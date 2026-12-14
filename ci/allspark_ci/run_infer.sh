#!/usr/bin/env bash
# Run the GX815P Build and Test stages from a PCIe Host.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash ci/allspark_ci/run_infer.sh
       bash ci/allspark_ci/run_infer.sh test --run-dir DIR
       bash ci/allspark_ci/run_infer.sh check-host --run-dir DIR
       bash ci/allspark_ci/run_infer.sh doctor
Build the current ggml working tree and test it on the assigned inference card.
check-host validates the Host without accessing the card. doctor also checks
the active Device Runtime profile under the card lock, without updating it.

Environment overrides:
  ALLSPARK_SOURCE_MODE      worktree (default) or checkout (require clean tracked files)
  ALLSPARK_INFER_IMAGE       Local Ubuntu 24.04 ADK image
  ALLSPARK_INFER_SDK_DIR     SDK cache (default: ~/.cache/ggml/allspark-infer)
  ALLSPARK_PCIE_DEVICE      Optional assigned PCIe device
  ALLSPARK_INFER_DEVICE_HOST  Board SSH host (default: 192.168.21.100)
  GX815P_INFER_DEVICE_PASSWORD_FILE  PyTorch password file (default: /home/nio/.ssh/infer-device-password)
  ALLSPARK_INFER_KERNEL_BUFFER_MODE  apply (default) or check
  ALLSPARK_INFER_WORKER      Board worker name for check mode (default: npu_worker)
  ALLSPARK_INFER_PROFILE     Board Runtime profile for check mode
  GX815P_HOST_IDK_ROOT       Host IDK root (default: /usr/local/idk)
USAGE
}

fail() { printf 'AllSpark inference CI: %s\n' "$*" >&2; exit 2; }

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
action=${1:-all}
case $# in
    0) ;;
    1) [[ "$action" == doctor ]] || fail "expected doctor" ;;
    3) [[ ( "$action" == test || "$action" == check-host ) && "$2" == --run-dir && -n "$3" ]] \
           || fail "expected test or check-host followed by --run-dir DIR" ;;
    *) usage >&2; exit 2 ;;
esac

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
image=${ALLSPARK_INFER_IMAGE:-sha256:ec75c94ffd6ba259359c03b6b4ef4289204908510a986e4c88ccc6254036150a}
idk=$(realpath -m "${GX815P_HOST_IDK_ROOT:-${IDK_ROOT:-/usr/local/idk}}")
pcie=${ALLSPARK_PCIE_DEVICE:-}
lock_root=/var/lock/ggml-allspark

container=""
preflight_dir=""
cleanup() {
    if [[ -n "$container" ]]; then
        docker stop -t 15 "$container" >/dev/null 2>&1 || true
        docker rm -f "$container" >/dev/null 2>&1 || true
    fi
    if [[ -n "$preflight_dir" ]]; then rm -rf -- "$preflight_dir"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

preflight_fail() {
    if [[ "$action" == doctor ]]; then
        if [[ -f "$preflight_dir/card-before.log" ]]; then cat "$preflight_dir/card-before.log" >&2; fi
        fail "$1"
    fi
    printf 'Infer preflight failed: %s\n' "$1" >&2
    local report_args=("${runner[@]}" test "${contract[@]}" --card-config "$container_report"
                       --card-preflight-error "$1")
    if [[ -n "$container" ]]; then
        docker exec --user "$owner" "$container" "${report_args[@]}" || true
    else
        docker run --pull=never "${common_args[@]}" --user "$owner" "${preflight_mount[@]}" "$image" \
            -c 'exec "$@"' bash "${report_args[@]}" || true
    fi
    exit 2
}

# Query the Host inventory before Build. Only Test and doctor open a board shell under the card lock.
check_host() {
    local tool device library selected
    card_args=(--report "$preflight_dir/card-config.json" --worker="${ALLSPARK_INFER_WORKER:-npu_worker}"
               --profile-env="${ALLSPARK_INFER_PROFILE:-}")
    if [[ "$action" != doctor ]]; then
        card_args+=(--mode "${ALLSPARK_INFER_KERNEL_BUFFER_MODE:-apply}")
    fi
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 8))' || preflight_fail "Host requires Python 3.8 or later"
    for tool in npu-smi ssh sshpass sha256sum flock docker; do
        command -v "$tool" >/dev/null || preflight_fail "missing Host tool: $tool"
    done
    selected=$(python3 -B "$here/script/infer_card_config.py" "${card_args[@]}" --pcie "$pcie" --validate-only) \
        || preflight_fail "${selected:-cannot select an inference card}"
    pcie=$selected
    card_index=${pcie##*_c}
    card_args+=(--pcie "$pcie")
    printf '[PASS] PCIe device %s and Host SSH configuration\n' "$pcie"
    [[ -c "$pcie" ]] || preflight_fail "missing device: $pcie"
    for device in /dev/nxc2c_pcie_ctrl /dev/dma_heap/system /dev/udmabuf; do
        [[ -c "$device" ]] || preflight_fail "missing device: $device"
    done
    for library in libruntime.so libinference_api.so; do
        [[ -f "$idk/lib/$library" ]] || preflight_fail "missing Host IDK library: $idk/lib/$library"
    done
    docker image inspect "$image" >/dev/null \
        || preflight_fail "set ALLSPARK_INFER_IMAGE to an installed Ubuntu 24.04 ADK image"
    printf '[PASS] Host tools, PCIe devices, IDK and Docker image\n'
}

lock_card() {
    local card_key card_lock
    mkdir -p "$lock_root" || preflight_fail "cannot create card lock directory: $lock_root"
    card_key=$(stat -Lc '%t-%T' -- "$pcie") || preflight_fail "cannot identify PCIe device: $pcie"
    card_lock="$lock_root/$card_key.lock"
    [[ -e "$card_lock" ]] || touch "$card_lock" || preflight_fail "cannot create the lock for $pcie"
    # Reuse lock files previously created by the root user in the Test container.
    exec 8<"$card_lock" || preflight_fail "cannot open the lock for $pcie"
    flock -n 8 || preflight_fail "card $card_index is busy"
}

if [[ "$action" == doctor ]]; then
    preflight_dir=$(mktemp -d)
    check_host
    lock_card
    python3 -B "$here/script/infer_card_config.py" "${card_args[@]}" --mode check \
        || preflight_fail "read-only Device Runtime check failed"
    printf '[PASS] Card idle, SSH and board Python available, active Kernel Buffer 256 MiB\n'
    exit 0
fi

checkout=$(git -C "$repo" rev-parse HEAD)
if (( $# )); then
    run_dir=$(realpath -m "$3")
    run=$run_dir
    run_directory_hash=$(printf '%s' "$run_dir" | sha256sum)
    ALLSPARK_RUN_ID=${ALLSPARK_RUN_ID:-infer-${run_directory_hash%% *}}
    ALLSPARK_EXPECTED_COMMIT=${ALLSPARK_EXPECTED_COMMIT:-$checkout}
    export ALLSPARK_SOURCE_MODE="${ALLSPARK_SOURCE_MODE:-checkout}"
else
    mkdir -p "$repo/out/allspark-infer"
    run=$(mktemp -d "$repo/out/allspark-infer/manual.XXXXXX")
    run_dir="$run/ci-run"
    mkdir -p "$run_dir"
    ALLSPARK_RUN_ID=${run##*/}
    ALLSPARK_EXPECTED_COMMIT=$checkout
    export ALLSPARK_SOURCE_MODE="${ALLSPARK_SOURCE_MODE:-worktree}"
fi
[[ "$ALLSPARK_EXPECTED_COMMIT" == "$checkout" ]] || fail "checkout HEAD does not match ALLSPARK_EXPECTED_COMMIT"
[[ "$ALLSPARK_RUN_ID" =~ ^[A-Za-z0-9_.-]+$ ]] || fail "invalid run ID"
export ALLSPARK_EXPECTED_COMMIT ALLSPARK_RUN_ID
printf 'Infer source %s (%s, HEAD %s)\nRun directory %s\n' "$repo" "$ALLSPARK_SOURCE_MODE" "$ALLSPARK_EXPECTED_COMMIT" "$run"

common_args=(--rm --init --entrypoint /bin/bash
    -v "$repo:$repo:ro" -w "$repo" -v "$run_dir:$run_dir"
    -e ALLSPARK_EXPECTED_COMMIT -e ALLSPARK_RUN_ID -e ALLSPARK_SOURCE_MODE
    -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e "GIT_CONFIG_VALUE_0=$repo"
    -e GIT_OPTIONAL_LOCKS=0)

# Git worktrees and separate git dirs can keep metadata outside the source mount.
git_dir=$(git -C "$repo" rev-parse --absolute-git-dir)
git_common_dir=$(cd "$repo" && realpath -- "$(git rev-parse --git-common-dir)")
if [[ "$git_common_dir" != "$repo/"* ]]; then
    common_args+=(-v "$git_common_dir:$git_common_dir:ro")
fi
if [[ "$git_dir" != "$repo/"* && "$git_dir" != "$git_common_dir" && "$git_dir" != "$git_common_dir/"* ]]; then
    common_args+=(-v "$git_dir:$git_dir:ro")
fi
owner="$(id -u):$(id -g)"

mkdir -p "$run_dir"
exec 7>>"$run_dir/.infer-test.lock"
flock -n 7 || fail "Test is already using $run_dir"
preflight_dir=$(mktemp -d "$run_dir/.card-preflight.XXXXXX")
container_report=/run/allspark-card-preflight/card-config.json
runner=(python3 -B "$here/runner.py")
timeout=${ALLSPARK_CASE_TIMEOUT:-600}
contract=(--target infer --run-dir "$run_dir" --commit "$ALLSPARK_EXPECTED_COMMIT" --run-id "$ALLSPARK_RUN_ID"
          --timeout "${timeout%s}")
preflight_mount=(-v "$preflight_dir:/run/allspark-card-preflight:ro")

check_host
if [[ "$action" == check-host ]]; then exit 0; fi

if [[ "$action" == all ]]; then
    sdk=$(realpath -m "${ALLSPARK_INFER_SDK_DIR:-$HOME/.cache/ggml/allspark-infer}")
    mkdir -p "$sdk/downloads"
    build_args=(-v "$sdk:$sdk" -e "ALLSPARK_DEPENDENCY_CACHE_DIR=$sdk/downloads"
        -e ALLSPARK_ARTIFACTORY_PASSWORD -e ARTIFACTORY_PASSWORD -e ALLSPARK_ARTIFACTORY_USER
        -e ALLSPARK_ACLIB_TARBALL -e ALLSPARK_ACLIB_SHA256 -e GX815P_INFER_RUNTIME_SHA256 -e GX815P_INFER_RUNTIME_TARBALL_URL
        -e ALLSPARK_CASE_TIMEOUT -e CCACHE_DISABLE=1 -e CMAKE_GENERATOR=Ninja
        -e "CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-8}")
    container="ggml-infer-$ALLSPARK_RUN_ID-build"
    docker run "${common_args[@]}" --name "$container" --user "$owner" "${build_args[@]}" "$image" \
        ci/allspark_ci/run.sh build --target infer --run-dir "$run_dir" 2>&1 | tee "$run/build-console.log"
    container=""
    digest=$(sha256sum "$run_dir/prepared.json")
    export ALLSPARK_PREPARED_SHA256=${digest%% *}
    printf 'Retry Test with the same Host configuration and checkout:\n'
    printf 'ALLSPARK_EXPECTED_COMMIT=%q ALLSPARK_RUN_ID=%q ALLSPARK_PREPARED_SHA256=%q ' \
        "$ALLSPARK_EXPECTED_COMMIT" "$ALLSPARK_RUN_ID" "$ALLSPARK_PREPARED_SHA256"
    printf 'bash ci/allspark_ci/run_infer.sh test --run-dir %q\n' "$run_dir"
fi

lock_card

# The Test container stays available for manifest verification and reporting.
container=$(docker run "${common_args[@]}" -d --name "ggml-infer-${preflight_dir##*.}-test" --ulimit core=0 \
    --device "$pcie" --device /dev/nxc2c_pcie_ctrl \
    --device /dev/dma_heap/system --device /dev/udmabuf \
    -v "$idk:$idk:ro" "${preflight_mount[@]}" \
    -e "GX815P_HOST_IDK_ROOT=$idk" -e "ALLSPARK_CARD_CONFIG_REPORT=$container_report" \
    -e ALLSPARK_CASE_TIMEOUT \
    "$image" -c '
        stop_test() {
            if read -r test_pid 2>/dev/null </run/allspark-test.pid; then
                kill -TERM "$test_pid" 2>/dev/null || true
                while [[ -e /run/allspark-test.pid ]]; do sleep 0.1; done
            fi
            exit 0
        }
        trap stop_test INT TERM
        sleep infinity &
        wait
    ') || preflight_fail "cannot start Infer Test container"

if [[ -z "${ALLSPARK_PREPARED_SHA256:-}" ]]; then
    digest=$(sha256sum "$run_dir/prepared.json" 2>&1) || preflight_fail "$digest"
    export ALLSPARK_PREPARED_SHA256=${digest%% *}
fi
contract+=(--manifest-sha256 "$ALLSPARK_PREPARED_SHA256")
payload_sha=$(docker exec "$container" "${runner[@]}" payload-sha256 "${contract[@]}" 2>&1) || preflight_fail "$payload_sha"
[[ "$payload_sha" =~ ^[0-9a-f]{64}$ ]] || preflight_fail "invalid payload SHA-256 from Test container"
verification=$(cd "$run_dir" && printf '%s  payload.tgz\n' "$payload_sha" | sha256sum -c - 2>&1) || preflight_fail "$verification"
printf '%s\n' "$verification"

preflight_status=0
python3 -B "$here/script/infer_card_config.py" "${card_args[@]}" || preflight_status=$?
if [[ -f "$preflight_dir/card-before.log" ]]; then cp "$preflight_dir/card-before.log" "$run/card-before.log"; fi
(( preflight_status == 0 )) || preflight_fail "Device Runtime configuration check failed"

docker exec -e ALLSPARK_PREPARED_SHA256 "$container" bash -c '
    run_dir=$1
    owner=$2
    finish_test() {
        [[ ! -d "$run_dir/results" ]] || chown -hR -- "$owner" "$run_dir/results"
        rm -f /run/allspark-test.pid
    }
    trap finish_test EXIT
    bash ci/allspark_ci/run.sh test --target infer --run-dir "$run_dir" &
    test_pid=$!
    printf "%s\n" "$test_pid" >/run/allspark-test.pid
    wait "$test_pid"
' bash "$run_dir" "$owner" 2>&1 | tee "$run/test-console.log" &
wait "$!"

printf 'Reports: %s/results/{final-result.json,junit.xml}\n' "$run_dir"
