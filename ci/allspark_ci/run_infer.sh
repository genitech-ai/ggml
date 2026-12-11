#!/usr/bin/env bash
# Run the GX815P Build and Test stages from a PCIe Host.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash ci/allspark_ci/run_infer.sh [--board ID --config FILE]
       bash ci/allspark_ci/run_infer.sh test --run-dir DIR [--board ID --config FILE]
Build the current ggml working tree and test it on the assigned inference card.

Environment overrides:
  ALLSPARK_SOURCE_MODE      worktree (default) or checkout (require clean tracked files)
  ALLSPARK_INFER_IMAGE       Local Ubuntu 24.04 ADK image
  ALLSPARK_INFER_SDK_DIR     SDK cache (default: ~/.cache/ggml/allspark-infer)
  ALLSPARK_PCIE_DEVICE      Assigned PCIe device (default: /dev/nxc2c_pcie_c0)
  ALLSPARK_INFER_BOARD      Assigned board ID
  ALLSPARK_INFER_CONFIG     Site JSON mapping of Infer board IDs
  ALLSPARK_INFER_CARD_CONFIG  Legacy Host PCIe-to-ADB mapping
  ALLSPARK_INFER_ADB_PORT   ADB server port override
  GX815P_HOST_IDK_ROOT       Host IDK root (default: /usr/local/idk)
USAGE
}

fail() { printf 'AllSpark inference CI: %s\n' "$*" >&2; exit 2; }

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/script/board_options.source"
board=${ALLSPARK_INFER_BOARD:-}
board_config=${ALLSPARK_INFER_CONFIG:-}
parse_board_options "$@"
repo=$(git -C "$here" rev-parse --show-toplevel)
image=${ALLSPARK_INFER_IMAGE:-sha256:ec75c94ffd6ba259359c03b6b4ef4289204908510a986e4c88ccc6254036150a}
idk=$(realpath -m "${GX815P_HOST_IDK_ROOT:-${IDK_ROOT:-/usr/local/idk}}")
lock_root=/var/lock/ggml-allspark

docker image inspect "$image" >/dev/null || fail "set ALLSPARK_INFER_IMAGE to an installed Ubuntu 24.04 ADK image"
checkout=$(git -C "$repo" rev-parse HEAD)
if (( test_only )); then
    run_dir=$(realpath -m "$run_dir")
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

mkdir -p "$run_dir"
exec 7>>"$run_dir/.infer-test.lock"
flock -n 7 || fail "Test is already using $run_dir"
preflight_dir=$(mktemp -d "$run_dir/.card-preflight.XXXXXX")
card_report="$preflight_dir/card-config.json"
container_report=/run/allspark-card-preflight/card-config.json
runner=(python3 -B "$here/runner.py")
timeout=${ALLSPARK_CASE_TIMEOUT:-600}
contract=(--target infer --run-dir "$run_dir" --commit "$ALLSPARK_EXPECTED_COMMIT" --run-id "$ALLSPARK_RUN_ID"
          --timeout "${timeout%s}")
preflight_mount=(-v "$preflight_dir:/run/allspark-card-preflight:ro")

preflight_fail() {
    local report_args=("${runner[@]}" test "${contract[@]}" --card-config "$container_report" --card-preflight-error "$1")
    if [[ -n "$container" ]]; then
        docker exec --user "$owner" "$container" "${report_args[@]}" || true
    else
        docker run "${common_args[@]}" --user "$owner" "${preflight_mount[@]}" "$image" \
            -c 'exec "$@"' bash "${report_args[@]}" || true
    fi
    exit 2
}

card_config=(python3 -B "$here/script/infer_card_config.py")
if [[ -n "$board" || -n "$board_config" ]]; then
    card_args=(--board "$board")
    mapping=$board_config
    requested_pcie=${ALLSPARK_PCIE_DEVICE:-}
else
    card_args=()
    mapping=${ALLSPARK_INFER_CARD_CONFIG:-}
    requested_pcie=${ALLSPARK_PCIE_DEVICE:-/dev/nxc2c_pcie_c0}
fi
[[ -z "$mapping" ]] || card_args+=(--mapping "$mapping")
pcie=$("${card_config[@]}" --print-pcie "${card_args[@]}" --pcie "$requested_pcie" 2>&1) || preflight_fail "$pcie"
printf 'Infer Test Host %s, board %s, PCIe %s\n' "$(hostname)" "${board:-legacy}" "$pcie"

if (( ! test_only )); then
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
fi

[[ -c "$pcie" && "$pcie" =~ ^/dev/nxc2c_pcie_c([0-9]+)$ ]] || preflight_fail "invalid PCIe device: $pcie"
card_index=${BASH_REMATCH[1]}
for device in /dev/nxc2c_pcie_ctrl /dev/dma_heap/system /dev/udmabuf; do
    [[ -c "$device" ]] || preflight_fail "missing device: $device"
done
for library in libruntime.so libinference_api.so; do
    [[ -f "$idk/lib/$library" ]] || preflight_fail "missing Host IDK library: $idk/lib/$library"
done
mkdir -p "$lock_root" || preflight_fail "cannot create card lock directory: $lock_root"
card_key=$(stat -Lc '%t-%T' -- "$pcie") || preflight_fail "cannot identify PCIe device: $pcie"
card_lock="$lock_root/$card_key.lock"
[[ -e "$card_lock" ]] || touch "$card_lock" || preflight_fail "cannot create the lock for $pcie"
# Reuse lock files previously created by the root user in the Test container.
exec 8<"$card_lock" || preflight_fail "cannot open the lock for $pcie"
flock -n 8 || preflight_fail "card $card_index is busy"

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

[[ -z "${ALLSPARK_INFER_ADB_PORT:-}" ]] || card_args+=(--adb-port "$ALLSPARK_INFER_ADB_PORT")
preflight_status=0
"${card_config[@]}" "${card_args[@]}" --pcie "$pcie" --card "$card_index" --report "$card_report" || preflight_status=$?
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
