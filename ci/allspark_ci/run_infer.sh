#!/usr/bin/env bash
# Run the GX815P Build and Test stages from a PCIe Host.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash ci/allspark_ci/run_infer.sh
Build the current ggml working tree and test it on the assigned inference card.

Environment overrides:
  ALLSPARK_SOURCE_MODE      worktree (default) or checkout (require clean tracked files)
  ALLSPARK_INFER_IMAGE       Local Ubuntu 24.04 ADK image
  ALLSPARK_INFER_SDK_DIR     SDK cache (default: ~/.cache/ggml/allspark-infer)
  ALLSPARK_PCIE_DEVICE       Assigned PCIe device (default: /dev/nxc2c_pcie_c0)
  GX815P_HOST_IDK_ROOT       Host IDK root (default: /usr/local/idk)
USAGE
}

fail() { printf 'AllSpark inference CI: %s\n' "$*" >&2; exit 2; }

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
[[ $# == 0 ]] || { usage >&2; exit 2; }

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
image=${ALLSPARK_INFER_IMAGE:-sha256:ec75c94ffd6ba259359c03b6b4ef4289204908510a986e4c88ccc6254036150a}
sdk=$(realpath -m "${ALLSPARK_INFER_SDK_DIR:-$HOME/.cache/ggml/allspark-infer}")
idk=$(realpath -m "${GX815P_HOST_IDK_ROOT:-${IDK_ROOT:-/usr/local/idk}}")
pcie=${ALLSPARK_PCIE_DEVICE:-/dev/nxc2c_pcie_c0}
lock_root=/var/lock/ggml-allspark

docker image inspect "$image" >/dev/null || fail "set ALLSPARK_INFER_IMAGE to an installed Ubuntu 24.04 ADK image"
command -v npu-smi >/dev/null || fail "npu-smi is required on the inference Host"
[[ -c "$pcie" && "$pcie" =~ ^/dev/nxc2c_pcie_c([0-9]+)$ ]] || fail "invalid PCIe device: $pcie"
card_index=${BASH_REMATCH[1]}
for device in /dev/nxc2c_pcie_ctrl /dev/dma_heap/system /dev/udmabuf; do
    [[ -c "$device" ]] || fail "missing device: $device"
done
for library in libruntime.so libinference_api.so libnxc2c-pcie.so.4; do
    [[ -f "$idk/lib/$library" ]] || fail "missing Host IDK library: $idk/lib/$library"
done
mkdir -p "$lock_root" "$sdk/downloads" "$repo/out/allspark-infer"
card_key=$(stat -Lc '%t-%T' -- "$pcie")

run=$(mktemp -d "$repo/out/allspark-infer/manual.XXXXXX")
run_dir="$run/ci-run"
mkdir -p "$run_dir"
ALLSPARK_EXPECTED_COMMIT=$(git -C "$repo" rev-parse HEAD)
ALLSPARK_RUN_ID=${run##*/}
export ALLSPARK_EXPECTED_COMMIT ALLSPARK_RUN_ID
export ALLSPARK_SOURCE_MODE="${ALLSPARK_SOURCE_MODE:-worktree}"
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
build_args=(-v "$sdk:$sdk" -e "ALLSPARK_DEPENDENCY_CACHE_DIR=$sdk/downloads"
    -e ALLSPARK_ARTIFACTORY_PASSWORD -e ARTIFACTORY_PASSWORD -e ALLSPARK_ARTIFACTORY_USER
    -e ALLSPARK_CASE_TIMEOUT -e CCACHE_DISABLE=1 -e CMAKE_GENERATOR=Ninja
    -e "CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-8}")
if [[ -f "$sdk/aclib.tar.gz" ]]; then
    build_args+=(-e "ALLSPARK_ACLIB_TARBALL=$sdk/aclib.tar.gz")
fi

cleanup() {
    docker stop -t 15 "$container" >/dev/null 2>&1 || true
    docker rm -f "$container" >/dev/null 2>&1 || true
}
container="ggml-infer-$ALLSPARK_RUN_ID-build"
trap cleanup EXIT
trap 'exit 130' INT TERM

docker run "${common_args[@]}" --name "$container" --user "$owner" "${build_args[@]}" "$image" \
    ci/allspark_ci/run.sh build --target infer --run-dir "$run_dir" 2>&1 | tee "$run/build-console.log"

card_status=$(npu-smi info -t process -i "$card_index" -c 0)
printf '%s\n' "$card_status" | tee "$run/card-before.log"
[[ "$card_status" == *'No running npu_worker process'* ]] || fail "card $card_index is busy"

digest=$(sha256sum "$run_dir/prepared.json")
export ALLSPARK_PREPARED_SHA256=${digest%% *}
container="ggml-infer-$ALLSPARK_RUN_ID-test"

docker run "${common_args[@]}" --name "$container" --ulimit core=0 \
    --device "$pcie" --device /dev/nxc2c_pcie_ctrl \
    --device /dev/dma_heap/system --device /dev/udmabuf \
    -v "$idk:$idk:ro" -v "$lock_root:/card-locks" \
    -e "GX815P_HOST_IDK_ROOT=$idk" -e "ALLSPARK_CARD_LOCK=/card-locks/$card_key.lock" \
    -e ALLSPARK_PREPARED_SHA256 \
    "$image" -c '
        trap '\''[[ ! -d "$1/results" ]] || chown -hR -- "$2" "$1/results"'\'' EXIT
        bash ci/allspark_ci/run.sh test --target infer --run-dir "$1" &
        test_pid=$!
        trap '\''kill -TERM "$test_pid" 2>/dev/null || true; wait "$test_pid"; exit 130'\'' INT TERM
        wait "$test_pid"
    ' bash "$run_dir" "$owner" 2>&1 | tee "$run/test-console.log"

printf 'Reports: %s/results/{final-result.json,junit.xml}\n' "$run_dir"
