#!/usr/bin/env bash
# Cross-compile ggml and run the frozen test plan on the assigned ASIC board.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash ci/allspark_ci/run_asic.sh
       bash ci/allspark_ci/run_asic.sh test --run-dir DIR

Environment overrides:
  ALLSPARK_ASIC_TOOLCHAIN_FILE  Preinstalled AArch64 ADK CMake toolchain (Build)
  ALLSPARK_ASIC_SDK_DIR        Dependency cache (default: ~/.cache/ggml/allspark-asic)
  ALLSPARK_ASIC_CONFIG         Optional override for config/asic_boards.json
  ALLSPARK_ASIC_BOARD          Locked board ID, e.g. p1a or p1b (Test)
  ALLSPARK_ASIC_BOARD_TMPDIR   Local scratch directory on the A-core (default: /tmp)
  GX815P_HOST_PASSWORD_FILE    Upper-host Jenkins Secret File
  GX815P_BOARD_PASSWORD_FILE   A-core Jenkins Secret File
  GX815P_KERNELBUFFER_POLICY   check (default) or apply on managed boards
  ALLSPARK_SOURCE_MODE         worktree (manual Build default) or checkout
  ALLSPARK_PREPARED_SHA256     Build's prepared.json digest (standalone Test)
USAGE
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)

if (( $# == 0 )); then
    mkdir -p "$repo/out/allspark-asic"
    run=$(mktemp -d "$repo/out/allspark-asic/manual.XXXXXX")
    run_dir="$run/ci-run"
    export ALLSPARK_RUN_ID="${run##*/}"
    export ALLSPARK_SOURCE_MODE="${ALLSPARK_SOURCE_MODE:-worktree}"
    sdk=$(realpath -m "${ALLSPARK_ASIC_SDK_DIR:-$HOME/.cache/ggml/allspark-asic}")
    export ALLSPARK_DEPENDENCY_CACHE_DIR="${ALLSPARK_DEPENDENCY_CACHE_DIR:-$sdk/downloads}"
    if [[ -z "${ALLSPARK_ACLIB_TARBALL:-}" && -f "$sdk/aclib.tar.gz" ]]; then
        export ALLSPARK_ACLIB_TARBALL="$sdk/aclib.tar.gz"
    fi
    printf 'ASIC run directory %s\n' "$run"
    # The ASIC build writes its console output to ci-run/build.log.
    if ! bash "$here/run.sh" build --target asic --run-dir "$run_dir"; then
        exit 2
    fi
    digest=$(sha256sum "$run_dir/prepared.json")
    export ALLSPARK_PREPARED_SHA256=${digest%% *}
else
    [[ $# == 3 && "$1" == test && "$2" == --run-dir && -n "$3" ]] || { usage >&2; exit 2; }
    run_dir=$(realpath -m "$3")
    run=$run_dir
fi

checkout=$(git -C "$repo" rev-parse HEAD)
run_directory_hash=$(printf '%s' "$run_dir" | sha256sum)
commit=${ALLSPARK_EXPECTED_COMMIT:-$checkout}
run_id=${ALLSPARK_RUN_ID:-asic-${run_directory_hash%% *}}
[[ "$commit" == "$checkout" ]] || { echo "AllSpark ASIC CI: checkout HEAD does not match Build commit" >&2; exit 2; }
exec python3 -B "$here/script/asic.py" test "$run_dir" "$commit" "$run_id" "$run/test-console.log"
