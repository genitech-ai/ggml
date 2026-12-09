#!/usr/bin/env bash
# Build and test GX815P on the local simulator.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash ci/allspark_ci/run_sim.sh
Build the current ggml working tree and test it on the GX815P simulator.

Environment overrides:
  ALLSPARK_SIM_REF      Optional revision override (a different commit uses a separate checkout)
  ALLSPARK_SOURCE_MODE  worktree (default) or checkout (require clean tracked files)
  ALLSPARK_SIM_SDK_DIR  SDK cache (default: ~/.cache/ggml/allspark-sim)
USAGE
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
[[ $# == 0 ]] || { usage >&2; exit 2; }

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
head=$(git -C "$repo" rev-parse HEAD)
ref=${ALLSPARK_SIM_REF:-HEAD}
commit=$(git -C "$repo" rev-parse --verify --end-of-options "$ref^{commit}") || exit 2
sdk=$(realpath -m "${ALLSPARK_SIM_SDK_DIR:-$HOME/.cache/ggml/allspark-sim}")

mkdir -p "$repo/out/allspark-sim"
run=$(mktemp -d "$repo/out/allspark-sim/manual.XXXXXX")
source_dir="$repo"
run_dir="$run/ci-run"
export ALLSPARK_SOURCE_MODE="${ALLSPARK_SOURCE_MODE:-worktree}"
if [[ "$commit" != "$head" ]]; then
    source_dir="$run/source"
    git clone --quiet --local --no-checkout "$repo" "$source_dir"
    git -C "$source_dir" checkout --quiet --detach "$commit"
    if [[ ! -d "$source_dir/ci/allspark_ci" ]]; then
        cp -a "$here" "$source_dir/ci/"
    fi
    export ALLSPARK_SOURCE_MODE=checkout
fi
printf 'SIM source %s (%s, HEAD %s)\nRun directory %s\n' "$source_dir" "$ALLSPARK_SOURCE_MODE" "$commit" "$run"

export ALLSPARK_EXPECTED_COMMIT="$commit" ALLSPARK_RUN_ID="${run##*/}"
unset ALLSPARK_PREPARED_SHA256
export ALLSPARK_DEPENDENCY_CACHE_DIR="${ALLSPARK_DEPENDENCY_CACHE_DIR:-$sdk/downloads}"
if [[ -z "${ALLSPARK_ACLIB_TARBALL:-}" && -f "$sdk/aclib.tar.gz" ]]; then
    export ALLSPARK_ACLIB_TARBALL="$sdk/aclib.tar.gz"
fi
exec bash "$source_dir/ci/allspark_ci/run.sh" all --target sim --run-dir "$run_dir"
