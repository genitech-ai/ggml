#!/usr/bin/env bash
# Install the runtime, ACLIB, and (x86_sim only) simulator for one platform
# and chip, then write a sourceable environment file.
#
#   bash ci/allspark_ci/script/install_allspark_deps.sh --platform x86_sim --npu-version GX815P
#   bash ci/allspark_ci/script/install_allspark_deps.sh --platform x86_infer --npu-version GX815P --build-mode release
#   bash ci/allspark_ci/script/install_allspark_deps.sh --platform aarch64 --npu-version GX819X
#
# x86_infer and aarch64 do not install a simulator.
# ACLIB_VERSION=develop uses ACLIB debug or develop by build mode. A version such as 0.1.1 uses release/<version>/aclib-ggml-<version>-...
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/dependency_config.source"
source "$SCRIPT_DIR/allspark_platform.source"

PLATFORM=""
NPU_VERSION=""
BUILD_MODE="${ALLSPARK_BUILD_MODE:-release}"
RUNTIME_ROOT="${ALLSPARK_RUNTIME_ROOT:-}"
PRINT_CONFIG=0

usage() {
  cat >&2 <<'EOF'
Usage: install_allspark_deps.sh --platform x86_sim|x86_infer|aarch64 --npu-version GX819X|GX819U|GX819C|GX815P|GX815E
       [--build-mode debug|release] [--runtime-root DIR] [--print-config]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform) [[ $# -ge 2 ]] || { usage; exit 2; }; PLATFORM="$2"; shift 2 ;;
    --npu-version) [[ $# -ge 2 ]] || { usage; exit 2; }; NPU_VERSION="$2"; shift 2 ;;
    --build-mode) [[ $# -ge 2 ]] || { usage; exit 2; }; BUILD_MODE="$2"; shift 2 ;;
    --runtime-root) [[ $# -ge 2 ]] || { usage; exit 2; }; RUNTIME_ROOT="$2"; shift 2 ;;
    --print-config) PRINT_CONFIG=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

[[ -n "$PLATFORM" && -n "$NPU_VERSION" ]] || { usage; exit 2; }
PLATFORM="$(allspark_normalize_platform "$PLATFORM")" || exit 2
case "$PLATFORM" in
  x86_sim|x86_infer|aarch64) ;;
  *) echo "Select platform x86_sim, x86_infer, or aarch64" >&2; exit 2 ;;
esac
allspark_aclib_product "$NPU_VERSION" >/dev/null || exit 2
case "$BUILD_MODE" in
  debug|release) ;;
  *) echo "Unsupported build mode: $BUILD_MODE (debug|release)" >&2; exit 2 ;;
esac

SIM_SELECTION="none"
SIM_HOME=""
if [[ "$PLATFORM" == "x86_sim" ]]; then
  SIM_SELECTION="$(allspark_sim_for_chip "$NPU_VERSION")"
  SIM_HOME="${ALLSPARK_DEPENDENCY_ROOT:-$PROJECT_DIR/.deps}/$(allspark_sim_dirname "$SIM_SELECTION")"
fi
ACLIB_URL="$(allspark_aclib_url "$PLATFORM" "$NPU_VERSION" "$BUILD_MODE")"
ACLIB_ROOT="${ALLSPARK_ACLIB_ROOT:-$PROJECT_DIR/.deps/aclib}"

if [[ "$PRINT_CONFIG" == "1" ]]; then
  printf 'platform=%s\nnpu_version=%s\nbuild_mode=%s\nsim_selection=%s\naclib_url=%s\n' \
    "$PLATFORM" "$NPU_VERSION" "$BUILD_MODE" "$SIM_SELECTION" "$ACLIB_URL"
  exit 0
fi

RUNTIME_ARGS=(--platform "$PLATFORM" --npu-version "$NPU_VERSION" --sim-version "$SIM_SELECTION")
[[ -n "$RUNTIME_ROOT" ]] && RUNTIME_ARGS+=(--root "$RUNTIME_ROOT")
RUNTIME_ROOT="$(
  ALLSPARK_PLATFORM="$PLATFORM" ALLSPARK_BUILD_MODE="$BUILD_MODE" \
    "$SCRIPT_DIR/install_allspark_runtime.sh" "${RUNTIME_ARGS[@]}"
)"

ACLIB_ARCH="$(allspark_aclib_arch "$PLATFORM")"
ACLIB_ARGS=(--npu-version "$NPU_VERSION" --url "$ACLIB_URL")
if [[ -n "${ALLSPARK_ACLIB_TARBALL:-}" ]]; then
  ACLIB_ARGS=(--npu-version "$NPU_VERSION" --tarball "$ALLSPARK_ACLIB_TARBALL")
fi
ALLSPARK_PLATFORM="$PLATFORM" ALLSPARK_BUILD_MODE="$BUILD_MODE" ALLSPARK_TARGET_ARCH="$ACLIB_ARCH" \
  "$SCRIPT_DIR/install_allspark_op_lib.sh" "${ACLIB_ARGS[@]}"

ENV_FILE="$(
  ALLSPARK_PLATFORM="$PLATFORM" \
    write_allspark_env_source "$PLATFORM" "$NPU_VERSION" "$RUNTIME_ROOT" "$ACLIB_ROOT" "$SIM_HOME"
)"
echo "Installed ${PLATFORM} ${NPU_VERSION} (${BUILD_MODE})."
echo "source ${ENV_FILE}"
