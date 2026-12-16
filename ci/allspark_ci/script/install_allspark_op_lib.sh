#!/bin/bash
# ACLIB 算子库安装脚本
#
# 用法:
#   bash ci/allspark_ci/script/install_allspark_op_lib.sh                    # 使用配置中的制品来源
#   bash ci/allspark_ci/script/install_allspark_op_lib.sh --tarball <PATH>   # 从本地 tarball 安装
#   bash ci/allspark_ci/script/install_allspark_op_lib.sh --url <URL>        # 从 artifactory 拉取并安装
#   bash ci/allspark_ci/script/install_allspark_op_lib.sh --url <URL> --npu-version GX819X
#
# 从算子库包中提取 ACLIB 库文件，将 .h 头文件安装到 <ACLIB_ROOT>/include/，
# 将 x86/aarch64 架构算子库以规范名 libop.so 安装到 <ACLIB_ROOT>/lib/x86|aarch64/。
# ggml AllSpark 后端通过 SONAME libop.so 加载算子库。
# Only real libop.so is installed; no library aliases are created.
# 如果包内携带 liballspark_plugins.so，也保留原名安装到同一架构目录。
# 默认安装根为 $PROJECT_DIR/.deps/aclib，可用环境变量 ALLSPARK_ACLIB_ROOT 覆盖。
# 编译期 CMake 从该环境变量读取安装根，头文件在 <root>/include。
#
# 算子库来源（优先级从高到低）:
#   1. --url URL：指定算子库下载链接，支持两种形式：
#      - 目录前缀（以 / 结尾）：自动解析最新日期子目录并下载
#        <base>/YYYYMMDD/develop_YYYYMMDD_tests.tar.gz，如
#        https://artifactory.nioint.com/artifactory/b2-allspark-daily-generic-local/Components/oplib/daily/develop/
#      - 完整 tar.gz 链接：直接下载
#   2. --tarball PATH：显式使用本地 tarball；
#   3. 按 depend_version 的 ACLIB_VERSION 拉包。debug 时固定拉 debug；develop 时 debug 构建拉 debug、
#      release 构建拉 develop；版本号（如 0.1.1）时两种构建都拉 release/<版本>/aclib-ggml-<版本>-...。
#      ALLSPARK_ACLIB_VERSION、ALLSPARK_OPLIB_URL / --url 可覆盖。
#      从环境变量 ALLSPARK_ARTIFACTORY_PASSWORD 读取 Artifactory 凭据。
#
# 选项:
#   --tarball PATH     本地 tarball 路径（仅显式指定时使用）
#   --url URL          artifactory 算子库 tar.gz 下载链接（与 --tarball 二选一，优先）
#   --npu-version VER  GX819X、GX819U、GX819C、GX815P 或 GX815E（默认 GX815P）
#   -h, --help         显示帮助信息

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/dependency_config.source"
source "$SCRIPT_DIR/allspark_platform.source"
# ACLIB 算子库安装根：默认 .deps/aclib（与 runtime/sim 同级），由 ALLSPARK_ACLIB_ROOT 覆盖。
ACLIB_DIR="${ALLSPARK_ACLIB_ROOT:-$PROJECT_DIR/.deps/aclib}"
ACLIB_INCLUDE_DIR="$ACLIB_DIR/include"
ACLIB_LIB_X86_DIR="$ACLIB_DIR/lib/x86"
ACLIB_LIB_AARCH64_DIR="$ACLIB_DIR/lib/aarch64"

# ACLIB packages must provide a real libop.so with the same SONAME.
ACLIB_LIBRARY_NAME="libop.so"

validate_aclib_library() {
    local library="$1"
    local soname
    [[ -f "$library" && ! -L "$library" ]] || {
        echo "[ERROR] ACLIB requires a regular libop.so: $library" >&2
        return 1
    }
    soname="$(readelf -d "$library" 2>/dev/null | sed -n 's/.*(SONAME).*\[\([^]]*\)\].*/\1/p')"
    [[ "$soname" == "libop.so" ]] || {
        echo "[ERROR] ACLIB libop.so must have SONAME libop.so, got: $soname" >&2
        return 1
    }
}

# Match the chip directory in both current and historical archives.
archive_chip_pattern() {
    case "$1" in
        GX815[PE]|GX815[PE]_FPGA|GX819[XUC]|GX819[XUC]_FPGA)
            printf '(%s|N%s%s)' "$1" 93 "${1:5}"
            ;;
        *) printf '%s' "$1" ;;
    esac
}

find_aclib_files() {
    local arch="$1" library="$2"
    shift 2
    find "$WORK_DIR" -regextype posix-extended \
        -regex ".*/${arch}/${ARCHIVE_CHIP_PATTERN}/[^/]+" -type f -name "$library" "$@"
}

find_aclib_library() {
    local legacy target_arch
    legacy="$(find_aclib_files "$1" libop.so -print -quit)"
    if [[ -n "$legacy" ]]; then printf '%s\n' "$legacy"; return; fi
    target_arch="${ALLSPARK_TARGET_ARCH:-$(uname -m)}"
    if [[ ( "$1" == x86 && "$target_arch" == x86_64 ) || ( "$1" == arm && "$target_arch" == aarch64 ) ]]; then
        [[ ! -L "$WORK_DIR/lib/libop.so" && -f "$WORK_DIR/lib/libop.so" ]] && printf '%s\n' "$WORK_DIR/lib/libop.so"
    fi
    return 0
}

install_extra_arch_libraries() {
    local arch_subdir="$1"
    local output_dir="$2"
    local extra_files

    extra_files=$(find_aclib_files "$arch_subdir" "*.so*" \
        ! -name "$ACLIB_LIBRARY_NAME" \
        ! -name "libhpcdnn.so" \
        ! -name "liballspark_plugins.so" \
        -print 2>/dev/null || true)
    if [ -z "$extra_files" ]; then
        return
    fi

    while IFS= read -r so_file; do
        local so_name
        so_name="$(basename "$so_file")"
        cp -f "$so_file" "$output_dir/$so_name"
        chmod +x "$output_dir/$so_name"
        echo "  ✓ $so_file -> $output_dir/$so_name"
    done <<< "$extra_files"
}

# 默认 tarball 路径
TARBALL="$PROJECT_DIR/op_lib_release.tar.gz"
# 是否显式指定 --tarball
TARBALL_EXPLICIT=0
# artifactory 下载链接（空 = 未显式指定 --url）
OPLIB_URL=""
# 默认 artifactory release 源（固定名，始终指向最新包）；可用 ALLSPARK_OPLIB_URL 覆盖
DEFAULT_OPLIB_URL="${ALLSPARK_OPLIB_URL:-}"
EXPECTED_SHA256="${ALLSPARK_ACLIB_SHA256:-}"
PRINT_CONFIG=0
# NPU 版本子目录（包内为 oplib/{x86,arm}/<NPU>/...）
NPU_VERSION="GX815P"
DOWNLOAD_DIR=""
WORK_DIR=""

# 解析参数
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tarball)
      [[ $# -ge 2 ]] || { echo "Missing tarball path." >&2; exit 2; }
      TARBALL="$2"
      TARBALL_EXPLICIT=1
      shift 2
      ;;
    --url)
      [[ $# -ge 2 ]] || { echo "Missing operator-library URL." >&2; exit 2; }
      OPLIB_URL="$2"
      shift 2
      ;;
    --npu-version)
      [[ $# -ge 2 ]] || { echo "Missing NPU version for --npu-version." >&2; exit 2; }
      NPU_VERSION="$2"
      shift 2
      ;;
    --print-config)
      PRINT_CONFIG=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--tarball PATH | --url URL] [--npu-version GX819X|GX819U|GX819C|GX815P|GX815E]"
      echo ""
      echo "ACLIB_VERSION=debug: both build modes fetch debug."
      echo "ACLIB_VERSION=develop: debug build fetches debug, release build fetches develop."
      echo "ACLIB_VERSION=<version>: both build modes fetch release/<version>/aclib-ggml-<version>-..."
      echo "ALLSPARK_ACLIB_VERSION overrides the configured value. The chip ID selects the ACLib product."
      echo ""
      echo "Extract ACLIB operator library from tarball (local or artifactory) and install to:"
      echo "  $ACLIB_INCLUDE_DIR        (headers)"
      echo "  $ACLIB_LIB_X86_DIR        (x86_64 .so, installed as $ACLIB_LIBRARY_NAME)"
      echo "  $ACLIB_LIB_AARCH64_DIR    (aarch64 .so, installed as $ACLIB_LIBRARY_NAME)"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

allspark_aclib_product "$NPU_VERSION" >/dev/null || exit 2
ARCHIVE_CHIP_PATTERN="$(archive_chip_pattern "$NPU_VERSION")"

# ==========================================
# 1. 检查输入 / 拉取算子库包
# ==========================================
echo "==========================================="
echo "  ACLIB 算子库安装脚本"
echo "==========================================="
echo ""

# 来源决策：--url 优先，其次显式 tarball，否则使用当前平台的默认包。
if [ -z "$OPLIB_URL" ] && [ "$TARBALL_EXPLICIT" -eq 0 ]; then
    if [[ -z "$DEFAULT_OPLIB_URL" ]]; then
        aclib_platform="${ALLSPARK_PLATFORM:-${ALLSPARK_TARGET_ARCH:-$(uname -m)}}"
        build_mode="${ALLSPARK_BUILD_MODE:-release}"
        DEFAULT_OPLIB_URL="$(allspark_aclib_url "$aclib_platform" "$NPU_VERSION" "$build_mode")" || exit 1
        echo "  ACLIB package (ACLIB_VERSION=$(allspark_aclib_version "$aclib_platform"), ${build_mode}, ${NPU_VERSION}):"
    fi
    OPLIB_URL="$DEFAULT_OPLIB_URL"
    echo "  Fetching the latest default release source:"
    echo "    $OPLIB_URL"
fi

if [[ "$PRINT_CONFIG" == "1" ]]; then
    printf 'aclib_url=%s\naclib_tarball=%s\naclib_npu=%s\naclib_sha256=%s\n' \
        "$OPLIB_URL" "$([[ "$TARBALL_EXPLICIT" == 1 ]] && printf '%s' "$TARBALL")" "$NPU_VERSION" "$EXPECTED_SHA256"
    exit 0
fi

dependency_require_sha256 "$EXPECTED_SHA256" "ACLIB"

# 优先从 artifactory URL 拉取；否则使用本地 tarball
if [ -n "$OPLIB_URL" ]; then
    AUTH_USER="${ALLSPARK_ARTIFACTORY_USER:-allspark_common.s}"
    AUTH_PASSWORD="${ALLSPARK_ARTIFACTORY_PASSWORD:-${ARTIFACTORY_PASSWORD:-}}"
    if [ -z "$AUTH_PASSWORD" ]; then
        echo "[ERROR] Artifactory password is required. Set ALLSPARK_ARTIFACTORY_PASSWORD." >&2
        exit 1
    fi

    # 目录前缀（以 / 结尾）时，自动解析最新日期子目录并拼接包名：
    #   <base>/YYYYMMDD/develop_YYYYMMDD_tests.tar.gz
    # 完整 URL（指向 tar.gz）时直接使用。
    if [[ "$OPLIB_URL" == */ ]]; then
        echo "  Resolving latest package under: $OPLIB_URL"
        LATEST_DATE="$(
            curl -s --user "${AUTH_USER}:${AUTH_PASSWORD}" "$OPLIB_URL" |
                grep -oE '[0-9]{8}/' | tr -d '/' | sort | tail -1
        )"
        if [ -z "$LATEST_DATE" ]; then
            echo "[ERROR] No YYYYMMDD package directories found under: $OPLIB_URL" >&2
            exit 1
        fi
        OPLIB_URL="${OPLIB_URL}${LATEST_DATE}/develop_${LATEST_DATE}_tests.tar.gz"
        echo "  Latest package: $OPLIB_URL"
    fi

    echo "  URL: $OPLIB_URL"
    echo "  NPU version: $NPU_VERSION"

    DOWNLOAD_DIR="$(mktemp -d)"
    trap 'rm -rf "$WORK_DIR" "$DOWNLOAD_DIR"' EXIT
    echo "  Download to: $DOWNLOAD_DIR/oplib.tar.gz"
    curl --fail --location --retry 3 --connect-timeout 20 \
        --user "${AUTH_USER}:${AUTH_PASSWORD}" \
        "$OPLIB_URL" --output "$DOWNLOAD_DIR/oplib.tar.gz"
    TARBALL="$DOWNLOAD_DIR/oplib.tar.gz"
    echo "  Download done ($(du -h "$TARBALL" | cut -f1))."
else
    if [ ! -f "$TARBALL" ]; then
        echo "[ERROR] Tarball not found: $TARBALL" >&2
        echo "  (hint: pass --url <artifactory-oplib-url> to pull from artifactory)" >&2
        exit 1
    fi
    echo "  Tarball: $TARBALL"
    echo "  NPU version: $NPU_VERSION"
fi

dependency_verify_sha256 "$TARBALL" "$EXPECTED_SHA256" || {
    echo "[ERROR] ACLIB package checksum mismatch: $TARBALL" >&2
    exit 1
}

for dir in "$ACLIB_INCLUDE_DIR" "$ACLIB_LIB_X86_DIR" "$ACLIB_LIB_AARCH64_DIR"; do
    mkdir -p "$dir"
done

# ==========================================
# 2. 解压到临时目录
# ==========================================
WORK_DIR=$(mktemp -d)
trap 'rm -rf "$WORK_DIR" "$DOWNLOAD_DIR"' EXIT
echo "  Extract to: $WORK_DIR"

tar -xzf "$TARBALL" -C "$WORK_DIR"
echo "  Extract done."

for header in op_api.h op_attrs.h op_types.h; do
    if ! find "$WORK_DIR" -name "$header" -type f -print -quit | grep -q .; then
        echo "[ERROR] Package is missing $header" >&2
        exit 1
    fi
done

# Validate current archive contents before changing an existing install.
for arch in x86 arm; do
    candidate="$(find_aclib_library "$arch")"
    if [[ -n "$candidate" ]]; then
        validate_aclib_library "$candidate"
        machine="$(readelf -h "$candidate" | sed -n 's/^[[:space:]]*Machine:[[:space:]]*//p')"
        case "$arch:$machine" in x86:*X86-64*|arm:*AArch64*) ;; *) echo "[ERROR] Wrong ELF architecture for $arch: $machine" >&2; exit 1 ;; esac
    elif [[ "$arch" == arm && "${ALLSPARK_TARGET_ARCH:-$(uname -m)}" == aarch64 ]] ||
         [[ "$arch" == x86 && "${ALLSPARK_TARGET_ARCH:-$(uname -m)}" == x86_64 ]]; then
        echo "[ERROR] Package is missing $arch ${NPU_VERSION}/libop.so" >&2
        exit 1
    fi
done

# ==========================================
# 3. 安装头文件
# ==========================================
echo ""
echo "[1/3] Installing headers..."

HEADER_FILES=("op_api.h" "op_attrs.h" "op_types.h")
INSTALLED_COUNT=0

for hdr in "${HEADER_FILES[@]}"; do
    # 在解压目录中查找头文件（可能在任意架构子目录下）
    found=$(find "$WORK_DIR" -name "$hdr" -type f 2>/dev/null | head -1)
    if [ -n "$found" ]; then
        cp -f "$found" "$ACLIB_INCLUDE_DIR/$hdr"
        echo "  ✓ $hdr -> $ACLIB_INCLUDE_DIR/$hdr"
        INSTALLED_COUNT=$((INSTALLED_COUNT + 1))
    else
        echo "  ⚠ $hdr not found in tarball"
    fi
done

if [ $INSTALLED_COUNT -eq 0 ]; then
    echo "[ERROR] No header files found in tarball." >&2
    exit 1
fi

# ==========================================
# 4. 安装 x86 架构 .so
# ==========================================
echo ""
echo "[2/3] Installing x86_64 library..."

ACLIB_X86_SO_FILE="$(find_aclib_library x86)"
if [ -z "$ACLIB_X86_SO_FILE" ]; then
    echo "  ⚠ No x86_64 libop.so found for ${NPU_VERSION} in tarball (skipped)"
else
    rm -f "$ACLIB_LIB_X86_DIR/libop.so" "$ACLIB_LIB_X86_DIR/libhpcdnn.so"
    cp -f "$ACLIB_X86_SO_FILE" "$ACLIB_LIB_X86_DIR/$ACLIB_LIBRARY_NAME"
    chmod +x "$ACLIB_LIB_X86_DIR/$ACLIB_LIBRARY_NAME"
    echo "  ✓ $ACLIB_X86_SO_FILE -> $ACLIB_LIB_X86_DIR/$ACLIB_LIBRARY_NAME"

fi

install_extra_arch_libraries "x86" "$ACLIB_LIB_X86_DIR"

X86_PLUGIN_FILES=$(find_aclib_files x86 liballspark_plugins.so -print 2>/dev/null || true)
if [ -n "$X86_PLUGIN_FILES" ]; then
    while IFS= read -r so_file; do
        cp -f "$so_file" "$ACLIB_LIB_X86_DIR/liballspark_plugins.so"
        chmod +x "$ACLIB_LIB_X86_DIR/liballspark_plugins.so"
        echo "  ✓ $so_file -> $ACLIB_LIB_X86_DIR/liballspark_plugins.so"
        break
    done <<< "$X86_PLUGIN_FILES"
fi

# ==========================================
# 5. 安装 aarch64 架构 .so
# ==========================================
echo ""
echo "[3/3] Installing aarch64 library..."

ACLIB_ARM_SO_FILE="$(find_aclib_library arm)"
if [ -z "$ACLIB_ARM_SO_FILE" ]; then
    echo "  ⚠ No aarch64 libop.so found for ${NPU_VERSION} in tarball (skipped)"
else
    rm -f "$ACLIB_LIB_AARCH64_DIR/libop.so" "$ACLIB_LIB_AARCH64_DIR/libhpcdnn.so"
    cp -f "$ACLIB_ARM_SO_FILE" "$ACLIB_LIB_AARCH64_DIR/$ACLIB_LIBRARY_NAME"
    chmod +x "$ACLIB_LIB_AARCH64_DIR/$ACLIB_LIBRARY_NAME"
    echo "  ✓ $ACLIB_ARM_SO_FILE -> $ACLIB_LIB_AARCH64_DIR/$ACLIB_LIBRARY_NAME"

fi

install_extra_arch_libraries "arm" "$ACLIB_LIB_AARCH64_DIR"

ARM_PLUGIN_FILES=$(find_aclib_files arm liballspark_plugins.so -print 2>/dev/null || true)
if [ -n "$ARM_PLUGIN_FILES" ]; then
    while IFS= read -r so_file; do
        cp -f "$so_file" "$ACLIB_LIB_AARCH64_DIR/liballspark_plugins.so"
        chmod +x "$ACLIB_LIB_AARCH64_DIR/liballspark_plugins.so"
        echo "  ✓ $so_file -> $ACLIB_LIB_AARCH64_DIR/liballspark_plugins.so"
        break
    done <<< "$ARM_PLUGIN_FILES"
fi

# ==========================================
# 6. 验证安装结果
# ==========================================
echo ""
echo "==========================================="
echo "  安装验证"
echo "==========================================="

ERRORS=0

echo "  Headers:"
for hdr in "${HEADER_FILES[@]}"; do
    if [ -f "$ACLIB_INCLUDE_DIR/$hdr" ]; then
        echo "    ✓ $ACLIB_INCLUDE_DIR/$hdr"
    else
        echo "    ✗ $ACLIB_INCLUDE_DIR/$hdr (NOT FOUND)"
        ERRORS=$((ERRORS + 1))
    fi
done

echo "  x86_64 library:"
for so_file in "$ACLIB_LIB_X86_DIR"/*.so; do
    if [ -f "$so_file" ]; then
        echo "    ✓ $so_file ($(du -h "$so_file" | cut -f1))"
    fi
done

echo "  aarch64 library:"
for so_file in "$ACLIB_LIB_AARCH64_DIR"/*.so; do
    if [ -f "$so_file" ]; then
        echo "    ✓ $so_file ($(du -h "$so_file" | cut -f1))"
    fi
done

if [ $ERRORS -gt 0 ]; then
    echo ""
    echo "  ⚠ $ERRORS errors during installation."
    exit 1
fi

# 记录来源（供发布侧生成 deps-lock / deps.json 指纹）
if [ -f "${TARBALL:-}" ]; then
    package_name="$(basename "$TARBALL")"
    [[ -z "$OPLIB_URL" ]] || package_name="${OPLIB_URL##*/}"
    {
        printf 'aclib_package\t%s\n' "$package_name"
        printf 'aclib_url\t%s\n' "${OPLIB_URL:-local:${TARBALL}}"
        printf 'aclib_package_sha256\t%s\n' "$(sha256sum "$TARBALL" | awk '{print $1}')"
        printf 'aclib_npu_version\t%s\n' "$NPU_VERSION"
    } > "$ACLIB_DIR/source.tsv"
fi

echo ""
echo "  安装完成 ✓"
