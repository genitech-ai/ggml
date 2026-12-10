#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/dependency_config.source"
source "$SCRIPT_DIR/allspark_platform.source"
RUNTIME_ROOT_DEFAULT="$PROJECT_DIR/.deps/allspark_runtime"
DEPENDENCY_ROOT="${ALLSPARK_DEPENDENCY_ROOT:-$PROJECT_DIR/.deps}"
RUNTIME_URL="${ALLSPARK_RUNTIME_URL:-$(dependency_config_get RUNTIME_BASE_URL)}"
SIM_URL="${ALLSPARK_ESL_URL:-$(dependency_config_get SIM_BASE_URL)}"
CACHE_DIR="${ALLSPARK_DEPENDENCY_CACHE_DIR:-$DEPENDENCY_ROOT/downloads}"

read_config() {
  dependency_config_get "$1" "${2:-required}"
}

usage() {
  cat >&2 <<'EOF'
Usage: install_allspark_runtime.sh [options]
  --platform PLATFORM       x86_sim, x86_infer, or aarch64 (default: x86_sim)
  --npu-version VERSION     GX819X, GX819U, GX819C, GX815P, or GX815E (default: GX815P)
  --version VERSION          AllSpark Runtime version
  --version-ubuntu24 VERSION Ubuntu 24.04 Runtime version
  --subversion SUBVERSION    AllSpark Runtime subversion
  --root DIR                 AllSpark Runtime install root
  --sim-version VERSION      x86_sim only: v20, v21.2, v21.3, all, or none
  --print-config              Print configured versions
EOF
}

RUNTIME_VERSION=""
RUNTIME_VERSION_UBUNTU24=""
RUNTIME_SUBVERSION=""
RUNTIME_OVERRIDE=0
PRINT_CONFIG=0
RUNTIME_ROOT="${ALLSPARK_RUNTIME_ROOT:-}"
PLATFORM="${ALLSPARK_PLATFORM:-}"
NPU_VERSION="${TARGET_NPU_VERSION:-GX815P}"
SIM_SELECTION="${ALLSPARK_SIM_VERSION:-}"
SIM_EXPLICIT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform) [[ $# -ge 2 ]] || { usage; exit 2; }; PLATFORM="$2"; shift 2 ;;
    --npu-version) [[ $# -ge 2 ]] || { usage; exit 2; }; NPU_VERSION="$2"; shift 2 ;;
    -v|--version) [[ $# -ge 2 ]] || { usage; exit 2; }; RUNTIME_VERSION="$2"; RUNTIME_OVERRIDE=1; shift 2 ;;
    --version-ubuntu24) [[ $# -ge 2 ]] || { usage; exit 2; }; RUNTIME_VERSION_UBUNTU24="$2"; RUNTIME_OVERRIDE=1; shift 2 ;;
    -s|--subversion) [[ $# -ge 2 ]] || { usage; exit 2; }; RUNTIME_SUBVERSION="$2"; RUNTIME_OVERRIDE=1; shift 2 ;;
    --root) [[ $# -ge 2 ]] || { usage; exit 2; }; RUNTIME_ROOT="$2"; shift 2 ;;
    --sim-version) [[ $# -ge 2 ]] || { usage; exit 2; }; SIM_SELECTION="$2"; SIM_EXPLICIT=1; shift 2 ;;
    --print-config) PRINT_CONFIG=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

RUNTIME_VERSION="${RUNTIME_VERSION:-${ART_VERSION:-$(read_config ART_VERSION)}}"
RUNTIME_VERSION_UBUNTU24="${RUNTIME_VERSION_UBUNTU24:-${ART_VERSION_UBUNTU24:-$(read_config ART_VERSION_UBUNTU24)}}"
RUNTIME_SUBVERSION="${RUNTIME_SUBVERSION:-${ART_SUB_VERSION:-$(read_config ART_SUB_VERSION)}}"
PLATFORM="$(allspark_normalize_platform "${PLATFORM:-x86_sim}")" || exit 2
allspark_aclib_product "$NPU_VERSION" >/dev/null || exit 2
if [[ "$PLATFORM" == "x86_infer" ]]; then
  RUNTIME_ROOT_DEFAULT="${GX815P_INFER_RUNTIME_ROOT:-$PROJECT_DIR/.deps/gx815p_infer/runtime}"
elif [[ "$PLATFORM" == "aarch64" ]]; then
  RUNTIME_ROOT_DEFAULT="${ALLSPARK_AARCH64_RUNTIME_ROOT:-$DEPENDENCY_ROOT/runtime_aarch64}"
fi
if [[ "$PLATFORM" != "x86_sim" ]]; then
  if [[ "$SIM_EXPLICIT" == "1" && "$SIM_SELECTION" != "none" ]]; then
    echo "SIM is installed only for x86_sim; skipping --sim-version $SIM_SELECTION" >&2
  fi
  SIM_SELECTION="none"
elif [[ -z "$SIM_SELECTION" ]]; then
  SIM_SELECTION="$(allspark_sim_for_chip "$NPU_VERSION")"
fi
if [[ "$PLATFORM" == "x86_sim" ]]; then
  RUNTIME_ROOT="${RUNTIME_ROOT:-$RUNTIME_ROOT_DEFAULT/${RUNTIME_VERSION}.${RUNTIME_SUBVERSION}}"
  CANONICAL_RUNTIME_ROOT="$RUNTIME_ROOT_DEFAULT/${RUNTIME_VERSION}.${RUNTIME_SUBVERSION}"
else
  RUNTIME_ROOT="${RUNTIME_ROOT:-$RUNTIME_ROOT_DEFAULT}"
  CANONICAL_RUNTIME_ROOT="$RUNTIME_ROOT_DEFAULT"
fi

case "$SIM_SELECTION" in
  none|v20|v21.2|v21.3|all) ;;
  *) echo "Unsupported --sim-version: $SIM_SELECTION" >&2; exit 2 ;;
esac

infer_runtime_sha256() {
  if [[ -n "${GX815P_INFER_RUNTIME_TARBALL_URL:-}${GX815P_INFER_RUNTIME_SHA256:-}" ]]; then
    printf '%s\n' "${GX815P_INFER_RUNTIME_SHA256:-}"
  else
    read_config RUNTIME_X86_INFER_SHA256 optional
  fi
}

source /etc/os-release
refresh_sim_runtime=0
if [[ "$PLATFORM" == x86_sim && "${VERSION_ID:-}" == 24.04 && "${ALLSPARK_CI_REFRESH_SIM_RUNTIME:-0}" == 1 ]]; then
  refresh_sim_runtime=1
fi
if [[ "$PRINT_CONFIG" == "1" ]]; then
  printf 'config_file=%s\nruntime_version=%s\nruntime_subversion=%s\nsim_selection=%s\n' \
    "$DEPENDENCY_CONFIG_FILE" "$RUNTIME_VERSION" "$RUNTIME_SUBVERSION" "$SIM_SELECTION"
  printf 'platform=%s\nnpu_version=%s\n' "$PLATFORM" "$NPU_VERSION"
  if [[ "$PLATFORM" == "x86_infer" ]]; then
    printf 'runtime_mode=pcie\nruntime_url=%s\nruntime_sha256=%s\n' \
      "${GX815P_INFER_RUNTIME_TARBALL_URL:-$(read_config RUNTIME_X86_INFER_URL)}" "$(infer_runtime_sha256)"
  elif [[ "$PLATFORM" == "aarch64" ]]; then
    printf 'runtime_mode=aarch64\nruntime_url=%s\n' \
      "${GX815P_RUNTIME_URL:-$(read_config RUNTIME_AARCH64_ADK_URL)}"
  else
    download_version="$RUNTIME_VERSION"
    package_variant="$RUNTIME_VERSION"
    if [[ "${VERSION_ID:-}" == "24.04" ]]; then
      download_version="$RUNTIME_VERSION_UBUNTU24"
      package_variant="${download_version}.ubuntu24"
    fi
    printf 'runtime_mode=sim\nruntime_download_version=%s\nruntime_url=%s/%s/allspark-runtime_%s.%s.tar.gz\n' \
      "$download_version" "$RUNTIME_URL" "$download_version" "$package_variant" "$RUNTIME_SUBVERSION"
    if [[ "$refresh_sim_runtime" == 1 ]]; then printf 'runtime_fetch=latest\n'; fi
  fi
  printf 'sim_base_url=%s\nsim_version_v20=%s\nsim_version_v212=%s\nsim_version_v213=%s\n' \
    "$SIM_URL" "$(read_config SIM_VERSION_V20)" "$(read_config SIM_VERSION_V212)" "$(read_config SIM_VERSION_V213)"
  exit 0
fi
AUTH_USER="${ALLSPARK_ARTIFACTORY_USER:-allspark_common.s}"
AUTH_PASSWORD="${ALLSPARK_ARTIFACTORY_PASSWORD:-${ARTIFACTORY_PASSWORD:-}}"

download() {
  local url="$1" output="$2"
  [[ -n "$AUTH_PASSWORD" ]] || {
    echo "Artifactory password is required. Set ALLSPARK_ARTIFACTORY_PASSWORD." >&2
    exit 2
  }
  curl --fail --location --retry 3 --connect-timeout 20 \
    --user "${AUTH_USER}:${AUTH_PASSWORD}" "$url" --output "$output"
}

cache_archive() {
  local url="$1" package="$2" expected="$3"
  local cache_key
  cache_key="$(printf '%s' "$url" | sha256sum | awk '{print $1}')"
  if [[ "$expected" =~ ^[0-9a-fA-F]{64}$ ]]; then
    cache_key+="/${expected,,}"
  fi
  printf '%s/%s/%s\n' "$CACHE_DIR" "$cache_key" "$package"
}

fetch_archive() {
  local url="$1" archive="$2" expected="$3"
  mkdir -p "$(dirname "$archive")"
  if [[ ! -f "$archive" ]]; then
    local partial
    partial="$(mktemp "$(dirname "$archive")/.download.XXXXXX")"
    if ! download "$url" "$partial" || ! dependency_verify_sha256 "$partial" "$expected"; then
      rm -f "$partial"
      return 1
    fi
    mv "$partial" "$archive"
  fi
  dependency_verify_sha256 "$archive" "$expected"
}

verify_installed_source() {
  local root="$1" url="$2" expected="$3" library="$4" allow_external="${5:-0}"
  local source="$root/source.tsv" recorded_url="" recorded_sha="" recorded_file_sha=""
  if [[ -f "$source" ]]; then
    recorded_url="$(awk -F '\t' '$1 == "runtime_url" || $1 == "runtime_source" || $1 == "sim_url" {print $2; exit}' "$source")"
    recorded_sha="$(awk -F '\t' '$1 == "runtime_package_sha256" || $1 == "sim_package_sha256" {print $2; exit}' "$source")"
    recorded_file_sha="$(awk -F '\t' '$1 == "library_sha256" {print $2; exit}' "$source")"
  fi
  if [[ -n "$recorded_url" && "$recorded_url" != "$url" ]]; then
    if [[ "$allow_external" == "1" ]]; then
      echo "WARNING: using explicitly selected Runtime with different recorded source: $root ($recorded_url)" >&2
      expected=""
    else
      echo "Installed dependency source differs from configured URL: $root ($recorded_url != $url)" >&2
      return 1
    fi
  elif [[ -z "$recorded_url" && "$allow_external" == "1" ]]; then
    expected=""
  fi
  if [[ -n "$expected" && "$recorded_sha" != "$expected" ]]; then
    echo "Installed dependency SHA256 missing or differs from configuration: $root" >&2
    return 1
  fi
  if [[ -n "$library" ]]; then
    if [[ -n "$recorded_file_sha" ]]; then
      dependency_verify_sha256 "$root/$library" "$recorded_file_sha" || return 1
    else
      echo "WARNING: installed dependency lacks a verifiable library fingerprint: $root" >&2
    fi
  fi
  if [[ -z "$recorded_url" ]]; then
    echo "WARNING: installed dependency has no recorded source: $root" >&2
  fi
}

runtime_matches_aclib_abi() {
  local runtime_root="$1"
  local aclib_library="${ALLSPARK_ACLIB_LIBRARY:-}"
  if [[ -z "$aclib_library" ]]; then
    local aclib_root="${ALLSPARK_ACLIB_ROOT:-$PROJECT_DIR/.deps/aclib}"
    local aclib_arch_dir="$aclib_root/lib/x86"
    if [[ "${ALLSPARK_TARGET_ARCH:-$(uname -m)}" == "aarch64" ||
          "${ALLSPARK_TARGET_ARCH:-$(uname -m)}" == "arm64" ]]; then
      aclib_arch_dir="$aclib_root/lib/aarch64"
    fi
    aclib_library="$aclib_arch_dir/libop.so"
  fi
  local inference_library="$runtime_root/output/lib/libinference_api.so"
  [[ ! -f "$aclib_library" ]] && return 0
  [[ -f "$inference_library" ]] || return 1
  command -v nm >/dev/null 2>&1 || return 0

  local required_symbol
  required_symbol="$(
    nm -D --undefined-only "$aclib_library" 2>/dev/null |
      awk '$1 == "U" && /AContext.*SetOutputShape/ { print $NF; exit }'
  )"
  [[ -z "$required_symbol" ]] && return 0
  nm -D --defined-only "$inference_library" 2>/dev/null |
    grep -F -- "$required_symbol" >/dev/null
}

validate_infer_runtime() {
  local root="$1"
  python3 "$SCRIPT_DIR/infer_runtime.py" "$root" --normalize || {
    echo "Select a PCIe Mirage Host runtime with --root or ALLSPARK_RUNTIME_ROOT; move an invalid cache aside before reinstalling: $root" >&2
    return 1
  }
}

install_infer_runtime() {
  local url="${GX815P_INFER_RUNTIME_TARBALL_URL:-$(read_config RUNTIME_X86_INFER_URL)}"
  local expected
  expected="$(infer_runtime_sha256)"
  local package_name="${url##*/}"
  local archive
  archive="$(cache_archive "$url" "$package_name" "$expected")"
  if [[ -e "$RUNTIME_ROOT" || -L "$RUNTIME_ROOT" ]]; then
    validate_infer_runtime "$RUNTIME_ROOT"
    local allow_external=0 library=""
    if [[ -n "$expected" ]]; then
      library="output/lib/libruntime.so"
    elif [[ "$RUNTIME_ROOT" != "$CANONICAL_RUNTIME_ROOT" ]]; then
      allow_external=1
    fi
    [[ "$allow_external" == 1 ]] || dependency_require_sha256 "$expected" "PCIe Runtime"
    verify_installed_source "$RUNTIME_ROOT" "$url" "$expected" "$library" "$allow_external"
    return
  fi
  dependency_require_sha256 "$expected" "PCIe Runtime"
  mkdir -p "$(dirname "$RUNTIME_ROOT")"
  echo "Preparing PCIe Mirage Host runtime: $package_name" >&2
  fetch_archive "$url" "$archive" "$expected"
  local temp_root payload
  temp_root="$(mktemp -d "$(dirname "$RUNTIME_ROOT")/.infer-runtime.XXXXXX")"
  if ! tar -xzf "$archive" -C "$temp_root"; then
    rm -rf "$temp_root"
    return 1
  fi
  payload="$temp_root"
  if [[ ! -d "$payload/output" && ! -d "$payload/host_lib" ]]; then
    local -a entries=("$temp_root"/*)
    if [[ ${#entries[@]} == 1 && -d "${entries[0]}" ]]; then
      payload="${entries[0]}"
    fi
  fi
  if ! validate_infer_runtime "$payload"; then
    rm -rf "$temp_root"
    return 1
  fi
  {
    printf 'runtime_package\t%s\n' "$package_name"
    printf 'runtime_url\t%s\n' "$url"
    printf 'runtime_package_sha256\t%s\n' "$(sha256sum "$archive" | awk '{print $1}')"
    printf 'runtime_mode\tpcie\n'
    printf 'library_sha256\t%s\n' "$(sha256sum "$payload/output/lib/libruntime.so" | awk '{print $1}')"
  } > "$payload/source.tsv"
  mv "$payload" "$RUNTIME_ROOT"
  [[ "$payload" == "$temp_root" ]] || rm -rf "$temp_root"
}

write_runtime_source() {
  local root="$1" url="$2" package_name="$3" download_version="$4" archive_sha="$5"
  local library_sha source_file
  library_sha="$(sha256sum "$root/output/lib/libruntime.so" | awk '{print $1}')"
  source_file="$(mktemp "$root/.source.tsv.XXXXXX")"
  {
    printf 'runtime_package\t%s\n' "$package_name"
    printf 'runtime_url\t%s\n' "$url"
    printf 'runtime_package_sha256\t%s\n' "$archive_sha"
    printf 'runtime_version\t%s\n' "$download_version"
    printf 'runtime_subversion\t%s\n' "$RUNTIME_SUBVERSION"
    printf 'library_sha256\t%s\n' "$library_sha"
  } > "$source_file"
  mv -fT "$source_file" "$root/source.tsv"
}

install_latest_sim_runtime() (
  set -e
  local url="$1" package_name="$2" download_version="$3"
  local archive_sha archive selected_runtime
  mkdir -p "$CACHE_DIR" "$(dirname "$RUNTIME_ROOT")"
  sim_runtime_download="$(mktemp "$CACHE_DIR/.sim-runtime.XXXXXX")"
  sim_runtime_unpack=""
  trap 'rm -f -- "$sim_runtime_download"; if [[ -n "$sim_runtime_unpack" ]]; then rm -rf -- "$sim_runtime_unpack"; fi' EXIT
  download "$url" "$sim_runtime_download"
  archive_sha="$(sha256sum "$sim_runtime_download" | awk '{print $1}')"
  selected_runtime="$RUNTIME_ROOT-$archive_sha"

  # Download again on every build. Reuse an installation only for the same archive.
  if [[ ! -d "$selected_runtime" ]]; then
    sim_runtime_unpack="$(mktemp -d "$(dirname "$RUNTIME_ROOT")/.runtime.XXXXXX")"
    tar -xzf "$sim_runtime_download" -C "$sim_runtime_unpack"
    if [[ ! -f "$sim_runtime_unpack/output/lib/libruntime.so" ]]; then
      echo "Invalid Runtime package: output/lib/libruntime.so not found." >&2
      return 1
    fi
    write_runtime_source "$sim_runtime_unpack" "$url" "$package_name" "$download_version" "$archive_sha"
    mv -T "$sim_runtime_unpack" "$selected_runtime"
  else
    write_runtime_source "$selected_runtime" "$url" "$package_name" "$download_version" "$archive_sha"
  fi
  archive="$(cache_archive "$url" "$package_name" "$archive_sha")"
  mkdir -p "$(dirname "$archive")"
  mv -fT "$sim_runtime_download" "$archive"
  printf 'Downloaded SIM Runtime SHA-256: %s\n' "$archive_sha" >&2
  printf '%s\n' "$selected_runtime"
)

install_runtime() {
  local download_version="$RUNTIME_VERSION"
  local package_variant="$RUNTIME_VERSION"
  if [[ "${VERSION_ID:-}" == "24.04" ]]; then
    download_version="$RUNTIME_VERSION_UBUNTU24"
    package_variant="${download_version}.ubuntu24"
  fi
  local package_name="allspark-runtime_${package_variant}.${RUNTIME_SUBVERSION}.tar.gz"
  local url="${RUNTIME_URL}/${download_version}/${package_name}"
  echo "Runtime package: $url" >&2
  if [[ "$refresh_sim_runtime" == 1 ]]; then
    RUNTIME_ROOT="$(install_latest_sim_runtime "$url" "$package_name" "$download_version")"
    return
  fi
  local expected="" archive
  if [[ "$RUNTIME_OVERRIDE" == "0" && -z "${ALLSPARK_RUNTIME_URL:-}${ART_VERSION:-}${ART_VERSION_UBUNTU24:-}${ART_SUB_VERSION:-}${ALLSPARK_RUNTIME_VERSION:-}${ALLSPARK_RUNTIME_SUBVERSION:-}" ]]; then
    if [[ "${VERSION_ID:-}" == "24.04" ]]; then
      expected="$(read_config ART_SHA256_UBUNTU24 optional)"
    else
      expected="$(read_config ART_SHA256 optional)"
    fi
  fi
  archive="$(cache_archive "$url" "$package_name" "$expected")"

  if [[ -f "$RUNTIME_ROOT/output/lib/libruntime.so" ]] &&
     ! runtime_matches_aclib_abi "$RUNTIME_ROOT"; then
    echo "Existing AllSpark Runtime is incompatible with the ACLIB operator library (libop.so); using a versioned install root." >&2
    RUNTIME_ROOT="${DEPENDENCY_ROOT}/allspark_runtime/${package_variant}.${RUNTIME_SUBVERSION}"
  fi
  if [[ -f "$RUNTIME_ROOT/output/lib/libruntime.so" ]]; then
    local allow_external=0
    [[ "$RUNTIME_ROOT" == "$CANONICAL_RUNTIME_ROOT" ]] || allow_external=1
    [[ "$allow_external" == 1 ]] || dependency_require_sha256 "$expected" "Runtime"
    verify_installed_source "$RUNTIME_ROOT" "$url" "$expected" "output/lib/libruntime.so" "$allow_external"
  fi

  local downloaded=0
  if [[ ! -f "$RUNTIME_ROOT/output/lib/libruntime.so" ]] ||
     ! runtime_matches_aclib_abi "$RUNTIME_ROOT"; then
    dependency_require_sha256 "$expected" "Runtime"
    mkdir -p "$(dirname "$RUNTIME_ROOT")"
    fetch_archive "$url" "$archive" "$expected"
    local temp_root
    temp_root="$(mktemp -d "$(dirname "$RUNTIME_ROOT")/.runtime.XXXXXX")"
    tar -xzf "$archive" -C "$temp_root"
    [[ -f "$temp_root/output/lib/libruntime.so" ]] || {
      rm -rf "$temp_root"
      echo "Invalid Runtime package: output/lib/libruntime.so not found." >&2
      exit 1
    }
    [[ ! -e "$RUNTIME_ROOT" ]] || {
      rm -rf "$temp_root"
      echo "Runtime root exists but is incomplete: $RUNTIME_ROOT" >&2
      exit 1
    }
    mv "$temp_root" "$RUNTIME_ROOT"
    downloaded=1
  fi

  # 仅在本次实际安装时记录来源（复用既有 Runtime 时不覆盖其 source.tsv，
  # 例如 aarch64 的 ADK Runtime 由 prepare_runtime.sh 写入）
  if [[ "$downloaded" == "1" && -f "$archive" ]]; then
    write_runtime_source "$RUNTIME_ROOT" "$url" "$package_name" "$download_version" \
      "$(sha256sum "$archive" | awk '{print $1}')"
  fi

  printf '%s\n' "$RUNTIME_ROOT"
}

install_sim() {
  local name="$1" version="$2" subversion="$3" ubuntu_subversion="$4" sha_key="$5"
  local package_subversion="$subversion"
  local expected
  if [[ "${VERSION_ID:-}" == "24.04" ]]; then
    package_subversion="ubuntu24.${ubuntu_subversion}"
    sha_key="${sha_key}_UBUNTU24"
  fi
  expected="$(read_config "$sha_key" optional)"
  [[ -z "${ALLSPARK_ESL_URL:-}" ]] || expected=""
  dependency_require_sha256 "$expected" "$name"
  local package_name="${version}.${package_subversion}.tar.gz"
  local url="${SIM_URL}/${version}/${package_name}" archive
  archive="$(cache_archive "$url" "$package_name" "$expected")"
  local target="$DEPENDENCY_ROOT/$name"

  if [[ -f "$target/lib/libjarvis.so" && -f "$target/config/simulation.yaml" ]]; then
    verify_installed_source "$target" "$url" "$expected" "lib/libjarvis.so"
    echo "Using existing ${name}: ${target}" >&2
    return
  fi
  mkdir -p "$DEPENDENCY_ROOT"
  fetch_archive "$url" "$archive" "$expected"
  local temp_root
  temp_root="$(mktemp -d "$DEPENDENCY_ROOT/.${name}.XXXXXX")"
  tar -xzf "$archive" -C "$temp_root"
  [[ -f "$temp_root/config/simulation.yaml" ]] || {
    rm -rf "$temp_root"
    echo "Invalid ${name} package: config/simulation.yaml not found." >&2
    exit 1
  }
  [[ -f "$temp_root/lib/libjarvis.so" ]] || {
    rm -rf "$temp_root"
    echo "Invalid ${name} package: lib/libjarvis.so not found." >&2
    exit 1
  }
  [[ ! -e "$target" ]] || {
    rm -rf "$temp_root"
    echo "Simulator root exists but is incomplete: $target" >&2
    exit 1
  }
  mv "$temp_root" "$target"

  # 记录来源（供 deps-lock 使用）
  if [[ -f "$archive" ]]; then
    {
      printf 'sim_name\t%s\n' "$name"
      printf 'sim_package\t%s\n' "$package_name"
      printf 'sim_url\t%s\n' "$url"
      printf 'sim_package_sha256\t%s\n' "$(sha256sum "$archive" | awk '{print $1}')"
      printf 'library_sha256\t%s\n' "$(sha256sum "$target/lib/libjarvis.so" | awk '{print $1}')"
    } > "$target/source.tsv"
  fi
}

install_adk_runtime() {
  local url="${GX815P_RUNTIME_URL:-$(read_config RUNTIME_AARCH64_ADK_URL)}"
  local expected="${GX815P_RUNTIME_SHA256:-}"
  if [[ -z "${GX815P_RUNTIME_URL:-}" && -z "$expected" ]]; then
    expected="$(read_config RUNTIME_AARCH64_ADK_SHA256 optional)"
  fi
  local package_name="${url##*/}"
  local archive
  archive="$(cache_archive "$url" "$package_name" "$expected")"
  if [[ -f "$RUNTIME_ROOT/output/lib/libruntime.so" ]]; then
    local allow_external=0
    if [[ "${ALLSPARK_CI_ASIC_RUNTIME:-0}" != 1 && "$RUNTIME_ROOT" != "$CANONICAL_RUNTIME_ROOT" ]]; then
      allow_external=1
    fi
    [[ "$allow_external" == 1 ]] || dependency_require_sha256 "$expected" "aarch64 Runtime"
    verify_installed_source "$RUNTIME_ROOT" "$url" "$expected" "output/lib/libruntime.so" "$allow_external"
    return
  fi
  dependency_require_sha256 "$expected" "aarch64 Runtime"
  mkdir -p "$(dirname "$RUNTIME_ROOT")"
  echo "Preparing aarch64 ADK runtime: $package_name" >&2
  fetch_archive "$url" "$archive" "$expected"
  local temp_root payload
  temp_root="$(mktemp -d "$(dirname "$RUNTIME_ROOT")/.adk-runtime.XXXXXX")"
  if ! tar -xzf "$archive" -C "$temp_root"; then
    rm -rf "$temp_root"
    return 1
  fi
  payload="$temp_root"
  if [[ ! -f "$payload/output/lib/libruntime.so" ]]; then
    local -a entries=("$temp_root"/*)
    if [[ ${#entries[@]} == 1 && -d "${entries[0]}" && -f "${entries[0]}/output/lib/libruntime.so" ]]; then
      payload="${entries[0]}"
    fi
  fi
  [[ -f "$payload/output/lib/libruntime.so" ]] || {
    rm -rf "$temp_root"
    echo "Invalid aarch64 Runtime package: output/lib/libruntime.so not found." >&2
    return 1
  }
  {
    printf 'runtime_package\t%s\n' "$package_name"
    printf 'runtime_url\t%s\n' "$url"
    printf 'runtime_package_sha256\t%s\n' "$(sha256sum "$archive" | awk '{print $1}')"
    printf 'runtime_mode\taarch64\n'
    printf 'library_sha256\t%s\n' "$(sha256sum "$payload/output/lib/libruntime.so" | awk '{print $1}')"
  } > "$payload/source.tsv"
  mv "$payload" "$RUNTIME_ROOT"
  [[ "$payload" == "$temp_root" ]] || rm -rf "$temp_root"
}

case "$PLATFORM" in
  x86_infer) install_infer_runtime ;;
  aarch64) install_adk_runtime ;;
  *) install_runtime >/dev/null ;;
esac
case "$SIM_SELECTION" in
  v20|all) install_sim sim_v20 "$(read_config SIM_VERSION_V20)" "$(read_config SIM_SUB_VERSION_V20)" "$(read_config SIM_SUB_VERSION_V20_UBUNTU24)" SIM_SHA256_V20 ;;
esac
case "$SIM_SELECTION" in
  v21.2|all) install_sim sim_v21_2 "$(read_config SIM_VERSION_V212)" "$(read_config SIM_SUB_VERSION_V212)" "$(read_config SIM_SUB_VERSION_V212_UBUNTU24)" SIM_SHA256_V212 ;;
esac
case "$SIM_SELECTION" in
  v21.3|all) install_sim sim_v21_3 "$(read_config SIM_VERSION_V213)" "$(read_config SIM_SUB_VERSION_V213)" "$(read_config SIM_SUB_VERSION_V213_UBUNTU24)" SIM_SHA256_V213 ;;
esac

printf '%s\n' "$RUNTIME_ROOT"
