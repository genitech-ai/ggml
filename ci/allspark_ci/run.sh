#!/usr/bin/env bash
# Run GX815P ggml tests on SIM, PCIe inference cards or ASIC boards.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash ci/allspark_ci/run.sh {config|build|verify|test|all} --target {sim|infer|asic} [--run-dir DIR]
  config  Print the resolved AllSpark SDK configuration, without downloading.
  build   Install pinned SDKs, compile ggml tests and freeze the payload.
  verify  Check the Build identity, test plan and payload digest.
  test    Verify and unpack the payload, then execute the frozen tests.
  all     Build and test on this runner.
USAGE
}

fail() { echo "AllSpark CI: $*" >&2; exit 2; }

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
installer="$here/script"
action=${1:-}
case "$action" in
    -h|--help) usage; exit 0 ;;
    config|build|verify|test|all) shift ;;
    *) usage >&2; exit 2 ;;
esac
target=""
run_dir=""
while (( $# )); do
    case "$1" in
        --target|--run-dir)
            [[ $# -ge 2 && -n "$2" ]] || fail "missing value for $1"
            if [[ "$1" == --target ]]; then target=$2; else run_dir=$2; fi
            shift 2 ;;
        *) fail "unknown option $1" ;;
    esac
done
case "$target" in sim|infer|asic) ;; *) fail "select --target sim, infer or asic" ;; esac
run_dir=$(realpath -m "${run_dir:-$repo/out/allspark/$target}")
idk=$(realpath -m "${GX815P_HOST_IDK_ROOT:-${IDK_ROOT:-/usr/local/idk}}")
deps="$run_dir/$target/deps"
build="$run_dir/$target/build"
case "$target" in
    sim) platform=x86_sim; aclib_arch=x86; export ALLSPARK_CI_REFRESH_SIM_RUNTIME=1 ;;
    infer) platform=x86_infer; aclib_arch=x86 ;;
    asic) platform=aarch64; aclib_arch=aarch64; export ALLSPARK_CI_ASIC_RUNTIME=1 ;;
esac

if [[ "$action" == config || "$action" == build || "$action" == all ]]; then
    export ALLSPARK_RUNTIME_VERSION_FILE="${ALLSPARK_RUNTIME_VERSION_FILE:-$installer/depend_version}"
    source "$installer/dependency_config.source"
    source "$installer/allspark_platform.source"
    case "${ALLSPARK_BUILD_MODE:-release}" in
        release) build_type=Release ;;
        debug) build_type=Debug ;;
        *) fail "unsupported build mode: $ALLSPARK_BUILD_MODE" ;;
    esac
    default_aclib_sha=""
    if [[ "$target" == sim ]]; then
        aclib_version=$(allspark_aclib_version "$platform")
        case "$aclib_version:$build_type" in
            debug:*|develop:Debug) default_aclib_sha=$(dependency_config_get ACLIB_GX815P_X86_DEBUG_SHA256 optional) ;;
            develop:Release) default_aclib_sha=$(dependency_config_get ACLIB_GX815P_X86_RELEASE_SHA256 optional) ;;
        esac
    fi
    export ALLSPARK_ACLIB_SHA256="${ALLSPARK_ACLIB_SHA256:-$default_aclib_sha}"
fi

if [[ "$action" == config ]]; then
    bash "$installer/install_allspark_deps.sh" --platform "$platform" --npu-version GX815P --print-config
    bash "$installer/install_allspark_runtime.sh" --platform "$platform" --npu-version GX815P --print-config
    printf 'aclib_sha256=%s\n' "$ALLSPARK_ACLIB_SHA256"
    if [[ "$target" == infer ]]; then printf 'test_idk_root=%s\n' "$idk"; fi
    if [[ "$target" == asic ]]; then
        printf 'toolchain_file=%s\n' "${ALLSPARK_ASIC_TOOLCHAIN_FILE:-}"
    fi
    exit 0
fi

source_mode=${ALLSPARK_SOURCE_MODE:-checkout}
case "$source_mode" in
    checkout|worktree) ;;
    *) fail "ALLSPARK_SOURCE_MODE must be checkout or worktree" ;;
esac

checkout=$(git -C "$repo" rev-parse HEAD)
commit=${ALLSPARK_EXPECTED_COMMIT:-$checkout}
run_directory_hash=$(printf '%s' "$run_dir" | sha256sum)
run_id=${ALLSPARK_RUN_ID:-$target-${run_directory_hash%% *}}
[[ "$commit" =~ ^[0-9a-f]{40}$ && "$run_id" =~ ^[A-Za-z0-9_.-]+$ ]] || fail "invalid checkout SHA or run ID"
[[ "$checkout" == "$commit" ]] || fail "checkout HEAD does not match ALLSPARK_EXPECTED_COMMIT"
timeout=${ALLSPARK_CASE_TIMEOUT:-600}
timeout=${timeout%s}
[[ "$timeout" =~ ^[1-9][0-9]*$ ]] || fail "ALLSPARK_CASE_TIMEOUT must be a positive number of seconds"

infer_test() {
    export ALLSPARK_EXPECTED_COMMIT="$commit" ALLSPARK_RUN_ID="$run_id" ALLSPARK_SOURCE_MODE="$source_mode"
    exec bash "$here/run_infer.sh" test --run-dir "$run_dir"
}

if [[ "$action" == test && "$target" == infer && -z "${ALLSPARK_CARD_CONFIG_REPORT:-}" ]]; then
    infer_test
fi
asic_test() {
    export ALLSPARK_EXPECTED_COMMIT="$commit" ALLSPARK_RUN_ID="$run_id" ALLSPARK_SOURCE_MODE="$source_mode"
    exec bash "$here/run_asic.sh" test --run-dir "$run_dir"
}

if [[ "$action" == test && "$target" == asic ]]; then
    asic_test
fi

runner=(python3 -B "$here/runner.py")
contract=(--target "$target" --run-dir "$run_dir" --commit "$commit" --run-id "$run_id"
          --timeout "$timeout" --idk "$idk")
[[ -z "${ALLSPARK_PREPARED_SHA256:-}" ]] || contract+=(--manifest-sha256 "$ALLSPARK_PREPARED_SHA256")
[[ -z "${ALLSPARK_CARD_CONFIG_REPORT:-}" ]] || contract+=(--card-config "$ALLSPARK_CARD_CONFIG_REPORT")

# A run directory belongs to one job. Serialize local retries and invalidate
# an old handoff before starting a new build.
mkdir -p "$run_dir"
exec 9>"$run_dir/.lock"
flock -n 9 || fail "run directory is in use: $run_dir"
unset LD_PRELOAD LD_LIBRARY_PATH SET_ALLSPARK_PLUGIN_PATH
export TARGET_NPU_VERSION=GX815P

sim_env() {
    local output=$1 sim=$2 libs=$3 dir
    local paths=("$libs" "$output/lib" "$sim/lib")
    for dir in "$output"/3rdparty/*/lib; do
        [[ ! -d "$dir" ]] || paths+=("$dir")
    done
    export LD_LIBRARY_PATH
    LD_LIBRARY_PATH=$(IFS=:; echo "${paths[*]}")
    export ALLSPARK_SIM_HOME="$sim" SIM_V212_HOME="$sim"
    export SET_CCA_KERNELBUFFER_SIZE="${SET_CCA_KERNELBUFFER_SIZE:-268435456}"
}

build_payload() (
    local sdk selected_runtime name test_targets toolchain dir link_flag sdk_links=
    local -a cmake_flags=() tests=()
    rm -f "$run_dir/prepared.json"
    if [[ "$source_mode" == checkout || "${GITHUB_ACTIONS:-}" == true ]]; then
        git -C "$repo" diff --quiet HEAD -- || fail "Build requires the tracked files of the selected commit"
    fi
    if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
        [[ -z "$(git -C "$repo" ls-files --others --exclude-standard)" ]] || fail "Build requires a clean CI checkout"
    fi
    if [[ -n "$ALLSPARK_ACLIB_SHA256" && ! "$ALLSPARK_ACLIB_SHA256" =~ ^[0-9a-fA-F]{64}$ ]]; then
        fail "invalid expected ACLib SHA-256"
    fi
    if [[ "$target" == asic ]]; then
        [[ -f "${ALLSPARK_ASIC_TOOLCHAIN_FILE:-}" ]] || fail "set ALLSPARK_ASIC_TOOLCHAIN_FILE to the AArch64 ADK toolchain file"
        toolchain=$(realpath -- "$ALLSPARK_ASIC_TOOLCHAIN_FILE")
    fi
    [[ -f "$repo/tests/allspark-tests/CMakeLists.txt" ]] || fail "build source does not contain tests/allspark-tests"
    test_targets=$("${runner[@]}" targets "${contract[@]}")
    mapfile -t tests <<< "$test_targets"
    unset ALLSPARK_ACLIB_LIBRARY
    export ALLSPARK_DEPENDENCY_ROOT="$deps" ALLSPARK_ACLIB_ROOT="$deps/aclib"
    export ALLSPARK_ARTIFACTORY_PASSWORD="${ALLSPARK_ARTIFACTORY_PASSWORD:-${ARTIFACTORY_PASSWORD:-}}"
    bash "$installer/install_allspark_deps.sh" --platform "$platform" --npu-version GX815P \
        --runtime-root "$deps/runtime"
    # Use the installation selected by the dependency installer for this build.
    selected_runtime=$(source "$deps/allspark_env.source"; printf '%s' "$ALLSPARK_RUNTIME_ROOT")
    sdk="$selected_runtime/output"
    if [[ "$target" == sim ]]; then
        sim_env "$sdk" "$deps/sim_v21_2" "$deps/aclib/lib/x86"
    elif [[ "$target" == asic ]]; then
        python3 -B "$here/script/asic.py" sdk "$sdk" "$deps/aclib/lib/$aclib_arch/libop.so"
        # Link the probe and tests against the ADK's target libraries without
        # putting ARM libraries in the build host's dynamic loader search path.
        for dir in "$sdk/lib" "$sdk"/3rdparty/*/lib "$deps/aclib/lib/$aclib_arch"; do
            [[ -d "$dir" ]] || continue
            printf -v link_flag '%q' "-Wl,-rpath-link,$dir"
            sdk_links+=" $link_flag"
        done
        cmake_flags+=("-DCMAKE_TOOLCHAIN_FILE=$toolchain" "-DGGML_OPENMP=OFF"
            "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=$installer/asic_find_root.cmake"
            "-DCMAKE_EXE_LINKER_FLAGS=$sdk_links" "-DCMAKE_SHARED_LINKER_FLAGS=$sdk_links")
        # CMake caches compiler and sysroot from the first configure.
        # A retry may select a different toolchain or sysroot.
        cmake_flags+=(--fresh)
    else
        # The Mirage build SDK omits Host services (e.g. libnx_supervisor_client).
        # Resolve ggml's direct API references here and check transitive imports on the Host.
        export LD_LIBRARY_PATH="$sdk/lib:$deps/aclib/lib/x86"
        cmake_flags+=("-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined")
    fi
    cmake -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE="$build_type" -DGGML_NATIVE=OFF \
        -DGGML_ALLSPARK_USE_GRAPH="${GGML_ALLSPARK_USE_GRAPH:-OFF}" \
        -DGGML_ALLSPARK=ON -DGGML_CPU=ON -DGGML_BUILD_TESTS=ON -DGGML_BACKEND_DL=OFF \
        -DBUILD_SHARED_LIBS=ON -DCMAKE_SKIP_RPATH=ON \
        -DALLSPARK_RUNTIME_ROOT="$sdk" -DALLSPARK_ACLIB_ROOT="$deps/aclib" \
        -DALLSPARK_ACLIB_LIBRARY="$deps/aclib/lib/$aclib_arch/libop.so" "${cmake_flags[@]}"
    cmake --build "$build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}" --target "${tests[@]}"

    stage=$(mktemp -d "$run_dir/.payload.XXXXXX")
    trap 'rm -rf -- "$stage"; rm -f -- "$run_dir/payload.tgz.tmp"' EXIT
    mkdir -p "$stage/bin" "$stage/lib"
    for name in "${tests[@]}"; do cp "$build/bin/$name" "$stage/bin/"; done
    cp -a "$build/src"/libggml*.so* "$build/src/ggml-allspark"/libggml-allspark.so* "$stage/lib/"
    cp -a "$deps/aclib/lib/$aclib_arch/." "$stage/lib/"
    if [[ "$target" == sim ]]; then
        mkdir "$stage/runtime"
        cp -a "$sdk/lib" "$stage/runtime/"
        if [[ -d "$sdk/3rdparty" ]]; then
            cp -a "$sdk/3rdparty" "$stage/runtime/"
        fi
        cp -a "$deps/sim_v21_2" "$stage/"
        cp "$deps/sim_v21_2/source.tsv" "$stage/sim-source.tsv"
    elif [[ "$target" == asic ]]; then
        python3 -B "$installer/asic.py" elf "$stage" > "$run_dir/elf-build.log"
        mkdir "$stage/control"
        cp "$here/runner.py" "$installer/asic.py" "$installer/asic_board_config.py" "$stage/control/"
        python3 -B "$installer/asic.py" toolchain "$toolchain" "$build" > "$stage/toolchain-source.tsv"
    fi
    cp "$deps/aclib/source.tsv" "$stage/aclib-source.tsv"
    cp "$selected_runtime/source.tsv" "$stage/runtime-source.tsv"
    "${runner[@]}" prepare "${contract[@]}" --source-mode "$source_mode" --stage "$stage"
)

if [[ "$target" == asic && ( "$action" == build || "$action" == all ) ]]; then
    trap 'exit 2' ERR
fi

case "$action" in
    build) build_payload > >(tee "$run_dir/build.log") 2>&1 ;;
    verify|test) exec "${runner[@]}" "$action" "${contract[@]}" ;;
    all)
        if [[ "$target" == infer ]]; then
            ALLSPARK_RUN_ID="$run_id" ALLSPARK_EXPECTED_COMMIT="$commit" \
                bash "$here/run_infer.sh" check-host --run-dir "$run_dir"
        fi
        build_payload > >(tee "$run_dir/build.log") 2>&1
        if [[ "$target" == infer ]]; then
            exec 9>&-
            infer_test
        elif [[ "$target" == asic ]]; then
            digest=$(sha256sum "$run_dir/prepared.json")
            export ALLSPARK_PREPARED_SHA256=${digest%% *}
            exec 9>&-
            asic_test
        fi
        exec "${runner[@]}" test "${contract[@]}" ;;
esac
