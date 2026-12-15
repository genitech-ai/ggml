"""Deploy and run the verified ggml handoff on a GX815P A-core."""

import argparse
from contextlib import contextmanager
import difflib
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner
from asic_board_config import BOARD_IDENTITY_SHELL, BOARD_LIBRARY, bind_board, board_settings, match_board_identity


KERNELBUFFER_CONFIG = Path("/etc/config/art/async_copy_buffer_config.json")
NXMAP_MISMATCH = re.compile(r"NXMAP.*library version .*not matched with driver", re.I)
DEVICE_FAILURE = re.compile(
    r"NPU CORE CRASH|core crash due to aom|SMMU.*fault|CMD_SYNC timeout|FW_RPT_TD_TASK_EXEC_TIMEOUT"
    r"|RegisterFatBin(?:ary)?.*(?:fail|rtError=10000)|kernelBufferSegAllocator_.*AllocMulti failed",
    re.I,
)

# Run this trusted bootstrap before importing anything from the shared payload.
# The A-core image is the same one PyTorch uses, so this stays on Python 3.8.
BOARD_BOOTSTRAP = r"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        chunk = stream.read(1024 * 1024)
        while chunk:
            digest.update(chunk)
            chunk = stream.read(1024 * 1024)
    return digest.hexdigest()

def extract_data(archive, root):
    with tarfile.open(archive, "r:gz") as payload:
        for member in payload.getmembers():
            name = member.name
            # Shared libraries in the ggml handoff use same-directory SONAME links.
            local_link = (member.issym() and member.linkname not in ("", ".", "..")
                          and "/" not in member.linkname)
            if (not (member.isfile() or member.isdir() or local_link)
                    or os.path.isabs(name) or ".." in name.split("/")):
                raise SystemExit("ASIC payload member is not safe: " + name)
        payload.extractall(root)

run_dir = Path(sys.argv[1])
descriptor = (run_dir / "prepared.json").read_bytes()
if hashlib.sha256(descriptor).hexdigest() != sys.argv[2]:
    raise SystemExit("ASIC prepared.json checksum mismatch")
with tempfile.TemporaryDirectory(dir=str(run_dir / "work"), prefix="unpack-") as temporary:
    root = Path(temporary)
    archive = run_dir / "payload.tgz"
    recorded = json.loads(descriptor.decode("utf-8"))["payload_sha256"]
    if sha256_file(str(archive)) != recorded:
        raise SystemExit("ASIC payload checksum mismatch")
    extract_data(str(archive), str(root))
    (root / "prepared.json").write_bytes(descriptor)
    control = root / "control"
    entry = control / "asic.py"
    sys.argv = [str(entry), "board", str(run_dir), str(root), sys.argv[3], sys.argv[4]]
    sys.path.insert(0, str(control))
    runpy.run_path(str(entry), run_name="__main__")
"""

# Same deployment proof as the PyTorch SVB board: the run directory is NFS, the
# published files match, and the reason for a failure is printed.
VERIFY_DEPLOYMENT = r"""
set -eu
fail() { printf 'board deployment check failed: %s\n' "$*" >&2; exit 72; }
tries=0
while ! { test -f "$1/prepared.json" && test -f "$1/payload.tgz" && test -d "$1/results" && test -d "$1/work"; }; do
    test "$tries" -lt 5 || fail "published files not visible after 10s: $1"
    sleep 2
    tries=$((tries + 1))
done
cd "$1" || fail "missing board run: $1"
fstype=$(findmnt -T . -n -o FSTYPE) || fail "cannot inspect mount: $1"
case "$fstype" in nfs|nfs4) ;; *) fail "$1 is ${fstype:-unknown}, expected NFS" ;; esac
test "$(findmnt -T . -n -o TARGET)" = "$2" || fail "NFS mount changed since preflight"
test "$(findmnt -T . -n -o SOURCE)" = "$4" || fail "NFS source changed since preflight"
test "$(findmnt -T work -n -o TARGET)" = "$2" || fail "work directory is not on the verified NFS mount"
test -w work || fail "work directory is not writable"
test -w results || fail "results directory is not writable"
command -v python3 >/dev/null 2>&1 || fail "python3 is missing"
python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 8) else 1)' || fail "python3 is older than 3.8"
printf '%s' "$3" | sha256sum -c - || fail "artifact checksum mismatch"
"""


def check_sdk(root, aclib):
    nxmap = root / "3rdparty/libnxmap/lib/libnxmap.so.1.0"
    for library in (root / "lib/libruntime.so", root / "lib/libinference_api.so", nxmap, aclib):
        runner.check_elf(library, "aarch64")
    if aclib.is_symlink() or not re.search(r"\(SONAME\).*\[libop\.so\]", command_output(["readelf", "-d", aclib])):
        raise runner.RunError(f"ASIC ACLib must be a regular libop.so with matching SONAME: {aclib}")
    if not re.search(r"\(NEEDED\).*\[libnxmap\.so(?:\.[^\]]+)?\]",
                     command_output(["readelf", "-d", root / "lib/libruntime.so"])):
        raise runner.RunError("ASIC ADK Runtime must link against NXMAP")
    # These are device-side objects, so their machine type differs from the A-core libraries.
    objects = ("runtime_identity.o", "task_profiling_timestamp.o", "sw_profiling_empty_kernel.o")
    # The ADK ships several variants. Select the P variant without assuming its internal directory name.
    candidates = [path.parent for path in (root / "lib").glob("*[pP]/runtime_identity.o")]
    if len(candidates) != 1:
        raise runner.RunError("expected one GX815P Runtime object directory")
    for name in objects:
        path = candidates[0] / name
        if not path.is_file() or not path.stat().st_size:
            raise runner.RunError(f"missing or empty GX815P Runtime object: {name}")


def check_payload(stage):
    for path in sorted([*(stage / "bin").iterdir(), *(stage / "lib").glob("libggml*.so")]):
        runner.check_elf(path, "aarch64")
        identity = command_output(["readelf", "-W", "-l", "-d", "-V", str(path)])
        if "(RPATH)" in identity or "(RUNPATH)" in identity:
            raise runner.RunError(f"unexpected build-time library search path: {path}")
        if path.parent.name == "bin" and not re.search(
                r"Requesting program interpreter: /[^\n]*ld-linux-aarch64[^\n]*", identity):
            raise runner.RunError(f"expected an AArch64 Linux program interpreter: {path}")
        print(identity)


def print_toolchain(toolchain, build):
    system = next(build.glob("CMakeFiles/*/CMakeSystem.cmake")).read_text()
    if 'set(CMAKE_SYSTEM_PROCESSOR "aarch64")' not in system and 'set(CMAKE_SYSTEM_PROCESSOR "arm64")' not in system:
        raise runner.RunError("CMake toolchain must target AArch64")
    compiler = next(build.glob("CMakeFiles/*/CMakeCXXCompiler.cmake")).read_text()
    cache = (build / "CMakeCache.txt").read_text()
    print(f"file\t{toolchain}")
    print(f"file_sha256\t{runner.digest(toolchain)}")
    for key in ("CMAKE_CXX_COMPILER", "CMAKE_CXX_COMPILER_ID", "CMAKE_CXX_COMPILER_VERSION"):
        value = re.search(rf'^set\({key} "([^"]*)"\)$', compiler, re.M)
        if value:
            print(f"{key.lower()}\t{value[1]}")
    sysroot = re.search(r"^CMAKE_SYSROOT:[^=]+=(.*)$", cache, re.M)
    if sysroot:
        print(f"sysroot\t{sysroot[1]}")


def command_output(argv, timeout=30):
    # Bound diagnostics as well as tests. A stalled device must not hold the board indefinitely.
    with tempfile.TemporaryFile() as output:
        rc = runner.run_command(argv, None, None, output, subprocess.STDOUT, timeout)
        output.seek(0)
        text = output.read().decode(errors="replace")
    if rc:
        raise runner.RunError(f"{argv[0]} exited {rc}: {text.strip()}")
    return text


@contextmanager
def exclusive_lock(path, label):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o664)
    with os.fdopen(fd, "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise runner.RunError(f"{label} is busy") from error
        yield


def configure_kernelbuffer(path, names, profile_env, apply, attempt):
    path = path.resolve(strict=True)
    original = path.read_bytes()
    config = json.loads(original)
    profiles = config.get("profiles") if isinstance(config, dict) else None
    if not isinstance(profiles, dict) or not profiles or not all(isinstance(value, dict) for value in profiles.values()):
        raise runner.RunError("invalid kernelbuffer profiles")

    def valid(value):
        return type(value) is int and value == 256

    before = {name: profile.get("kernelbuffer_size") for name, profile in profiles.items()}
    selected = {name: next((key for key in (name, profile_env, "default") if key in profiles), None)
                for name in sorted(names)}
    if None in selected.values() and "default" not in profiles:
        raise runner.RunError("no matching kernelbuffer profile or default")
    changed = [name for name, value in before.items() if not valid(value)]
    if not apply and changed:
        raise runner.RunError(f"kernelbuffer profiles must be 256 MiB: {changed}")

    def replace(data):
        info = path.stat()
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
            pending = Path(output.name)
            try:
                os.fchown(output.fileno(), info.st_uid, info.st_gid)
                os.fchmod(output.fileno(), stat.S_IMODE(info.st_mode))
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)

    if apply and changed:
        runner.write_atomic(attempt / "kernelbuffer.before.json", original)
        for name in changed:
            profiles[name]["kernelbuffer_size"] = 256
        contents = (json.dumps(config, indent=4) + "\n").encode()
        try:
            replace(contents)
            if path.read_bytes() != contents:
                raise runner.RunError("kernelbuffer readback differs from the written configuration")
        except (OSError, runner.RunError, runner.Cancelled):
            if path.read_bytes() != original:
                replace(original)
            raise
    return {"verified": True, "after_mib": 256, "active_profiles": selected,
            "before_mib": before, "updated_profiles": changed if apply else []}


def board_env(board, payload):
    libraries = payload / "lib"
    runtime = Path(board["runtime_lib_dir"]).resolve(strict=True)
    env = dict(os.environ, LC_ALL="C", TARGET_NPU_VERSION="GX815P")
    for key in tuple(env):
        if key.startswith(("SIM_", "ALLSPARK_ARTIFACTORY_", "LD_")) or key in {
            "ALLSPARK_SIM_HOME", "ALLSPARK_RUNTIME_ROOT", "ALLSPARK_USE_INFER_RUNTIME",
            "ARTIFACTORY_PASSWORD", "SET_CCA_KERNELBUFFER_SIZE", "SET_ALLSPARK_PLUGIN_PATH",
            "RUNTIME_ASYNC_COPY_BUFFER_CONFIG_PROFILE",
        }:
            env.pop(key)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, (runtime, libraries)))
    if board.get("profile_env"):
        env["RUNTIME_ASYNC_COPY_BUFFER_CONFIG_PROFILE"] = board["profile_env"]
    return env, {"libruntime.so": runtime / "libruntime.so", "libop.so": libraries / "libop.so"}


def binding_diagnostics(error, env):
    details = dict(program=error.program, exit_code=error.status, output=error.output,
                   library_path=env["LD_LIBRARY_PATH"], preload=env.get("LD_PRELOAD", ""))
    # Minimal board images may lack getconf or use an ldd without --version.
    for key, command in (("ldd_version", ["ldd", "--version"]), ("libc_version", ["getconf", "GNU_LIBC_VERSION"])):
        try:
            details[key] = command_output(command, timeout=5).strip().split("\n", 1)[0]
        except (OSError, runner.RunError, subprocess.TimeoutExpired) as failure:
            details[key] = f"unavailable ({failure})"
    return details


def check_board_bindings(payload, cases, attempt, env, expected):
    runtime = expected["libruntime.so"].parent
    resolved = {}
    for case in cases:
        program = payload / "bin" / case["argv"][0]
        # Inventory dependencies without forcing lazy relocations in unused ACLib code.
        bindings = runner.check_bindings(program, attempt, env, expected, arch="aarch64", relocations=False)
        for name, path in bindings.items():
            if name.startswith(("libjarvis.so", "libnxc2c-pcie.so")):
                raise runner.RunError(f"unexpected ASIC dependency: {name}")
            if BOARD_LIBRARY.fullmatch(name):
                path = Path(path).resolve(strict=True)
                if runtime not in path.parents:
                    raise runner.RunError(f"{name} must come from {runtime}: {path}")
                resolved[name] = path
    if not any(name.startswith("libnxmap.so") for name in resolved):
        raise runner.RunError("ASIC tests did not resolve a board NXMAP library")
    resolved.update(expected)
    for path in resolved.values():
        runner.check_elf(path, "aarch64")
    return {name: {"path": str(path.resolve()), "sha256": runner.digest(path)}
            for name, path in sorted(resolved.items())}


def check_library_baseline(resolved, baseline):
    for name, checksum in baseline.items():
        if name not in resolved or resolved[name]["sha256"] != checksum.lower():
            raise runner.RunError(f"board library SHA-256 differs from site baseline: {name}")


def check_loaded_libraries(attempt, expected):
    mappings = set()
    with (attempt / "device-init.maps").open(errors="replace") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and fields[5].startswith("/"):
                mappings.add(Path(fields[5].rstrip()))
    loaded = {}
    for name, path in expected.items():
        target = path.resolve(strict=True)
        candidates = {mapping for mapping in mappings
                      if mapping == target or re.fullmatch(rf"{re.escape(name)}(?:\..+)?", mapping.name)}
        if candidates != {target}:
            raise runner.RunError(f"device-init expected only {target}, mapped {sorted(map(str, candidates))}")
        loaded[name] = str(target)
    return loaded


def check_device_idle(device):
    if not stat.S_ISCHR(device.stat().st_mode) or not os.access(device, os.R_OK | os.W_OK):
        raise runner.RunError(f"cannot access ASIC device: {device}")
    with tempfile.TemporaryFile() as output:
        rc = runner.run_command(["fuser", str(device)], None, None, output, subprocess.STDOUT, 15)
        output.seek(0)
        details = output.read().decode(errors="replace").strip()
    if rc != 1 or details:
        raise runner.RunError(f"cannot confirm {device} is idle: {details or f'fuser exited {rc}'}")


def board_health(attempt, before, runtime_log):
    after = command_output(["dmesg", "--color=never"])
    delta = "\n".join(line[1:] for line in difflib.unified_diff(before.splitlines(), after.splitlines(), n=0)
                      if line.startswith("+") and not line.startswith("+++"))
    (attempt / "dmesg.delta.log").write_text(delta)
    if runtime_log:
        with runtime_log.open("rb") as log:
            old_device, old_inode, old_size = (attempt / "runtime.position").read_text().split()
            status = os.fstat(log.fileno())
            if (status.st_dev, status.st_ino) != (int(old_device), int(old_inode)) or status.st_size < int(old_size):
                raise runner.RunError("board Runtime log rotated or was truncated during Test")
            log.seek(int(old_size))
            runtime_delta = log.read().decode(errors="replace")
        (attempt / "runtime.delta.log").write_text(runtime_delta)
        delta += "\n" + runtime_delta
    if NXMAP_MISMATCH.search(delta):
        raise runner.RunError("NXMAP library and board driver version mismatch")
    return next((line for line in delta.splitlines() if DEVICE_FAILURE.search(line)), None)


def make_result(manifest, attempt):
    result = {key: manifest[key] for key in ("target", "commit", "run_id", "arch")}
    result["attempt"] = attempt.name
    result["cases"] = [dict(case, status="NOT_RUN") for case in manifest["cases"]]
    return result


def board_test(run_dir, payload, board, board_id):
    manifest = json.loads((payload / "prepared.json").read_text())
    cases = manifest["cases"]
    if not cases or cases[0]["id"] != "device-init" or cases[0]["argv"] != ["test-allspark"]:
        raise runner.RunError("ASIC plan requires device-init as its first case")
    for case in cases:
        if (not isinstance(case["argv"], list) or len(case["argv"]) != 1
                or not re.fullmatch(r"[A-Za-z0-9_.+][A-Za-z0-9_.+-]*", case["argv"][0])
                or case["argv"][0] in {".", ".."} or case["id"] != runner.CASE_IDS.get(case["argv"][0], case["argv"][0])
                or type(case["timeout_sec"]) is not int or case["timeout_sec"] < 1):
            raise runner.RunError("invalid frozen ASIC case")
    results = run_dir / "results"
    attempt = results / "board"
    attempt.mkdir()
    result = make_result(manifest, attempt)
    result.update(board=board_id, source_mode=manifest["source_mode"], payload_sha256=manifest["payload_sha256"])
    stop = threading.Event()

    def watch_cancel():
        while not stop.wait(1):
            if (results / "cancel-requested").is_file():
                os.kill(os.getpid(), signal.SIGTERM)
                return

    watcher = threading.Thread(target=watch_cancel, daemon=True)
    watcher.start()
    try:
        if platform.machine() not in {"aarch64", "arm64"}:
            raise runner.RunError("ASIC Test requires an AArch64 A-core")
        if command_output(["findmnt", "-T", str(results), "-n", "-o", "FSTYPE"]).strip() not in {"nfs", "nfs4"}:
            raise runner.RunError(f"ASIC results path is not on the configured NFS: {results}")
        model = ""
        try:
            model = Path("/proc/device-tree/model").read_bytes().replace(b"\0", b"").decode("utf-8", "replace")
        except OSError:
            model = ""
        match_board_identity(board_id, f"{platform.node()} {model}".strip())
        if platform.node() != board["hostname"]:
            raise runner.RunError(f"ASIC board identity changed after selecting {board_id}")
        if board.get("expected_model"):
            model = Path("/proc/device-tree/model").read_text().rstrip("\0\n")
            if model != board["expected_model"]:
                raise runner.RunError(f"ASIC device model does not match {board_id}")
        prefix = platform.node().split("-", 1)[0].lower()
        with exclusive_lock(Path(f"/tmp/{prefix}-board-ci.lock"), "ASIC board"):
            if (results / "cancel-requested").is_file():
                raise runner.Cancelled("ASIC run cancelled before preflight")
            device = Path(board["npu_device"])
            check_device_idle(device)
            check_env, expected = board_env(board, payload)
            before = command_output(["dmesg", "--color=never"])
            runtime_log = Path(board["runtime_log"]) if "runtime_log" in board else None
            if runtime_log:
                with runtime_log.open("rb") as log:
                    status = os.fstat(log.fileno())
                (attempt / "runtime.position").write_text(f"{status.st_dev} {status.st_ino} {status.st_size}\n")
            result["board_environment"] = {
                "arch": platform.machine(), "kernel": platform.release(),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "libraries": check_board_bindings(payload, cases, attempt, check_env, expected),
            }
            runner.write_json(attempt / "board-environment.json", result["board_environment"])
            check_library_baseline(result["board_environment"]["libraries"], board.get("runtime_sha256", {}))
            result["board_preflight"] = configure_kernelbuffer(
                KERNELBUFFER_CONFIG, [case["argv"][0] for case in cases],
                board.get("profile_env", ""), board["kernelbuffer_policy"] == "apply", attempt)
            runner.write_json(attempt / "board-preflight.json", result["board_preflight"])
            critical = board_health(attempt, before, runtime_log)
            if critical:
                raise runner.RunError(f"board preflight detected a device failure: {critical}")

            # Preload only in test processes. The ldd shell would initialize the Runtime too.
            test_env = dict(check_env, LD_PRELOAD=str(expected["libruntime.so"]))
            for case in result["cases"]:
                init = case["id"] == "device-init"
                case_env = dict(test_env, GGML_ALLSPARK_DUMP_MAPS="1") if init else test_env
                try:
                    runner.run_case(case, payload / "bin" / case["argv"][0], attempt, case_env, "asic")
                except runner.Cancelled:
                    try:
                        board_health(attempt, before, runtime_log)
                    except (runner.RunError, OSError, subprocess.TimeoutExpired) as error:
                        result["diagnostic_error"] = str(error)
                    raise
                critical = board_health(attempt, before, runtime_log)
                if critical:
                    case.update(status="TEST_FAIL", exit_code=1, message=critical)
                    result["blocked_reason"] = "device failure stopped the remaining tests"
                    break
                if init:
                    if case["status"] != "PASS":
                        result["blocked_reason"] = "device initialization failed"
                        break
                    result["loaded_libraries"] = check_loaded_libraries(attempt, expected)
            check_device_idle(device)
            if not all(case["status"] == "PASS" for case in result["cases"]):
                result.update(classification="TEST_FAIL", exit_code=1)
            else:
                result.update(classification="PASS", exit_code=0)
    except runner.Cancelled as error:
        result.update(classification="CANCELLED", exit_code=130, error=str(error))
    except (runner.RunError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        result.update(classification="INFRA_FAIL", exit_code=2, error=str(error))
        if isinstance(error, runner.BindingError):
            result["ldd"] = binding_diagnostics(error, check_env)
    finally:
        stop.set()
        watcher.join()
    result["run_complete"] = all(case["status"] not in {"NOT_RUN", "CANCELLED"} for case in result["cases"])
    runner.publish(results, result)
    runner.write_json(results / "board-terminal.json", {"exit_code": result["exit_code"]})
    return result["exit_code"]


def collect(remote, host_run, attempt, manifest, board_id):
    archive = host_run / "reports.tar"
    if remote.run_host(["tar", "-C", host_run, "-cf", archive, "results"], timeout=600):
        raise runner.RunError("could not archive ASIC results on the upper host")
    with tempfile.TemporaryDirectory(dir=attempt) as temp:
        local = Path(temp) / "reports.tar"
        remote.download(archive, local)
        with tarfile.open(local, mode="r:") as reports_tar:
            reports_tar.extractall(attempt, filter="data")
    reports = attempt / "results"
    terminal = json.loads((reports / "board-terminal.json").read_text())
    result = json.loads((reports / "final-result.json").read_text())
    if not isinstance(result, dict) or not isinstance(terminal, dict) or result.get("attempt") != "board":
        raise runner.RunError("invalid ASIC terminal report")
    if result.get("board") != board_id:
        raise runner.RunError("ASIC result belongs to another board")
    for field in ("target", "commit", "run_id", "arch", "payload_sha256"):
        if result.get(field) != manifest[field]:
            raise runner.RunError(f"ASIC result has mismatched {field}")
    classifications = {0: "PASS", 1: "TEST_FAIL", 2: "INFRA_FAIL", 130: "CANCELLED"}
    code = result.get("exit_code")
    if type(code) is not int or terminal.get("exit_code") != code or code not in classifications:
        raise runner.RunError("invalid ASIC board terminal status")
    if result.get("classification") != classifications[code]:
        raise runner.RunError("ASIC report classification disagrees with exit code")
    cases = result.get("cases", [])
    if (not isinstance(cases, list) or len(cases) != len(manifest["cases"])
            or any(not isinstance(case, dict) or any(case.get(key) != expected[key] for key in ("id", "argv", "timeout_sec"))
                   for case, expected in zip(cases, manifest["cases"]))
            or (result["exit_code"] == 0 and any(case.get("status") != "PASS" for case in cases))):
        raise runner.RunError("ASIC result does not match the frozen test plan")
    if "ldd" in result:
        details = result["ldd"]
        fields = ("program", "output", "library_path", "preload", "ldd_version", "libc_version")
        if (code != 2 or not isinstance(details, dict) or any(not isinstance(details.get(k), str) for k in fields)
                or details["program"] not in {case["argv"][0] for case in cases}
                or (details.get("exit_code") is not None and type(details["exit_code"]) is not int)):
            raise runner.RunError("invalid ASIC ldd diagnostics")
    if not (reports / "junit.xml").is_file():
        raise runner.RunError("ASIC board terminal report has no JUnit")
    result["board_attempt"] = str(Path(attempt.name) / "results" / result["attempt"])
    result["attempt"] = attempt.name
    return result


def probe_nfs(remote, board, pending, required):
    token = uuid.uuid4().hex
    probe = Path(__file__).with_name("asic_nfs.py").read_text()
    prepare = """
set -eu
umask 022
mkdir -p -- "$1"
mkdir -- "$2"
mkdir -m 1777 -- "$2/results" "$2/work"
printf %s "$3" > "$2/probe"
"""
    if remote.run_host(["sh", "-c", prepare, "sh", pending.parent, pending, token]):
        raise runner.RunError(remote.failure("cannot prepare ASIC NFS probe"))
    try:
        command = ["python3", "-B", "-c", probe, board["board_runs_root"], pending.parent, pending.name,
                   token, board.get("mount_point", ""), board.get("nfs_source") or "", str(required),
                   board.get("fallback_mount_point") or ""]
        output = remote.run_board(command, capture=True, timeout=90)
        info = json.loads(output)
        if not isinstance(info, dict) or not all(isinstance(info.get(key), str) for key in ("root", "mount", "source")):
            raise runner.RunError("invalid ASIC NFS probe response")
        root = Path(info["root"])
        mount = Path(info["mount"])
        if not mount.is_absolute() or ".." in root.parts or not (root == mount or mount in root.parents):
            raise runner.RunError("invalid ASIC NFS probe path")
        verify = """
set -eu
tries=0
while ! test -f "$1/results/probe.reply"; do
    test "$tries" -lt 5 || exit 72
    sleep 2
    tries=$((tries + 1))
done
cmp -s "$1/probe" "$1/results/probe.reply"
"""
        if remote.run_host(["sh", "-c", verify, "sh", pending]):
            raise runner.RunError(remote.failure("ASIC NFS writeback missing or mismatched"))
        print(f"[ASIC] NFS verified: mount={mount} source={info['source']} root={root} attempt={info.get('attempt', 1)}",
              flush=True)
        return root, mount, info["source"]
    finally:
        if remote.run_host(["rm", "-f", "--", pending / "probe", pending / "results/probe.reply"]):
            raise runner.RunError(remote.failure("cannot clean up ASIC NFS probe"))


def deploy(remote, run_dir, host_run, board, manifest, digest):
    unpacked = manifest.get("unpacked_bytes")
    if type(unpacked) is not int or unpacked < 1:
        raise runner.RunError("ASIC handoff lacks unpacked size; rebuild with the current checkout")
    required = (run_dir / "payload.tgz").stat().st_size + unpacked + 128 * 1024 * 1024
    pending = host_run.with_name(f".{host_run.name}.incoming")
    if board.get("nfs_source"):
        print(f"[ASIC] Checking NFS {board['nfs_source']} on {board['mount_point']}, need {required} bytes", flush=True)
    else:
        print(f"[ASIC] Checking existing NFS mounts, need {required} bytes", flush=True)
    root, mount, source = probe_nfs(remote, board, pending, required)
    board_run = root / host_run.name
    print("[ASIC] Uploading prepared.json and payload.tgz", flush=True)
    for name in ("prepared.json", "payload.tgz"):
        remote.upload(run_dir / name, pending / name)
    hashes = f"{digest}  prepared.json\n{manifest['payload_sha256']}  payload.tgz\n"
    publish = """
set -eu
cd "$1"
printf "%s" "$2" | sha256sum -c -
chmod 644 prepared.json payload.tgz
mv -T -- "$1" "$3"
"""
    if remote.run_host(["sh", "-c", publish, "sh", pending, hashes, host_run], timeout=600):
        raise runner.RunError(remote.failure("ASIC upload checksum or publication failed"))
    command = ["sh", "-c", VERIFY_DEPLOYMENT, "sh", board_run, mount, hashes, source]
    if remote.run_board(command, timeout=600):
        raise runner.RunError(remote.failure("ASIC board cannot verify NFS deployment"))
    return board_run


def cleanup_deployment(remote, host_run):
    # Keep published reports. Only remove this run's archives and empty staging directories.
    if not re.fullmatch(r"ggml-[0-9a-f]{32}", host_run.name):
        raise runner.RunError("invalid ASIC cleanup directory")
    pending = host_run.with_name(f".{host_run.name}.incoming")
    command = """
set -eu
for run in "$1" "$2"; do
    test -d "$run" || continue
    test ! -L "$run" || exit 1
    rm -f -- "$run/payload.tgz" "$run/reports.tar"
    if test -d "$run/work"; then rmdir -- "$run/work"; fi
    if test ! -f "$run/results/board-terminal.json"; then
        rm -f -- "$run/prepared.json"
        if test -d "$run/results"; then rmdir -- "$run/results"; fi
        rmdir -- "$run"
    fi
done
"""
    if remote.run_host(["sh", "-c", command, "sh", pending, host_run]):
        raise runner.RunError(remote.failure(f"cannot clean up ASIC deployment {host_run}"))


def report_bindings(attempt, console, details):
    # Jenkins may not be able to traverse the container user's private attempt directory.
    log = attempt.parent / f"{attempt.name}.ldd"
    status = "no exit code" if details.get("exit_code") is None else f"exit {details['exit_code']}"
    text = (f"[ASIC] ldd {details['program']} ({status})\n"
            f"[ASIC] ldd --version: {details['ldd_version']}\n"
            f"[ASIC] getconf GNU_LIBC_VERSION: {details['libc_version']}\n"
            f"[ASIC] LD_PRELOAD={details['preload'] or '<unset>'}\n"
            f"[ASIC] LD_LIBRARY_PATH={details['library_path']}\n"
            f"{details['output']}")
    print(text, flush=True)
    try:
        console.write((text + "\n").encode())
        runner.write_atomic(log, text.encode())
        log.chmod(0o644)
    except OSError as error:
        print(f"[ASIC] Could not save ldd diagnostics: {error}", flush=True)


def control_test(args):
    from asic_remote import BoardLease, SSHTransport

    results = args.run_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.run_dir / ".lock", "ASIC run directory"):
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=results))
        fallback = dict(target="asic", arch="aarch64", commit=args.commit, run_id=args.run_id,
                        attempt=attempt.name, cases=[])
        with args.console.open("wb") as console:
            try:
                fallback = make_result(fallback | {"cases": runner.plan(600)}, attempt)
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", args.run_id):
                    raise runner.RunError("invalid ASIC run ID")
                args.target = "asic"
                args.manifest_sha256 = os.environ.get("ALLSPARK_PREPARED_SHA256")
                manifest = runner.verify(args)
                board_id = os.environ.get("ALLSPARK_ASIC_BOARD", "")
                fallback = make_result(manifest, attempt)
                fallback.update(board=board_id, source_mode=manifest["source_mode"],
                                payload_sha256=manifest["payload_sha256"])
                board = board_settings(os.environ.get("ALLSPARK_ASIC_CONFIG"), board_id)
                remote = SSHTransport(board, console)
                identity = remote.run_board(["sh", "-c", BOARD_IDENTITY_SHELL], capture=True)
                locks = bind_board(board, board_id, identity)
                remote_name = f"ggml-{uuid.uuid4().hex}"
                host_run = Path(board["host_runs_root"]) / remote_name
                lease = BoardLease(remote, locks, board_id, remote_name)
                fallback["remote_run"] = str(host_run)
                launched = collected = unconfirmed = False
                lease.update("acquire")
                try:
                    board_run = deploy(remote, args.run_dir, host_run, board, manifest, args.manifest_sha256)
                    fallback["board_run"] = str(board_run)
                    print("[ASIC] Deployment verified, starting board tests "
                          f"(kernelbuffer policy: {board['kernelbuffer_policy']})", flush=True)
                    lease.update("refresh")
                    timeout = 180 + sum(case["timeout_sec"] + 100 for case in manifest["cases"])
                    command = ["python3", "-B", "-c", BOARD_BOOTSTRAP, board_run, args.manifest_sha256,
                               json.dumps(board), board_id]
                    launched = unconfirmed = True
                    rc = remote.run_board(command, timeout=timeout, refresh=lambda: lease.update("refresh"))
                    unconfirmed = rc == 255
                    result = collect(remote, host_run, attempt, manifest, board_id)
                    unconfirmed = False
                    collected = True
                    result["remote_run"] = str(host_run)
                    result["board_run"] = str(board_run)
                    if rc != result["exit_code"] and rc != 255:
                        raise runner.RunError(f"ASIC SSH status {rc} disagrees with board report")
                finally:
                    if unconfirmed:
                        fallback["remote_state"] = "DETACHED"
                        try:
                            remote.run_host(["touch", "--", host_run / "results/cancel-requested"], timeout=20)
                        except (OSError, runner.RunError, runner.Cancelled, subprocess.TimeoutExpired):
                            pass
                        print(f"ASIC board {board_id} state unconfirmed, retained lock for {remote_name}", flush=True)
                    else:
                        try:
                            if not launched or collected:
                                cleanup_deployment(remote, host_run)
                            else:
                                print(f"[ASIC] Retained uncollected results in {host_run}", flush=True)
                        finally:
                            lease.update("release")
            except (runner.Cancelled, subprocess.TimeoutExpired) as error:
                cancelled = isinstance(error, runner.Cancelled)
                result = fallback | {"classification": "CANCELLED" if cancelled else "INFRA_FAIL",
                                     "exit_code": 130 if cancelled else 2, "error": str(error), "run_complete": False}
            except (runner.RunError, OSError, ValueError, tarfile.TarError) as error:
                result = fallback | {"classification": "INFRA_FAIL", "exit_code": 2,
                                     "error": str(error), "run_complete": False}
            runner.publish(results, result)
            if "ldd" in result:
                report_bindings(attempt, console, result["ldd"])
            if "board_preflight" in result:
                preflight = result["board_preflight"]
                updated = ", ".join(preflight["updated_profiles"]) or "none"
                print(f"[ASIC] Kernel buffer verified: {preflight['after_mib']} MiB, updated profiles: {updated}",
                      flush=True)
            if "loaded_libraries" in result:
                print(f"[ASIC] device-init mapped {result['loaded_libraries']}", flush=True)
            for case in result["cases"]:
                if case.get("exit_code") == 127:
                    print(f"[ASIC] {case['id']}: {case.get('message', 'process exited 127')}", flush=True)
        print(f"{result['classification']}: {result.get('error', results / 'final-result.json')}", flush=True)
        print(f"ASIC console: {args.console}", flush=True)
        return result["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    sdk = commands.add_parser("sdk")
    sdk.add_argument("root", type=Path)
    sdk.add_argument("aclib", type=Path)
    payload = commands.add_parser("elf")
    payload.add_argument("stage", type=Path)
    toolchain = commands.add_parser("toolchain")
    toolchain.add_argument("file", type=Path)
    toolchain.add_argument("build", type=Path)
    test = commands.add_parser("test")
    test.add_argument("run_dir", type=Path)
    test.add_argument("commit")
    test.add_argument("run_id")
    test.add_argument("console", type=Path)
    board = commands.add_parser("board")
    board.add_argument("run_dir", type=Path)
    board.add_argument("payload", type=Path)
    board.add_argument("settings", type=json.loads)
    board.add_argument("board_id")
    args = parser.parse_args()
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, runner.cancel)
    try:
        if args.action == "sdk":
            check_sdk(args.root, args.aclib)
        elif args.action == "elf":
            check_payload(args.stage)
        elif args.action == "toolchain":
            print_toolchain(args.file, args.build)
        elif args.action == "board":
            return board_test(args.run_dir, args.payload, args.settings, args.board_id)
        else:
            return control_test(args)
    except runner.Cancelled:
        return 130
    except (runner.RunError, OSError, ValueError, StopIteration, subprocess.TimeoutExpired) as error:
        print(f"AllSpark ASIC CI: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
