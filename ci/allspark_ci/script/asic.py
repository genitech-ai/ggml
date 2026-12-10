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
import shlex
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


BOARD_LOCK = Path("/tmp/n93p-board-ci.lock")
KERNELBUFFER_CONFIG = Path("/etc/config/art/async_copy_buffer_config.json")
BOARD_LIBRARY = re.compile(r"lib(?:runtime|inference_api|nxmap|nx_buffer|nx_log)\.so(?:\.[A-Za-z0-9_.-]+)?")
NXMAP_MISMATCH = re.compile(r"NXMAP.*library version .*not matched with driver", re.I)
DEVICE_FAILURE = re.compile(
    r"NPU CORE CRASH|core crash due to aom|SMMU.*fault|CMD_SYNC timeout|FW_RPT_TD_TASK_EXEC_TIMEOUT"
    r"|RegisterFatBin(?:ary)?.*(?:fail|rtError=10000)|kernelBufferSegAllocator_.*AllocMulti failed",
    re.I,
)

# Run this trusted bootstrap before importing anything from the shared payload.
BOARD_BOOTSTRAP = """
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys
import tarfile
import tempfile

run_dir = Path(sys.argv[1])
descriptor = (run_dir / "prepared.json").read_bytes()
if hashlib.sha256(descriptor).hexdigest() != sys.argv[2]:
    raise SystemExit("ASIC prepared.json checksum mismatch")
with tempfile.TemporaryDirectory(prefix="ggml-asic-") as temporary:
    root = Path(temporary)
    archive = root / "payload.tgz"
    shutil.copyfile(run_dir / "payload.tgz", archive)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != json.loads(descriptor)["payload_sha256"]:
            raise SystemExit("ASIC payload checksum mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as payload:
            payload.extractall(root, filter="data")
    (root / "prepared.json").write_bytes(descriptor)
    control = root / "control"
    entry = control / "asic.py"
    sys.argv = [str(entry), "board", str(run_dir), str(root), sys.argv[3], sys.argv[4]]
    sys.path.insert(0, str(control))
    runpy.run_path(str(entry), run_name="__main__")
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
    for name in ("runtime_identity.o", "task_profiling_timestamp.o", "sw_profiling_empty_kernel.o"):
        if (root / "lib/n93p" / name).stat().st_size == 0:
            raise runner.RunError(f"empty N93P Runtime object: {name}")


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


def command_output(argv):
    # Bound diagnostics as well as tests. A stalled device must not hold the board indefinitely.
    with tempfile.TemporaryFile() as output:
        rc = runner.run_command(argv, None, None, output, subprocess.STDOUT, 30)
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


def board_settings(config, board_id):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", board_id or ""):
        raise runner.RunError("set ALLSPARK_ASIC_BOARD to an assigned board")
    if not config:
        raise runner.RunError("set ALLSPARK_ASIC_CONFIG to the site board mapping")
    boards = json.loads(Path(config).read_text())
    board = boards.get(board_id) if isinstance(boards, dict) else None
    if not isinstance(board, dict):
        raise runner.RunError(f"unknown ASIC board: {board_id}")
    for key in ("host_ssh", "board_ssh"):
        if not isinstance(board.get(key), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", board[key]):
            raise runner.RunError(f"invalid SSH destination: {key}")
    settings = dict(runtime_lib_dir="/usr/local/lib", npu_device="/dev/nnp0", kernelbuffer_policy="check") | board
    for key in ("host_runs_root", "board_runs_root", "runtime_lib_dir", "npu_device", "runtime_log"):
        if key == "runtime_log" and key not in settings:
            continue
        value = settings.get(key)
        if not isinstance(value, str) or not value.startswith("/") or ".." in Path(value).parts or any(
                character in value for character in "\r\n\0"):
            raise runner.RunError(f"invalid absolute path: {key}")
    policy = settings["kernelbuffer_policy"]
    if policy != "check" and (policy != "apply" or settings.get("dedicated") is not True):
        raise runner.RunError("kernelbuffer apply requires a dedicated board")
    profile = settings.get("profile_env", "")
    if not isinstance(profile, str) or "\0" in profile:
        raise runner.RunError("invalid kernelbuffer profile_env")
    baseline = settings.get("runtime_sha256", {})
    if not isinstance(baseline, dict) or any(
            not BOARD_LIBRARY.fullmatch(name) or not isinstance(value, str) or not re.fullmatch(r"[A-Fa-f0-9]{64}", value)
            for name, value in baseline.items()):
        raise runner.RunError("invalid board runtime_sha256 baseline")
    return settings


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
    if not apply and any(not valid(before[profile]) for profile in selected.values()):
        raise runner.RunError(f"active kernelbuffer profiles must be 256 MiB: {selected}")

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


def check_board_bindings(payload, cases, attempt, env, expected):
    runtime = expected["libruntime.so"].parent
    resolved = {}
    for case in cases:
        program = payload / "bin" / case["argv"][0]
        bindings = runner.check_bindings(program, attempt, env, expected, arch="aarch64")
        for name, path in bindings.items():
            if name.startswith(("libjarvis.so", "libnxc2c-pcie.so")):
                raise runner.RunError(f"unexpected ASIC dependency: {name}")
            if BOARD_LIBRARY.fullmatch(name):
                path = Path(path).resolve(strict=True)
                if not path.is_relative_to(runtime):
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
    stderr = (attempt / "device-init.stderr.log").read_text(errors="replace")
    mappings = {Path(path.strip()) for path in re.findall(r"calling init:[ \t]+([^\n]+)", stderr)}
    for name, path in expected.items():
        candidates = {mapping.resolve() for mapping in mappings
                      if re.fullmatch(rf"{re.escape(name)}(?:\..+)?", mapping.name) or mapping.resolve() == path.resolve()}
        if candidates != {path.resolve()}:
            raise runner.RunError(f"device-init did not load exactly {path}")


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
    return {key: manifest[key] for key in ("target", "commit", "run_id", "arch")} | {
        "attempt": attempt.name,
        "cases": [dict(case, status="NOT_RUN") for case in manifest["cases"]],
    }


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
        with exclusive_lock(BOARD_LOCK, "ASIC board"):
            if (results / "cancel-requested").is_file():
                raise runner.Cancelled("ASIC run cancelled before preflight")
            device = Path(board["npu_device"])
            check_device_idle(device)
            env, expected = board_env(board, payload)
            before = command_output(["dmesg", "--color=never"])
            runtime_log = Path(board["runtime_log"]) if "runtime_log" in board else None
            if runtime_log:
                with runtime_log.open("rb") as log:
                    status = os.fstat(log.fileno())
                (attempt / "runtime.position").write_text(f"{status.st_dev} {status.st_ino} {status.st_size}\n")
            result["board_environment"] = {
                "arch": platform.machine(), "kernel": platform.release(),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "libraries": check_board_bindings(payload, cases, attempt, env, expected),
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

            for case in result["cases"]:
                init = case["id"] == "device-init"
                case_env = dict(env, LD_DEBUG="libs") if init else env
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
                    check_loaded_libraries(attempt, expected)
            check_device_idle(device)
            if not all(case["status"] == "PASS" for case in result["cases"]):
                result.update(classification="TEST_FAIL", exit_code=1)
            else:
                result.update(classification="PASS", exit_code=0)
    except runner.Cancelled as error:
        result.update(classification="CANCELLED", exit_code=130, error=str(error))
    except (runner.RunError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        result.update(classification="INFRA_FAIL", exit_code=2, error=str(error))
    finally:
        stop.set()
        watcher.join()
    result["run_complete"] = all(case["status"] not in {"NOT_RUN", "CANCELLED"} for case in result["cases"])
    runner.publish(results, result)
    runner.write_json(results / "board-terminal.json", {"exit_code": result["exit_code"]})
    return result["exit_code"]


def ssh(destination, command, console, timeout=60, stdin=None, stdout=None):
    argv = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
            "--", destination, shlex.join(map(str, command))]
    if stdin is None:
        stdin = subprocess.DEVNULL
    return runner.run_command(argv, None, None, console if stdout is None else stdout, console, timeout, stdin=stdin)


def request_cancel(host, host_run, console):
    try:
        ssh(host, ["touch", "--", host_run / "results/cancel-requested"], console, timeout=20)
    except (OSError, subprocess.TimeoutExpired, runner.Cancelled):
        pass
    print(f"ASIC terminal state unconfirmed for {host_run}", file=sys.stderr, flush=True)


def collect(board, host_run, attempt, console, manifest):
    with tempfile.TemporaryFile() as output:
        if ssh(board["host_ssh"], ["tar", "-C", host_run, "-cf", "-", "results"], console, stdout=output):
            raise runner.RunError("could not fetch ASIC results from the upper host")
        output.seek(0)
        with tarfile.open(fileobj=output, mode="r:") as archive:
            archive.extractall(attempt, filter="data")
    reports = attempt / "results"
    terminal = json.loads((reports / "board-terminal.json").read_text())
    result = json.loads((reports / "final-result.json").read_text())
    for field in ("target", "commit", "run_id", "arch", "payload_sha256"):
        if result.get(field) != manifest[field]:
            raise runner.RunError(f"ASIC result has mismatched {field}")
    if terminal.get("exit_code") != result.get("exit_code") or result.get("exit_code") not in {0, 1, 2, 130}:
        raise runner.RunError("invalid ASIC board terminal status")
    cases = result.get("cases", [])
    if (not isinstance(cases, list) or len(cases) != len(manifest["cases"])
            or any(not isinstance(case, dict) or any(case.get(key) != expected[key] for key in ("id", "argv", "timeout_sec"))
                   for case, expected in zip(cases, manifest["cases"]))
            or (result["exit_code"] == 0 and any(case.get("status") != "PASS" for case in cases))):
        raise runner.RunError("ASIC result does not match the frozen test plan")
    if not (reports / "junit.xml").is_file():
        raise runner.RunError("ASIC board terminal report has no JUnit")
    result["board_attempt"] = str(Path(attempt.name) / "results" / result["attempt"])
    result["attempt"] = attempt.name
    return result


def control_test(args):
    results = args.run_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.run_dir / ".lock", "ASIC run directory"):
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=results))
        fallback = dict(target="asic", arch="aarch64", commit=args.commit, run_id=args.run_id,
                        attempt=attempt.name, cases=[])
        published = False
        with args.console.open("wb") as console:
            try:
                fallback = make_result(fallback | {"cases": runner.plan(600)}, attempt)
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", args.run_id):
                    raise runner.RunError("invalid ASIC run ID")
                args.target = "asic"
                args.manifest_sha256 = os.environ.get("ALLSPARK_PREPARED_SHA256")
                manifest = runner.verify(args)
                fallback = make_result(manifest, attempt)
                fallback.update(source_mode=manifest["source_mode"], payload_sha256=manifest["payload_sha256"])
                board_id = os.environ.get("ALLSPARK_ASIC_BOARD", "")
                board = board_settings(os.environ.get("ALLSPARK_ASIC_CONFIG"), board_id)
                remote_name = f"{args.run_id}.{uuid.uuid4().hex}"
                host_run = Path(board["host_runs_root"]) / remote_name
                pending = host_run.with_name(f".{host_run.name}.incoming")
                board_run = Path(board["board_runs_root"]) / remote_name
                host = board["host_ssh"]

                def upload_command(command, stdin=None):
                    if ssh(host, command, console, stdin=stdin, timeout=600):
                        raise runner.RunError(f"ASIC upload failed on {host}: {command[0]}")

                upload_command(["mkdir", "--", pending])
                upload_command(["mkdir", "-m", "2775", "--", pending / "results"])
                for name in ("prepared.json", "payload.tgz"):
                    with (args.run_dir / name).open("rb") as source:
                        upload_command(["sh", "-c", 'cat > "$1"', "sh", pending / name], stdin=source)
                # Validate the staged bytes before publishing the directory to the A-core.
                hashes = f"{args.manifest_sha256}  prepared.json\n{manifest['payload_sha256']}  payload.tgz\n"
                upload_command(["sh", "-c", 'cd "$1" && printf "%s" "$2" | sha256sum -c - && mv -T -- "$1" "$3"',
                                "sh", pending, hashes, host_run])
                published = True
                timeout = 180 + sum(case["timeout_sec"] + 100 for case in manifest["cases"])
                rc = ssh(board["board_ssh"], ["python3", "-B", "-c", BOARD_BOOTSTRAP, board_run,
                                             args.manifest_sha256, json.dumps(board), board_id], console, timeout)
                try:
                    result = collect(board, host_run, attempt, console, manifest)
                except (OSError, ValueError, tarfile.TarError, runner.RunError) as error:
                    if rc == 255:
                        request_cancel(host, host_run, console)
                    raise runner.RunError(f"ASIC board returned {rc} without a valid terminal report: {error}") from error
                if rc != result["exit_code"] and rc != 255:
                    raise runner.RunError(f"ASIC SSH status {rc} disagrees with board report")
            except (runner.Cancelled, subprocess.TimeoutExpired) as error:
                if published:
                    request_cancel(host, host_run, console)
                cancelled = isinstance(error, runner.Cancelled)
                result = fallback | {"classification": "CANCELLED" if cancelled else "INFRA_FAIL",
                                     "exit_code": 130 if cancelled else 2, "error": str(error), "run_complete": False}
            except (runner.RunError, OSError, ValueError, tarfile.TarError) as error:
                result = fallback | {"classification": "INFRA_FAIL", "exit_code": 2,
                                     "error": str(error), "run_complete": False}
            if published:
                result["remote_run"] = str(host_run)
            runner.publish(results, result)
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
