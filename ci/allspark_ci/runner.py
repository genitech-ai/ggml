"""Freeze the AllSpark build handoff and execute the ggml test plan."""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
import zlib
from contextlib import ExitStack
from pathlib import Path


TEST_DIR = Path(__file__).resolve().parents[2] / "tests/allspark-tests"
CASE_IDS = {
    "test-allspark": "device-init",
}
# These two links in the released simulator point to the vendor's source tree.
SIM_SOURCE_LINKS = {
    "sim_v21_2/parameter/npu_subsystem/config/config",
    "sim_v21_2/parameter/npu_subsystem/config_td/config_td",
}


class RunError(Exception):
    pass


class BindingError(RunError):
    def __init__(self, message, program, status, output):
        super().__init__(message)
        self.program = program.name
        self.status = status
        self.output = output


class Cancelled(Exception):
    pass


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def write_atomic(path, contents):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_bytes(contents)
    pending.replace(path)


def write_json(path, data):
    write_atomic(path, (json.dumps(data, indent=2) + "\n").encode())


def plan(timeout):
    targets = sorted(source.name[:-len(".cpp")] for source in TEST_DIR.glob("*.cpp") if source.is_file())
    if not targets:
        raise RunError(f"no test sources in {TEST_DIR}")
    if any(not re.fullmatch(r"[a-zA-Z0-9_.+][a-zA-Z0-9_.+-]*", target) or target in {".", ".."} for target in targets):
        raise RunError(f"invalid test executable name in {TEST_DIR}")
    targets.sort(key=lambda target: target not in CASE_IDS)
    cases = [{"id": CASE_IDS.get(target, target), "argv": [target], "timeout_sec": timeout} for target in targets]
    if len({case["id"] for case in cases}) != len(cases):
        raise RunError(f"duplicate test case ID in {TEST_DIR}")
    return cases


def check_elf(path, arch="x86_64"):
    with path.open("rb") as stream:
        header = stream.read(20)
    machine = {"x86_64": b"\x3e\x00", "aarch64": b"\xb7\x00"}[arch]
    if header[:6] != b"\x7fELF\x02\x01" or header[18:20] != machine:
        raise RunError(f"expected {arch} ELF: {path}")


def prepare(args):
    stage = args.stage
    cases = plan(args.timeout)
    arch = "aarch64" if args.target == "asic" else "x86_64"
    for case in cases:
        check_elf(stage / "bin" / case["argv"][0], arch)
    check_elf(stage / "lib/libop.so", arch)
    if args.target == "asic":
        for library in (stage / "lib").iterdir():
            if re.match(r"lib(?:runtime|inference_api|nxmap|nxc2c-pcie|jarvis)\.so", library.name):
                raise RunError(f"board-provided library must stay out of payload: {library}")
            if ".so" in library.name:
                check_elf(library, arch)

    def archive_member(member):
        if member.name.removeprefix("./") in SIM_SOURCE_LINKS and member.issym() and member.linkname.startswith("/"):
            return None
        tarfile.data_filter(member, str(stage))
        return member

    temporary = args.run_dir / "payload.tgz.tmp"
    archive = args.run_dir / "payload.tgz"
    with tarfile.open(temporary, "w:gz", compresslevel=1) as payload:
        payload.add(stage, arcname=".", filter=archive_member)
    checksum = digest(temporary)
    temporary.replace(archive)
    manifest = {
        "schema_version": 1,
        "state": "PREPARED",
        "target": args.target,
        "commit": args.commit,
        "source_mode": args.source_mode,
        "run_id": args.run_id,
        "payload_sha256": checksum,
        "cases": cases,
        "dependencies": {
            name.stem: dict(line.split("\t", 1) for line in name.read_text().splitlines())
            for name in sorted(stage.glob("*-source.tsv"))
        },
    }
    if args.target == "asic":
        manifest["arch"] = arch
        manifest["unpacked_bytes"] = sum(member.size for member in payload.members if member.isfile())
    write_json(args.run_dir / "prepared.json", manifest)
    print(f"PREPARED {args.target} {args.commit} {args.run_id}", flush=True)


def read_manifest(args):
    descriptor = args.run_dir / "prepared.json"
    if args.target == "asic" and not args.manifest_sha256:
        raise RunError("ASIC Test requires the prepared.json SHA-256 from Build")
    content = descriptor.read_bytes()
    if args.manifest_sha256 and hashlib.sha256(content).hexdigest() != args.manifest_sha256:
        raise RunError("prepared.json SHA-256 does not match the Build stage output")
    manifest = json.loads(content.decode())
    if not isinstance(manifest, dict) or (manifest.get("schema_version"), manifest.get("state")) != (1, "PREPARED"):
        raise RunError("unsupported or incomplete Build handoff")
    for field, expected in (("target", args.target), ("commit", args.commit), ("run_id", args.run_id)):
        if manifest.get(field) != expected:
            raise RunError(f"prepared {field} does not match this Test stage")
    if args.target == "asic" and manifest.get("arch") != "aarch64":
        raise RunError("invalid ASIC payload architecture")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases or not isinstance(cases[0], dict):
        raise RunError("missing frozen test plan")
    timeout = cases[0].get("timeout_sec")
    if type(timeout) is not int or timeout < 1 or cases != plan(timeout):
        raise RunError("invalid frozen test plan")
    return manifest


def verify(args):
    manifest = read_manifest(args)
    payload = args.run_dir / "payload.tgz"
    if not payload.is_file():
        raise RunError(f"missing Build payload: {payload}")
    if args.target in {"infer", "asic"} and digest(payload) != manifest.get("payload_sha256"):
        raise RunError("payload.tgz SHA-256 does not match prepared.json")
    return manifest


def cancel(signum, _frame):
    raise Cancelled(signal.Signals(signum).name)


def run_command(argv, cwd, env, stdout, stderr, timeout, stdin=None):
    with subprocess.Popen(argv, cwd=cwd, env=env, stdin=stdin, stdout=stdout, stderr=stderr,
                          start_new_session=True) as process:
        try:
            return process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, Cancelled):
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
            # A child can outlive its leader even when wait() succeeded.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise


def runtime_environment(args, payload):
    env = dict(os.environ, LC_ALL="C", TARGET_NPU_VERSION="GX815P")
    for variable in ("LD_PRELOAD", "LD_LIBRARY_PATH", "SET_ALLSPARK_PLUGIN_PATH", "ALLSPARK_SIM_HOME", "SIM_V212_HOME",
                     "ALLSPARK_ARTIFACTORY_PASSWORD", "ARTIFACTORY_PASSWORD"):
        env.pop(variable, None)
    libraries = payload / "lib"
    expected = {}
    if args.target == "infer":
        env.pop("SET_CCA_KERNELBUFFER_SIZE", None)
        runtime = args.idk / "lib"
        paths = [runtime, libraries]
        expected = {name: runtime / name for name in ("libruntime.so", "libinference_api.so")}
        expected["libop.so"] = libraries / "libop.so"
    else:
        runtime = payload / "runtime/lib"
        sim = payload / "sim_v21_2"
        paths = [libraries, runtime, sim / "lib", *sorted((payload / "runtime/3rdparty").glob("*/lib"))]
        env.update(ALLSPARK_SIM_HOME=str(sim), SIM_V212_HOME=str(sim))
        env.setdefault("SET_CCA_KERNELBUFFER_SIZE", "268435456")

    for path in expected.values():
        if not path.is_file():
            raise RunError(f"missing Runtime or ACLib component: {path}")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, paths))
    return env, expected


def check_bindings(program, attempt, env, expected, arch="x86_64", *, relocations=True):
    command = ["ldd", "-r"] if relocations else ["ldd"]
    label = " ".join(command)
    check_elf(program, arch)
    log = attempt / f"{program.name}.ldd"
    with log.open("w") as output:
        try:
            status = run_command([*command, program], attempt, env, output, subprocess.STDOUT, 60)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise BindingError(f"{label} failed for {program.name}: {error}", program, None,
                               log.read_text(errors="replace")) from error
    text = log.read_text(errors="replace")
    failure = re.search(r"^.*(?:not found|undefined symbol:).*$", text, re.MULTILINE)
    if status or failure:
        detail = failure.group().strip() if failure else text.strip().split("\n", 1)[0]
        message = f"unresolved SDK dependency: {log} ({label} exited {status})"
        if detail:
            message += f": {detail}"
        raise BindingError(message, program, status, text)
    bindings = dict(re.findall(r"^\s*(\S+)\s+=>\s+(.+?)\s+\(0x[0-9a-f]+\)", text, re.MULTILINE))
    # glibc lists absolute LD_PRELOAD entries without a "name =>" prefix.
    if env.get("LD_PRELOAD"):
        for path in re.findall(r"^\s*(/[^\n]+?)\s+\(0x[0-9a-f]+\)", text, re.MULTILINE):
            if path == env["LD_PRELOAD"]:
                bindings.setdefault(Path(path).name, path)
    for name, path in expected.items():
        resolved = bindings.get(name)
        if not resolved or Path(resolved).resolve() != path.resolve():
            message = f"{program.name} did not resolve {name} to {path}; see {log}"
            raise BindingError(message, program, status, text)
    return bindings


def check_infer_bindings(program, attempt, env, expected):
    bindings = check_bindings(program, attempt, env, expected)
    log = attempt / f"{program.name}.ldd"
    if any(name.startswith("libjarvis.so") for name in bindings):
        raise RunError(f"unexpected simulator dependency in PCIe mode: {log}")
    pcie = {name: Path(path) for name, path in bindings.items() if re.fullmatch(r"libnxc2c-pcie\.so(?:\..+)?", name)}
    host_lib = expected["libruntime.so"].parent
    if not pcie or any(path.resolve() != (host_lib / name).resolve() for name, path in pcie.items()):
        raise RunError(f"{program.name} did not resolve a PCIe library from {host_lib}; see {log}")
    return pcie


def run_case(case, program, attempt, env, target):
    log = attempt / f"{case['id']}.log"
    start = time.monotonic()
    try:
        with log.open("w") as output, log.with_suffix(".stderr.log").open("w") as errors:
            status = run_command([program, *case["argv"][1:]], attempt, env, output, errors, case["timeout_sec"])
        if status:
            message = f"process exited {status}"
            if target == "asic" and status == 127:
                with log.with_suffix(".stderr.log").open(errors="replace") as stream:
                    for line in stream:
                        if "symbol lookup error:" in line or "error while loading shared libraries:" in line:
                            message += f": {line.strip()}"
                            break
            case.update(status="TEST_FAIL", exit_code=status, message=message)
            return
        if target in {"infer", "asic"}:
            for path in (log, log.with_suffix(".stderr.log")):
                with path.open(errors="replace") as stream:
                    if any(re.search(r"RegisterFatBin(?:ary)?.*(?:fail|rtError=10000)", line, re.IGNORECASE)
                           for line in stream):
                        raise RunError("Runtime reported a kernel registration failure")
        case.update(status="PASS", exit_code=0)
    except subprocess.TimeoutExpired:
        case.update(status="TIMEOUT", exit_code=124, message=f"timed out after {case['timeout_sec']} seconds")
    except RunError as error:
        case.update(status="TEST_FAIL", exit_code=1, message=str(error))
    except Cancelled:
        case.update(status="CANCELLED", exit_code=130, message="test interrupted")
        raise
    finally:
        case["duration_sec"] = round(time.monotonic() - start, 3)
        print(f"{case['id']}: {case['status']} ({log})", flush=True)


def publish(results, result):
    suite = ET.Element("testsuite", name=f"allspark-{result['target']}")
    for case in result["cases"]:
        node = ET.SubElement(suite, "testcase", name=case["id"], classname=suite.attrib["name"],
                             time=str(case.get("duration_sec", 0)))
        status = case["status"]
        if status == "NOT_RUN":
            ET.SubElement(node, "skipped", message="required test did not run")
        elif status != "PASS":
            ET.SubElement(node, "failure", type=status, message=case.get("message", status))
    if "error" in result:
        node = ET.SubElement(suite, "testcase", name="execution-environment", classname=suite.attrib["name"])
        ET.SubElement(node, "error", type=result["classification"], message=result["error"])
    suite.attrib.update(tests=str(len(suite)), failures=str(len(suite.findall("./testcase/failure"))),
                        errors=str(len(suite.findall("./testcase/error"))), skipped=str(len(suite.findall("./testcase/skipped"))))
    write_atomic(results / "junit.xml", ET.tostring(suite, encoding="utf-8", xml_declaration=True))
    write_json(results / "final-result.json", result)


def test(args):
    results = args.run_dir / "results"
    results.mkdir(exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=results))
    result = {"target": args.target, "commit": args.commit, "run_id": args.run_id,
              "attempt": attempt.name, "cases": []}
    try:
        result["cases"] = [dict(case, status="NOT_RUN") for case in plan(args.timeout)]
        if args.target == "infer":
            card_config = {}
            if args.card_config and args.card_config.is_file():
                card_config = json.loads(args.card_config.read_text())
                if not isinstance(card_config, dict):
                    raise RunError("invalid Device Runtime preflight report")
                result["card_config"] = card_config
            if args.card_preflight_error:
                raise RunError(card_config.get("error") or args.card_preflight_error)
            if card_config.get("verified") is not True or card_config.get("after_mib") != 256:
                raise RunError("Infer Test requires Device Runtime preflight from run_infer.sh")
        manifest = verify(args)
        result["payload_sha256"] = manifest["payload_sha256"]
        result["source_mode"] = manifest.get("source_mode", "checkout")
        result["cases"] = [dict(case, status="NOT_RUN") for case in manifest["cases"]]
        with ExitStack() as cleanup:
            payload = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix="payload-", dir=args.run_dir)))
            with tarfile.open(args.run_dir / "payload.tgz", "r:gz") as archive:
                archive.extractall(payload, filter="data")
            env, expected = runtime_environment(args, payload)
            if args.target == "infer":
                host_runtime = {name: path for name, path in expected.items() if name != "libop.so"}
                for case in result["cases"]:
                    host_runtime.update(check_infer_bindings(payload / "bin" / case["argv"][0], attempt, env, expected))
                result["host_runtime_sha256"] = {name: digest(path) for name, path in host_runtime.items()}
            for case in result["cases"]:
                run_case(case, payload / "bin" / case["argv"][0], attempt, env, args.target)
        passed = all(case["status"] == "PASS" for case in result["cases"])
        result.update(classification="PASS" if passed else "TEST_FAIL", exit_code=0 if passed else 1)
    except Cancelled as error:
        result.update(classification="CANCELLED", exit_code=130, error=str(error))
    except (OSError, RunError, ValueError, EOFError, tarfile.TarError, zlib.error, subprocess.TimeoutExpired) as error:
        result.update(classification="INFRA_FAIL", exit_code=2, error=str(error))
    result["run_complete"] = bool(result["cases"]) and all(
        case["status"] not in {"NOT_RUN", "CANCELLED"} for case in result["cases"])
    publish(results, result)
    print(f"{result['classification']}: {result.get('error', results / 'final-result.json')}", flush=True)
    return result["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("targets", "prepare", "payload-sha256", "verify", "test"))
    parser.add_argument("--target", choices=("sim", "infer", "asic"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-mode", choices=("checkout", "worktree"), default="checkout")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--idk", type=Path)
    parser.add_argument("--card-config", type=Path)
    parser.add_argument("--card-preflight-error")
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    try:
        if args.action == "targets":
            for case in plan(args.timeout):
                print(case["argv"][0])
        elif args.action == "prepare":
            prepare(args)
        elif args.action == "payload-sha256":
            checksum = read_manifest(args).get("payload_sha256")
            if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
                raise RunError("invalid payload SHA-256 in prepared.json")
            print(checksum)
        elif args.action == "verify":
            verify(args)
            print(f"Verified {args.target} {args.commit} {args.run_id}")
        else:
            if args.target == "asic":
                raise RunError("use run_asic.sh to start board tests")
            return test(args)
    except Cancelled:
        return 130
    except (OSError, RunError, ValueError, tarfile.TarError) as error:
        print(f"AllSpark CI: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
