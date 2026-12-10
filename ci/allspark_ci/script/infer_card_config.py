"""Check the assigned inference card's Device Runtime configuration."""

import argparse
import base64
import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path


CONFIG = Path("/etc/config/art/async_copy_buffer_config.json")
KERNEL_BUFFER_MIB = 256


def stage_config(path, contents, attrs, suffix):
    fd, name = tempfile.mkstemp(prefix=path.name + suffix, dir=str(path.parent))
    pending = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            current = os.fstat(stream.fileno())
            if (current.st_uid, current.st_gid) != (attrs.st_uid, attrs.st_gid):
                os.fchown(stream.fileno(), attrs.st_uid, attrs.st_gid)
            stream.write(contents)
            stream.flush()
            os.fchmod(stream.fileno(), stat.S_IMODE(attrs.st_mode))
            os.fsync(stream.fileno())
    except OSError:
        pending.unlink()
        raise
    return pending


def configure_device(args, report):
    attrs = CONFIG.lstat()
    if not stat.S_ISREG(attrs.st_mode):
        raise ValueError("expected a regular Device Runtime config file: {}".format(CONFIG))
    original = CONFIG.read_bytes()
    config = json.loads(original)
    profiles = config.get("profiles") if isinstance(config, dict) else None
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("expected a non-empty Device Runtime profiles object")

    if not args.apply:
        # Match AsyncCopyBufferConfig::ParseBufferSize on the Device.
        profile = next((name for name in (args.worker, args.profile_env, "default") if name in profiles), None)
        values = profiles.get(profile)
        size = values.get("kernelbuffer_size") if isinstance(values, dict) else None
        report.update(profile=profile, before_mib=size, after_mib=size)
        if type(size) is not int or size <= 0:
            raise ValueError("missing or invalid kernelbuffer_size in profile {!r}".format(profile))
        if size != KERNEL_BUFFER_MIB:
            raise ValueError("profile {!r} has kernelbuffer_size={} MiB, expected {} MiB".format(
                profile, size, KERNEL_BUFFER_MIB))
        return

    before = {}
    changed = []
    report.update(profiles_before_mib=before, changed_profiles=[], after_mib=None)
    for name, values in profiles.items():
        if not isinstance(values, dict):
            raise ValueError("Device Runtime profile {!r} must be an object".format(name))
        size = values.get("kernelbuffer_size")
        before[name] = size
        if type(size) is not int or size != KERNEL_BUFFER_MIB:
            values["kernelbuffer_size"] = KERNEL_BUFFER_MIB
            changed.append(name)
    if not changed:
        report["after_mib"] = KERNEL_BUFFER_MIB
        return

    updated = (json.dumps(config, indent=4) + "\n").encode()
    backup = stage_config(CONFIG, original, attrs, ".bak-ggml-ci-")
    report["backup"] = str(backup)
    pending = stage_config(CONFIG, updated, attrs, ".ggml-ci-")
    try:
        current = CONFIG.lstat()
        if (current.st_dev, current.st_ino) != (attrs.st_dev, attrs.st_ino) or CONFIG.read_bytes() != original:
            raise ValueError("Device Runtime config changed during preflight")
        replacement = pending.stat()
        os.replace(str(pending), str(CONFIG))
        try:
            if CONFIG.read_bytes() != updated:
                raise ValueError("Device Runtime config readback differs from the requested update")
        except (OSError, ValueError) as error:
            try:
                current = CONFIG.lstat()
                if (current.st_dev, current.st_ino) != (replacement.st_dev, replacement.st_ino):
                    raise ValueError("Device Runtime config was replaced by another process")
                pending = stage_config(CONFIG, backup.read_bytes(), attrs, ".restore-ggml-ci-")
                os.replace(str(pending), str(CONFIG))
                if CONFIG.read_bytes() != original:
                    raise ValueError("original config readback failed")
                report["restored"] = True
            except (OSError, ValueError) as restore_error:
                raise ValueError("{}; restore failed: {} (backup: {})".format(error, restore_error, backup)) from error
            raise
        report.update(after_mib=KERNEL_BUFFER_MIB, updated=True, changed_profiles=changed)
    finally:
        if pending.exists():
            pending.unlink()


def preflight(args, report):
    if not args.mapping:
        raise ValueError("set ALLSPARK_INFER_CARD_CONFIG to the Host PCIe-to-ADB mapping file")
    mapping = json.loads(args.mapping.read_text())
    if not isinstance(mapping, dict):
        raise ValueError("expected a Device Runtime mapping keyed by PCIe device")
    card = mapping.get(args.pcie)
    if not isinstance(card, dict):
        raise ValueError(f"no Device Runtime mapping for {args.pcie}")
    serial = card.get("adb_serial")
    apply = card.get("apply", False)
    if not isinstance(serial, str) or not serial or type(apply) is not bool:
        raise ValueError(f"invalid Device Runtime mapping for {args.pcie}")
    if any(device != args.pcie and isinstance(entry, dict) and entry.get("adb_serial") == serial
           for device, entry in mapping.items()):
        raise ValueError(f"ADB serial {serial!r} maps to multiple PCIe devices")
    report.update(adb_serial=serial, mode="apply" if apply else "check")
    if apply:
        device_args = ["--apply"]
    else:
        worker = card.get("worker", "npu_worker")
        profile_env = card.get("profile_env", "")
        if not isinstance(worker, str) or not worker or not isinstance(profile_env, str):
            raise ValueError(f"invalid Device Runtime profile mapping for {args.pcie}")
        report["worker"] = worker
        device_args = ["--worker=" + worker, "--profile-env=" + profile_env]

    status = subprocess.run(["npu-smi", "info", "-t", "process", "-i", args.card, "-c", "0"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    args.report.with_name("card-before.log").write_text(status.stdout)
    if status.returncode or "No running npu_worker process" not in status.stdout:
        raise ValueError(f"card {args.card}/chip 0 is busy or unavailable; see card-before.log")

    # Older ADB devices require a PTY. Send a compact quoted command with
    # stdin closed, and use the JSON response to detect Device errors.
    script = base64.b64encode(zlib.compress(Path(__file__).read_bytes())).decode()
    command = ["python3", "-c", f"import base64,zlib; exec(zlib.decompress(base64.b64decode({script!r})))", "--device",
               *device_args]
    adb = ["adb"]
    if args.adb_port:
        adb.extend(["-P", args.adb_port])
    response = subprocess.run([*adb, "-s", serial, "shell", shlex.join(command)], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=60)
    try:
        device = json.loads(response.stdout)
    except ValueError as error:
        message = response.stderr.strip() or response.stdout.strip() or "empty response"
        raise ValueError(f"no Device Runtime response from ADB serial {serial!r}: {message}") from error
    if not isinstance(device, dict):
        raise ValueError("invalid Device Runtime response")
    report.update(device)
    if response.returncode or device.get("verified") is not True or device.get("after_mib") != KERNEL_BUFFER_MIB:
        raise ValueError(device.get("error") or "Device Runtime readback did not confirm a 256 MiB Kernel Buffer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker", default="npu_worker")
    parser.add_argument("--profile-env", default="")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--adb-port")
    parser.add_argument("--pcie")
    parser.add_argument("--card")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = {"verified": False, "updated": False, "expected_mib": KERNEL_BUFFER_MIB}
    try:
        if args.device:
            configure_device(args, report)
        else:
            report.update(pcie_device=args.pcie, card=int(args.card), chip=0)
            preflight(args, report)
        report["verified"] = True
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        report.update(verified=False, error=str(error))
    output = json.dumps(report) + "\n"
    if args.device:
        sys.stdout.write(output)
    else:
        args.report.write_text(output)
        print("Device Runtime: " + output, end="", flush=True)
    return 0 if report["verified"] else 2


if __name__ == "__main__":
    sys.exit(main())
