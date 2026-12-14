"""Validate the Host mapping and check the assigned inference card via ADB."""

import argparse
import base64
import json
import shlex
import subprocess
import sys
import zlib
from pathlib import Path

from infer_device_runtime import KERNEL_BUFFER_MIB


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate mapping key: {key}")
        result[key] = value
    return result


def card_settings(pcie, path):
    mapping = json.loads(path.read_text(), object_pairs_hook=unique_keys)
    if not isinstance(mapping, dict):
        raise ValueError("expected a Device Runtime mapping keyed by PCIe device")
    card = mapping.get(pcie)
    if not isinstance(card, dict):
        raise ValueError(f"no Device Runtime mapping for {pcie}")
    serial = card.get("adb_serial")
    apply = card.get("apply", True)
    if not isinstance(serial, str) or not serial or serial != serial.strip():
        raise ValueError(f"set adb_serial for {pcie} to its verified ADB serial")
    if type(apply) is not bool:
        raise ValueError(f"apply for {pcie} must be true or false")
    if any(device != pcie and isinstance(entry, dict) and entry.get("adb_serial") == serial
           for device, entry in mapping.items()):
        raise ValueError(f"ADB serial {serial!r} maps to multiple PCIe devices")
    worker = card.get("worker", "npu_worker")
    profile_env = card.get("profile_env", "")
    if not isinstance(worker, str) or not worker or not isinstance(profile_env, str):
        raise ValueError(f"invalid Device Runtime profile mapping for {pcie}")
    return serial, apply, worker, profile_env


def preflight(args, report, settings):
    serial, apply, worker, profile_env = settings
    apply = apply and not args.read_only
    report.update(adb_serial=serial, mode="apply" if apply else "check")
    if apply:
        device_args = ["--apply"]
    else:
        report["worker"] = worker
        device_args = ["--worker=" + worker, "--profile-env=" + profile_env]

    status = subprocess.run(["npu-smi", "info", "-t", "process", "-i", args.card, "-c", "0"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    args.report.with_name("card-before.log").write_text(status.stdout)
    if status.returncode or "No running npu_worker process" not in status.stdout:
        raise ValueError(f"card {args.card}/chip 0 is busy or unavailable; see card-before.log")

    # Older ADB devices require a PTY. Send a compact quoted command with
    # stdin closed, and use the JSON response to detect Device errors.
    source = Path(__file__).with_name("infer_device_runtime.py").read_bytes()
    script = base64.b64encode(zlib.compress(source)).decode()
    command = ["python3", "-c", f"import base64,zlib; exec(zlib.decompress(base64.b64decode({script!r})))",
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true", help="validate the Host mapping without accessing the card")
    mode.add_argument("--read-only", action="store_true", help="check the active profile without changing the card")
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--adb-port")
    parser.add_argument("--pcie", required=True)
    parser.add_argument("--card", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = {"verified": False, "updated": False, "expected_mib": KERNEL_BUFFER_MIB}
    try:
        report.update(pcie_device=args.pcie, card=int(args.card), chip=0)
        try:
            settings = card_settings(args.pcie, args.mapping)
        except (OSError, ValueError) as error:
            raise ValueError(f"invalid Host mapping {args.mapping}: {error}") from error
        if args.validate_only:
            return 0
        preflight(args, report, settings)
        report["verified"] = True
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        report.update(verified=False, error=str(error))
    output = json.dumps(report) + "\n"
    args.report.write_text(output)
    print("Device Runtime: " + output, end="", flush=True)
    return 0 if report["verified"] else 2


if __name__ == "__main__":
    sys.exit(main())
