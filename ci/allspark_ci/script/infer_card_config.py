"""Check the assigned inference card and manage its Device Runtime over SSH."""

import argparse
import json
import os
import re
import shlex
import stat
import subprocess
import sys
from pathlib import Path

from infer_card_discovery import single_pcie_device
from infer_device_runtime import KERNEL_BUFFER_MIB


def device_ssh():
    # Share the password file provisioned for the PyTorch Infer Host runner.
    password_file = Path(os.environ.get("GX815P_INFER_DEVICE_PASSWORD_FILE", "/home/nio/.ssh/infer-device-password"))
    if not password_file.is_file() or not os.access(password_file, os.R_OK):
        raise ValueError(f"cannot read device SSH password file: {password_file}")
    attrs = password_file.stat()
    if stat.S_IMODE(attrs.st_mode) & 0o077 or not attrs.st_size:
        raise ValueError(f"device SSH password file must be non-empty and private (chmod 600): {password_file}")

    host = os.environ.get("ALLSPARK_INFER_DEVICE_HOST", "192.168.21.100")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", host):
        raise ValueError("invalid ALLSPARK_INFER_DEVICE_HOST")
    return [
        "sshpass", "-f", str(password_file), "ssh", "-T",
        "-o", "PreferredAuthentications=password,keyboard-interactive",
        "-o", "PubkeyAuthentication=no", "-o", "NumberOfPasswordPrompts=1",
        "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "LogLevel=ERROR", f"root@{host}",
    ]


def preflight(args, report, ssh):
    card = str(report["card"])
    status = subprocess.run(["npu-smi", "info", "-t", "process", "-i", card, "-c", "0"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    args.report.with_name("card-before.log").write_text(status.stdout)
    if status.returncode or "No running npu_worker process" not in status.stdout:
        raise ValueError(f"card {card}/chip 0 is busy or unavailable; see card-before.log")

    # sshpass reads its own file, leaving stdin available for the board script.
    command = ["python3", "-"]
    if report["mode"] == "apply":
        command.append("--apply")
    else:
        report["worker"] = args.worker
        command.extend(["--worker=" + args.worker, "--profile-env=" + args.profile_env])
    source = Path(__file__).with_name("infer_device_runtime.py").read_text()
    response = subprocess.run([*ssh, shlex.join(command)], input=source, capture_output=True, text=True, timeout=180)
    try:
        device = json.loads(response.stdout)
    except ValueError as error:
        message = response.stderr.strip().splitlines()
        reason = message[-1][:240] if message else "missing or invalid Device Runtime response"
        raise ValueError(f"device SSH to {ssh[-1]} failed (exit {response.returncode}): {reason}") from error
    if not isinstance(device, dict):
        raise ValueError("invalid Device Runtime response")
    report.update(device)
    if response.returncode or device.get("verified") is not True or device.get("after_mib") != KERNEL_BUFFER_MIB:
        raise ValueError(device.get("error") or "Device Runtime readback did not confirm a 256 MiB Kernel Buffer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="validate Host settings and print the PCIe path")
    parser.add_argument("--mode", choices=("check", "apply"), default="check")
    parser.add_argument("--worker", default="npu_worker")
    parser.add_argument("--profile-env", default="")
    parser.add_argument("--pcie")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = {"verified": False, "updated": False, "expected_mib": KERNEL_BUFFER_MIB,
              "transport": "ssh", "mode": args.mode}
    try:
        ssh = device_ssh()
        pcie = single_pcie_device()
        if args.pcie and args.pcie != pcie:
            raise ValueError(f"assigned PCIe device {args.pcie} does not match the only card {pcie}")
        report.update(pcie_device=pcie, card=int(pcie.rsplit("_c", 1)[1]), chip=0, ssh_target=ssh[-1])
        if args.validate_only:
            print(pcie)
            return 0
        preflight(args, report, ssh)
        report["verified"] = True
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        report.update(verified=False, error=str(error))
    output = json.dumps(report) + "\n"
    args.report.write_text(output)
    print("Device Runtime: " + output, end="", flush=True)
    return 0 if report["verified"] else 2


if __name__ == "__main__":
    sys.exit(main())
