"""Check the assigned inference card's Device Runtime configuration."""

import argparse
import base64
import json
import re
import shlex
import socket
import subprocess
import sys
import zlib
from pathlib import Path

from infer_device_runtime import KERNEL_BUFFER_MIB


def card_settings(args):
    named = args.board is not None
    if named and not re.fullmatch(r"[A-Za-z0-9_.-]+", args.board):
        raise ValueError("select an Infer board with --board or ALLSPARK_INFER_BOARD")
    if not args.mapping:
        if named:
            raise ValueError("set --config or ALLSPARK_INFER_CONFIG to the Infer site mapping")
        raise ValueError("set ALLSPARK_INFER_CARD_CONFIG to the Host PCIe-to-ADB mapping file")
    mapping = json.loads(args.mapping.read_text())
    if not isinstance(mapping, dict):
        raise ValueError("expected a JSON object in the Infer site mapping")

    key = args.board if named else args.pcie
    card = mapping.get(key)
    if not isinstance(card, dict):
        raise ValueError(f"no Device Runtime mapping for {key}")
    pcie = card.get("pcie_device") if named else key
    if not isinstance(pcie, str) or not re.fullmatch(r"/dev/nxc2c_pcie_c[0-9]+", pcie):
        raise ValueError(f"invalid PCIe device in Infer mapping for {key}")
    if args.pcie and pcie != args.pcie:
        raise ValueError(f"Infer board {key!r} uses {pcie}, but {args.pcie} was requested")
    host = socket.gethostname()
    if named and card.get("expected_host") != host:
        raise ValueError(f"Infer board {key!r} requires expected_host={card.get('expected_host')!r}, running on {host!r}")

    serial = card.get("adb_serial")
    apply = card.get("apply", not named)
    if not isinstance(serial, str) or not serial or type(apply) is not bool:
        raise ValueError(f"invalid Device Runtime mapping for {key}")
    if any(other != key and isinstance(entry, dict) and entry.get("adb_serial") == serial
           and (not named or entry.get("expected_host") == host and entry.get("pcie_device") != pcie)
           for other, entry in mapping.items()):
        raise ValueError(f"ADB serial {serial!r} maps to multiple PCIe devices on {host}")

    worker = card.get("worker", "npu_worker")
    profile_env = card.get("profile_env", "")
    if not apply and (not isinstance(worker, str) or not worker or not isinstance(profile_env, str)):
        raise ValueError(f"invalid Device Runtime profile mapping for {key}")
    return pcie, serial, apply, worker, profile_env


def preflight(args, report):
    pcie, serial, apply, worker, profile_env = card_settings(args)
    report.update(pcie_device=pcie, adb_serial=serial, mode="apply" if apply else "check")
    if args.board is not None:
        report["board_id"] = args.board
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

    # Keep the command within older ADB shell limits by sending only the
    # Device Runtime script. Those devices require a PTY with stdin closed.
    device_script = Path(__file__).with_name("infer_device_runtime.py")
    script = base64.b64encode(zlib.compress(device_script.read_bytes())).decode()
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
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--board")
    parser.add_argument("--print-pcie", action="store_true")
    parser.add_argument("--adb-port")
    parser.add_argument("--pcie")
    parser.add_argument("--card")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.print_pcie:
        try:
            pcie, *_ = card_settings(args)
            print(pcie)
            return 0
        except (OSError, ValueError) as error:
            print(f"AllSpark Infer CI: {error}", file=sys.stderr)
            return 2
    report = {"verified": False, "updated": False, "expected_mib": KERNEL_BUFFER_MIB}
    try:
        report.update(pcie_device=args.pcie, card=int(args.card), chip=0)
        preflight(args, report)
        report["verified"] = True
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        report.update(verified=False, error=str(error))
    output = json.dumps(report) + "\n"
    args.report.write_text(output)
    print("Device Runtime: " + output, end="", flush=True)
    return 0 if report["verified"] else 2


if __name__ == "__main__":
    sys.exit(main())
