"""Validate the Host's PCIe-to-ADB mapping for the assigned inference card."""

import argparse
import json
import sys
from pathlib import Path


def card_settings(pcie, mapping_path):
    if not mapping_path:
        raise ValueError("set ALLSPARK_INFER_CARD_CONFIG to the Host PCIe-to-ADB mapping file")
    mapping = json.loads(mapping_path.read_text())
    if not isinstance(mapping, dict):
        raise ValueError("expected a Device Runtime mapping keyed by PCIe device")
    card = mapping.get(pcie)
    if not isinstance(card, dict):
        raise ValueError(f"no Device Runtime mapping for {pcie}")
    serial = card.get("adb_serial")
    apply = card.get("apply", True)
    if not isinstance(serial, str) or not serial or type(apply) is not bool:
        raise ValueError(f"invalid Device Runtime mapping for {pcie}")
    if any(device != pcie and isinstance(entry, dict) and entry.get("adb_serial") == serial
           for device, entry in mapping.items()):
        raise ValueError(f"ADB serial {serial!r} maps to multiple PCIe devices")
    worker = card.get("worker", "npu_worker")
    profile_env = card.get("profile_env", "")
    if not apply and (not isinstance(worker, str) or not worker or not isinstance(profile_env, str)):
        raise ValueError(f"invalid Device Runtime profile mapping for {pcie}")
    return serial, apply, worker, profile_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcie", required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    args = parser.parse_args()
    try:
        card_settings(args.pcie, args.mapping)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
