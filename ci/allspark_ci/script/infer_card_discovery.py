"""Discover the PCIe card on a dedicated inference Host."""

import re
from pathlib import Path


def single_pcie_device():
    devices = sorted(str(path) for path in Path("/dev").glob("nxc2c_pcie_c*")
                     if re.fullmatch(r"nxc2c_pcie_c[0-9]+", path.name) and path.is_char_device())
    if len(devices) != 1:
        raise ValueError(f"expected one PCIe card on a dedicated Host, found {len(devices)}: {devices}")
    return devices[0]
