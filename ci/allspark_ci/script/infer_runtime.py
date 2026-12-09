#!/usr/bin/env python3
"""Validate the PCIe Host runtime used by inference-card builds and payloads."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


LIBRARIES = ("libruntime.so", "libinference_api.so")


def validate_host_runtime(root: Path, library_dir: Path = None) -> None:
    """Check actual ELF dependencies without loading or executing the runtime."""
    root = root.resolve()
    library_dir = library_dir or root / "output/lib"
    for name in LIBRARIES:
        library = library_dir / name
        if not library.is_file():
            raise ValueError(f"missing PCIe Host runtime library: {library}")
        try:
            library.resolve().relative_to(root)
        except ValueError as error:
            raise ValueError(f"Host runtime library escapes the payload root: {library}") from error
        try:
            result = subprocess.run(
                ["readelf", "--file-header", "--dynamic", str(library)],
                check=True, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"},
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError(f"cannot inspect Host runtime ELF: {library}: {error}") from error
        if not re.search(r"Machine:\s+Advanced Micro Devices X86-64", result.stdout):
            raise ValueError(f"Host runtime is not x86-64 ELF: {library}")
        needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", result.stdout)
        if any(item.startswith("libjarvis.so") for item in needed):
            raise ValueError(f"simulator dependency libjarvis.so is forbidden in PCIe Host runtime: {library}")
        if name == "libruntime.so" and not any(
            re.fullmatch(r"libnxc2c-pcie\.so(?:\..+)?", item) for item in needed
        ):
            raise ValueError(f"PCIe dependency libnxc2c-pcie.so is missing from {library}; simulator runtime is not supported")


def normalize_host_runtime(root: Path) -> None:
    """Make CMake's output/lib paths select the validated x86 Host libraries."""
    root = root.resolve()
    library_dir = next(
        (path for path in (root / "output/host_lib", root / "host_lib", root / "output/lib")
         if (path / "libruntime.so").is_file()),
        root / "output/lib",
    )
    # Validate before changing an existing installation, especially a stale sim cache.
    validate_host_runtime(root, library_dir)
    output_dir = root / "output/lib"
    if library_dir != output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name in LIBRARIES:
            destination = output_dir / name
            if destination.exists() and not destination.is_symlink():
                backup = destination.with_name(name + ".aarch64")
                if backup.exists():
                    destination.unlink()
                else:
                    destination.rename(backup)
            if destination.is_symlink():
                destination.unlink()
            destination.symlink_to(os.path.relpath(library_dir / name, output_dir))
    validate_host_runtime(root)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()
    try:
        if args.normalize:
            normalize_host_runtime(args.root)
        else:
            validate_host_runtime(args.root)
    except (OSError, ValueError) as error:
        print(f"Invalid inference-card runtime: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
