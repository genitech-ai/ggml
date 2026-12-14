"""Check or update the Kernel Buffer configuration on the inference card."""

import argparse
import json
import os
import stat
import sys
import tempfile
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", default="npu_worker")
    parser.add_argument("--profile-env", default="")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    report = {"verified": False, "updated": False, "expected_mib": KERNEL_BUFFER_MIB}
    try:
        configure_device(args, report)
        report["verified"] = True
    except (OSError, ValueError) as error:
        report["error"] = str(error)
    print(json.dumps(report))
    return 0 if report["verified"] else 2


if __name__ == "__main__":
    sys.exit(main())
