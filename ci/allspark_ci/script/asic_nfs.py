"""Locate the upper host's staging directory on the A-core before uploading the payload."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def mount_table():
    result = subprocess.run(["findmnt", "-J", "-l", "-o", "TARGET,SOURCE,FSTYPE"],
                            capture_output=True, text=True, timeout=5)
    if result.returncode:
        raise RuntimeError(f"cannot list board mounts: {result.stderr.strip()}")
    return {Path(item["target"]): (item["fstype"], item["source"])
            for item in json.loads(result.stdout)["filesystems"]}


def empty_mount_point(point, table):
    # Do not cover other jobs' files or create directories on a different export.
    if point in table or point.resolve() != point or any(point in target.parents for target in table):
        raise RuntimeError(f"unsafe NFS mount point: {point}")
    for parent in point.parents:
        if parent in table and table[parent][0] in ("nfs", "nfs4"):
            raise RuntimeError(f"refusing to mount {point} inside NFS mount {parent}")
    point.mkdir(parents=True, exist_ok=True)
    return not any(point.iterdir())


def nfs_mounts(point, source, fallback=None):
    table = mount_table()
    mounts = {target: name for target, (kind, name) in table.items() if kind in ("nfs", "nfs4")}
    if not source:
        return mounts

    if point in table and mounts.get(point) != source:
        kind, actual = table[point]
        raise RuntimeError(f"{point} already mounted as {kind} from {actual}, expected NFS from {source}")
    if point in mounts:
        return {point: source}
    matching = {target: name for target, name in mounts.items() if name == source}
    if matching:
        return matching

    if not empty_mount_point(point, table):
        if fallback is None:
            raise RuntimeError(f"refusing to mount over non-empty directory: {point}")
        if not empty_mount_point(fallback, table):
            raise RuntimeError(f"both NFS mount directories are non-empty: {point}, {fallback}")
        point = fallback
    command = ["mount", "-t", "nfs", "-o", "nolock", source, str(point)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"mount {source} on {point} timed out after 30s") from None
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"mount {source} on {point} failed (status {result.returncode}): {detail}")
    kind, actual = mount_table().get(point, ("unmounted", "unknown"))
    if kind not in ("nfs", "nfs4") or actual != source:
        raise RuntimeError(f"expected NFS from {source} on {point} after mount, found {kind} from {actual}")
    return {point: source}


def candidates(mounts, configured, host):
    # A site can mount the export itself or a parent of the CI directory.
    # Try only known path suffixes, never walk unrelated directories on the board.
    roots = [configured]
    for mount in mounts:
        for root in (configured, host):
            for index in range(1, len(root.parts) + 1):
                roots.append(mount.joinpath(*root.parts[index:]))
    for root in dict.fromkeys(roots):
        if any(root == mount or mount in root.parents for mount in mounts):
            yield root


def probe(configured, host, pending, token, point, source, required, fallback=None):
    mounts = nfs_mounts(point, source, fallback)
    if not mounts:
        raise RuntimeError("no NFS or NFS4 mounts on the board")
    summary = ", ".join(f"{target} ({source})" for target, source in mounts.items())
    roots = list(candidates(mounts, configured, host))
    inaccessible = set()
    for attempt in range(6):
        matches = []
        for root in roots:
            marker = root / pending / "probe"
            try:
                if marker.is_symlink() or not marker.is_file() or marker.read_bytes() != token.encode():
                    continue
            except PermissionError:
                inaccessible.add(root)
                continue
            except FileNotFoundError:
                continue
            matches.append(root)
        if matches:
            break
        if attempt < 5:
            time.sleep(2)
    if not matches:
        reason = f"probe not visible under {configured} or alternative NFS paths; mounts: {summary}"
        if inaccessible:
            reason += f"; permission denied at {min(inaccessible)}"
        raise RuntimeError(reason)
    if len(matches) != 1:
        raise RuntimeError(f"ambiguous NFS probe: {', '.join(map(str, matches))}")

    root = matches[0]
    directory = root / pending
    results = directory / "results"
    work = directory / "work"
    if directory.is_symlink() or results.is_symlink() or work.is_symlink():
        raise RuntimeError("unexpected link in NFS staging directory")
    # A local directory or nested mount can hide a path below the selected NFS mount.
    target = subprocess.check_output(["findmnt", "-n", "-T", str(results), "-o", "TARGET"],
                                     text=True, timeout=5).strip()
    mount = Path(target)
    if mount not in mounts or mount not in results.resolve().parents:
        raise RuntimeError(f"results directory is not on a discovered NFS mount: {results}")
    if work.stat().st_dev != results.stat().st_dev or not os.access(work, os.W_OK | os.X_OK):
        raise RuntimeError(f"cannot unpack on the shared filesystem: {work}")
    usage = os.statvfs(str(work))
    if usage.f_flag & os.ST_NOEXEC:
        raise RuntimeError(f"cannot execute tests on {mount}: noexec")
    free = usage.f_bavail * usage.f_frsize
    if free < required:
        raise RuntimeError(f"insufficient space on {mount}: need {required} bytes, available {free}")
    reply_path = results / "probe.reply"
    with reply_path.open("x") as reply:
        reply.write(token)
    reply_path.chmod(0o644)
    return {"root": str(root), "mount": target, "source": mounts[mount], "attempt": attempt + 1}


if __name__ == "__main__":
    try:
        root, host, pending, token, point, source, required, fallback = sys.argv[1:]
        info = probe(Path(root), Path(host), pending, token, Path(point), source, int(required),
                     Path(fallback) if fallback else None)
        print(json.dumps(info))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ASIC NFS probe failed: {error}")
