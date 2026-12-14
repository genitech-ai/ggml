"""Locate the upper host's staging directory on the A-core before uploading the payload."""

import json
from pathlib import Path
import subprocess
import sys
import time


def nfs_mounts():
    result = subprocess.run(["findmnt", "-J", "-l", "-t", "nfs,nfs4", "-o", "TARGET,SOURCE,FSTYPE"],
                            capture_output=True, text=True, timeout=5)
    if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
        return {}
    if result.returncode:
        raise RuntimeError(f"cannot list NFS mounts: {result.stderr.strip()}")
    return {Path(item["target"]): item["source"] for item in json.loads(result.stdout)["filesystems"]
            if item["fstype"] in ("nfs", "nfs4")}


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


def probe(configured, host, pending, token):
    mounts = nfs_mounts()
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
    if directory.is_symlink() or results.is_symlink():
        raise RuntimeError("unexpected link in NFS staging directory")
    # A local directory or nested mount can hide a path below the selected NFS mount.
    target = subprocess.check_output(["findmnt", "-n", "-T", str(results), "-o", "TARGET"],
                                     text=True, timeout=5).strip()
    mount = Path(target)
    if mount not in mounts or mount not in results.resolve().parents:
        raise RuntimeError(f"results directory is not on a discovered NFS mount: {results}")
    reply_path = results / "probe.reply"
    with reply_path.open("x") as reply:
        reply.write(token)
    reply_path.chmod(0o644)
    return {"root": str(root), "mount": target, "source": mounts[mount], "attempt": attempt + 1}


if __name__ == "__main__":
    try:
        print(json.dumps(probe(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ASIC NFS probe failed: {error}")
