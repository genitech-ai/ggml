"""Resolve a Jenkins assignment to one GX815P upper host and A-core."""

import json
import os
from pathlib import Path
import re

import runner


BOARD_LIBRARY = re.compile(r"lib(?:runtime|inference_api|nxmap|nx_buffer|nx_log)\.so(?:\.[A-Za-z0-9_.-]+)?")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/asic_boards.json"
JENKINS_CONFIG = Path(__file__).resolve().parents[3] / "out/asic-boards.json"


def mount_path(value, key):
    if (not isinstance(value, str) or not re.fullmatch(r"/[A-Za-z0-9_./-]+", value)
            or ".." in Path(value).parts or len(Path(value).parts) < 2):
        raise runner.RunError(f"invalid ASIC {key}")
    return Path(value)


def board_settings(config, board_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", board_id or "") or board_id == "auto":
        raise runner.RunError("set ALLSPARK_ASIC_BOARD to the locked board ID")
    boards = json.loads(Path(config or DEFAULT_CONFIG).read_text())
    board = boards.get(board_id) if isinstance(boards, dict) else None
    if not isinstance(board, dict):
        raise runner.RunError(f"unknown ASIC board: {board_id}")
    settings = dict(runtime_lib_dir="/usr/local/lib", npu_device="/dev/nnp0", kernelbuffer_policy="check") | board
    # Only the generated Jenkins route may use the staged credentials.
    settings.pop("jenkins_ssh", None)
    if "host_ssh" in board or "board_ssh" in board:
        # Existing site files use two SSH aliases with their own authentication and routing.
        for key in ("host_ssh", "board_ssh"):
            if not isinstance(board.get(key), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", board[key]):
                raise runner.RunError(f"invalid SSH destination: {key}")
    else:
        for endpoint in ("host", "board"):
            for key in (endpoint, endpoint + "_user"):
                if not isinstance(board.get(key), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", board[key]):
                    raise runner.RunError(f"invalid SSH setting: {key}")
            port = board.get(endpoint + "_port")
            if type(port) is not int or not 1 <= port <= 65535:
                raise runner.RunError(f"invalid SSH port for {endpoint}")
        for key in ("host_nfs_root", "mount_point"):
            if not isinstance(board.get(key), str) or not re.fullmatch(r"/[A-Za-z0-9_./-]+", board[key]):
                raise runner.RunError(f"invalid ASIC NFS path: {key}")
        settings["host_runs_root"] = board["host_nfs_root"] + "/ggml-asic/runs"
        settings["board_runs_root"] = board["mount_point"] + "/ggml-asic/runs"
    for key in ("host_runs_root", "board_runs_root", "runtime_lib_dir", "npu_device", "runtime_log"):
        if key == "runtime_log" and key not in settings:
            continue
        value = settings.get(key)
        if not isinstance(value, str) or not value.startswith("/") or ".." in Path(value).parts or any(
                character in value for character in "\r\n\0"):
            raise runner.RunError(f"invalid absolute path: {key}")
    # Jenkins supplies SSH aliases and paired run roots, without a mount specification.
    # Only inherit the managed export when both roots describe the same subdirectory.
    if "host_ssh" in board and "nfs_source" not in board:
        default = json.loads(DEFAULT_CONFIG.read_text()).get(board_id)
        if default:
            host = Path(default["host_nfs_root"])
            runs = Path(board["host_runs_root"])
            mount = default["mount_point"]
            if host in runs.parents and Path(mount) / runs.relative_to(host) == Path(board["board_runs_root"]):
                settings.setdefault("mount_point", mount)
                settings.setdefault("fallback_mount_point", default.get("fallback_mount_point"))
                settings["nfs_source"] = default["nfs_source"]
                # The generated Jenkins file hardcodes check for both managed SSH routes.
                # Site files and explicit ownership settings keep their own policy.
                if (config and Path(config).resolve() == JENKINS_CONFIG
                        and "dedicated" not in board and board.get("kernelbuffer_policy") == "check"
                        and default.get("dedicated") is True and board.get("mount_point") == mount
                        and board.get("jenkins_resource") == default["jenkins_resource"]
                        and board["host_ssh"] == f"asic-upper-{board_id}"
                        and board["board_ssh"] == f"asic-acore-{board_id}"):
                    # Keep the Jenkins run roots and lock path, but use the managed
                    # endpoints for nested SSH instead of the board alias's ssh -W.
                    settings["jenkins_ssh"] = {
                        key: default[key] for key in ("host", "host_user", "host_port", "board", "board_user", "board_port")
                    }
                    settings["dedicated"] = True
                    settings["kernelbuffer_policy"] = default["kernelbuffer_policy"]
    source = settings.get("nfs_source")
    if source is not None:
        if (not isinstance(source, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*:/[A-Za-z0-9_./-]+", source)
                or ".." in Path(source.split(":", 1)[1]).parts):
            raise runner.RunError("invalid ASIC nfs_source")
        mount = mount_path(settings.get("mount_point"), "mount_point")
        if mount not in Path(settings["board_runs_root"]).parents:
            raise runner.RunError("invalid ASIC mount_point")
        if settings.get("fallback_mount_point") is not None:
            fallback = mount_path(settings["fallback_mount_point"], "fallback_mount_point")
            if fallback == mount or fallback in mount.parents or mount in fallback.parents:
                raise runner.RunError("ASIC mount points must be independent")
    policy = os.environ.get("GX815P_KERNELBUFFER_POLICY", settings["kernelbuffer_policy"])
    if policy not in ("check", "apply") or (policy == "apply" and settings.get("dedicated") is not True):
        raise runner.RunError("kernelbuffer apply requires a managed CI board or dedicated site board")
    settings["kernelbuffer_policy"] = policy
    profile = settings.get("profile_env", "")
    if not isinstance(profile, str) or "\0" in profile:
        raise runner.RunError("invalid kernelbuffer profile_env")
    baseline = settings.get("runtime_sha256", {})
    if not isinstance(baseline, dict) or any(
            not BOARD_LIBRARY.fullmatch(name) or not isinstance(value, str) or not re.fullmatch(r"[A-Fa-f0-9]{64}", value)
            for name, value in baseline.items()):
        raise runner.RunError("invalid board runtime_sha256 baseline")
    return settings


# Same probe as the PyTorch SVB launch check: hostname, then the device-tree model.
BOARD_IDENTITY_SHELL = (
    "printf '%s\\n' \"$(hostname) $(tr -d '\\0' </proc/device-tree/model 2>/dev/null || true)\""
)


def match_board_identity(board_id, identity):
    match = re.search(r"^([a-z0-9]+)-.*-" + re.escape(board_id) + r"(?:\s|$)", identity, re.I)
    if not match:
        raise runner.RunError(f"ASIC board identity does not match {board_id}")
    return match


def bind_board(settings, board_id, identity):
    match = match_board_identity(board_id, identity)
    hostname = identity.split()[0]
    settings["hostname"] = hostname
    prefix = match[1].lower()
    if "host_ssh" in settings:
        return Path(settings["host_runs_root"]) / ".locks"
    return Path(settings["host_nfs_root"]) / f"{prefix}-ci" / ".locks"
