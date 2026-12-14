"""SSH transport and upper-host ownership for GX815P board tests."""

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

import runner


def command_result(output):
    # Password prompts and known-host warnings share the SSH session with the
    # command output. The board check needs the identity line by itself.
    lines = []
    for raw in output.replace("\r\n", "\n").splitlines():
        line = raw.strip()
        if not line or line.startswith("Warning:") or line.lower().endswith("password:"):
            continue
        lines.append(line)
    if not lines:
        raise runner.RunError("ASIC board probe returned no output")
    return lines[-1]


def password(endpoint):
    variable = f"GX815P_{endpoint.upper()}_PASSWORD_FILE"
    path = Path(os.environ.get(variable, ""))
    if not path.is_file():
        raise runner.RunError(f"set {variable} to the Jenkins Secret File")
    value = path.read_text().rstrip("\r\n")
    if not value or any(character in value for character in "\r\n\0"):
        raise runner.RunError(f"invalid password file for {variable}")
    return value


class SSHTransport:
    def __init__(self, board, console):
        self.console = console
        self.alias = "host_ssh" in board
        self.destination = {}
        self.options = {}
        self.passwords = {}
        self.last_output = ""
        self.transfer_mode = "scp"
        for endpoint in ("host", "board"):
            options = ["-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
            if self.alias:
                destination = board[endpoint + "_ssh"]
                options += ["-o", "BatchMode=yes"]
            else:
                destination = board[endpoint + "_user"] + "@" + board[endpoint]
                self.passwords[endpoint] = password(endpoint)
                options += ["-o", f"Port={board[endpoint + '_port']}", "-o", "StrictHostKeyChecking=accept-new",
                            "-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=password",
                            "-o", "NumberOfPasswordPrompts=1", "-o", "ControlPath=none"]
            self.destination[endpoint] = destination
            self.options[endpoint] = options

    def _run(self, argv, endpoints, timeout, capture=False, refresh=None):
        # Only the Jenkins Test node needs pexpect. Never pass either password to a shell.
        try:
            import pexpect
        except ImportError as error:
            raise runner.RunError("ASIC Test requires the Python pexpect package") from error

        deadline = time.monotonic() + timeout
        try:
            child = pexpect.spawn(argv[0], argv[1:], echo=False, encoding="utf-8", codec_errors="replace",
                                  env=dict(os.environ, LC_ALL="C"))
        except pexpect.ExceptionPexpect as error:
            raise runner.RunError(f"cannot start ASIC {argv[0]} client") from error
        try:
            if not self.alias:
                for endpoint in endpoints:
                    destination = self.destination[endpoint]
                    prompt = r"(?im)^\r?" + re.escape(destination) + r"'s password:\s*$"
                    wait = max(0, min(30, deadline - time.monotonic()))
                    if child.expect([prompt, pexpect.EOF, pexpect.TIMEOUT], timeout=wait):
                        raise runner.RunError(f"ASIC SSH connection or authentication failed for {endpoint}")
                    child.sendline(self.passwords[endpoint])
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv[0], timeout)
                interval = min(remaining, 300) if refresh else remaining
                if child.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=interval) == 0:
                    break
                if refresh and time.monotonic() < deadline:
                    refresh()
                else:
                    raise subprocess.TimeoutExpired(argv[0], timeout)
            output = child.before.replace("\r\n", "\n")
            child.close()
            status = child.exitstatus if child.exitstatus is not None else 255
            if not capture or status:
                for value in self.passwords.values():
                    output = output.replace(value, "***")
                self.console.write(output.encode())
                self.console.flush()
            self.last_output = output
            if capture:
                if status:
                    raise runner.RunError(self.failure(f"ASIC board probe failed with status {status}"))
                return command_result(output)
            return status
        except pexpect.ExceptionPexpect:
            raise runner.RunError(f"ASIC {argv[0]} session failed") from None
        finally:
            child.close(force=True)

    def failure(self, message):
        detail = (self.last_output or "").strip()
        if len(detail) > 2000:
            detail = detail[-2000:]
        if detail:
            return f"{message}: {detail}"
        return message

    def run_host(self, command, timeout=60):
        argv = ["ssh", "-T", *self.options["host"], self.destination["host"], shlex.join(map(str, command))]
        return self._run(argv, ["host"], timeout)

    def run_board(self, command, timeout=60, capture=False, refresh=None):
        argv = ["ssh", "-T", *self.options["board"], self.destination["board"], shlex.join(map(str, command))]
        if self.alias:
            return self._run(argv, [], timeout, capture, refresh)
        # The inner SSH reads its password from the upper host's controlling terminal.
        argv = ["ssh", "-tt", *self.options["host"], self.destination["host"], "exec " + shlex.join(argv)]
        return self._run(argv, ["host", "board"], timeout, capture, refresh)

    def _transfer(self, local, board_path, upload):
        # Use the Jenkins SSH wrapper for aliases. For explicit routes the
        # controller connects to the A-core through the upper host's SSH port.
        ssh = shutil.which("ssh") or "ssh"
        options = list(self.options["board"])
        stream = self.transfer_mode == "ssh"
        if not self.alias:
            proxy = shlex.join([ssh, *self.options["host"], "-W", "%h:%p", self.destination["host"]])
            if stream:
                proxy = 'sshpass -f "$GX815P_HOST_PASSWORD_FILE" ' + proxy
            options += ["-o", "ProxyCommand=" + proxy]
        timeout = 3600 if upload else 600
        destination = self.destination["board"]
        if stream:
            # Embedded images may lack both scp and SFTP. Keep binary data
            # off the interactive terminal and separate from SSH diagnostics.
            command = ("cat > " if upload else "cat ") + shlex.quote(str(board_path))
            argv = [ssh, "-T", *options, "--", destination, command]
            if not self.alias:
                argv = ["sshpass", "-f", os.environ["GX815P_BOARD_PASSWORD_FILE"], *argv]
            with local.open("rb" if upload else "wb") as data:
                rc = runner.run_command(argv, None, None, self.console if upload else data, self.console, timeout,
                                        stdin=data if upload else subprocess.DEVNULL)
            if rc:
                raise runner.RunError(f"ASIC SSH transfer failed for {local.name} (status {rc})")
        else:
            remote = f"{destination}:{board_path}"
            paths = [str(local), remote] if upload else [remote, str(local)]
            argv = ["scp", "-O", "-q", "-S", ssh, *options, "--", *paths]
            if self._run(argv, ["host", "board"], timeout):
                raise runner.RunError(self.failure(f"ASIC SCP transfer failed for {local.name}"))

    def upload(self, source, target):
        self._transfer(source, target, True)

    def download(self, source, target):
        self._transfer(target, source, False)


# The shared controller serializes holder updates across jobs with this guard.
LOCK_SCRIPT = """
set -eu
umask 077
mkdir -p -- "$1"
cd "$1"
exec 9> .controller.lock
flock -w 30 9
lock="$2.lock"
if [ "$4" = acquire ]; then
    mkdir "$lock" || exit 73
else
    read -r owner timestamp < "$lock/holder"
    [ "$owner" = "$3" ] || exit 74
fi
if [ "$4" = release ]; then
    rm -- "$lock/holder"
    rmdir -- "$lock"
else
    printf '%s %s\\n' "$3" "$(date +%s)" > "$lock/holder.tmp"
    mv -f -- "$lock/holder.tmp" "$lock/holder"
fi
"""


class BoardLease:
    def __init__(self, remote, root, board_id, owner):
        self.remote = remote
        self.root = root
        self.board_id = board_id
        self.owner = owner

    def update(self, action):
        rc = self.remote.run_host(["sh", "-c", LOCK_SCRIPT, "sh", self.root, self.board_id, self.owner, action])
        if rc == 73:
            raise runner.RunError(f"ASIC board {self.board_id} is busy")
        if rc:
            raise runner.RunError(f"cannot {action} upper-host lock for {self.board_id}")
