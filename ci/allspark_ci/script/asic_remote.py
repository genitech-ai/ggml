"""SSH transport and upper-host ownership for GX815P board tests."""

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

import asic_board_config
import runner


def command_result(output):
    # Password prompts and known-host warnings share the SSH session with the
    # command output. The board check needs the identity line by itself.
    lines = []
    for raw in output.replace("\r\n", "\n").splitlines():
        line = raw.strip()
        if not line or line.startswith("Warning:") or line.lower().endswith("password:"):
            continue
        # A forced PTY can append one closing message per SSH hop.
        if re.fullmatch(r"Connection to \S+ closed(?: by remote host)?\.", line):
            continue
        lines.append(line)
    if not lines:
        raise runner.RunError("ASIC board probe returned no output")
    return lines[-1]


def password(endpoint, secret_dir=None):
    variable = f"GX815P_{endpoint.upper()}_PASSWORD_FILE"
    path = secret_dir / endpoint if secret_dir else Path(os.environ.get(variable, ""))
    if not path.is_file():
        if secret_dir:
            raise runner.RunError(f"missing staged ASIC {endpoint} password file")
        raise runner.RunError(f"set {variable} to the Jenkins Secret File")
    value = path.read_text().rstrip("\r\n")
    if not value or any(character in value for character in "\r\n\0"):
        label = endpoint if secret_dir else variable
        raise runner.RunError(f"invalid password file for {label}")
    return value


class SSHTransport:
    def __init__(self, board, console):
        self.console = console
        secret_dir = None
        if "jenkins_ssh" in board:
            board = board["jenkins_ssh"]
            secret_dir = asic_board_config.JENKINS_CONFIG.parents[1] / ".asic-secrets"
        self.alias = "host_ssh" in board
        self.destination = {}
        self.options = {}
        self.passwords = {}
        self.last_output = ""
        for endpoint in ("host", "board"):
            options = ["-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
            if self.alias:
                destination = board[endpoint + "_ssh"]
                options += ["-o", "BatchMode=yes"]
            else:
                destination = board[endpoint + "_user"] + "@" + board[endpoint]
                self.passwords[endpoint] = password(endpoint, secret_dir)
                options += ["-o", f"Port={board[endpoint + '_port']}", "-o", "StrictHostKeyChecking=accept-new",
                            "-o", "BatchMode=no", "-o", "LogLevel=ERROR",
                            "-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=password",
                            "-o", "NumberOfPasswordPrompts=1", "-o", "ControlPath=none"]
            self.destination[endpoint] = destination
            self.options[endpoint] = options

    def _login_error(self, endpoint, output, timed_out):
        # The upper host can reject its password while we wait for the board prompt.
        if self.destination["host"] in output and "Permission denied" in output:
            endpoint = "host"
        reason = "password prompt timed out" if timed_out else "connection closed"
        # Never copy the authentication transcript into the CI report.
        for message in ("Permission denied", "Connection refused", "No route to host",
                        "Connection timed out", "Host key verification failed"):
            if message.lower() in output.lower():
                reason = message
                break
        return runner.RunError(
            f"ASIC SSH connection or authentication failed for {endpoint} ({self.destination[endpoint]}): {reason}")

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
                    status = child.expect([prompt, pexpect.EOF, pexpect.TIMEOUT], timeout=wait)
                    if status:
                        raise self._login_error(endpoint, child.before, status == 2)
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
            for value in self.passwords.values():
                output = output.replace(value, "***")
            if not capture or status:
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

    def _transfer(self, argv, timeout, failure):
        # OpenSSH scp executes /usr/bin/ssh directly. -S keeps the PATH ssh, including
        # the Jenkins password wrapper that /usr/bin/ssh does not see.
        argv = ["scp", "-q", "-S", shutil.which("ssh") or "ssh", *argv]
        if self._run(argv, ["host"], timeout):
            raise runner.RunError(self.failure(failure))

    def upload(self, source, target):
        self._transfer([*self.options["host"], "--", str(source), f"{self.destination['host']}:{target}"],
                       3600, f"ASIC upload failed for {source.name}")

    def download(self, source, target):
        self._transfer([*self.options["host"], "--", f"{self.destination['host']}:{source}", str(target)],
                       600, "could not fetch ASIC results from the upper host")


# The shared controller serializes holder updates across jobs with this guard.
LOCK_SCRIPT = """
set -eu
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
        if action == "acquire":
            # A new namespace would bypass the other projects' board lock.
            prepare = 'test -d "$1" && mkdir -p -- "$2"'
            if self.remote.run_host(["sh", "-c", prepare, "sh", self.root.parent, self.root]):
                raise runner.RunError("cannot access the shared upper-host CI directory")
        rc = self.remote.run_host(["sh", "-c", LOCK_SCRIPT, "sh", self.root, self.board_id, self.owner, action])
        if rc == 73:
            raise runner.RunError(f"ASIC board {self.board_id} is busy")
        if rc:
            raise runner.RunError(f"cannot {action} upper-host lock for {self.board_id}")
