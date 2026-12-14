"""Offline SSH, deployment, ownership and terminal report tests."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI / "script"))
import ast
import hashlib
import tarfile
import asic
import asic_remote
from asic_board_config import board_settings
import runner


class RemoteTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for endpoint in ("host", "board"):
            key = self.root / endpoint
            key.write_text(endpoint + "-test-secret\n")
            os.environ[f"GX815P_{endpoint.upper()}_PASSWORD_FILE"] = str(key)
        os.environ.pop("ALLSPARK_ASIC_CONFIG", None)
        os.environ["ALLSPARK_ASIC_BOARD"] = "p1a"
        self.board = board_settings(None, "p1a")
        self.log = io.BytesIO()

    def test_real_pty_password_order_and_no_secret_in_argv_or_log(self):
        ssh = self.root / "ssh"
        ssh.write_text("""#!/usr/bin/env python3
import getpass, os, shlex, sys
assert all("test-secret" not in arg for arg in sys.argv)
user, command = sys.argv[-2:]
secret = getpass.getpass(user + "'s password: ")
if user == "jenkins@10.116.37.202":
    assert "Port=1000" in sys.argv and secret == "host-test-secret"
    assert "-tt" in sys.argv and command.startswith("exec ssh ")
    os.execvp("ssh", shlex.split(command)[1:])
assert "Port=22" in sys.argv and user == "root@192.168.1.10"
assert secret == "board-test-secret"
print("gx815p-ci-p1a" if command == "hostname" else "completed")
""")
        ssh.chmod(0o700)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        remote = asic_remote.SSHTransport(self.board, self.log)
        self.assertEqual(remote.run_board(["hostname"], capture=True), "gx815p-ci-p1a")
        self.assertEqual(remote.run_board(["test", "a b"]), 0)
        self.assertIn(b"completed", self.log.getvalue())
        self.assertNotIn(b"test-secret", self.log.getvalue())

    def test_alias_hostname_ignores_ssh_diagnostics(self):
        ssh = self.root / "ssh"
        ssh.write_text("""#!/usr/bin/env python3
import sys
sys.stdout.write("Warning: Permanently added '[10.116.37.202]:1000' (ED25519) to the list of known hosts.\\n")
sys.stdout.write("root@192.168.1.10's password: \\n")
sys.stdout.write("gx815p-ci-p1a\\n")
""")
        ssh.chmod(0o700)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        board = dict(self.board, host_ssh="asic-upper-p1a", board_ssh="asic-acore-p1a")
        remote = asic_remote.SSHTransport(board, self.log)
        self.assertEqual(remote.run_board(["hostname"], capture=True), "gx815p-ci-p1a")

    def test_alias_transfer_uses_path_ssh(self):
        ssh = self.root / "ssh"
        ssh.write_text("#!/bin/sh\nexit 0\n")
        ssh.chmod(0o700)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        board = dict(self.board, host_ssh="asic-upper-p1a", board_ssh="asic-acore-p1a")
        remote = asic_remote.SSHTransport(board, self.log)
        seen = {}

        def record(argv, endpoints, timeout, capture=False, refresh=None):
            seen["argv"] = argv
            return 0

        remote._run = record
        source = self.root / "prepared.json"
        source.write_text("{}\n")
        remote.upload(source, "/tmp/prepared.json")
        self.assertEqual(seen["argv"][:5], ["scp", "-O", "-q", "-S", str(ssh.resolve())])
        self.assertTrue(seen["argv"][-1].endswith("asic-acore-p1a:/tmp/prepared.json"))

        remote.download("/tmp/reports.tar", self.root / "reports.tar")
        self.assertEqual(seen["argv"][-2], "asic-acore-p1a:/tmp/reports.tar")

    def test_native_scp_tunnels_to_board_without_password_in_argv(self):
        remote = asic_remote.SSHTransport(self.board, self.log)
        with patch.object(remote, "_run", return_value=0) as run:
            remote.upload(self.root / "payload.tgz", "/tmp/payload.tgz")
        argv, endpoints, _ = run.call_args.args
        self.assertEqual(endpoints, ["host", "board"])
        proxy = next(arg for arg in argv if arg.startswith("ProxyCommand="))
        self.assertIn("Port=1000", proxy)
        self.assertIn("-W %h:%p jenkins@10.116.37.202", proxy)
        self.assertIn("root@192.168.1.10:/tmp/payload.tgz", argv)
        self.assertNotIn("test-secret", " ".join(argv))

    def test_scp_round_trip_with_alias_wrapper(self):
        ssh = self.root / "ssh"
        ssh.write_text("""#!/usr/bin/env python3
import os, shlex, sys
assert sys.argv[-2] == "asic-acore-p1a"
command = shlex.split(sys.argv[-1])
assert command[0] == "scp"
os.execvp("scp", command)
""")
        ssh.chmod(0o700)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        source = self.root / "payload.tgz"
        source.write_bytes(bytes(range(256)) * 4096)
        board = dict(self.board, host_ssh="asic-upper-p1a", board_ssh="asic-acore-p1a")
        remote = asic_remote.SSHTransport(board, self.log)
        remote.upload(source, self.root / "remote.tgz")
        remote.download(self.root / "remote.tgz", self.root / "download.tgz")
        self.assertEqual((self.root / "download.tgz").read_bytes(), source.read_bytes())

    def test_ssh_stream_round_trip_is_binary_clean(self):
        ssh = self.root / "ssh"
        ssh.write_text("""#!/usr/bin/env python3
import os, sys
assert "-T" in sys.argv and sys.argv[-2] == "asic-acore-p1a"
print("diagnostic", file=sys.stderr)
os.execl("/bin/sh", "sh", "-c", sys.argv[-1])
""")
        ssh.chmod(0o700)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        source = self.root / "source"
        source.write_bytes(bytes(range(256)) * 8192)
        board = dict(self.board, host_ssh="asic-upper-p1a", board_ssh="asic-acore-p1a")
        with tempfile.TemporaryFile() as console:
            remote = asic_remote.SSHTransport(board, console)
            remote.transfer_mode = "ssh"
            remote.upload(source, self.root / "on-board")
            remote.download(self.root / "on-board", self.root / "received")
        self.assertEqual((self.root / "received").read_bytes(), source.read_bytes())

    def test_missing_credentials_fail_before_connection(self):
        for key in ("GX815P_HOST_PASSWORD_FILE", "GX815P_BOARD_PASSWORD_FILE"):
            with patch.dict(os.environ, {key: ""}), self.assertRaisesRegex(runner.RunError, key):
                asic_remote.SSHTransport(self.board, self.log)

    def test_repeated_host_prompt_never_gets_board_password(self):
        ssh = self.root / "ssh"
        ssh.write_text("""#!/usr/bin/env python3
import getpass
prompt = "jenkins@10.116.37.202's password: "
getpass.getpass(prompt)
getpass.getpass(prompt)
""")
        ssh.chmod(0o700)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        remote = asic_remote.SSHTransport(self.board, self.log)
        with self.assertRaisesRegex(runner.RunError, "authentication failed"):
            remote.run_board(["hostname"], timeout=1)
        self.assertNotIn(b"test-secret", self.log.getvalue())

    def failure(self, message):
        return message

    def run_host(self, command, timeout=60):
        self.assertIn(asic_remote.LOCK_SCRIPT, command)
        return subprocess.run(command, cwd=self.root, timeout=timeout, capture_output=True).returncode

    def test_active_lock_cannot_be_replaced_or_released_by_another_job(self):
        locks = self.root / ".locks"
        first = asic_remote.BoardLease(self, locks, "p1a", "job1")
        second = asic_remote.BoardLease(self, locks, "p1a", "job2")
        first.update("acquire")
        first.update("refresh")
        for action in ("acquire", "refresh", "release"):
            with self.subTest(action=action), self.assertRaises(runner.RunError):
                second.update(action)
        self.assertEqual((locks / "p1a.lock/holder").read_text().split()[0], "job1")
        first.update("release")
        second.update("acquire")
        second.update("release")

    def upload(self, source, target):
        self.assertEqual(target.parent.parent, self.root / "scratch")
        self.assertEqual(target.parent.stat().st_mode & 0o777, 0o700)
        self.uploaded = True
        shutil.copyfile(source, target)
        if self.mode == "corrupt":
            target.write_bytes(b"bad data")

    def download(self, source, target):
        self.assertEqual(source.parent.parent, self.root / "scratch")
        if self.mode == "fetch-failed":
            raise runner.RunError("download failed")
        shutil.copyfile(source, target)

    def run_board(self, command, **options):
        if command[0] == "sh" and "device-tree/model" in " ".join(map(str, command)):
            return "gx815p-svb-p1a board"
        if options.get("capture"):
            process = subprocess.run(list(map(str, command)), text=True, capture_output=True)
            if process.returncode:
                raise runner.RunError(process.stderr.strip())
            return process.stdout.strip()
        if asic.BOARD_BOOTSTRAP not in command:
            return subprocess.run(command, capture_output=True).returncode
        self.assertEqual(command[0], "python3")
        self.started = True
        if self.mode == "disconnect":
            return 255
        if self.mode == "cancel":
            raise runner.Cancelled("interrupted")
        options["refresh"]()
        run = command[4]
        result = asic.make_result(self.manifest, run / "results/board")
        for case in result["cases"]:
            case["status"] = "PASS"
        result.update(classification="PASS", exit_code=0, run_complete=True,
                      board="p1b" if self.mode == "wrong-board" else "p1a",
                      payload_sha256=self.manifest["payload_sha256"])
        runner.publish(run / "results", result)
        runner.write_json(run / "results/board-terminal.json", {"exit_code": 0})
        return 255 if self.mode == "late-disconnect" else 0

    def control(self, mode):
        self.mode = mode
        self.started = self.uploaded = False
        (self.root / "scratch").mkdir(exist_ok=True)
        self.board.update(board_tmpdir=str(self.root / "scratch"), host_runs_root="/unused", board_runs_root="/unused")
        args = SimpleNamespace(run_dir=self.root, console=self.root / "console", run_id="job", commit="a" * 40)
        payload = self.root / "payload.tgz"
        payload.write_bytes(b"test payload")
        self.manifest = dict(schema_version=1, state="PREPARED", target="asic", arch="aarch64", source_mode="checkout",
                             run_id=args.run_id, commit=args.commit, cases=runner.plan(600),
                             payload_sha256=runner.digest(payload))
        self.manifest["unpacked_bytes"] = 2 ** 60 if mode == "no-space" else 2048
        runner.write_json(self.root / "prepared.json", self.manifest)
        os.environ["ALLSPARK_PREPARED_SHA256"] = runner.digest(self.root / "prepared.json")
        with patch.object(asic_remote, "SSHTransport", return_value=self), \
                patch.object(asic, "board_settings", return_value=self.board), redirect_stdout(io.StringIO()):
            status = asic.control_test(args)
        self.assertTrue((self.root / "results/junit.xml").is_file())
        result = json.loads((self.root / "results/final-result.json").read_text())
        self.assertEqual(result["exit_code"], status)
        lock = self.root / ".ggml-asic/locks/p1a.lock"
        self.assertEqual(lock.is_dir(), mode in ("disconnect", "cancel"))
        return result

    def test_controller_collects_terminal_report_even_after_late_disconnect(self):
        for mode in ("pass", "late-disconnect"):
            with self.subTest(mode=mode):
                result = self.control(mode)
                self.assertEqual(result["classification"], "PASS", result.get("error"))
                self.assertFalse(Path(result["board_run"]).exists())

    def test_failed_deploy_releases_lock_without_launch(self):
        for mode in ("corrupt", "no-space"):
            with self.subTest(mode=mode):
                result = self.control(mode)
                self.assertEqual(result["classification"], "INFRA_FAIL")
                self.assertFalse(self.started)
                self.assertEqual(self.uploaded, mode == "corrupt")
                self.assertFalse(Path(result["board_run"]).exists())
                if mode == "no-space":
                    self.assertIn("insufficient space", result["error"])

    def test_uncollected_reports_are_retained(self):
        for mode in ("wrong-board", "fetch-failed"):
            with self.subTest(mode=mode):
                result = self.control(mode)
                self.assertEqual(result["classification"], "INFRA_FAIL")
                self.assertTrue((Path(result["board_run"]) / "results/board-terminal.json").is_file())

    def test_unconfirmed_run_retains_ownership_and_requests_cancel(self):
        result = self.control("disconnect")
        self.assertEqual(result["remote_state"], "DETACHED")
        self.assertTrue((Path(result["board_run"]) / "results/cancel-requested").is_file())

    def test_cancel_notifies_board_and_retains_ownership(self):
        result = self.control("cancel")
        self.assertEqual(result["classification"], "CANCELLED")
        self.assertEqual(result["remote_state"], "DETACHED")
        self.assertTrue((Path(result["board_run"]) / "results/cancel-requested").is_file())

    def test_never_remove_a_directory_not_created_by_this_job(self):
        with self.assertRaisesRegex(runner.RunError, "invalid ASIC cleanup"):
            asic.cleanup_board(self, self.root)
        self.assertTrue(self.root.is_dir())

    def test_bootstrap_stays_on_python_3_8(self):
        self.assertNotIn("file_digest", asic.BOARD_BOOTSTRAP)
        self.assertNotIn('filter="data"', asic.BOARD_BOOTSTRAP)
        self.assertIn("(3, 8)", asic.PREPARE_BOARD)
        self.assertNotIn("(3, 12)", asic.PREPARE_BOARD)
        module = ast.parse(asic.BOARD_BOOTSTRAP)
        functions = "\n".join(
            ast.get_source_segment(asic.BOARD_BOOTSTRAP, node)
            for node in module.body if isinstance(node, ast.FunctionDef)
        )
        namespace = {"hashlib": hashlib, "os": os, "tarfile": tarfile}
        exec(functions, namespace)
        payload = self.root / "payload.tgz"
        with payload.open("wb") as stream:
            stream.write(b"not a digest yet")
        self.assertEqual(len(namespace["sha256_file"](str(payload))), 64)
        unsafe = self.root / "unsafe.tgz"
        with tarfile.open(unsafe, "w:gz") as archive:
            info = tarfile.TarInfo("../escape")
            archive.addfile(info, io.BytesIO(b"x"))
        with self.assertRaises(SystemExit):
            namespace["extract_data"](str(unsafe), str(self.root / "out"))
