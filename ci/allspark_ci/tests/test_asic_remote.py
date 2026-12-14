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

    def run_host(self, command, timeout=60):
        return subprocess.run(command, timeout=timeout, capture_output=True).returncode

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
        shutil.copyfile(source, target)
        if self.mode == "corrupt":
            target.write_bytes(b"bad data")

    def download(self, source, target):
        shutil.copyfile(source, target)

    def run_board(self, command, **options):
        if command[0] == "hostname":
            return "gx815p-test-p1a"
        if command[0] == "sh":
            return int(self.mode == "mount")
        self.assertEqual(command[0], "python3")
        self.started = True
        if self.mode == "disconnect":
            return 255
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
        (self.root / "gx815p-ci").mkdir(exist_ok=True)
        self.mode = mode
        self.started = False
        self.board.update(host_nfs_root=str(self.root), host_runs_root=str(self.root / "runs"),
                          board_runs_root=str(self.root / "runs"))
        args = SimpleNamespace(run_dir=self.root, console=self.root / "console", run_id="job", commit="a" * 40)
        payload = self.root / "payload.tgz"
        payload.write_bytes(b"test payload")
        self.manifest = dict(schema_version=1, state="PREPARED", target="asic", arch="aarch64", source_mode="checkout",
                             run_id=args.run_id, commit=args.commit, cases=runner.plan(600),
                             payload_sha256=runner.digest(payload))
        runner.write_json(self.root / "prepared.json", self.manifest)
        os.environ["ALLSPARK_PREPARED_SHA256"] = runner.digest(self.root / "prepared.json")
        with patch.object(asic_remote, "SSHTransport", return_value=self), \
                patch.object(asic, "board_settings", return_value=self.board), redirect_stdout(io.StringIO()):
            status = asic.control_test(args)
        self.assertTrue((self.root / "results/junit.xml").is_file())
        result = json.loads((self.root / "results/final-result.json").read_text())
        self.assertEqual(result["exit_code"], status)
        lock = self.root / "gx815p-ci/.locks/p1a.lock"
        self.assertEqual(lock.is_dir(), mode == "disconnect")
        return result

    def test_controller_collects_terminal_report_even_after_late_disconnect(self):
        for mode in ("pass", "late-disconnect"):
            with self.subTest(mode=mode):
                self.assertEqual(self.control(mode)["classification"], "PASS")

    def test_failed_deploy_releases_lock_without_launch(self):
        for mode in ("corrupt", "mount"):
            with self.subTest(mode=mode):
                self.assertEqual(self.control(mode)["classification"], "INFRA_FAIL")
                self.assertFalse(self.started)

    def test_wrong_board_result_rejected(self):
        self.assertEqual(self.control("wrong-board")["classification"], "INFRA_FAIL")

    def test_disconnect_retains_ownership_and_requests_cancel(self):
        result = self.control("disconnect")
        self.assertEqual(result["remote_state"], "DETACHED")
        self.assertTrue((Path(result["remote_run"]) / "results/cancel-requested").is_file())
