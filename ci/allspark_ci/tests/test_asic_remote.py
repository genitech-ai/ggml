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
        os.environ.pop("GX815P_KERNELBUFFER_POLICY", None)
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

    def test_jenkins_uses_nested_ssh_for_both_boards(self):
        config = self.root / "out/asic-boards.json"
        config.parent.mkdir()
        secrets = self.root / ".asic-secrets"
        secrets.mkdir()
        for endpoint in ("host", "board"):
            (secrets / endpoint).write_text(endpoint + "-staged-secret\n")
            os.environ.pop(f"GX815P_{endpoint.upper()}_PASSWORD_FILE")
        ssh = self.root / "ssh"
        ssh.write_text("""#!/usr/bin/env python3
import getpass, os, shlex, sys
user, command = sys.argv[-2:]
assert all("staged-secret" not in arg and "asic-acore" not in arg for arg in sys.argv)
assert "-W" not in sys.argv and "BatchMode=yes" not in sys.argv
if user == "jenkins@10.116.37.202":
    assert "Port=1000" in sys.argv and "-tt" in sys.argv and command.startswith("exec ssh ")
    assert getpass.getpass(user + "'s password: ") == "host-staged-secret"
    os.execvp("ssh", shlex.split(command)[1:])
assert "Port=22" in sys.argv and command == "hostname"
board = {"root@192.168.1.10": "p1a", "root@192.168.1.20": "p1b"}[user]
assert getpass.getpass(user + "'s password: ") == "board-staged-secret"
print("n93p-ci-" + board)
print("Connection to " + user.split("@")[1] + " closed by remote host.")
print("Connection to 10.116.37.202 closed.")
""")
        ssh.chmod(0o700)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        for board_id in ("p1a", "p1b"):
            settings = dict(jenkins_resource=f"asic-37.202_{board_id}", host_ssh=f"asic-upper-{board_id}",
                            board_ssh=f"asic-acore-{board_id}", host_runs_root="/home/jenkins/nfs/n93p-ci/runs",
                            board_runs_root="/mnt_nfs/n93p-ci/runs", mount_point="/mnt_nfs", kernelbuffer_policy="check")
            config.write_text(json.dumps({board_id: settings}))
            with self.subTest(board=board_id), patch("asic_board_config.JENKINS_CONFIG", config):
                board = board_settings(config, board_id)
                remote = asic_remote.SSHTransport(board, self.log)
                identity = remote.run_board(["hostname"], timeout=5, capture=True)
                self.assertEqual(identity, "n93p-ci-" + board_id)
                self.assertEqual(asic.bind_board(board, board_id, identity), Path(settings["host_runs_root"]) / ".locks")
                self.assertNotIn("staged-secret", json.dumps(board))
        self.assertNotIn(b"staged-secret", self.log.getvalue())
        (secrets / "board").unlink()
        with patch("asic_board_config.JENKINS_CONFIG", config), self.assertRaisesRegex(runner.RunError, "staged ASIC board"):
            asic_remote.SSHTransport(board, self.log)

    def test_ssh_error_identifies_the_failed_hop(self):
        ssh = self.root / "ssh"
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        for endpoint, error in (("host", "Connection refused"), ("board", "No route to host")):
            with self.subTest(endpoint=endpoint):
                ssh.write_text(f"""#!/usr/bin/env python3
import getpass
if "{endpoint}" == "board":
    getpass.getpass("jenkins@10.116.37.202's password: ")
print("ssh: connect to host test port 22: {error}")
""")
                ssh.chmod(0o700)
                remote = asic_remote.SSHTransport(self.board, self.log)
                with self.assertRaisesRegex(runner.RunError, f"for {endpoint} .*{error}"):
                    remote.run_board(["hostname"], timeout=5, capture=True)
        self.assertNotIn(b"test-secret", self.log.getvalue())

    def test_host_rejection_during_board_login_keeps_credentials_private(self):
        ssh = self.root / "ssh"
        ssh.write_text("""#!/usr/bin/env python3
import getpass
user = "jenkins@10.116.37.202"
value = getpass.getpass(user + "'s password: ")
print(user + ": Permission denied (password).", value)
""")
        ssh.chmod(0o700)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        remote = asic_remote.SSHTransport(self.board, self.log)
        with self.assertRaisesRegex(runner.RunError, "for host .*Permission denied") as error:
            remote.run_board(["hostname"], timeout=5, capture=True)
        self.assertNotIn("test-secret", str(error.exception))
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
        self.assertEqual(seen["argv"][:4], ["scp", "-q", "-S", str(ssh.resolve())])
        self.assertTrue(seen["argv"][-1].endswith("asic-upper-p1a:/tmp/prepared.json"))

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
        self.assertTrue(self.probed)
        self.assertFalse((target.parent / "probe").exists())
        self.assertFalse((target.parent / "results/probe.reply").exists())
        self.uploaded = True
        shutil.copyfile(source, target)
        if self.mode == "corrupt":
            target.write_bytes(b"bad data")

    def download(self, source, target):
        if self.mode == "fetch-failed":
            raise runner.RunError("download failed")
        shutil.copyfile(source, target)

    def run_board(self, command, **options):
        if command[0] == "sh" and "device-tree/model" in " ".join(map(str, command)):
            return "gx815p-svb-p1a board"
        if options.get("capture"):
            process = subprocess.run(command, text=True, capture_output=True)
            if process.returncode:
                raise runner.RunError(process.stderr.strip())
            self.probed = True
            if self.mode == "bad-reply":
                reply = next((self.root / "runs").glob("*/results/probe.reply"))
                reply.write_text("wrong")
            return process.stdout
        if command[0] == "sh":
            return subprocess.run(command, capture_output=True).returncode
        self.assertEqual(command[0], "python3")
        self.started = True
        if self.mode == "disconnect":
            return 255
        if self.mode == "cancel":
            raise runner.Cancelled("interrupted")
        options["refresh"]()
        run = command[4]
        if self.mode == "ldd":
            return self.run_binding_failure(run, json.loads(command[6]))
        result = asic.make_result(self.manifest, run / "results/board")
        for case in result["cases"]:
            case["status"] = "PASS"
        result.update(classification="PASS", exit_code=0, run_complete=True,
                      board="p1b" if self.mode == "wrong-board" else "p1a",
                      payload_sha256=self.manifest["payload_sha256"])
        runner.publish(run / "results", result)
        runner.write_json(run / "results/board-terminal.json", {"exit_code": 0})
        return 255 if self.mode == "late-disconnect" else 0

    def run_binding_failure(self, run, board):
        # Exercise the board preflight and report transfer without executing an ARM binary.
        board["runtime_lib_dir"] = str(self.root)
        (run / "bin").mkdir()
        (run / "bin/test-allspark").write_bytes(b"\x7fELF\x02\x01" + bytes(12) + b"\xb7\x00")
        commands = {
            "dmesg": "exit 0",
            "getconf": "echo 'glibc 2.35'",
            "ldd": """if [ "$1" = --version ]; then echo 'ldd 2.35'; exit; fi
test "$#" = 1 && test -z "${LD_PRELOAD+x}" && test -n "$LD_LIBRARY_PATH" || exit 1
echo 'libruntime.so => /usr/local/lib/libruntime.so (0x1000)'
echo 'libc.so.6: version GLIBC_2.38 not found' >&2
echo 'undefined symbol: missing_symbol' >&2
exit 1""",
        }
        for name, command in commands.items():
            tool = self.root / name
            tool.write_text("#!/bin/sh\n" + command + "\n")
            tool.chmod(0o755)
        with patch.object(asic.platform, "machine", return_value="aarch64"), \
                patch.object(asic.platform, "node", return_value=board["hostname"]), \
                patch.object(asic, "exclusive_lock"), patch.object(asic, "check_device_idle"):
            return asic.board_test(run, run, board, "p1a")

    def control(self, mode):
        (self.root / "gx815p-ci").mkdir(exist_ok=True)
        self.mode = mode
        self.started = self.probed = self.uploaded = False
        self.board.update(host_nfs_root=str(self.root), host_runs_root=str(self.root / "runs"),
                          board_runs_root="/unmounted/runs", mount_point=str(self.root), nfs_source="test:/share")
        findmnt = self.root / "findmnt"
        findmnt.write_text("""#!/bin/sh
case "$1" in
    -J) echo "$MOUNTS" ;;
    *) case "$*" in *FSTYPE) echo nfs4 ;; *SOURCE) echo test:/share ;; *) echo "$MOUNT" ;; esac ;;
esac
""")
        findmnt.chmod(0o755)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        os.environ["MOUNT"] = str(self.root)
        mounts = [{"target": str(self.root), "source": "test:/share", "fstype": "nfs4"}]
        if mode == "mount":
            mounts[0]["source"] = "other:/share"
        os.environ["MOUNTS"] = json.dumps({"filesystems": mounts})
        args = SimpleNamespace(run_dir=self.root, console=self.root / "console", run_id="job", commit="a" * 40)
        payload = self.root / "payload.tgz"
        payload.write_bytes(b"test payload")
        self.manifest = dict(schema_version=1, state="PREPARED", target="asic", arch="aarch64", source_mode="checkout",
                             run_id=args.run_id, commit=args.commit, cases=runner.plan(600),
                             payload_sha256=runner.digest(payload), unpacked_bytes=10)
        if mode == "no-space":
            self.manifest["unpacked_bytes"] = 1 << 60
        runner.write_json(self.root / "prepared.json", self.manifest)
        os.environ["ALLSPARK_PREPARED_SHA256"] = runner.digest(self.root / "prepared.json")
        self.stdout = io.StringIO()
        with patch.object(asic_remote, "SSHTransport", return_value=self), \
                patch.object(asic, "board_settings", return_value=self.board), redirect_stdout(self.stdout):
            status = asic.control_test(args)
        self.assertTrue((self.root / "results/junit.xml").is_file())
        result = json.loads((self.root / "results/final-result.json").read_text())
        self.assertEqual(result["exit_code"], status)
        lock = self.root / "gx815p-ci/.locks/p1a.lock"
        self.assertEqual(lock.is_dir(), mode in ("disconnect", "cancel"))
        return result

    def test_board_binding_failure_reaches_jenkins(self):
        result = self.control("ldd")
        self.assertEqual(result["classification"], "INFRA_FAIL")
        self.assertTrue(all(case["status"] == "NOT_RUN" for case in result["cases"]))
        self.assertIn("GLIBC_2.38 not found", result["error"])
        details = result["ldd"]
        self.assertEqual(details["exit_code"], 1)
        self.assertEqual(details["program"], "test-allspark")
        self.assertEqual(details["libc_version"], "glibc 2.35")
        self.assertEqual(details["ldd_version"], "ldd 2.35")
        results = self.root / "results"
        original = results / result["board_attempt"] / "test-allspark.ldd"
        self.assertEqual(details["output"], original.read_text())
        self.assertIn("libruntime.so =>", details["output"])
        self.assertIn("undefined symbol: missing_symbol", details["output"])
        archive = results / (result["attempt"] + ".ldd")
        self.assertEqual(archive.stat().st_mode & 0o777, 0o644)
        for text in (self.stdout.getvalue(), (self.root / "console").read_text(), archive.read_text()):
            self.assertIn(details["output"], text)
            self.assertIn("LD_LIBRARY_PATH=" + details["library_path"], text)
            self.assertIn("LD_PRELOAD=<unset>", text)
            self.assertNotIn("test-secret", text)

    def test_only_test_processes_preload_board_runtime(self):
        def run_case(case, program, attempt, env, target):
            self.assertEqual(env["LD_PRELOAD"], str(self.root / "libruntime.so"))
            self.assertEqual(env["LD_LIBRARY_PATH"], checks.call_args.args[3]["LD_LIBRARY_PATH"])
            self.assertEqual("GGML_ALLSPARK_DUMP_MAPS" in env, case["id"] == "device-init")
            case.update(status="PASS", exit_code=0)

        config = self.root / "async_copy_buffer_config.json"
        profiles = {name: {"kernelbuffer_size": 128}
                    for name in ("default", "arg_app", "planner", "map_loc", "desens", "parking")}
        config.write_text(json.dumps({"profiles": profiles}))
        with patch.object(asic, "check_board_bindings", return_value={}) as checks, \
                patch.object(asic, "KERNELBUFFER_CONFIG", config), \
                patch.object(asic, "check_loaded_libraries", return_value={}) as mappings, \
                patch.object(runner, "run_case", side_effect=run_case) as tests:
            result = self.control("ldd")
        self.assertEqual(result["classification"], "PASS", result.get("error"))
        self.assertNotIn("LD_PRELOAD", checks.call_args.args[3])
        self.assertEqual(tests.call_count, len(result["cases"]))
        mappings.assert_called_once()
        self.assertEqual(result["board_preflight"]["updated_profiles"], list(profiles))
        self.assertTrue(all(p["kernelbuffer_size"] == 256 for p in json.loads(config.read_text())["profiles"].values()))
        self.assertIn("Kernel buffer verified: 256 MiB", self.stdout.getvalue())

    def test_board_environment_and_process_maps(self):
        with patch.dict(os.environ, LD_PRELOAD="/other/libruntime.so", LD_BIND_NOW="1"):
            env, expected = asic.board_env({"runtime_lib_dir": self.root}, self.root)
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("LD_BIND_NOW", env)
        (self.root / "lib").mkdir()
        runtime = self.root / "libruntime.so.1"
        runtime.touch()
        expected["libruntime.so"].symlink_to(runtime)
        op = expected["libop.so"]
        op.touch()

        def write_maps(*paths):
            (self.root / "device-init.maps").write_text("".join(
                f"1000-2000 r-xp 00000000 08:01 123 {path}\n" for path in paths))

        write_maps(runtime, runtime, op)
        self.assertEqual(asic.check_loaded_libraries(self.root, expected),
                         {"libruntime.so": str(runtime), "libop.so": str(op)})
        for paths in [(op,), (runtime,), ("/other/libruntime.so", op), (runtime, "/other/libruntime.so", op)]:
            with self.subTest(paths=paths), self.assertRaisesRegex(runner.RunError, "device-init expected"):
                write_maps(*paths)
                asic.check_loaded_libraries(self.root, expected)

    def test_board_ldd_resolves_runtime_without_preload(self):
        env, expected = asic.board_env({"runtime_lib_dir": self.root}, self.root)
        (self.root / "lib").mkdir()
        for path in [*expected.values(), self.root / "libnxmap.so.1"]:
            path.touch()

        def ldd(argv, cwd, env, output, stderr, timeout):
            self.assertEqual(argv, ["ldd", self.root / "bin/test-allspark"])
            self.assertNotIn("LD_PRELOAD", env)
            self.assertEqual(env["LD_LIBRARY_PATH"], f"{self.root}:{self.root}/lib")
            output.write(f"  libruntime.so => {expected['libruntime.so']} (0x1000)\n"
                         f"  libop.so => {expected['libop.so']} (0x2000)\n"
                         f"  libnxmap.so.1 => {self.root}/libnxmap.so.1 (0x3000)\n")
            return 0

        with patch.object(runner, "check_elf"), patch.object(runner, "run_command", side_effect=ldd):
            libraries = asic.check_board_bindings(self.root, [{"argv": ["test-allspark"]}], self.root, env, expected)
        self.assertEqual(libraries["libruntime.so"]["path"], str(expected["libruntime.so"]))

    def test_lazy_symbol_failure_is_reported(self):
        case = {"id": "device-init", "argv": ["test-allspark"], "timeout_sec": 5}

        def fail(argv, cwd, env, output, stderr, timeout):
            stderr.write("test-allspark: symbol lookup error: libop.so: undefined symbol: missing_symbol\n")
            return 127

        with patch.object(runner, "run_command", side_effect=fail), redirect_stdout(io.StringIO()):
            runner.run_case(case, self.root / "test-allspark", self.root, {}, "asic")
        self.assertEqual(case["status"], "TEST_FAIL")
        self.assertEqual(case["exit_code"], 127)
        self.assertIn("undefined symbol: missing_symbol", case["message"])

    def test_missing_library_with_zero_status_still_fails(self):
        program = self.root / "test-allspark"

        def ldd(argv, cwd, env, output, stderr, timeout):
            self.assertEqual(argv, ["ldd", "-r", program])
            output.write("libop.so => not found\n")
            return 0

        with patch.object(runner, "check_elf"), patch.object(runner, "run_command", side_effect=ldd), \
                self.assertRaisesRegex(runner.BindingError, "libop.so => not found") as error:
            runner.check_bindings(program, self.root, {}, {})
        self.assertEqual(error.exception.status, 0)

    def test_unavailable_version_tools_preserve_ldd_timeout(self):
        program = self.root / "test-allspark"
        with patch.object(runner, "check_elf"), \
                patch.object(runner, "run_command", side_effect=subprocess.TimeoutExpired("ldd", 60)), \
                self.assertRaises(runner.BindingError) as error:
            runner.check_bindings(program, self.root, {}, {})
        with patch.object(asic, "command_output", side_effect=FileNotFoundError("missing tool")):
            details = asic.binding_diagnostics(error.exception, {"LD_LIBRARY_PATH": "/lib"})
        self.assertIsNone(details["exit_code"])
        self.assertIn("timed out", str(error.exception))
        self.assertIn("unavailable", details["libc_version"])

    def test_controller_collects_terminal_report_even_after_late_disconnect(self):
        for mode in ("pass", "late-disconnect"):
            with self.subTest(mode=mode):
                result = self.control(mode)
                self.assertEqual(result["classification"], "PASS", result.get("error"))
                self.assertEqual(result["board_run"], result["remote_run"])
                run = Path(result["board_run"])
                self.assertTrue((run / "results/board-terminal.json").is_file())
                for name in ("payload.tgz", "reports.tar", "work"):
                    self.assertFalse((run / name).exists())

    def test_failed_deploy_releases_lock_without_launch(self):
        for mode in ("corrupt", "mount", "bad-reply", "no-space"):
            with self.subTest(mode=mode):
                result = self.control(mode)
                self.assertEqual(result["classification"], "INFRA_FAIL")
                self.assertFalse(self.started)
                self.assertEqual(self.uploaded, mode == "corrupt")
                self.assertFalse(list(self.root.rglob("probe*")))
                self.assertFalse(list((self.root / "runs").glob("*.incoming")))
                if mode == "no-space":
                    self.assertIn("insufficient space", result["error"])
                if mode == "mount":
                    self.assertIn("expected NFS", result["error"])
                if mode == "bad-reply":
                    self.assertIn("writeback", result["error"])

    def test_uncollected_reports_are_retained(self):
        for mode in ("wrong-board", "fetch-failed"):
            with self.subTest(mode=mode):
                result = self.control(mode)
                self.assertEqual(result["classification"], "INFRA_FAIL")
                self.assertTrue((Path(result["board_run"]) / "results/board-terminal.json").is_file())

    def test_cancel_notifies_board_and_retains_ownership(self):
        result = self.control("cancel")
        self.assertEqual(result["classification"], "CANCELLED")
        self.assertEqual(result["remote_state"], "DETACHED")
        self.assertTrue((Path(result["board_run"]) / "results/cancel-requested").is_file())

    def test_never_remove_a_directory_not_created_by_this_job(self):
        with self.assertRaisesRegex(runner.RunError, "invalid ASIC cleanup"):
            asic.cleanup_deployment(self, self.root)
        self.assertTrue(self.root.is_dir())

    def test_disconnect_retains_ownership_and_requests_cancel(self):
        result = self.control("disconnect")
        self.assertEqual(result["remote_state"], "DETACHED")
        self.assertTrue((Path(result["remote_run"]) / "results/cancel-requested").is_file())
        self.assertTrue((Path(result["remote_run"]) / "payload.tgz").is_file())


class DeploymentCheckTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        findmnt = self.bin / "findmnt"
        findmnt.write_text('#!/bin/sh\ncase "$*" in *FSTYPE) echo "$FIND_FSTYPE" ;; *SOURCE) echo test:/share ;; *) echo /mnt ;; esac\n')
        findmnt.chmod(0o755)
        self.env = os.environ.copy()
        self.env["PATH"] = str(self.bin) + os.pathsep + self.env["PATH"]
        self.env["FIND_FSTYPE"] = "nfs4"

    def run_check(self, hashes):
        run = self.root / "run"
        (run / "results").mkdir(parents=True)
        (run / "results").chmod(0o1777)
        (run / "work").mkdir()
        (run / "prepared.json").touch()
        (run / "payload.tgz").touch()
        return subprocess.run(
            ["bash", "-c", asic.VERIFY_DEPLOYMENT, "sh", str(run), "/mnt", hashes, "test:/share"],
            env=self.env, capture_output=True, text=True,
        )

    def test_nfs_deployment_accepts_matching_files(self):
        payload = self.root / "payload.tgz"
        payload.write_bytes(b"payload")
        digest = subprocess.check_output(["sha256sum", str(payload)], text=True).split()[0]
        prepared = self.root / "prepared.json"
        prepared.write_bytes(b"{}")
        prepared_digest = subprocess.check_output(["sha256sum", str(prepared)], text=True).split()[0]
        run = self.root / "run"
        (run / "results").mkdir(parents=True)
        (run / "results").chmod(0o1777)
        (run / "work").mkdir()
        shutil.copy(payload, run / "payload.tgz")
        shutil.copy(prepared, run / "prepared.json")
        hashes = f"{prepared_digest}  prepared.json\n{digest}  payload.tgz\n"
        result = subprocess.run(
            ["bash", "-c", asic.VERIFY_DEPLOYMENT, "sh", str(run), "/mnt", hashes, "test:/share"],
            env=self.env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_wrong_filesystem_is_named(self):
        self.env["FIND_FSTYPE"] = "ext4"
        result = self.run_check("")
        self.assertIn("expected NFS", result.stderr)
        self.assertEqual(result.returncode, 72)

    def test_visibility_retry_after_publish(self):
        sleep = self.bin / "sleep"
        sleep.write_text('#!/bin/sh\ntest "$1" = 2 && echo wait >> "$RETRIES"\n')
        sleep.chmod(0o755)
        log = self.root / "retries"
        self.env["RETRIES"] = str(log)
        result = subprocess.run(["sh", "-c", asic.VERIFY_DEPLOYMENT, "sh", self.root / "missing", "/mnt", ""],
                                env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 72)
        self.assertIn("published files not visible", result.stderr)
        self.assertEqual(log.read_text().splitlines(), ["wait"] * 5)

    def test_bootstrap_unpacks_inside_shared_work_directory(self):
        work = self.root / "work"
        work.mkdir()
        archive = self.root / "payload.tgz"
        entry = b"from pathlib import Path\nPath('location').write_text(str(Path(__file__).parent.parent))\n"
        with tarfile.open(archive, "w:gz") as payload:
            info = tarfile.TarInfo("control/asic.py")
            info.size = len(entry)
            payload.addfile(info, io.BytesIO(entry))
        prepared = self.root / "prepared.json"
        runner.write_json(prepared, {"payload_sha256": runner.digest(archive)})
        subprocess.run([sys.executable, "-B", "-c", asic.BOARD_BOOTSTRAP, self.root, runner.digest(prepared),
                        "{}", "p1a"], cwd=self.root, check=True)
        self.assertEqual(Path((self.root / "location").read_text()).parent, work)
        self.assertFalse(list(work.iterdir()))

    def test_bootstrap_stays_on_python_3_8(self):
        self.assertNotIn("file_digest", asic.BOARD_BOOTSTRAP)
        self.assertNotIn('filter="data"', asic.BOARD_BOOTSTRAP)
        self.assertIn("(3, 8)", asic.VERIFY_DEPLOYMENT)
        self.assertNotIn("(3, 12)", asic.VERIFY_DEPLOYMENT)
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
