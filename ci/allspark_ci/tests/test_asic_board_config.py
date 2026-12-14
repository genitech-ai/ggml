"""Offline checks for GX815P board selection and preflight."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI / "script"))
import asic
from asic_board_config import bind_board, board_settings
import runner


class BoardConfigTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "config.json"
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GX815P_KERNELBUFFER_POLICY", None)
        os.environ.pop("ALLSPARK_ASIC_BOARD_TMPDIR", None)

    def test_assignment_selects_both_hops_and_shared_locks(self):
        for board_id, host, device in (("p1a", "10.116.37.202", "192.168.1.10"),
                                       ("p1b", "10.116.89.160", "192.168.1.20")):
            with self.subTest(board=board_id):
                board = board_settings(None, board_id)
                self.assertEqual((board["host"], board["host_port"]), (host, 1000))
                self.assertEqual((board["board"], board["board_port"]), (device, 22))
                self.assertEqual(board["board_tmpdir"], "/tmp")
                bind_board(board, board_id, "gx815p-svb-" + board_id + " board")
                self.assertEqual(board["hostname"], "gx815p-svb-" + board_id)
                self.assertEqual(board["kernelbuffer_policy"], "check")
        model_board = board_settings(None, "p1a")
        bind_board(model_board, "p1a", "gx815p-svb custom-p1a")
        self.assertEqual(model_board["hostname"], "gx815p-svb")

    def test_only_locked_known_boards_are_accepted(self):
        for selection in ("", "auto", "../p1a", "p1c"):
            with self.subTest(selection=selection), self.assertRaises(runner.RunError):
                board_settings(None, selection)
        for host in ("wrong board-p1a", "gx815p-svb-p1b", "gx815p-svb-p1a.example", "unknown", "../ci-p1a"):
            with self.subTest(host=host), self.assertRaises(runner.RunError):
                bind_board(board_settings(None, "p1a"), "p1a", host)

    def test_site_config_and_policy(self):
        settings = dict(host_ssh="site-host", board_ssh="site-board", host_runs_root="/runs",
                        board_runs_root="/mnt/runs", runtime_sha256={"libnxmap.so": "e" * 64})
        self.config.write_text(json.dumps({"p1a": settings}))
        board = board_settings(self.config, "p1a")
        self.assertEqual(board["host_ssh"], "site-host")
        self.assertEqual(board["board_tmpdir"], "/tmp")
        with patch.dict(os.environ, ALLSPARK_ASIC_BOARD_TMPDIR="/var/tmp"):
            self.assertEqual(board_settings(self.config, "p1a")["board_tmpdir"], "/var/tmp")
        os.environ["GX815P_KERNELBUFFER_POLICY"] = "apply"
        self.assertEqual(board_settings(None, "p1a")["kernelbuffer_policy"], "apply")
        with self.assertRaises(runner.RunError):
            board_settings(self.config, "p1a")
        settings["dedicated"] = True
        self.config.write_text(json.dumps({"p1a": settings}))
        self.assertEqual(board_settings(self.config, "p1a")["kernelbuffer_policy"], "apply")

    def test_invalid_route(self):
        for key, value in (("host_port", True), ("board_port", 70000), ("host", "-x"),
                           ("board_user", "invalid user"), ("board_tmpdir", "/mnt/../tmp"),
                           ("board_tmpdir", "/tmp/unsafe;path")):
            self.config.write_text(json.dumps({"p1a": board_settings(None, "p1a") | {key: value}}))
            with self.subTest(key=key), self.assertRaises(runner.RunError):
                board_settings(self.config, "p1a")

    def test_all_profiles_checked_and_atomic_update_preserves_settings(self):
        data = {"profiles": {"default": {"kernelbuffer_size": 256}, "other": {"setting": 1},
                             "worker": {"kernelbuffer_size": 128}}}
        self.config.write_text(json.dumps(data))
        before = self.config.read_bytes()
        with self.assertRaises(runner.RunError):
            asic.configure_kernelbuffer(self.config, ["test-allspark"], "", False, self.root)
        self.assertEqual(self.config.read_bytes(), before)
        result = asic.configure_kernelbuffer(self.config, ["test-allspark"], "", True, self.root)
        self.assertEqual(result["updated_profiles"], ["other", "worker"])
        self.assertEqual((self.root / "kernelbuffer.before.json").read_bytes(), before)
        self.assertEqual(json.loads(self.config.read_text())["profiles"]["other"]["setting"], 1)
        result = asic.configure_kernelbuffer(self.config, ["test-allspark"], "", True, self.root)
        self.assertEqual(result["updated_profiles"], [])
        self.assertEqual((self.root / "kernelbuffer.before.json").read_bytes(), before)

    def test_invalid_configuration_never_written(self):
        for data in ("bad json", "{}", '{"profiles": {"default": 128}}'):
            self.config.write_text(data)
            with self.assertRaises((runner.RunError, ValueError)):
                asic.configure_kernelbuffer(self.config, ["test-allspark"], "", True, self.root)
            self.assertEqual(self.config.read_text(), data)
