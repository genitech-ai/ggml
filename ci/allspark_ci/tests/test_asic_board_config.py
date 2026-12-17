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

    def test_assignment_selects_both_hops_and_shared_locks(self):
        for board_id, host, device in (("p1a", "10.116.37.202", "192.168.1.10"),
                                       ("p1b", "10.116.37.202", "192.168.1.20")):
            with self.subTest(board=board_id):
                board = board_settings(None, board_id)
                self.assertEqual((board["host"], board["host_port"]), (host, 1000))
                self.assertEqual((board["board"], board["board_port"]), (device, 22))
                self.assertEqual(board["board_runs_root"], "/mnt_nfs/ggml-asic/runs")
                self.assertEqual(board["fallback_mount_point"], "/mnt/ggml-asic-nfs")
                locks = bind_board(board, board_id, "gx815p-svb-" + board_id + " board")
                self.assertEqual(locks, Path("/home/jenkins/nfs/gx815p-ci/.locks"))
                self.assertEqual(board["hostname"], "gx815p-svb-" + board_id)
                self.assertEqual(board["kernelbuffer_policy"], "apply")
                self.assertIs(board["dedicated"], True)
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
                        board_runs_root="/mnt/runs", runtime_sha256={"libnxmap.so": "e" * 64},
                        jenkins_ssh={"host": "site-host"})
        self.config.write_text(json.dumps({"p1a": settings}))
        self.assertNotIn("jenkins_ssh", board_settings(self.config, "p1a"))
        self.assertEqual(board_settings(self.config, "p1a")["host_ssh"], "site-host")
        self.assertEqual(board_settings(self.config, "p1a")["kernelbuffer_policy"], "check")
        os.environ["GX815P_KERNELBUFFER_POLICY"] = "apply"
        self.assertEqual(board_settings(None, "p1a")["kernelbuffer_policy"], "apply")
        with self.assertRaises(runner.RunError):
            board_settings(self.config, "p1a")
        settings["dedicated"] = True
        self.config.write_text(json.dumps({"p1a": settings}))
        self.assertEqual(board_settings(self.config, "p1a")["kernelbuffer_policy"], "apply")

    def test_jenkins_aliases_inherit_only_the_matching_export(self):
        settings = dict(host_ssh="asic-upper-p1a", board_ssh="asic-acore-p1a",
                        host_runs_root="/home/jenkins/nfs/ci/ggml-asic", board_runs_root="/mnt_nfs/ci/ggml-asic")
        self.config.write_text(json.dumps({"p1a": settings}))
        board = board_settings(self.config, "p1a")
        self.assertEqual(board["mount_point"], "/mnt_nfs")
        self.assertEqual(board["fallback_mount_point"], "/mnt/ggml-asic-nfs")
        self.assertEqual(board["nfs_source"], "192.168.1.100:/home/jenkins/nfs")
        for override in ({"nfs_source": None}, {"host_runs_root": "/different/export"}):
            self.config.write_text(json.dumps({"p1a": settings | override}))
            self.assertIsNone(board_settings(self.config, "p1a").get("nfs_source"))

    def test_generated_jenkins_routes_use_managed_policy(self):
        for board_id in ("p1a", "p1b"):
            settings = dict(jenkins_resource=f"asic-37.202_{board_id}", host_ssh=f"asic-upper-{board_id}",
                            board_ssh=f"asic-acore-{board_id}", host_runs_root="/home/jenkins/nfs/ci/runs",
                            board_runs_root="/mnt_nfs/ci/runs", mount_point="/mnt_nfs", kernelbuffer_policy="check")
            self.config.write_text(json.dumps({board_id: settings}))
            self.assertEqual(board_settings(self.config, board_id)["kernelbuffer_policy"], "check")
            with self.subTest(board=board_id), patch("asic_board_config.JENKINS_CONFIG", self.config):
                board = board_settings(self.config, board_id)
                self.assertEqual(board["kernelbuffer_policy"], "apply")
                self.assertIs(board["dedicated"], True)
                with patch.dict(os.environ, GX815P_KERNELBUFFER_POLICY="check"):
                    self.assertEqual(board_settings(self.config, board_id)["kernelbuffer_policy"], "check")
                    self.assertEqual(board_settings(None, board_id)["kernelbuffer_policy"], "check")
                for override in ({"dedicated": False}, {"dedicated": True}, {"jenkins_resource": "other"},
                                 {"host_ssh": "other"}, {"board_ssh": "other"}, {"board_runs_root": "/mnt_nfs/other"},
                                 {"nfs_source": None}):
                    self.config.write_text(json.dumps({board_id: settings | override}))
                    with self.subTest(override=override):
                        self.assertNotIn("jenkins_ssh", board_settings(self.config, board_id))
                        self.assertEqual(board_settings(self.config, board_id)["kernelbuffer_policy"], "check")

    def test_fallback_must_be_an_independent_absolute_path(self):
        board = board_settings(None, "p1a")
        for fallback in ("/", "mnt/ggml", "/mnt/../etc", "/mnt_nfs", "/mnt_nfs/ggml"):
            self.config.write_text(json.dumps({"p1a": board | {"fallback_mount_point": fallback}}))
            with self.subTest(fallback=fallback), self.assertRaises(runner.RunError):
                board_settings(self.config, "p1a")

    def test_invalid_route(self):
        for key, value in (("host_port", True), ("board_port", 70000), ("host", "-x"),
                           ("board_user", "invalid user"), ("mount_point", "/mnt/../tmp"), ("mount_point", "/"),
                           ("nfs_source", "-o:/export"), ("nfs_source", "host:/../etc"), ("nfs_source", "bad")):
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

    def test_kernelbuffer_readback_failure_restores_original(self):
        original = b'{"profiles": {"default": {"kernelbuffer_size": 128}}}'
        self.config.write_bytes(original)
        with patch.object(Path, "read_bytes", side_effect=[original, b"unexpected", b"unexpected"]), \
                self.assertRaisesRegex(runner.RunError, "readback"):
            asic.configure_kernelbuffer(self.config, ["test-allspark"], "", True, self.root)
        self.assertEqual(self.config.read_bytes(), original)
        self.assertEqual((self.root / "kernelbuffer.before.json").read_bytes(), original)

    def test_invalid_configuration_never_written(self):
        for data in ("bad json", "{}", '{"profiles": {"default": 128}}'):
            self.config.write_text(data)
            with self.assertRaises((runner.RunError, ValueError)):
                asic.configure_kernelbuffer(self.config, ["test-allspark"], "", True, self.root)
            self.assertEqual(self.config.read_text(), data)
