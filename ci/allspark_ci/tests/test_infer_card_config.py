"""Offline tests for the inference card mapping and Device Runtime preflight."""

import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI / "script"))
import infer_card_config as host
import infer_device_runtime as device


class InferCardTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pcie = "/dev/nxc2c_pcie_c1"
        self.mapping = self.root / "cards.json"
        self.report = self.root / "card-config.json"
        self.config = self.root / "board.json"
        self.card = {"adb_serial": "board-1", "apply": True}
        self.mapping.write_text(json.dumps({self.pcie: self.card}))
        self.config.write_text(json.dumps({"profiles": {"default": {"kernelbuffer_size": 128},
                                                       "worker": {"kernelbuffer_size": 256}}}))

    def run_host(self, *options, status=0):
        argv = ["infer_card_config.py", "--pcie", self.pcie, "--card", "1", "--mapping", str(self.mapping),
                "--report", str(self.report), "--adb-port", "5041", *options]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(host.main(), status, output.getvalue())

    def test_validate_only_does_not_access_card_or_issue_verified_report(self):
        with patch.object(subprocess, "run") as run:
            self.run_host("--validate-only")
            run.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_missing_override_reports_all_cases_not_run(self):
        # Emulate only the reporting container. No Build, SDK download or device access is allowed.
        docker = self.root / "docker"
        docker.write_text("""#!/usr/bin/env bash
set -eu
[[ "$1" == run ]]
while [[ "$1" != python3 ]]; do shift; done
[[ "$4" == test && " $* " == *" --card-preflight-error "* ]]
exec "$@"
""")
        docker.chmod(0o755)
        missing = self.root / "missing.json"
        env = {"PATH": str(self.root) + os.pathsep + os.environ["PATH"], "ALLSPARK_INFER_CARD_CONFIG": str(missing)}
        result = subprocess.run(["bash", str(CI / "run_infer.sh"), "check-host", "--run-dir", str(self.root)],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        results = self.root / "results"
        report = json.loads((results / "final-result.json").read_text())
        self.assertEqual(report["classification"], "INFRA_FAIL")
        self.assertIn(str(missing), report["error"])
        self.assertTrue(report["cases"])
        self.assertEqual({case["status"] for case in report["cases"]}, {"NOT_RUN"})
        suite = ET.parse(results / "junit.xml").getroot()
        self.assertEqual(suite.get("errors"), "1")
        self.assertEqual(int(suite.get("skipped")), len(report["cases"]))

    def test_invalid_mapping_fails_before_device_access(self):
        for value in ("{", "[]", "{}", '{"a": 1, "a": 2}', json.dumps({self.pcie: {"adb_serial": ""}}),
                      json.dumps({self.pcie: dict(self.card, apply="false")}),
                      json.dumps({self.pcie: self.card, "/dev/nxc2c_pcie_c0": self.card})):
            with self.subTest(value=value), patch.object(subprocess, "run") as run:
                self.mapping.write_text(value)
                self.run_host("--validate-only", status=2)
                run.assert_not_called()
                report = json.loads(self.report.read_text())
                self.assertFalse(report["verified"])
                self.assertIn(str(self.mapping), report["error"])

    def test_busy_card_stops_before_adb(self):
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "busy")) as run:
            self.run_host(status=2)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], ["npu-smi", "info", "-t", "process", "-i", "1", "-c", "0"])
        self.assertIn("busy", json.loads(self.report.read_text())["error"])

    def test_adb_failure_prevents_verification(self):
        responses = [subprocess.CompletedProcess([], 0, "No running npu_worker process"),
                     subprocess.CompletedProcess([], 1, "", "device offline")]
        with patch.object(subprocess, "run", side_effect=responses):
            self.run_host("--read-only", status=2)
        report = json.loads(self.report.read_text())
        self.assertFalse(report["verified"])
        self.assertIn("device offline", report["error"])

    def run_on_board(self, *options, status=0):
        # Run the Device CLI against a temporary file, never the system configuration.
        def invoke(command, **kwargs):
            if command[0] == "npu-smi":
                return subprocess.CompletedProcess(command, 0, "No running npu_worker process")
            self.assertEqual(command[:-1], ["adb", "-P", "5041", "-s", "board-1", "shell"])
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            self.assertLess(len(command[-1]), 4096)
            argv = shlex.split(command[-1])
            self.assertEqual(argv[:2], ["python3", "-c"])
            with patch.object(sys, "argv", argv[2:]), redirect_stdout(io.StringIO()) as output:
                code = device.main()
            return subprocess.CompletedProcess(command, code, output.getvalue(), "")

        with patch.object(device, "CONFIG", self.config), patch.object(subprocess, "run", side_effect=invoke):
            self.run_host(*options, status=status)
        return json.loads(self.report.read_text())

    def test_doctor_never_updates_dedicated_card(self):
        original = self.config.read_bytes()
        report = self.run_on_board("--read-only", status=2)
        self.assertEqual(report["mode"], "check")
        self.assertEqual(report["before_mib"], 128)
        self.assertFalse(report["verified"])
        self.card["worker"] = "worker"
        self.mapping.write_text(json.dumps({self.pcie: self.card}))
        self.assertTrue(self.run_on_board("--read-only")["verified"])
        self.assertEqual(self.config.read_bytes(), original)
        self.assertFalse(list(self.root.glob("*.bak-*")))

    def test_shared_card_uses_selected_profile(self):
        self.card.update(apply=False, profile_env="worker")
        self.mapping.write_text(json.dumps({self.pcie: self.card}))
        report = self.run_on_board()
        self.assertEqual(report["profile"], "worker")
        self.assertEqual(report["after_mib"], 256)
        self.assertFalse(report["updated"])

    def test_dedicated_card_backs_up_and_updates_once(self):
        original = self.config.read_bytes()
        del self.card["apply"]
        self.mapping.write_text(json.dumps({self.pcie: self.card}))
        report = self.run_on_board()
        self.assertEqual(report["changed_profiles"], ["default"])
        self.assertEqual(Path(report["backup"]).read_bytes(), original)
        self.assertTrue(report["updated"])
        self.assertFalse(self.run_on_board()["updated"])


if __name__ == "__main__":
    unittest.main()
