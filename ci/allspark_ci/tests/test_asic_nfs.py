"""NFS path selection uses the current run's probe, never the mount order."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI / "script"))
import asic_nfs


class NfsProbeTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.first = self.root / "mnt_nfs"
        self.second = self.root / "mnt"
        self.configured = self.first / "ci/ggml-asic"
        self.host = Path("/home/jenkins/nfs/ci/ggml-asic")
        self.pending = ".ggml-test.incoming"
        self.mounts = {self.first: "server:/export", self.second: "server:/other"}

    def publish(self, directory, token="sample"):
        pending = directory / self.pending
        (pending / "results").mkdir(parents=True)
        (pending / "probe").write_text(token)
        return pending

    def probe(self, mounted):
        with patch.object(asic_nfs, "nfs_mounts", return_value=self.mounts), \
                patch.object(asic_nfs.subprocess, "check_output", return_value=str(mounted)):
            return asic_nfs.probe(self.configured, self.host, self.pending, "sample")

    def test_configured_mount(self):
        pending = self.publish(self.configured)
        info = self.probe(self.first)
        self.assertEqual(info["root"], str(self.configured))
        self.assertEqual(info["attempt"], 1)
        self.assertEqual((pending / "results/probe.reply").read_text(), "sample")

    def test_alternative_export_depth_and_mismatched_probe(self):
        wrong = self.publish(self.configured, "old")
        other = self.second / "ggml-asic"
        self.publish(other)
        info = self.probe(self.second)
        self.assertEqual(info["root"], str(other))
        self.assertFalse((wrong / "results/probe.reply").exists())

    def test_ambiguous_mounts_never_write(self):
        self.publish(self.configured)
        self.publish(self.second / "ci/ggml-asic")
        with self.assertRaisesRegex(RuntimeError, "ambiguous"):
            self.probe(self.first)
        self.assertFalse(list(self.root.rglob("probe.reply")))

    def test_local_directory_is_not_a_candidate(self):
        self.mounts.pop(self.first)
        self.publish(self.configured)
        with patch.object(asic_nfs.time, "sleep") as sleep, self.assertRaisesRegex(RuntimeError, "not visible"):
            self.probe(self.second)
        self.assertEqual(sleep.call_count, 5)
        sleep.assert_called_with(2)

    def test_delayed_marker(self):
        with patch.object(asic_nfs.time, "sleep", side_effect=lambda _: self.publish(self.configured)):
            self.assertEqual(self.probe(self.first)["attempt"], 2)

    def test_nested_local_mount_is_rejected(self):
        self.publish(self.configured)
        with self.assertRaisesRegex(RuntimeError, "not on a discovered NFS"):
            self.probe(self.configured)

    def test_symlinked_results_and_preexisting_reply_are_rejected(self):
        pending = self.publish(self.configured)
        results = pending / "results"
        results.rmdir()
        results.symlink_to(self.root)
        with self.assertRaisesRegex(RuntimeError, "unexpected link"):
            self.probe(self.first)
        results.unlink()
        results.mkdir()
        reply = results / "probe.reply"
        reply.write_text("other")
        with self.assertRaises(FileExistsError):
            self.probe(self.first)
        self.assertEqual(reply.read_text(), "other")
