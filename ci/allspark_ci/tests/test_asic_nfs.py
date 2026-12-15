"""NFS path selection uses the current run's probe, never the mount order."""

import os
from pathlib import Path
import subprocess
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
        (pending / "work").mkdir()
        (pending / "probe").write_text(token)
        return pending

    def probe(self, mounted):
        with patch.object(asic_nfs, "nfs_mounts", return_value=self.mounts), \
                patch.object(asic_nfs.subprocess, "check_output", return_value=str(mounted)):
            return asic_nfs.probe(self.configured, self.host, self.pending, "sample", self.first, "", 1)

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

    def test_insufficient_space_and_noexec_prevent_writeback(self):
        pending = self.publish(self.configured)
        for flags, available, message in ((0, 0, "insufficient space"), (os.ST_NOEXEC, 100, "noexec")):
            usage = os.statvfs_result((4096, 4096, 100, available, available, 0, 0, 0, flags, 255))
            with self.subTest(message=message), patch.object(os, "statvfs", return_value=usage), \
                    self.assertRaisesRegex(RuntimeError, message):
                self.probe(self.first)
            self.assertFalse((pending / "results/probe.reply").exists())


class NfsMountTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.point = Path(directory.name) / "mnt_nfs"
        self.fallback = self.point.parent / "mnt/ggml-asic-nfs"
        self.source = "server:/export"
        self.mounted = {self.point: ("nfs4", self.source)}
        table = patch.object(asic_nfs, "mount_table")
        self.table = table.start()
        self.addCleanup(table.stop)
        mount = patch.object(asic_nfs.subprocess, "run", return_value=subprocess.CompletedProcess([], 0))
        self.mount = mount.start()
        self.addCleanup(mount.stop)

    def test_mount_once_and_verify(self):
        self.table.side_effect = [{}, self.mounted, self.mounted]
        for _ in range(2):
            self.assertEqual(asic_nfs.nfs_mounts(self.point, self.source), {self.point: self.source})
        self.mount.assert_called_once_with(["mount", "-t", "nfs", "-o", "nolock", self.source, str(self.point)],
                                           capture_output=True, text=True, timeout=30)

    def test_nonempty_primary_uses_fallback_and_reuses_it_on_the_next_run(self):
        self.point.mkdir()
        keep = self.point / "keep"
        keep.write_text("existing data")
        mounted = {self.fallback: ("nfs4", self.source)}
        self.table.side_effect = [{}, mounted, mounted]
        for _ in range(2):
            mounts = asic_nfs.nfs_mounts(self.point, self.source, self.fallback)
            self.assertEqual(mounts, {self.fallback: self.source})
        self.assertEqual(keep.read_text(), "existing data")
        self.assertTrue(self.fallback.is_dir())
        self.mount.assert_called_once_with(["mount", "-t", "nfs", "-o", "nolock", self.source, str(self.fallback)],
                                           capture_output=True, text=True, timeout=30)

    def test_empty_primary_does_not_create_fallback(self):
        self.table.side_effect = [{}, self.mounted]
        self.assertEqual(asic_nfs.nfs_mounts(self.point, self.source, self.fallback), {self.point: self.source})
        self.assertFalse(self.fallback.exists())

    def test_fallback_never_covers_existing_data_or_links(self):
        self.table.return_value = {}
        self.point.mkdir()
        (self.point / "keep").touch()
        self.fallback.parent.mkdir()
        self.fallback.symlink_to(self.point)
        with self.assertRaisesRegex(RuntimeError, "unsafe"):
            asic_nfs.nfs_mounts(self.point, self.source, self.fallback)
        self.fallback.unlink()
        self.fallback.mkdir()
        (self.fallback / "keep").touch()
        with self.assertRaisesRegex(RuntimeError, "both NFS mount directories are non-empty"):
            asic_nfs.nfs_mounts(self.point, self.source, self.fallback)
        self.assertTrue((self.fallback / "keep").is_file())
        self.mount.assert_not_called()

    def test_fallback_rejects_foreign_mounts(self):
        self.point.mkdir()
        (self.point / "keep").touch()
        for target in (self.fallback, self.fallback.parent, self.fallback / "child"):
            self.table.return_value = {target: ("nfs4", "server:/other")}
            with self.subTest(target=target), self.assertRaisesRegex(RuntimeError, "unsafe|inside NFS"):
                asic_nfs.nfs_mounts(self.point, self.source, self.fallback)
        self.assertFalse(self.fallback.exists())
        self.mount.assert_not_called()

    def test_reuse_same_export_at_another_mount_point(self):
        other = self.point.parent / "mnt"
        self.table.return_value = {other: ("nfs", self.source)}
        self.assertEqual(asic_nfs.nfs_mounts(self.point, self.source), {other: self.source})
        self.mount.assert_not_called()

    def test_probe_only_without_source(self):
        self.table.return_value = {}
        self.assertEqual(asic_nfs.nfs_mounts(self.point, ""), {})
        self.mount.assert_not_called()

    def test_never_replace_a_conflicting_mount(self):
        for entry in (("nfs", "server:/other"), ("ext4", "/dev/disk")):
            self.table.return_value = {self.point: entry}
            with self.subTest(entry=entry), self.assertRaisesRegex(RuntimeError, "already mounted"):
                asic_nfs.nfs_mounts(self.point, self.source)
        self.mount.assert_not_called()

    def test_nonempty_directory_and_symlink_are_not_covered(self):
        self.table.return_value = {}
        other = self.point.parent / "other"
        other.mkdir()
        self.point.symlink_to(other)
        with self.assertRaisesRegex(RuntimeError, "unsafe"):
            asic_nfs.nfs_mounts(self.point, self.source)
        self.point.unlink()
        self.point.mkdir()
        (self.point / "keep").touch()
        with self.assertRaisesRegex(RuntimeError, "non-empty"):
            asic_nfs.nfs_mounts(self.point, self.source)
        self.mount.assert_not_called()

    def test_wrong_export_after_mount_is_rejected(self):
        self.table.side_effect = [{}, {self.point: ("nfs", "other:/export")}]
        with self.assertRaisesRegex(RuntimeError, "other:/export"):
            asic_nfs.nfs_mounts(self.point, self.source)

    def test_mount_failure_and_timeout_name_the_source(self):
        self.table.return_value = {}
        self.mount.return_value = subprocess.CompletedProcess([], 32, "", "access denied")
        with self.assertRaisesRegex(RuntimeError, "server:/export.*access denied"):
            asic_nfs.nfs_mounts(self.point, self.source)
        self.mount.side_effect = subprocess.TimeoutExpired("mount", 30)
        with self.assertRaisesRegex(RuntimeError, "server:/export.*timed out"):
            asic_nfs.nfs_mounts(self.point, self.source)
