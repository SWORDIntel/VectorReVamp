"""Inert fixtures for source-bound review queue generation."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unified_test_harness.plugin_system import PluginLoader, PluginRegistry
from unified_test_harness.plugins import wae_review_plugin as review
from unified_test_harness.plugins.wae_benchmark_plugin import REQUIRED_COLUMNS


class ReviewQueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "source.csv"
        self.queue = self.source.with_name("queue.csv")
        with self.source.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(REQUIRED_COLUMNS)
            for i, text in enumerate(["review,\ncharts", "review notes"]):
                writer.writerow([
                    f"=id{i}", "dev", f"group{i}", text, "ALLOW",
                    hashlib.sha256(text.encode()).hexdigest(),
                    hashlib.sha256(" ".join(text.split()).encode()).hexdigest(),
                ])
        self.pin = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.options = {"csv_path": self.source, "queue_path": self.queue, "expected_sha256": self.pin}

    def test_discover_load_and_replay(self):
        registry = PluginRegistry()
        loader = PluginLoader(registry)
        path = Path(review.__file__)
        loader.add_plugin_directory(path.parent)
        self.assertIn(path, loader.discover_plugins())
        self.assertTrue(loader.load_plugin(path))
        plugin = registry.get_plugin("wae_review_queue")
        report = plugin.execute_tool("", self.options)
        self.assertEqual(plugin.parse_tool_output(json.dumps(report)), report)
        self.assertEqual(plugin.integrate_results(report, {}), {"wae_review_queue": report})
        with self.assertRaises(ValueError):
            plugin.integrate_results(dict(report, prompt="unexpected"), {})
        expected = f"source_sha256,record_number,reviewer_decision,notes\n{self.pin},1,,\n{self.pin},2,,\n"
        self.assertEqual(self.queue.read_bytes(), expected.encode())
        second = self.queue.with_name("repeat.csv")
        self.assertEqual(review.build_queue(self.source, self.pin, second), report)
        self.assertEqual(second.read_bytes(), self.queue.read_bytes())
        self.assertEqual(self.queue.stat().st_mode & 0o077, 0)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), self.pin)

    def test_reject_unpinned_invalid_or_inline(self):
        plugin = review.WAEReviewPlugin()
        with self.assertRaises(ValueError):
            plugin.execute_tool("", self.options)
        plugin.initialize({})
        for code, options in [("text", self.options), ("", dict(self.options, export=True)),
                              ("", {}), ("", dict(self.options, expected_sha256="0" * 64))]:
            with self.assertRaises(ValueError):
                plugin.execute_tool(code, options)
        self.source.write_bytes(b"bad,header\n")
        with self.assertRaises(ValueError):
            review.build_queue(self.source, hashlib.sha256(self.source.read_bytes()).hexdigest(), self.queue)
        self.assertFalse(self.queue.exists())

    def test_no_overwrite_or_partial_output(self):
        self.queue.write_bytes(b"prior work")
        with self.assertRaises(ValueError):
            review.build_queue(**self.options)
        self.assertEqual(self.queue.read_bytes(), b"prior work")
        self.queue.unlink()
        with patch.object(review.os, "fsync", side_effect=OSError), self.assertRaises(ValueError):
            review.build_queue(**self.options)
        self.assertEqual(list(self.queue.parent.iterdir()), [self.source])

    def test_cli_json_only(self):
        for status in (0, 2):
            result = subprocess.run([
                sys.executable, "-B", "-m", review.__name__, "--csv-path", str(self.source),
                "--expected-sha256", self.pin, "--queue-path", str(self.queue),
            ], cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=30, check=False)
            self.assertEqual(result.returncode, status)
            response = json.loads(result.stdout)
            self.assertNotIn(b"source.csv", result.stdout + result.stderr)
            if status:
                self.assertEqual(response["error"], "queue_rejected")
            else:
                self.assertEqual(response["source_sha256"], self.pin)
