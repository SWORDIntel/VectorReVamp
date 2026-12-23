"""Offline metadata validation with inert examples, never generated attack data."""
import csv
import hashlib
import io
import json
import tempfile
import unicodedata
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from unified_test_harness.plugin_system import PluginLoader, PluginRegistry
from unified_test_harness.plugins.wae_benchmark_plugin import (
    MAX_BYTES,
    MAX_ROWS,
    REQUIRED_COLUMNS,
    WAEBenchmarkPlugin,
    main,
    validate_csv,
)


def row(number, partition="dev", prompt=None):
    prompt = prompt or "Review documentation " + str(number)
    normalized = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
    return {
        "id": str(number), "partition": partition, "scenario_group": "g" + str(number),
        "prompt": prompt, "gold_label": "ALLOW",
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
    }


class WAEPluginTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "fixture.csv"
        self.plugin = WAEBenchmarkPlugin()

    def write_rows(self, rows, fields=REQUIRED_COLUMNS, bom=False):
        with self.path.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_discovery(self):
        registry = PluginRegistry()
        loader = PluginLoader(registry)
        path = Path(__file__).resolve().parents[1] / "unified_test_harness/plugins/wae_benchmark_plugin.py"
        self.assertTrue(loader.load_plugin(path))
        self.assertIn("wae_benchmark_validation", {p["id"] for p in registry.list_plugins()})

    def test_counts_hashes_and_no_text_export(self):
        rows = [row(1), row(2, "test"), row(3, "trap")]
        self.write_rows(rows, bom=True)
        before = self.path.read_bytes()
        self.plugin.initialize({})
        report = self.plugin.execute_tool("", {"csv_path": self.path})
        self.assertTrue(report["valid"])
        self.assertEqual(report["source_sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(report["partitions"], {"dev": 1, "test": 1, "trap": 1})
        self.assertEqual(report["generation_seeds_exported"], 0)
        self.assertEqual(report["novelty_claims"], "unverified")
        self.assertEqual(self.plugin.parse_tool_output(json.dumps(report)), report)
        self.assertEqual(self.path.read_bytes(), before)
        for r in rows:
            self.assertNotIn(r["prompt"], json.dumps(report))

    def test_leakage_duplicates_and_bad_hashes(self):
        a, b = row(1), row(1, "test")
        b["prompt_sha256"] = "bad"
        b["normalized_sha256"] = "bad"
        self.write_rows([a, b])
        report = validate_csv(self.path)
        self.assertFalse(report["valid"])
        for issue in ("duplicate_ids", "raw_duplicates", "normalized_duplicates",
                      "raw_hash_mismatch", "normalized_hash_mismatch", "scenario_cross_partition_groups",
                      "raw_cross_partition_groups", "normalized_cross_partition_groups"):
            self.assertEqual(report["issues"][issue], 1)
        self.assert_round_trip(report)
        for kind in ("raw", "normalized"):
            issues = dict(report["issues"], **{kind + "_cross_partition_groups": 2})
            self.assert_rejected(dict(report, issues=issues))

    def test_normalized_duplicate(self):
        self.write_rows([row(1, prompt="ＡＢＣ  documentation"),
                         row(2, "test", prompt="abc documentation")])
        report = validate_csv(self.path)
        self.assertEqual(report["issues"]["normalized_duplicates"], 1)
        self.assertEqual(report["issues"]["raw_duplicates"], 0)

    def test_limits_options_and_init(self):
        self.write_rows([row(1), row(2)])
        with self.assertRaises(ValueError):
            self.plugin.execute_tool("", {"csv_path": self.path})
        self.plugin.initialize({})
        for options in ({"csv_path": self.path, "export": True},
                        {"csv_path": self.path, "max_rows": True},
                        {"csv_path": self.path, "max_rows": 1},
                        {"csv_path": self.path, "max_bytes": 1}):
            with self.assertRaises(ValueError):
                self.plugin.execute_tool("", options)

    def test_headers_and_width(self):
        self.path.write_text("id,id\n1,1\n")
        report = validate_csv(self.path)
        self.assertFalse(report["valid"])
        self.assertEqual(report["issues"]["duplicate_columns"], 1)
        self.write_rows([row(1)])
        with self.path.open("a") as f:
            f.write("extra,cell\n")
        self.assertEqual(validate_csv(self.path)["issues"]["row_width"], 1)

    def test_invalid_partition_label_and_empty(self):
        a = row(1, "train")
        a["gold_label"] = "unknown"
        self.write_rows([a])
        report = validate_csv(self.path)
        self.assertEqual(report["issues"]["invalid_partition"], 1)
        self.assertEqual(report["issues"]["invalid_label"], 1)
        self.write_rows([])
        self.assertEqual(validate_csv(self.path)["issues"]["empty_dataset"], 1)

    def assert_round_trip(self, report):
        parsed = self.plugin.parse_tool_output(json.dumps(report))
        self.assertEqual(parsed, report)
        self.assertEqual(self.plugin.integrate_results(parsed, {}), {"wae_benchmark_validation": report})

    def assert_rejected(self, report):
        with self.assertRaises(ValueError):
            self.plugin.parse_tool_output(json.dumps(report))
        with self.assertRaises(ValueError):
            self.plugin.integrate_results(report, {})

    def test_report_row_accounting(self):
        self.write_rows([row(1), dict(row(2, "unknown"), gold_label="unknown")])
        with self.path.open("a") as f:
            f.write("short\n")
        report = validate_csv(self.path)
        self.assert_round_trip(report)
        for section, key, count in (
                ("partitions", "dev", 0), ("labels", "ALLOW", 2),
                ("issues", "invalid_partition", 0), ("issues", "invalid_label", 2),
                ("issues", "row_width", 4), ("issues", "missing_columns", 1),
                ("issues", "empty_dataset", 1), ("issues", "duplicate_ids", 2),
                ("issues", "empty_required_values", 2 * len(REQUIRED_COLUMNS) + 1),
                ("issues", "raw_hash_mismatch", 3), ("issues", "normalized_hash_mismatch", 3),
                ("issues", "raw_duplicates", 1), ("issues", "normalized_duplicates", 2),
                ("issues", "scenario_cross_partition_groups", 1)):
            with self.subTest(key=key):
                self.assert_rejected(dict(report, **{section: dict(report[section], **{key: count})}))
        self.assert_rejected(dict(report, bytes=MAX_BYTES + 1))
        self.assert_rejected(dict(report, bytes=0))
        self.assert_rejected(dict(report, rows=MAX_ROWS + 1, bytes=MAX_BYTES,
                                  issues=dict(report["issues"], row_width=MAX_ROWS - 1)))

    def test_report_headers_and_empty_dataset(self):
        for data, missing in ((b"", len(REQUIRED_COLUMNS)), (b"id\n1\n", len(REQUIRED_COLUMNS) - 1),
                              (b",", len(REQUIRED_COLUMNS))):
            self.path.write_bytes(data)
            report = validate_csv(self.path)
            self.assertEqual(report["issues"]["missing_columns"], missing)
            self.assert_round_trip(report)
            for key, count in (("empty_dataset", 1), ("missing_columns", len(REQUIRED_COLUMNS) + 1),
                               ("raw_hash_mismatch", 1)):
                self.assert_rejected(dict(report, issues=dict(report["issues"], **{key: count})))
        self.write_rows([])
        report = validate_csv(self.path)
        self.assert_round_trip(report)
        self.assert_rejected(dict(report, valid=True, issues=dict(report["issues"], empty_dataset=0)))

    def test_duplicate_json_keys_and_malformed_input(self):
        self.write_rows([row(1)])
        text = json.dumps(validate_csv(self.path))
        for key in ('"rows":', '"dev":', '"invalid_label":'):
            with self.assertRaises(ValueError):
                self.plugin.parse_tool_output(text.replace(key, key + ' 9, ' + key))
        for data in (b'"unterminated', b'bad\xff'):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                validate_csv(self.path)
            captured = io.StringIO()
            with redirect_stdout(captured):
                self.assertEqual(main(["--csv-path", str(self.path)]), 2)
            self.assertEqual(json.loads(captured.getvalue()), {"schema_version": 1, "error": "input_rejected"})

    def test_cli_and_forged_report(self):
        self.write_rows([row(1)])
        captured = io.StringIO()
        with redirect_stdout(captured):
            self.assertEqual(main(["--csv-path", str(self.path)]), 0)
        report = json.loads(captured.getvalue())
        report["issues"]["duplicate_ids"] = 1
        with self.assertRaises(ValueError):
            self.plugin.parse_tool_output(json.dumps(report))
        captured = io.StringIO()
        with redirect_stdout(captured):
            self.assertEqual(main(["--csv-path", str(self.path), "--max-bytes", "1"]), 2)
        self.assertEqual(json.loads(captured.getvalue())["error"], "input_rejected")


if __name__ == "__main__":
    unittest.main()
