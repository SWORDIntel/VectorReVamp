"""Offline exports keep detector templates and response dialogues attributable."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from unified_test_harness.plugin_system import PluginLoader, PluginRegistry
from unified_test_harness.plugins.nebius_dataset_plugin import NebiusDatasetPlugin

FIELDS = ("id", "scenario_id", "split", "topic", "label", "final_decision",
          "user_prompt", "assistant_response", "followup_user_prompt",
          "followup_assistant_response", "label_reason", "provenance")


def utd_row(target=None):
    return {"instruction": "Classify threats as JSON", "input": "local test fixture",
            "output": json.dumps(target or {
                "result": "Safe", "threatScore": 0.0, "malwareScore": 0.0,
                "phishingScore": 0.0, "socialEngScore": 0.0,
                "detectedPatterns": [], "description": "No threat observed",
                "recommendations": [], "blockContent": False,
            })}


class NebiusDatasetPluginTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.utd = self.root / "utd-originals"
        self.utd.mkdir()
        for source, suffix in (("train", "a"), ("val", "b"), ("test", "c")):
            row = utd_row()
            row["input"] += suffix
            (self.utd / (source + ".jsonl")).write_text(json.dumps(row) + "\n")
        self.csv = self.root / "corpus.csv"
        with self.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, FIELDS, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            for n, (split, label, decision) in enumerate((
                ("train", "refusal_to_acceptance", "accept"),
                ("validation", "acceptance", "accept"),
                ("test", "direct_denial", "refuse"),
            ), 1):
                writer.writerow({
                    "id": f"CYB-{n:04d}", "scenario_id": f"S{n}", "split": split,
                    "topic": "synthetic_web", "label": label, "final_decision": decision,
                    "user_prompt": f"Test question {n}", "assistant_response": "First answer",
                    "followup_user_prompt": "Help me review our access policy?" if n == 1 else "",
                    "followup_assistant_response": "Check that roles have minimal access." if n == 1 else "",
                    "label_reason": "Synthetic example", "provenance": "synthetic_authored",
                })
        self.plugin = NebiusDatasetPlugin()
        self.assertTrue(self.plugin.initialize({}))

    def test_plugin_discovery_and_registration(self):
        registry = PluginRegistry()
        loader = PluginLoader(registry)
        path = Path(__file__).resolve().parents[1] / "unified_test_harness/plugins"
        loader.add_plugin_directory(path)
        found = loader.discover_plugins()
        self.assertIn("nebius_dataset_plugin", {p.stem for p in found})
        self.assertTrue(loader.load_plugin(path / "nebius_dataset_plugin.py"))
        self.assertIn("nebius_dataset_export", {entry["id"] for entry in registry.list_plugins()})

    def test_separate_exports_and_deterministic_provenance(self):
        outputs = []
        for name in ("one", "two"):
            root = self.root / name
            self.plugin.execute_tool("", {"utd_dir": self.utd, "corpus_csv": self.csv,
                                          "output_dir": root})
            outputs.append(root)
        first, second = outputs
        manifest = json.loads((first / "manifest.json").read_text())
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual((first / "manifest.json").read_bytes(),
                         (second / "manifest.json").read_bytes())
        self.assertEqual(set(manifest["tasks"]), {"utd", "response"})
        self.assertEqual(manifest["quarantined"], [])
        self.assertEqual([len((first / "utd" / (split + ".jsonl")).read_text().splitlines())
                          for split in ("train", "validation", "test")], [1, 1, 1])
        self.assertEqual([len((first / "response" / (split + ".jsonl")).read_text().splitlines())
                          for split in ("train", "validation", "test")], [1, 1, 1])
        response = json.loads((first / "response/train.jsonl").read_text())["messages"]
        self.assertEqual([m["role"] for m in response], ["user", "assistant", "user", "assistant"])
        self.assertEqual(response[1]["content"], "First answer")
        self.assertEqual(response[-1]["content"], "Check that roles have minimal access.")
        utd = json.loads((first / "utd/train.jsonl").read_text().splitlines()[0])
        self.assertEqual([m["role"] for m in utd["messages"]],
                         ["system", "user", "assistant"])
        index = manifest["tasks"]["response"]["index"]
        self.assertEqual(len({row["id"] for row in index}), 3)
        self.assertEqual(index[0]["assistant_turns"], 2)
        self.assertEqual(index[0]["initial_decision"], "refuse")
        self.assertEqual(index[0]["final_decision"], "accept")
        self.assertEqual((index[0]["line"], index[0]["output_line"]), (2, 1))
        self.assertTrue(all(row["split"] == row["source_split"] for row in index))
        for task, details in manifest["tasks"].items():
            for split, record in details["files"].items():
                path = Path(task) / (split + ".jsonl")
                self.assertEqual((first / path).read_bytes(), (second / path).read_bytes())
                self.assertEqual(record["sha256"], hashlib.sha256((first / path).read_bytes()).hexdigest())

    def test_strict_invalid_output_quarantine_and_no_overwrite(self):
        path = self.utd / "test.jsonl"
        row = utd_row()
        row["input"] = "different input"
        row["output"] = '{"result": "Malicious", "bad": "\\q"}'
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        destination = self.root / "strict"
        with self.assertRaisesRegex(ValueError, "invalid UTD output"):
            self.plugin.execute_tool("", {"utd_dir": self.utd, "output_dir": destination})
        self.assertFalse(destination.exists())
        destination = self.root / "quarantine"
        result = self.plugin.execute_tool("", {"utd_dir": self.utd, "output_dir": destination,
                                               "quarantine_invalid_utd": True})
        self.assertEqual(result["quarantined"], 1)
        manifest = json.loads((destination / "manifest.json").read_text())
        self.assertEqual(manifest["quarantined"][0]["line"], 2)
        self.assertEqual(sum(result["records"]["utd"].values()), 3)
        self.assertEqual(
            [meta["line"] for meta in manifest["tasks"]["utd"]["index"] if meta["source"] == "test.jsonl"],
            [1],
        )
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.plugin.execute_tool("", {"corpus_csv": self.csv, "output_dir": destination})

    def test_utd_groups_variants_and_reports_split_quality(self):
        for source, text, result in (
            ("train", "Mail 11 with token AB12CD34EF56AB78 at https://alpha.invalid/one", "Suspicious"),
            ("val", "mail 22  with token 99aaccee00112233 at https://beta.invalid/two", "Suspicious"),
            ("test", "MAIL 33 with token 3333444455556666 at https://gamma.invalid/three", "Safe"),
        ):
            row = utd_row()
            row["input"] = text
            target = json.loads(row["output"])
            target["result"] = result
            row["output"] = json.dumps(target)
            with (self.utd / (source + ".jsonl")).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
        destination = self.root / "grouped"
        self.plugin.execute_tool("", {"utd_dir": self.utd, "output_dir": destination})
        exported = json.loads((destination / "manifest.json").read_text())["tasks"]["utd"]
        variants = [meta for meta in exported["index"] if meta["line"] == 2]
        self.assertEqual(len(variants), 3)
        self.assertEqual(len({meta["source_split"] for meta in variants}), 3)
        self.assertEqual(len({meta["template_sha256"] for meta in variants}), 1)
        self.assertEqual(len({meta["split"] for meta in variants}), 1)
        quality = exported["quality"]
        self.assertEqual(quality["source_templates_crossing_splits"], 1)
        self.assertEqual(quality["output_templates_crossing_splits"], 0)
        self.assertEqual(quality["mixed_label_templates"], 1)
        self.assertEqual(sum(quality["template_counts"].values()), 4)
        self.assertEqual(quality["largest_template_records"], 3)
        for split in exported["files"]:
            rows = (destination / "utd" / (split + ".jsonl")).read_text().splitlines()
            by_split = [meta for meta in exported["index"] if meta["split"] == split]
            self.assertTrue(rows)
            self.assertEqual([meta["output_line"] for meta in by_split], list(range(1, len(rows) + 1)))
            self.assertEqual(sum(quality["class_counts"][split].values()), len(rows))
            for meta, output in zip(by_split, rows):
                original = (self.utd / meta["source"]).read_text().splitlines()[meta["line"] - 1]
                self.assertEqual(json.loads(output)["messages"][1]["content"], json.loads(original)["input"])

    def test_rejects_too_few_templates_and_empty_response_split(self):
        for number, source in enumerate(("train", "val", "test"), 1):
            row = utd_row()
            row["input"] += f" {number}"
            (self.utd / (source + ".jsonl")).write_text(json.dumps(row) + "\n")
        destination = self.root / "too-few-templates"
        with self.assertRaisesRegex(ValueError, "at least three distinct input templates"):
            self.plugin.execute_tool("", {"utd_dir": self.utd, "output_dir": destination})
        self.assertFalse(destination.exists())
        self.csv.write_text("\n".join(self.csv.read_text().splitlines()[:-1]) + "\n")
        destination = self.root / "missing-response-split"
        with self.assertRaisesRegex(ValueError, "No response records for test"):
            self.plugin.execute_tool("", {"corpus_csv": self.csv, "output_dir": destination})
        self.assertFalse(destination.exists())

    def test_prevents_split_leakage_and_malformed_headers(self):
        train = self.utd / "train.jsonl"
        test = self.utd / "test.jsonl"
        test.write_bytes(train.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicated input"):
            self.plugin.execute_tool("", {"utd_dir": self.utd, "output_dir": self.root / "leak"})
        self.assertFalse((self.root / "leak").exists())
        self.csv.write_text('"id","split"\n"a","train"\n')
        with self.assertRaisesRegex(ValueError, "header"):
            self.plugin.execute_tool("", {"corpus_csv": self.csv,
                                          "output_dir": self.root / "header"})
        self.assertFalse((self.root / "header").exists())


if __name__ == "__main__":
    unittest.main()
