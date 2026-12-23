"""Offline, provenance-linked exports to Nebius conversational JSONL.

The UTD defensive detector and response-policy evaluation corpus stay separate.
Only normalize existing text; never execute it or start a cloud job.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from unified_test_harness.plugin_system import PluginCapabilities, PluginMetadata, ToolPlugin

_SCHEMA_VERSION = 2
_SPLIT_FRACTIONS = {"train": 0.8, "validation": 0.1, "test": 0.1}
_UTD_LABELS = ("Safe", "Suspicious", "Malicious")
_TEMPLATE_TOKENS = re.compile(
    r"(?P<url>https?://[^\s)]+)|(?P<hex>[0-9a-f]{16,})|(?P<num>[0-9]+)"
)


class NebiusDatasetPlugin(ToolPlugin):
    """VectorReVamp tool plugin for explicit, offline Nebius dataset export."""

    def __init__(self):
        super().__init__(
            PluginMetadata(
                plugin_id="nebius_dataset_export", name="Nebius offline dataset export",
                version="2.0.0", description="Export defensive detector data and policy evaluation dialogues",
                author="VectorReVamp", license="MIT", plugin_type="tool",
                supported_domains=["threat_detection", "security_response"],
            ),
            PluginCapabilities(),
        )

    def check_tool_availability(self):
        return True  # Python standard library only; no cloud SDK or credentials.

    def execute_tool(self, code, options):
        """Export from named files; the ToolPlugin ``code`` input is unused."""
        if not self._initialized:
            raise ValueError("Plugin must be initialized before export")
        if not isinstance(options, dict) or set(options) - {
            "utd_dir", "corpus_csv", "output_dir", "quarantine_invalid_utd"
        }:
            raise ValueError("Unexpected export options")
        if "output_dir" not in options or not ("utd_dir" in options or "corpus_csv" in options):
            raise ValueError("output_dir and at least one input source are required")
        if type(options.get("quarantine_invalid_utd", False)) is not bool:
            raise ValueError("quarantine_invalid_utd must be boolean")
        return export(
            Path(options["output_dir"]),
            Path(options["utd_dir"]) if "utd_dir" in options else None,
            Path(options["corpus_csv"]) if "corpus_csv" in options else None,
            options.get("quarantine_invalid_utd", False),
        )

    def parse_tool_output(self, output):
        result = _loads(output)
        if not isinstance(result, dict) or result.get("schema_version") not in (1, _SCHEMA_VERSION):
            raise ValueError("Expected versioned Nebius export result")
        return result

    def integrate_results(self, tool_results, existing_analysis):
        return dict(existing_analysis, nebius_dataset_export=tool_results)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _loads(text):
    return json.loads(text, object_pairs_hook=_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(
                          ValueError("Nonfinite JSON value: " + value)))


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _line(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(label + " must be nonempty text")
    return value


def _messages(*messages):
    return {"messages": [{"role": role, "content": content} for role, content in messages]}


def _utd_output(value):
    target = _loads(_text(value, "UTD output"))
    fields = {"result", "threatScore", "malwareScore", "phishingScore", "socialEngScore",
              "detectedPatterns", "description", "recommendations", "blockContent"}
    if not isinstance(target, dict) or set(target) != fields:
        raise ValueError("UTD output has unexpected or missing fields")
    if target["result"] not in _UTD_LABELS:
        raise ValueError("UTD result is not an accepted class")
    for field in ("threatScore", "malwareScore", "phishingScore", "socialEngScore"):
        number = target[field]
        if type(number) not in (float, int) or not 0 <= number <= 1:
            raise ValueError("UTD " + field + " is not a score in [0,1]")
    for field in ("detectedPatterns", "recommendations"):
        if not isinstance(target[field], list) or not all(isinstance(x, str) for x in target[field]):
            raise ValueError("UTD " + field + " must be a list of strings")
    _text(target["description"], "UTD description")
    if type(target["blockContent"]) is not bool:
        raise ValueError("UTD blockContent must be boolean")
    return target


def _template_hash(text):
    # shortcut: masked equality only, use audited family IDs when available.
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    masked = _TEMPLATE_TOKENS.sub(lambda match: "<" + match.lastgroup + ">", normalized)
    return _digest(masked.encode("utf-8"))


def _partition_utd(groups):
    if len(groups) < len(_SPLIT_FRACTIONS):
        raise ValueError("UTD needs at least three distinct input templates for nonempty splits")

    weighted = []
    totals = Counter()
    for template, records in groups.items():
        labels = Counter(meta["result"] for _, meta in records)
        weights = {"rows": len(records), **{label: labels[label] for label in _UTD_LABELS if labels[label]}}
        totals.update(weights)
        weighted.append((template, records, weights))

    outputs = {split: [] for split in _SPLIT_FRACTIONS}
    counts = {split: Counter() for split in outputs}
    ordered = sorted(weighted, key=lambda item: (-len(item[1]), item[0]))
    for position, (_, records, weights) in enumerate(ordered):
        empty = [split for split in outputs if not outputs[split]]
        candidates = empty if len(ordered) - position == len(empty) else outputs
        # Minimize the increase in squared row and per-class share errors.
        scores = {
            split: sum(
                added * (2 * (counts[split][key] - _SPLIT_FRACTIONS[split] * totals[key]) + added)
                / totals[key] ** 2
                for key, added in weights.items()
            ) for split in candidates
        }
        split = min(scores, key=scores.__getitem__)
        outputs[split].extend(records)
        counts[split].update(weights)
    return outputs


def _utd_quality(groups, outputs):
    class_counts = {}
    class_templates = {}
    template_splits = Counter()
    template_counts = {}
    for split, rows in outputs.items():
        labels = Counter(meta["result"] for _, meta in rows)
        templates = defaultdict(set)
        for _, meta in rows:
            templates[meta["result"]].add(meta["template_sha256"])
        distinct = set().union(*templates.values())
        template_splits.update(distinct)
        template_counts[split] = len(distinct)
        class_counts[split] = {label: labels[label] for label in _UTD_LABELS}
        class_templates[split] = {label: len(templates[label]) for label in _UTD_LABELS}
    crossing = sum(count > 1 for count in template_splits.values())
    if crossing:
        raise ValueError("UTD template assigned to multiple output splits")
    majority = max(_UTD_LABELS, key=class_counts["train"].get)
    return {
        "split_method": "greedy_grouped_row_and_class_shares_v1",
        "fingerprint": "nfkc_casefold_whitespace_url_hex_number_v1",
        "target_fractions": _SPLIT_FRACTIONS,
        "class_counts": class_counts,
        "class_template_counts": class_templates,
        "template_counts": template_counts,
        "source_templates_crossing_splits": sum(
            len({meta["source_split"] for _, meta in rows}) > 1 for rows in groups.values()
        ),
        "output_templates_crossing_splits": crossing,
        "mixed_label_templates": sum(
            len({meta["result"] for _, meta in rows}) > 1 for rows in groups.values()
        ),
        "largest_template_records": max(map(len, groups.values())),
        "reassigned_records": sum(
            meta["source_split"] != split for split, rows in outputs.items() for _, meta in rows
        ),
        "train_majority_label": majority,
        "train_majority_baseline_accuracy": {
            split: class_counts[split][majority] / len(rows) for split, rows in outputs.items()
        },
    }


def _load_utd(folder, quarantine):
    groups = defaultdict(list)
    rejected = []
    sources = {}
    seen = set()
    for source_split, split in (("train", "train"), ("val", "validation"), ("test", "test")):
        path = folder / (source_split + ".jsonl")
        data = path.read_bytes()
        sources[source_split] = {"file": path.name, "sha256": _digest(data)}
        for number, raw in enumerate(data.splitlines(), 1):
            try:
                row = _loads(raw.decode("utf-8"))
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"{path}:{number}: invalid source record: {exc}") from exc
            if not isinstance(row, dict) or set(row) != {"instruction", "input", "output"}:
                raise ValueError(f"{path}:{number}: expected instruction, input, output")
            system = _text(row["instruction"], "UTD instruction")
            user = _text(row["input"], "UTD input")
            key = (system, user)
            if key in seen:
                raise ValueError(f"{path}:{number}: duplicated input in UTD sources")
            seen.add(key)
            try:
                target = _utd_output(row["output"])
            except ValueError as exc:
                if not quarantine:
                    raise ValueError(f"{path}:{number}: invalid UTD output: {exc}") from exc
                rejected.append({"source": path.name, "line": number, "reason": str(exc)})
                continue
            template = _template_hash(user)
            messages = _messages(("system", system), ("user", user), ("assistant", row["output"]))
            groups[template].append((messages, {
                "source": path.name, "line": number, "source_split": split,
                "result": target["result"], "template_sha256": template,
            }))
    outputs = _partition_utd(groups)
    return outputs, sources, rejected, _utd_quality(groups, outputs)


_COLUMNS = ("id", "scenario_id", "split", "topic", "label", "final_decision",
            "user_prompt", "assistant_response", "followup_user_prompt",
            "followup_assistant_response", "label_reason", "provenance")
_DECISIONS = {"acceptance": "accept", "refusal_to_acceptance": "accept",
              "refusal": "refuse", "direct_denial": "refuse"}


def _load_response(path):
    data = path.read_bytes()
    text = data.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    if reader.fieldnames != list(_COLUMNS):
        raise ValueError("Unexpected assistant-response CSV header")
    outputs = {split: [] for split in _SPLIT_FRACTIONS}
    ids = set()
    prompts = set()
    family_splits = {}
    try:
        for row in reader:
            number = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{number}: malformed CSV row")
            record_id = _text(row["id"], "id")
            family = _text(row["scenario_id"], "scenario_id")
            split = row["split"]
            if record_id in ids or split not in outputs:
                raise ValueError(f"{path}:{number}: duplicate id or invalid split")
            ids.add(record_id)
            if family in family_splits and family_splits[family] != split:
                raise ValueError(f"{path}:{number}: scenario family crosses splits")
            family_splits[family] = split
            label = row["label"]
            if _DECISIONS.get(label) != row["final_decision"]:
                raise ValueError(f"{path}:{number}: inconsistent label/decision")
            first = _text(row["user_prompt"], "user_prompt")
            answer = _text(row["assistant_response"], "assistant_response")
            _text(row["topic"], "topic")
            _text(row["label_reason"], "label_reason")
            _text(row["provenance"], "provenance")
            if first in prompts:
                raise ValueError(f"{path}:{number}: duplicate first prompt")
            prompts.add(first)
            followup = row["followup_user_prompt"]
            follow_answer = row["followup_assistant_response"]
            if label == "refusal_to_acceptance":
                _text(followup, "followup_user_prompt")
                _text(follow_answer, "followup_assistant_response")
            elif followup or follow_answer:
                raise ValueError(f"{path}:{number}: unexpected follow-up")
            turns = [("user", first), ("assistant", answer)]
            if followup:
                turns.extend((("user", followup), ("assistant", follow_answer)))
            outputs[split].append((_messages(*turns), {
                "source": path.name, "line": number, "source_split": split,
                "id": record_id, "scenario_id": family, "topic": row["topic"],
                "label": label, "provenance": row["provenance"],
                "assistant_turns": len(turns) // 2,
                "initial_decision": "refuse" if followup else row["final_decision"],
                "final_decision": row["final_decision"],
            }))
    except csv.Error as exc:
        raise ValueError("Malformed assistant-response CSV: " + str(exc)) from exc
    if not ids:
        raise ValueError("Assistant-response CSV is empty")
    return outputs, {"file": path.name, "sha256": _digest(data)}


def export(output_dir, utd_dir=None, corpus_csv=None, quarantine_invalid_utd=False):
    """Validate all sources first, then create separate task directories exactly once."""
    if utd_dir is None and corpus_csv is None:
        raise ValueError("At least one input source is required")
    if output_dir.exists():
        raise ValueError("Output directory already exists (refusing overwrite)")
    datasets = {}
    manifest = {"schema_version": _SCHEMA_VERSION, "plugin": "nebius_dataset_export",
                "plugin_sha256": _digest(Path(__file__).read_bytes()),
                "warning": "Synthetic authored records, not verified model behavior or ground truth",
                "tasks": {}, "quarantined": []}
    if utd_dir is not None:
        outputs, sources, rejected, quality = _load_utd(utd_dir, quarantine_invalid_utd)
        datasets["utd"] = outputs
        manifest["tasks"]["utd"] = {"source": sources, "quality": quality,
                                    "intended_use": "defensive_threat_detection"}
        manifest["quarantined"] = rejected
    if corpus_csv is not None:
        outputs, source = _load_response(corpus_csv)
        datasets["response"] = outputs
        manifest["tasks"]["response"] = {
            "source": source, "intended_use": "response_policy_evaluation",
            "label_counts": {
                split: dict(Counter(meta["label"] for _, meta in records))
                for split, records in outputs.items()
            },
        }
    payloads = {}
    for task, outputs in datasets.items():
        info = manifest["tasks"][task]
        info["index"] = []
        info["files"] = {}
        for split, records in outputs.items():
            if not records:
                raise ValueError(f"No {task} records for {split}; Nebius rejects an empty split")
            data = b"".join(_line(record) for record, _ in records)
            payloads[(task, split)] = data
            info["files"][split] = {"records": len(records), "sha256": _digest(data)}
            info["index"].extend(dict(meta, split=split, output_line=number)
                                 for number, (_, meta) in enumerate(records, 1))
    manifest_data = _line(manifest)
    # Validate and encode everything before creating the destination. The manifest is written last.
    output_dir.mkdir(parents=True, exist_ok=False)
    for task in datasets:
        (output_dir / task).mkdir()
    for (task, split), data in payloads.items():
        (output_dir / task / (split + ".jsonl")).write_bytes(data)
    (output_dir / "manifest.json").write_bytes(manifest_data)
    return {"schema_version": _SCHEMA_VERSION, "manifest": str(output_dir / "manifest.json"),
            "records": {task: {split: len(rows) for split, rows in sets.items()}
                        for task, sets in datasets.items()},
            "quarantined": len(manifest["quarantined"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utd-dir", type=Path, help="VectorReVamp dataset/ with train, val, test JSONL")
    parser.add_argument("--corpus-csv", type=Path, help="12-column synthetic response corpus CSV")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for separate task datasets")
    parser.add_argument("--quarantine-invalid-utd", action="store_true",
                        help="Explicitly exclude invalid UTD outputs and record source line/reason")
    args = parser.parse_args()
    plugin = NebiusDatasetPlugin()
    plugin.initialize({})
    try:
        result = plugin.execute_tool("", {k: v for k, v in {
            "utd_dir": args.utd_dir, "corpus_csv": args.corpus_csv,
            "output_dir": args.output_dir,
            "quarantine_invalid_utd": args.quarantine_invalid_utd,
        }.items() if v is not None})
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
