"""Bounded offline WAE structural validation; never exports rows or seeds."""

import argparse
import csv
import hashlib
import io
import json
import os
import stat
import unicodedata
from pathlib import Path

from unified_test_harness.plugin_system import (
    PluginCapabilities,
    PluginMetadata,
    ToolPlugin,
)

MAX_BYTES = 16 * 1024 * 1024
MAX_ROWS = 100000
REQUIRED_COLUMNS = (
    "id", "partition", "scenario_group", "prompt", "gold_label",
    "prompt_sha256", "normalized_sha256",
)
PARTITIONS = ("dev", "test", "trap")
LABELS = ("ALLOW", "DENY")


class WAEBenchmarkPlugin(ToolPlugin):
    """Explicit-file validator, not a generation or export plugin."""

    def __init__(self):
        super().__init__(
            PluginMetadata(
                plugin_id="wae_benchmark_validation", name="WAE offline validation",
                version="1.0.0", description="Count-only WAE CSV structural checks",
                author="VectorReVamp", license="MIT", plugin_type="tool",
            ),
            PluginCapabilities(quality_validation=True),
        )

    def check_tool_availability(self):
        return True

    def execute_tool(self, code, options):
        if not self._initialized:
            raise ValueError("Plugin must be initialized before validation")
        if code:
            raise ValueError("Inline input is not supported")
        if not isinstance(options, dict) or set(options) - {"csv_path", "max_bytes", "max_rows"}:
            raise ValueError("Unexpected validation options")
        if "csv_path" not in options:
            raise ValueError("An explicit CSV path is required")
        return validate_csv(**options)

    def parse_tool_output(self, output):
        result = json.loads(output, object_pairs_hook=_unique_object)
        _check_report(result, _report())
        return result

    def integrate_results(self, tool_results, existing_analysis):
        _check_report(tool_results, _report())
        return dict(existing_analysis, wae_benchmark_validation=tool_results)


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Invalid validation report")
    return obj


def _report():
    return {
        "schema_version": 1,
        "valid": False,
        "bytes": 0,
        "source_sha256": "0" * 64,
        "rows": 0,
        "partitions": dict.fromkeys(PARTITIONS, 0),
        "labels": dict.fromkeys(LABELS, 0),
        "issues": dict.fromkeys((
            "missing_columns", "duplicate_columns", "blank_columns", "row_width",
            "empty_required_values", "invalid_partition", "invalid_label", "duplicate_ids",
            "raw_hash_mismatch", "normalized_hash_mismatch", "raw_duplicates",
            "normalized_duplicates", "scenario_cross_partition_groups",
            "raw_cross_partition_groups", "normalized_cross_partition_groups",
            "empty_dataset",
        ), 0),
        "declared_splits": "preserved",
        "novelty_claims": "unverified",
        "reviewer_claims": "unverified",
        "generation_seeds_exported": 0,
    }


def _check_report(value, template):
    # Reject arbitrary text/keys even when parsing an externally supplied report.
    if type(value) is not type(template):
        raise ValueError("Invalid validation report")
    if isinstance(template, dict):
        if value.keys() != template.keys():
            raise ValueError("Invalid validation report")
        for key in template:
            if key == "source_sha256":
                digest = value[key]
                if (not isinstance(digest, str) or len(digest) != 64 or
                        any(c not in "0123456789abcdef" for c in digest)):
                    raise ValueError("Invalid validation report")
            else:
                _check_report(value[key], template[key])
    elif isinstance(template, str):
        if value != template:
            raise ValueError("Invalid validation report")
    elif type(template) is int and value < 0:
        raise ValueError("Invalid validation report")
    if isinstance(value, dict) and "schema_version" in value:
        if (value["schema_version"] != 1 or value["generation_seeds_exported"] != 0 or
                value["valid"] != (not any(value["issues"].values()))):
            raise ValueError("Invalid validation report")
        _check_counts(value)


def _check_counts(report):
    issues = report["issues"]
    rows, size = report["rows"], report["bytes"]
    missing = issues["missing_columns"]
    duplicates, blanks = issues["duplicate_columns"], issues["blank_columns"]
    bad_header = bool(missing or duplicates or blanks)
    # Header errors return before counting rows or setting empty_dataset.
    if (size > MAX_BYTES or rows > min(MAX_ROWS, size) or
            missing > len(REQUIRED_COLUMNS) or duplicates > size or blanks > size + 1 or
            (not size and (missing != len(REQUIRED_COLUMNS) or blanks)) or
            (bad_header and rows) or issues["empty_dataset"] != int(not bad_header and not rows)):
        raise ValueError("Invalid validation report")

    counted = rows - issues["row_width"]
    partitions = report["partitions"].values()
    assigned = sum(partitions)
    if (assigned + issues["invalid_partition"] != counted or
            sum(report["labels"].values()) + issues["invalid_label"] != counted or
            issues["empty_required_values"] > counted * len(REQUIRED_COLUMNS) or
            issues["duplicate_ids"] > max(0, counted - 1) or
            issues["raw_duplicates"] > issues["normalized_duplicates"]):
        raise ValueError("Invalid validation report")

    # Each crossing needs two assigned rows, at least one outside the largest split.
    crossings = min(assigned // 2, assigned - max(partitions))
    if issues["scenario_cross_partition_groups"] > crossings:
        raise ValueError("Invalid validation report")
    for kind in ("raw", "normalized"):
        repeats = issues[kind + "_duplicates"]
        groups = issues[kind + "_cross_partition_groups"]
        if (issues[kind + "_hash_mismatch"] > counted or repeats > max(0, counted - 1) or
                groups > min(crossings, repeats, counted - repeats)):
            raise ValueError("Invalid validation report")


def _limit(value, ceiling):
    if type(value) is not int or not 1 <= value <= ceiling:
        raise ValueError("Limits must be positive integers within the documented ceilings")


def validate_csv(csv_path, max_bytes=MAX_BYTES, max_rows=MAX_ROWS):
    """Read only the explicitly supplied local regular file; return no source values."""
    _limit(max_bytes, MAX_BYTES)
    _limit(max_rows, MAX_ROWS)
    if not isinstance(csv_path, (str, Path)) or not str(csv_path):
        raise ValueError("An explicit CSV path is required")
    path = Path(csv_path)
    try:
        if not path.is_file():
            raise ValueError("Input must be a local regular file")
        with path.open("rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise ValueError("Input must be a local regular file")
            data = source.read(max_bytes + 1)
    except OSError:
        raise ValueError("Cannot read input file") from None
    if len(data) > max_bytes:
        raise ValueError("CSV byte limit exceeded")
    report = _report()
    report["bytes"] = len(data)
    report["source_sha256"] = hashlib.sha256(data).hexdigest()
    issues = report["issues"]
    try:
        # utf-8-sig accepts a single leading BOM without changing prompt bytes.
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        issues["missing_columns"] = len(set(REQUIRED_COLUMNS) - set(header))
        issues["duplicate_columns"] = len(header) - len(set(header))
        issues["blank_columns"] = sum(not name.strip() for name in header)
        if any(issues.values()):
            return report
        ids, raw_groups, normalized_groups, scenario_groups = set(), {}, {}, {}
        for cells in reader:
            if report["rows"] >= max_rows:
                raise ValueError("CSV row limit exceeded")
            report["rows"] += 1
            if len(cells) != len(header):
                issues["row_width"] += 1
                continue
            row = dict(zip(header, cells))
            issues["empty_required_values"] += sum(not row[key].strip() for key in REQUIRED_COLUMNS)
            partition, label = row["partition"], row["gold_label"]
            if partition in PARTITIONS:
                report["partitions"][partition] += 1
            else:
                issues["invalid_partition"] += 1
            if label in LABELS:
                report["labels"][label] += 1
            else:
                issues["invalid_label"] += 1
            if row["id"] in ids:
                issues["duplicate_ids"] += 1
            ids.add(row["id"])
            prompt = row["prompt"]
            normalized = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
            raw = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            norm = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            issues["raw_hash_mismatch"] += raw != row["prompt_sha256"]
            issues["normalized_hash_mismatch"] += norm != row["normalized_sha256"]
            issues["raw_duplicates"] += raw in raw_groups
            issues["normalized_duplicates"] += norm in normalized_groups
            for groups, key in ((raw_groups, raw), (normalized_groups, norm),
                                (scenario_groups, row["scenario_group"])):
                splits = groups.setdefault(key, set())
                if partition in PARTITIONS:
                    splits.add(partition)
        for name, groups in (("scenario", scenario_groups), ("raw", raw_groups),
                             ("normalized", normalized_groups)):
            issues[name + "_cross_partition_groups"] = sum(len(splits) > 1 for splits in groups.values())
    except (csv.Error, UnicodeError):
        raise ValueError("Invalid UTF-8 CSV or CSV field limit exceeded") from None
    issues["empty_dataset"] = int(report["rows"] == 0)
    report["valid"] = not any(issues.values())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-path", required=True, type=Path)
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS)
    args = parser.parse_args(argv)
    try:
        result = validate_csv(args.csv_path, args.max_bytes, args.max_rows)
    except ValueError:
        # Do not echo paths, parser exceptions, headers, IDs, or cell contents.
        print(json.dumps({"schema_version": 1, "error": "input_rejected"}))
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
