"""Create a blank, source-bound WAE review index without copying any cells."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from unified_test_harness.plugin_system import (
    PluginCapabilities,
    PluginMetadata,
    ToolPlugin,
)
from unified_test_harness.plugins import wae_benchmark_plugin as benchmark


class WAEReviewPlugin(ToolPlugin):
    def __init__(self):
        super().__init__(
            PluginMetadata(
                plugin_id="wae_review_queue", name="WAE review queue", version="1.0.0",
                description="Generate blank review slots for a pinned, validated CSV",
                author="VectorReVamp", license="MIT", plugin_type="tool",
            ),
            PluginCapabilities(),
        )

    def check_tool_availability(self):
        return True

    def execute_tool(self, code, options):
        if not self._initialized:
            raise ValueError("Plugin must be initialized before use")
        if code or not isinstance(options, dict) or set(options) != {
            "csv_path", "expected_sha256", "queue_path"
        }:
            raise ValueError("Expected only a benchmark path, source pin and queue path")
        return build_queue(**options)

    def parse_tool_output(self, output):
        report = benchmark.WAEBenchmarkPlugin().parse_tool_output(output)
        if not report["valid"]:
            raise ValueError("A queue requires a valid benchmark")
        return report

    def integrate_results(self, tool_results, existing_analysis):
        report = self.parse_tool_output(json.dumps(tool_results, allow_nan=False))
        return dict(existing_analysis, wae_review_queue=report)


def _publish(path, digest, rows):
    # Only the file digest and logical record count cross the rendering boundary.
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temp = Path(pending.name)
        try:
            pending.write(b"source_sha256,record_number,reviewer_decision,notes\n")
            for number in range(1, rows + 1):
                pending.write(f"{digest},{number},,\n".encode("ascii"))
            pending.flush()
            os.fsync(pending.fileno())
            # Same-directory link publishes complete bytes and never replaces prior work.
            os.link(temp, path)
        finally:
            temp.unlink()


def build_queue(csv_path, expected_sha256, queue_path):
    if not isinstance(queue_path, (str, Path)) or not str(queue_path):
        raise ValueError("An explicit output path is required")
    report = benchmark.validate_csv(csv_path)
    if not report["valid"] or type(expected_sha256) is not str or report["source_sha256"] != expected_sha256:
        raise ValueError("Invalid benchmark or source pin mismatch")
    try:
        _publish(Path(queue_path), report["source_sha256"], report["rows"])
    except OSError:
        raise ValueError("Cannot publish queue; use a fresh path in an existing directory") from None
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--queue-path", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = build_queue(**vars(args))
    except ValueError:
        print(json.dumps({"schema_version": 1, "error": "queue_rejected"}))
        return 2
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
