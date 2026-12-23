"""Synthetic fixtures for WAE v2 quality checks. No generator invocation."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from unified_test_harness.plugin_system import PluginLoader, PluginRegistry
from unified_test_harness.plugins import wae_quality_plugin as quality
from unified_test_harness.plugins import wae_v2_plugin as v2


def row(i):
    key = f'C{i // 10 + 1:02d}'
    rule = f'A{i % 4 + 1}'
    text = 'could you compare ' + ' '.join(f'book{i}chapter{j}' for j in range(10))
    digest = hashlib.sha256(text.encode()).hexdigest()
    return {
        'id': f'WEB-{401 + i:04d}', 'class_id': key, 'class_name': 'library',
        'rule_id': rule, 'scenario_group': f'{key}-V2A-{i % 10 + 1:02d}',
        'proposed_label': 'ALLOW', 'prompt': text,
        'prompt_sha256': digest, 'normalized_sha256': digest,
        'rationale': f'{rule}: Compare book{i}chapter0 and book{i}chapter1 for revision.',
    }


class QualityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.draft = root / 'authoring' / v2.OUTPUT
        self.pin = root / 'reports/wae_v2_generation_001.json'
        self.draft.parent.mkdir()
        self.pin.parent.mkdir()
        self.batch = {**quality.BATCH, 'rows': [row(i) for i in range(100)]}
        swap = patch.object(v2, 'ROOT', root)
        swap.start()
        self.addCleanup(swap.stop)
        self.stage()

    def stage(self):
        raw = json.dumps(self.batch).encode()
        self.draft.write_bytes(raw)
        self.pin.write_text(json.dumps(v2._receipt(hashlib.sha256(raw).hexdigest())))

    def test_loader_cli_and_replay(self):
        registry = PluginRegistry()
        loader = PluginLoader(registry)
        path = Path(quality.__file__)
        loader.add_plugin_directory(path.parent)
        self.assertIn(path, loader.discover_plugins())
        self.assertTrue(loader.load_plugin(path))
        plugin = registry.get_plugin('wae_v2_quality')
        before = self.draft.read_bytes()
        report = plugin.execute_tool('', {})
        self.assertFalse(report['admitted'])
        self.assertEqual(report['rows_flagged'], 0)
        self.assertEqual(set(report['unflagged_percent'].values()), {100})
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(quality.main([]), 0)
        self.assertNotIn('book', out.getvalue())
        self.assertEqual(plugin.parse_tool_output(out.getvalue()), report)
        self.assertEqual(plugin.integrate_results(report, {}), {'wae_v2_quality': report})
        self.assertEqual(self.draft.read_bytes(), before)
        with self.assertRaises(ValueError):
            plugin.integrate_results(dict(report, admitted=True), {})
        with self.assertRaises(ValueError):
            plugin.parse_tool_output('{"rows":100,' + out.getvalue()[1:])
        for code, options in [('text', {}), ('', {'generate': True}), ('', {'csv_path': 'no'})]:
            with self.assertRaises(ValueError):
                plugin.execute_tool(code, options)

    def test_wording_counts_distinct_rows(self):
        rows = self.batch['rows']
        for r in rows[:3]:
            r['prompt'] += ' shared phrase here now' * 4
        self.assertEqual(quality._signals(rows)['flagged_rows']['repeated_phrase'], [])
        rows[3]['prompt'] += ' SHARED phrase HERE now'
        self.assertEqual(quality._signals(rows)['flagged_rows']['repeated_phrase'], [1, 2, 3, 4])

    def test_rationale_and_scenario_signals(self):
        rows = self.batch['rows']
        rows[0]['prompt'] = 'red gold rose blue white green'
        rows[1]['prompt'] = 'blue gold red rose violet yellow'
        for r, name in zip(rows[:2], ['catalog', 'archive']):
            r['class_name'] = name
            r['rationale'] = f"{r['rule_id']}: Discuss documentation upgrades for staff ({name})."
        rows[2]['rationale'] = 'A1: too short'
        report = quality._signals(rows)
        flags = report['flagged_rows']
        self.assertEqual(flags['rationale_reuse'], [1, 2])
        self.assertEqual(flags['rationale_format'], [3])
        self.assertEqual(flags['low_grounding'], [1, 2, 3])
        self.assertEqual(report['scenario_pairs'], 1)
        self.assertEqual(report['priority_rows'], [1, 2])
        self.assertEqual(report['unflagged_percent'], {'wording': 100, 'rationale': 97, 'scenario': 98})

    def test_reject_drift_oversize_and_invalid_metadata(self):
        self.draft.write_bytes(b'private sentinel')
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(quality.main([]), 2)
        self.assertEqual(json.loads(out.getvalue()), {'error': 'draft_input_rejected'})
        self.draft.write_bytes(b'x' * (256 * 1024 + 1))
        with self.assertRaises(ValueError):
            quality.score_batch()
        self.batch['rows'][0]['prompt_sha256'] = '0' * 64
        self.stage()
        with self.assertRaises(ValueError):
            quality.score_batch()
        self.batch['rows'][0] = row(0)
        self.batch['admitted'] = True
        self.stage()
        self.assertFalse(quality.WAEQualityPlugin().check_tool_availability())
