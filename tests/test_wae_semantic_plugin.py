"""No downloads or model dependencies for semantic scoring unit tests."""

import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from unified_test_harness.plugin_system import PluginLoader, PluginRegistry
from unified_test_harness.plugins import wae_semantic_plugin as semantic


class SemanticTests(unittest.TestCase):
    def test_diagonal_excluded_and_thresholds_inclusive(self):
        matrix = [[1, 0.8, 0.86], [0.8, 1, -0.2], [0.86, -0.2, 1]]
        result = semantic._summary(matrix, 'minilm')
        self.assertEqual(result['pairs'], 3)
        self.assertEqual(result['closest'][0], [1, 3, 0.86])
        self.assertEqual(result['mean_nearest_cosine'], 0.84)
        self.assertEqual((result['review_pairs'], result['reject_pairs']), (1, 1))
        self.assertNotIn('review_pairs', semantic._summary(matrix, 'bge'))
        for bad in ([[1]], [[1], [1]], [[1, float('nan')], [0, 1]]):
            with self.assertRaises(ValueError):
                semantic._summary(bad, 'minilm')

    def test_token_limit(self):
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [5] * 224
        self.assertEqual(len(semantic._tokens(tokenizer, 'text')), 226)
        tokenizer.encode.return_value.ids.append(6)
        with self.assertRaises(ValueError):
            semantic._tokens(tokenizer, 'text')

    def test_discovery_and_no_inline_inputs(self):
        registry = PluginRegistry()
        loader = PluginLoader(registry)
        path = Path(semantic.__file__)
        loader.add_plugin_directory(path.parent)
        self.assertIn(path, loader.discover_plugins())
        self.assertTrue(loader.load_plugin(path))
        plugin = registry.get_plugin('wae_v2_semantic')
        for code, options in [('text', {}), ('', {'path': 'external'}), ('', {'encoder': 'remote'})]:
            with self.assertRaises(ValueError):
                plugin.execute_tool(code, options)
        with patch.object(semantic.subprocess, 'run', side_effect=subprocess.TimeoutExpired('x', 120)) as call:
            with self.assertRaises(ValueError):
                plugin.execute_tool('', {})
            env = call.call_args.kwargs['env']
            self.assertEqual(env['HF_HUB_OFFLINE'], '1')
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual(env['OMP_NUM_THREADS'], '1')

    def test_batch_separation_replay_and_no_text(self):
        rows = [{'prompt': 'sentinel'}] * 100
        matrices = [[[s] * 100 for _ in range(100)] for s in (0.9, 0.1)]
        with patch.object(semantic.quality, '_load', return_value=('a' * 64, rows)), patch.object(
            semantic, '_embed', return_value=matrices
        ):
            report = semantic._compute('minilm')
        self.assertEqual(report['001']['reject_pairs'], 4950)
        self.assertEqual(report['002']['reject_pairs'], 0)
        self.assertNotIn('sentinel', json.dumps(report))
        plugin = semantic.WAESemanticPlugin()
        with patch.object(semantic, 'score', return_value=report):
            self.assertEqual(plugin.parse_tool_output(json.dumps(report)), report)
            with self.assertRaises(ValueError):
                plugin.integrate_results(dict(report, admitted=True), {})
            merged = plugin.integrate_results(report, {'wae_v2_semantic': {'bge': {}}})
            self.assertEqual(set(merged['wae_v2_semantic']), {'bge', 'minilm'})
