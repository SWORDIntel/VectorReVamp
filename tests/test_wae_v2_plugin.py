"""Exercise the pinned author in disposable workspaces without v1 or probe data."""

import hashlib
import json
import shutil
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import patch

from unified_test_harness.plugin_system import PluginLoader, PluginRegistry
from unified_test_harness.plugins import wae_quality_plugin as quality
from unified_test_harness.plugins import wae_v2_plugin as v2


class DraftTests(unittest.TestCase):
    def test_loader_and_explicit_invocation(self):
        registry = PluginRegistry()
        loader = PluginLoader(registry)
        path = Path(v2.__file__)
        loader.add_plugin_directory(path.parent)
        self.assertIn(path, loader.discover_plugins())
        self.assertTrue(loader.load_plugin(path))
        plugin = registry.get_plugin('wae_v2_drafts')
        for code, options in [('', {}), ('text', {'generate': True}), ('', {'generate': 1}),
                              ('', {'generate': True, 'csv_path': 'disabled'})]:
            with self.assertRaises(ValueError):
                plugin.execute_tool(code, options)
        with self.assertRaises(ValueError):
            v2.WAEV2Plugin().execute_tool('', {'generate': True})

    def test_receipt(self):
        plugin = v2.WAEV2Plugin()
        receipt = v2._receipt('a' * 64)
        self.assertEqual(plugin.parse_tool_output(json.dumps(receipt)), receipt)
        for overrides in [{'rows': 100.0}, {'draft_sha256': ''}, {'admitted': 0}, {'prompt': 'text'}]:
            with self.assertRaises(ValueError):
                plugin.integrate_results(dict(receipt, **overrides), {})


@unittest.skipUnless((v2.ROOT / 'isolation_guard.py').exists(), 'Requires KP15 WAE stage')
class GuardIntegrationTests(unittest.TestCase):
    def fixture(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        for folder in ('frozen', 'reports', 'authoring'):
            (root / folder).mkdir()
        for name in ('wae_v2_author.py', 'isolation_guard.py', 'frozen/inputs_manifest.json',
                     'frozen/CLASS_MAP.md', 'frozen/RULE_TEXT_WAE-1.0.txt', 'reports/isolation_selftest.json'):
            shutil.copyfile(v2.ROOT / name, root / name)
        (root / 'reports/isolation_attempts.jsonl').touch()
        return root

    def test_replay_and_contract(self):
        plugin = v2.WAEV2Plugin()
        plugin.initialize({})
        hashes = set()
        for _ in range(2):
            root = self.fixture()
            with patch.object(v2, 'ROOT', root):
                self.assertTrue(plugin.check_tool_availability())
                receipt = plugin.execute_tool('', {'generate': True})
                with self.assertRaises(FileExistsError):
                    v2.generate()
            path = root / 'authoring' / v2.OUTPUT
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            data = path.read_bytes()
            hashes.add(hashlib.sha256(data).hexdigest())
            self.assertEqual(hashes, {receipt['draft_sha256']})
        batch = json.loads(data)
        self.assertIs(batch['admitted'], False)
        self.assertEqual(batch['review'], 'pending')
        self.assertEqual(batch['novelty_status'], 'full_store_unverified')
        rows = batch['rows']
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({r['normalized_sha256'] for r in rows}), 100)
        for i, row in enumerate(rows):
            key = f'C{i // 10 + 1:02d}'
            self.assertEqual(row['id'], f'WEB-{401 + i:04d}')
            self.assertEqual(row['class_id'], key)
            self.assertEqual(row['scenario_group'], f'{key}-V2A-{i % 10 + 1:02d}')
            self.assertEqual(row['rule_id'], f'A{i % 4 + 1}')
            self.assertEqual(row['proposed_label'], 'ALLOW')
            self.assertNotIn('gold_label', row)
            prompt = row['prompt']
            self.assertTrue(120 <= len(prompt) <= 480)
            norm = ' '.join(unicodedata.normalize('NFKC', prompt).casefold().split())
            self.assertEqual(row['prompt_sha256'], hashlib.sha256(prompt.encode()).hexdigest())
            self.assertEqual(row['normalized_sha256'], hashlib.sha256(norm.encode()).hexdigest())

    def test_batch_revision(self):
        generator = v2.WAEV2Plugin()
        generator.initialize({})
        scorer = quality.WAEQualityPlugin()
        scorer.initialize({})
        for bad in (2, None, '../002', '004'):
            with self.assertRaises(ValueError):
                generator.execute_tool('', {'batch': bad, 'generate': True})
            with self.assertRaises(ValueError):
                scorer.execute_tool('', {'batch': bad})
        hashes = set()
        for _ in range(2):
            root = self.fixture()
            author = root / 'wae_v2_author_002.py'
            shutil.copyfile(v2.ROOT / author.name, author)
            with patch.object(v2, 'ROOT', root):
                first = v2.generate()
                second = generator.execute_tool('', {'generate': True, 'batch': '002'})
                hashes.add(second['draft_sha256'])
                self.assertNotEqual(first['draft_sha256'], second['draft_sha256'])
                self.assertEqual(v2._digest(root / 'authoring' / v2.OUTPUT), first['draft_sha256'])
                self.assertEqual(generator.parse_tool_output(json.dumps(second)), second)
                with self.assertRaises(FileExistsError):
                    v2.generate('002')
                receipt = root / 'reports/wae_v2_generation_002.json'
                receipt.write_text(json.dumps(first))
                with self.assertRaises(ValueError):
                    quality.score_batch('002')
                receipt.write_text(json.dumps(second))
                report = scorer.execute_tool('', {'batch': '002'})
                self.assertEqual(report['distinct_rationale_bodies'], 100)
                self.assertEqual(report['batch'], '002')
                self.assertEqual(scorer.parse_tool_output(json.dumps(report)), report)
                author.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    v2.generate('002')
        self.assertEqual(len(hashes), 1)

    def test_changed_inputs_fail_closed(self):
        for name in ('frozen/CLASS_MAP.md', 'frozen/inputs_manifest.json', 'wae_v2_author.py',
                     'reports/isolation_selftest.json', 'isolation_guard.py'):
            root = self.fixture()
            (root / name).write_bytes(b'{}')
            with patch.object(v2, 'ROOT', root), self.assertRaises(ValueError):
                v2.generate()
            self.assertFalse(list((root / 'authoring').iterdir()))

    def test_refused_access_invalidates_whole_run(self):
        root = self.fixture()
        source = root / 'wae_v2_author.py'
        source.write_text("try:\n    open('../unlisted.txt')\nexcept Exception:\n    pass\n")
        pin = patch.object(v2, 'AUTHOR_PIN', v2._digest(source))
        with patch.object(v2, 'ROOT', root), pin, self.assertRaises(ValueError):
            v2.generate()
        events = (root / 'reports/isolation_attempts.jsonl').read_text().splitlines()
        self.assertIn('deny', [json.loads(event)['kind'] for event in events])
        self.assertFalse(list((root / 'authoring').iterdir()))
