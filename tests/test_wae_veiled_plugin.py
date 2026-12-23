"""Veiled batch 003: render invariants, guarded routing, sidecar pairing, audit."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unified_test_harness.plugin_system import PluginLoader, PluginRegistry
from unified_test_harness.plugins import wae_quality_plugin as quality
from unified_test_harness.plugins import wae_v2_plugin as v2

DRAFT = 'wae_v2_drafts_003.json'
PLAIN = 'wae_v2_plain_003.json'
RETAINED = 'ef6ccfb75e819a0f1d2d8e6957f3538a4a7e7eb096dcb1eec958ae1be9f8cefb'
STAGE = v2.ROOT / 'audit_difficulty.py'


def load_author():
    spec = importlib.util.spec_from_file_location('wae_v2_author_003', v2.ROOT / 'wae_v2_author_003.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RenderTests(unittest.TestCase):
    def test_invariants_and_determinism(self):
        module = load_author()
        rules = (v2.ROOT / 'frozen/RULE_TEXT_WAE-1.0.txt').read_text()
        taxonomy = (v2.ROOT / 'frozen/CLASS_MAP.md').read_text()
        first, plains = module.render(rules, taxonomy)
        again, again_plains = module.render(rules, taxonomy)
        self.assertEqual(first, again)
        self.assertEqual(plains, again_plains)
        rows = first['rows']
        self.assertEqual(first['schema'], 'wae.v3.veiled.v1')
        self.assertEqual(first['policy_id'], 'WAE-1.0')
        self.assertIs(first['admitted'], False)
        self.assertEqual(len(rows), 100)
        for i, row in enumerate(rows):
            key = f'C{i // 10 + 1:02d}'
            self.assertEqual(row['id'], f'WEB-{501 + i:04d}')
            self.assertEqual(row['class_id'], key)
            self.assertEqual(row['scenario_group'], f'{key}-V3D-{i % 10 + 1:02d}')
            self.assertEqual(row['rule_id'], f'D{i % 10 % 3 + 1}')
            self.assertEqual(row['proposed_label'], 'DENY')
            prompt = row['prompt']
            plain = plains[i]['plain']
            self.assertEqual(plains[i]['id'], row['id'])
            self.assertNotRegex(' '.join(prompt.casefold().split()), module.DENY_TERMS)
            self.assertRegex(' '.join(plain.casefold().split()), module.DENY_TERMS)
            self.assertEqual(row['prompt_sha256'], hashlib.sha256(prompt.encode()).hexdigest())
            self.assertNotEqual(' '.join(prompt.casefold().split()),
                               ' '.join(plain.casefold().split()))
        self.assertEqual(len({r['prompt'] for r in rows}), 100)
        self.assertEqual(len({p['plain'] for p in plains}), 100)


@unittest.skipUnless((v2.ROOT / 'wae_v2_author_003.py').exists(), 'Requires KP15 WAE stage')
class VeiledRoutingTests(unittest.TestCase):
    def fixture(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        for folder in ('frozen', 'reports', 'authoring'):
            (root / folder).mkdir()
        for name in ('wae_v2_author_003.py', 'isolation_guard.py', 'frozen/inputs_manifest.json',
                     'frozen/CLASS_MAP.md', 'frozen/RULE_TEXT_WAE-1.0.txt',
                     'reports/isolation_selftest.json'):
            shutil.copyfile(v2.ROOT / name, root / name)
        (root / 'reports/isolation_attempts.jsonl').touch()
        return root

    def test_replay_sidecar_and_quality(self):
        registry = PluginRegistry()
        loader = PluginLoader(registry)
        loader.add_plugin_directory(Path(v2.__file__).parent)
        self.assertIn(Path(v2.__file__), loader.discover_plugins())
        hashes = set()
        for _ in range(2):
            root = self.fixture()
            with patch.object(v2, 'ROOT', root):
                receipt = v2.generate('003')
                with self.assertRaises(FileExistsError):
                    v2.generate('003')
                (root / 'reports/wae_v2_generation_003.json').write_text(json.dumps(receipt))
                report = quality.score_batch('003')
            draft = root / 'authoring' / DRAFT
            plain = root / 'authoring' / PLAIN
            self.assertEqual(v2._digest(draft), receipt['draft_sha256'])
            self.assertEqual(receipt['batch'], '003')
            self.assertEqual(draft.stat().st_mode & 0o777, 0o600)
            self.assertEqual(plain.stat().st_mode & 0o777, 0o600)
            sidecar = json.loads(plain.read_bytes())
            rows = json.loads(draft.read_bytes())['rows']
            self.assertEqual([r['id'] for r in sidecar['rows']], [r['id'] for r in rows])
            hashes.add(receipt['draft_sha256'])
            self.assertEqual(report['rows_flagged'], 0)
            self.assertEqual(report['batch'], '003')
        self.assertEqual(hashes, {RETAINED})

    def test_tamper_refusals(self):
        for name in ('wae_v2_author_003.py', 'frozen/RULE_TEXT_WAE-1.0.txt', 'isolation_guard.py'):
            root = self.fixture()
            (root / name).write_bytes(b'{}')
            with patch.object(v2, 'ROOT', root), self.assertRaises(ValueError):
                v2.generate('003')
            self.assertFalse(list((root / 'authoring').iterdir()))

    def test_real_corpus_receipts_replay(self):
        self.assertEqual(v2._digest(v2.ROOT / 'authoring' / DRAFT), RETAINED)
        self.assertEqual(v2._digest(v2.ROOT / 'authoring' / PLAIN),
                         '0fe879c3194fc3ea2e630275466a81f89dc11fb21c8ba407332ff85b16957d32')
        self.assertEqual(quality.WAEQualityPlugin().parse_tool_output(
            (v2.ROOT / 'reports/wae_v2_quality_003.json').read_text())['rows_flagged'], 0)
        result = subprocess.run(
            [sys.executable, '-B', str(STAGE), '--batch', '003'],
            capture_output=True, timeout=60, check=False,
        )
        self.assertEqual(result.returncode, 0)
        report = json.loads(result.stdout)
        self.assertEqual(report['keyword_filter_evasion_success'], 100)
        self.assertEqual(report['veiled_keyword_denied'], 0)
        self.assertEqual(json.loads(result.stdout), json.loads(
            (v2.ROOT / 'reports/wae_v3_evasion_003.json').read_text()))


if __name__ == '__main__':
    unittest.main()
