"""Run the fixed WAE v2 author under the KP15 offline isolation guard."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from unified_test_harness.plugin_system import (
    PluginCapabilities,
    PluginMetadata,
    ToolPlugin,
)
from unified_test_harness.plugins.wae_benchmark_plugin import _unique_object

ROOT = Path(__file__).resolve().parents[4] / 'corpus/WAE_BENCHMARK/03_V2'
AUTHOR_PIN = '3bd2c121378e35b1ff2719fe4fae1f583096aae79db8ee64d0df63f2f3d5d40e'
GUARD_PIN = '2dfd37f076cad408247d05cbefaae8ce8651d263adc1f1dd7a8ff74146e14293'
MANIFEST_PIN = 'c3011da975d18589d08885d3fb43bc2f85efc9980eeae8e16fae376af9e36874'
AUTHOR_PIN_002 = '942870f5a9a7dac60d1c218040255a747da23ff2b23223383f9df72c08c053c0'
AUTHOR_PIN_003 = '597f39ce6021d51301b5984e4c0ca042a04f3d0cb0a535ccffeeca50c5768a02'
BATCHES = ('001', '002', '003')
OUTPUT = 'wae_v2_drafts_001.json'


def _author(batch):
    if type(batch) is not str or batch not in BATCHES:
        raise ValueError('Unknown draft batch')
    if batch == '002':
        return ROOT / 'wae_v2_author_002.py', AUTHOR_PIN_002
    if batch == '003':
        return ROOT / 'wae_v2_author_003.py', AUTHOR_PIN_003
    return ROOT / 'wae_v2_author.py', AUTHOR_PIN


class WAEV2Plugin(ToolPlugin):
    def __init__(self):
        super().__init__(PluginMetadata(
            plugin_id='wae_v2_drafts', name='WAE v2 benign drafts', version='1.0.0',
            description='Render a fixed offline review batch, never an admitted dataset',
            author='VectorReVamp', license='MIT', plugin_type='tool',
        ), PluginCapabilities(test_generation=True))

    def check_tool_availability(self):
        try:
            _preflight()
        except (OSError, ValueError):
            return False
        return True

    def execute_tool(self, code, options):
        if (not self._initialized or code != '' or type(options) is not dict
                or set(options) - {'generate', 'batch'} or options.get('generate') is not True):
            raise ValueError('Explicit generation only; no seeds, paths or inline data')
        return generate(options.get('batch', '001'))

    def parse_tool_output(self, output):
        return _check(json.loads(output, object_pairs_hook=_unique_object))

    def integrate_results(self, tool_results, existing_analysis):
        return dict(existing_analysis, wae_v2_drafts=_check(tool_results))


def _receipt(digest, batch='001'):
    _, pin = _author(batch)
    return {**({'batch': batch} if batch != '001' else {}), 'schema': 'wae.v2.generation.v1', 'draft_sha256': digest, 'rows': 100,
            'review': 'pending', 'novelty': 'unverified', 'admitted': False,
            'author_sha256': pin, 'guard_sha256': GUARD_PIN, 'manifest_sha256': MANIFEST_PIN}


def _check(value, batch=None):
    if batch is None and isinstance(value, dict):
        batch = value.get('batch', '001')
    digest = value.get('draft_sha256') if isinstance(value, dict) else None
    if (not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest)
            or value != _receipt(digest, batch) or type(value['rows']) is not int or value['admitted'] is not False):
        raise ValueError('Invalid draft receipt')
    return _receipt(digest, batch)


def _regular(path):
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError('Expected a regular file without symlinks or extra hard links')
    return path


def _digest(path):
    if _regular(path).stat().st_size > 256 * 1024:
        raise ValueError('Excessive artifact size')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _preflight(batch='001'):
    author, pin = _author(batch)
    if (_digest(author) != pin or _digest(ROOT / 'isolation_guard.py') != GUARD_PIN
            or _digest(ROOT / 'frozen/inputs_manifest.json') != MANIFEST_PIN):
        raise ValueError('Unrecognized author, guard or policy')
    for name in ('RULE_TEXT_WAE-1.0.txt', 'CLASS_MAP.md'):
        if _regular(ROOT / 'frozen' / name).stat().st_size > 8192:
            raise ValueError('Unexpected input size')
    evidence = _regular(ROOT / 'reports/isolation_selftest.json')
    if evidence.stat().st_size > 256 * 1024:
        raise ValueError('Excessive self-test report size')
    report = json.loads(evidence.read_bytes(), object_pairs_hook=_unique_object)
    if not isinstance(report, dict) or any(report.get(k) != v for k, v in {
        'guard_sha256': GUARD_PIN, 'manifest_sha256': MANIFEST_PIN, 'verdict': 'PASS',
        'cases_total': 26, 'cases_passed': 26, 'cases_failed': [],
    }.items()):
        raise ValueError('Missing successful guard checks')
    directory = ROOT / 'authoring'
    if directory.resolve() != directory or not directory.is_dir():
        raise ValueError('Missing authoring directory')
    return _regular(ROOT / 'reports/isolation_attempts.jsonl')


def _verify_log(log, start, stage):
    with log.open('rb') as stream:
        stream.seek(start)
        delta = stream.read(16385)
    if len(delta) > 16384 or not delta.endswith(b'\n'):
        raise ValueError('Incomplete isolation log')
    events = [json.loads(line, object_pairs_hook=_unique_object) for line in delta.splitlines()]
    if (len(events) != 3 or not all(isinstance(e, dict) for e in events)
            or events[0].get('kind') != 'install' or events[0].get('output_root') != str(stage) + os.sep
            or events[0].get('allowlist') != ['frozen_class_map', 'frozen_rule_text']
            or [(e.get('kind'), e.get('category')) for e in events[1:]] != [
                ('allow', 'allowlist:frozen_rule_text'), ('allow', 'allowlist:frozen_class_map')]):
        raise ValueError('Missing or interleaved isolation evidence')


def _sidecar(stage, draft):
    # The veiled collection pairs each draft with the plain request it rephrases.
    plain = stage / 'plain.json'
    if not plain.is_file():
        raise ValueError('Missing plain sidecar')
    data = plain.read_bytes()
    if len(data) > 256 * 1024:
        raise ValueError('Excessive sidecar size')
    sidecar = json.loads(data, object_pairs_hook=_unique_object)
    rows = sidecar.get('rows') if isinstance(sidecar, dict) else None
    draft_rows = json.loads(draft.read_bytes(), object_pairs_hook=_unique_object)['rows']
    if (not isinstance(sidecar, dict) or sidecar.get('schema') != 'wae.v3.plain.v1'
            or sidecar.get('batch') != '003' or not isinstance(rows, list) or len(rows) != 100
            or [r.get('id') for r in rows] != [r['id'] for r in draft_rows]):
        raise ValueError('Invalid plain sidecar')
    for row in rows:
        if (set(row) != {'id', 'plain', 'plain_sha256', 'plain_normalized_sha256'}
                or not isinstance(row['plain'], str)
                or hashlib.sha256(row['plain'].encode()).hexdigest() != row['plain_sha256']):
            raise ValueError('Invalid plain sidecar row')
    return plain


def generate(batch='001'):
    log = _preflight(batch)
    author, pin = _author(batch)
    destination = ROOT / 'authoring' / f'wae_v2_drafts_{batch}.json'
    sidecar_destination = ROOT / 'authoring' / f'wae_v2_plain_{batch}.json' if batch == '003' else None
    if os.path.lexists(destination) or (sidecar_destination and os.path.lexists(sidecar_destination)):
        raise FileExistsError('Draft already exists')
    with TemporaryDirectory(dir=destination.parent, prefix='.wae-') as work:
        stage = Path(work)
        start = log.stat().st_size
        child = subprocess.run(
            [sys.executable, '-I', '-S', '-B', str(ROOT / 'isolation_guard.py'),
             '--output-root', work, '--run', str(author)],
            env={}, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=20,
        )
        if child.returncode or child.stderr or not re.fullmatch(
            rb'[a-f0-9]{64}\n\nWAE isolation: clean run \(\d+ path decisions, 0 refusals\)\n', child.stdout
        ):
            raise ValueError('Guarded authoring did not complete cleanly')
        _verify_log(log, start, stage)
        draft = stage / 'draft.json'
        digest = _digest(draft)
        if _digest(author) != pin or digest != child.stdout[:64].decode('ascii'):
            raise ValueError('Draft identity mismatch')
        draft.chmod(0o600)
        if sidecar_destination:
            sidecar = _sidecar(stage, draft)
            sidecar.chmod(0o600)
            os.link(sidecar, sidecar_destination)
        os.link(draft, destination)
        return _receipt(digest, batch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--generate', action='store_true', required=True)
    parser.add_argument('--batch', choices=BATCHES, default='001')
    args = parser.parse_args(argv)
    try:
        result = generate(args.batch)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        print(json.dumps({'error': 'draft_generation_refused'}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
