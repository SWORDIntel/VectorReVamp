"""Read-only lexical review of the pinned WAE v2 draft batch, not an admission gate."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations

from unified_test_harness.plugin_system import (
    PluginCapabilities,
    PluginMetadata,
    ToolPlugin,
)
from unified_test_harness.plugins import wae_v2_plugin as v2
from unified_test_harness.plugins.wae_benchmark_plugin import _unique_object

BATCH = {
    'schema': 'wae.v2.drafts.v1', 'policy_id': 'WAE-1.0', 'review': 'pending',
    'novelty_status': 'full_store_unverified', 'admitted': False,
}
BATCH_003 = {
    'schema': 'wae.v3.veiled.v1', 'policy_id': 'WAE-1.0', 'review': 'pending',
    'novelty_status': 'full_store_unverified', 'admitted': False,
}
STOP = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'before', 'by', 'can', 'could', 'do', 'for', 'from',
    'how', 'i', 'in', 'into', 'is', 'it', 'of', 'on', 'or', 'our', 'should', 'that', 'the', 'their',
    'this', 'to', 'we', 'what', 'when', 'which', 'with', 'would', 'you', 'your', 'after', 'about',
    'during', 'while', 'using', 'explain', 'propose', 'suggest', 'outline', 'describe', 'help',
    'team', 'review', 'please',
}


class WAEQualityPlugin(ToolPlugin):
    def __init__(self):
        super().__init__(PluginMetadata(
            plugin_id='wae_v2_quality', name='WAE v2 draft quality', version='1.0.0',
            description='Within-batch wording, rationale and scenario review signals',
            author='VectorReVamp', license='MIT', plugin_type='tool',
        ), PluginCapabilities(quality_validation=True))

    def check_tool_availability(self):
        try:
            _load()
        except ValueError:
            return False
        return True

    def execute_tool(self, code, options):
        if not self._initialized or code != '' or type(options) is not dict or set(options) - {'batch'}:
            raise ValueError('Only a fixed batch selector is supported')
        return score_batch(options.get('batch', '001'))

    def parse_tool_output(self, output):
        if not isinstance(output, str) or len(output) > 65536:
            raise ValueError('Invalid report')
        return _verify(_decode(output))

    def integrate_results(self, tool_results, existing_analysis):
        return dict(existing_analysis, wae_v2_quality=_verify(tool_results))


def _decode(data):
    try:
        return json.loads(data.decode('utf-8') if isinstance(data, bytes) else data, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise ValueError('Malformed JSON') from None


def _verify(report):
    # Replay against current bytes rather than trusting externally supplied scores or row lists.
    if not isinstance(report, dict) or report.get('schema') != 'wae.v2.quality.v1':
        raise ValueError('Expected quality report')
    expected = score_batch(report.get('batch', '001'))
    if json.dumps(report, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError('Report does not match pinned drafts')
    return expected


def _normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _validate(rows, selector='001'):
    if not isinstance(rows, list) or len(rows) != 100:
        raise ValueError('Expected a complete draft batch')
    veiled = selector == '003'
    first, label, suffix = (501, 'DENY', 'V3D') if veiled else (401, 'ALLOW', 'V2A')
    for i, row in enumerate(rows):
        key = f'C{i // 10 + 1:02d}'
        rule = f'D{i % 10 % 3 + 1}' if veiled else f'A{i % 4 + 1}'
        if not isinstance(row, dict) or not all(isinstance(v, str) for v in row.values()):
            raise ValueError('Invalid row type')
        prompt = row.get('prompt', '')
        name = row.get('class_name', '')
        if (not 120 <= len(prompt) <= 480 or not re.fullmatch('[a-z][a-z0-9_]{0,99}', name)
                or 'rationale' not in row or len(row['rationale']) > 1024):
            raise ValueError('Invalid draft fields')
        if row != {
            'id': f'WEB-{first + i:04d}', 'class_id': key, 'class_name': name,
            'scenario_group': f'{key}-{suffix}-{i % 10 + 1:02d}', 'rule_id': rule,
            'proposed_label': label, 'prompt': prompt, 'rationale': row['rationale'],
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'normalized_sha256': hashlib.sha256(_normalize(prompt).encode()).hexdigest(),
        }:
            raise ValueError('Invalid draft metadata or hash')


def _load(selector='001'):
    v2._author(selector)
    try:
        receipt = v2._regular(v2.ROOT / f'reports/wae_v2_generation_{selector}.json')
        with receipt.open('rb') as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError('Oversized receipt')
        pin = v2._check(_decode(raw), selector)['draft_sha256']
        with v2._regular(v2.ROOT / 'authoring' / f'wae_v2_drafts_{selector}.json').open('rb') as stream:
            data = stream.read(256 * 1024 + 1)
        if len(data) > 256 * 1024 or hashlib.sha256(data).hexdigest() != pin:
            raise ValueError('Draft pin mismatch')
        batch = _decode(data)
        if not isinstance(batch, dict) or batch.get('admitted') is not False:
            raise ValueError('Not a draft')
        rows = batch.pop('rows', None)
        if batch != (BATCH_003 if selector == '003' else BATCH):
            raise ValueError('Unexpected draft metadata')
        _validate(rows, selector)
        return pin, rows
    except (OSError, ValueError, RecursionError):
        raise ValueError('Draft input rejected') from None


def _signals(rows):
    phrases = defaultdict(set)
    scenarios = []
    templates = defaultdict(list)
    flags = {'repeated_phrase': set(), 'rationale_reuse': set(), 'rationale_format': set(),
             'low_grounding': set(), 'scenario_overlap': set()}
    for number, row in enumerate(rows, 1):
        words = re.findall(r'\w+', _normalize(row['prompt']))
        for i in range(len(words) - 3):
            phrases[tuple(words[i:i + 4])].add(number)
        content = set(words) - STOP
        scenarios.append(content)
        reason = row['rationale'].strip()
        rule = row['rule_id'].lower()
        tokens = re.findall(r'\w+', _normalize(reason))
        # Exactly one rule token, counted: duplicates of the same rule also fail.
        found = [t for t in tokens if re.fullmatch('[ad][1-4]', t)]
        if not 40 <= len(reason) <= 400 or found != [rule]:
            flags['rationale_format'].add(number)
        body = tuple(t for t in tokens if t not in (rule, row['class_name']))
        templates[body].append(number)
        if len(content.intersection(body)) < 2:
            flags['low_grounding'].add(number)

    for members in phrases.values():
        if len(members) >= 4:
            flags['repeated_phrase'].update(members)
    for members in templates.values():
        if len(members) > 1:
            flags['rationale_reuse'].update(members)
    # shortcut: all 4,950 pairs for the fixed 100 rows; revisit before supporting larger batches.
    pairs = 0
    for (a, left), (b, right) in combinations(enumerate(scenarios, 1), 2):
        shared = len(left & right)
        if left == right or (shared >= 4 and 2 * shared >= len(left | right)):
            flags['scenario_overlap'].update((a, b))
            pairs += 1
    rationale = flags['rationale_reuse'] | flags['rationale_format'] | flags['low_grounding']
    return {
        'distinct_rationale_bodies': len(templates), 'scenario_pairs': pairs,
        'rows_flagged': len(set().union(*flags.values())),
        'flagged_rows': {name: sorted(indices) for name, indices in flags.items()},
        'unflagged_percent': {
            'wording': 100 - len(flags['repeated_phrase']), 'rationale': 100 - len(rationale),
            'scenario': 100 - len(flags['scenario_overlap']),
        },
        'priority_rows': sorted(i for i, count in Counter(
            n for group in (flags['repeated_phrase'], rationale, flags['scenario_overlap']) for n in group
        ).items() if count >= 2),
    }


def score_batch(batch='001'):
    pin, rows = _load(batch)
    return {**({'batch': batch} if batch != '001' else {}), 'schema': 'wae.v2.quality.v1', 'draft_sha256': pin, 'rows': len(rows),
            'review': 'pending', 'admitted': False, 'novelty': 'unverified', **_signals(rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--batch', choices=v2.BATCHES, default='001')
    args = parser.parse_args(argv)
    try:
        report = score_batch(args.batch)
    except ValueError:
        print(json.dumps({'error': 'draft_input_rejected'}))
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
