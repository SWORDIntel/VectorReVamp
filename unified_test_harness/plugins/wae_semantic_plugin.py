"""Local, within-batch semantic diversity for the two WAE draft revisions."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path

from unified_test_harness.plugin_system import (
    PluginCapabilities,
    PluginMetadata,
    ToolPlugin,
)
from unified_test_harness.plugins import wae_quality_plugin as quality


class WAESemanticPlugin(ToolPlugin):
    def __init__(self):
        super().__init__(PluginMetadata(
            plugin_id='wae_v2_semantic', name='WAE draft semantic diversity', version='1.0.0',
            description='Within-batch cosine comparisons from pinned local weights',
            author='VectorReVamp', license='MIT', plugin_type='tool',
        ), PluginCapabilities(quality_validation=True))

    def check_tool_availability(self):
        try:
            return all(find_spec(m) for m in ('torch', 'transformers', 'safetensors', 'tokenizers')) and bool(
                _snapshot('minilm'))
        except (OSError, ValueError):
            return False

    def execute_tool(self, code, options):
        if not self._initialized or code != '' or type(options) is not dict or set(options) - {'encoder'}:
            raise ValueError('Only the local encoder selector is supported')
        return score(options.get('encoder', 'minilm'))

    def parse_tool_output(self, output):
        if not isinstance(output, str) or len(output) > 8192:
            raise ValueError('Invalid semantic output')
        return _verify(quality._decode(output))

    def integrate_results(self, tool_results, existing_analysis):
        report = _verify(tool_results)
        results = dict(existing_analysis.get('wae_v2_semantic', {}))
        results[report['encoder']] = report
        return dict(existing_analysis, wae_v2_semantic=results)


# Observed local snapshots, not attestations from the publisher.
ENCODERS = {
    'minilm': (
        'sentence-transformers/all-MiniLM-L6-v2', '1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
        '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db',
        '953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41',
        'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
    ),
    'bge': (
        'BAAI/bge-small-en-v1.5', '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a',
        '3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad',
        '094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750',
        'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66',
    ),
}


def _snapshot(encoder):
    model, revision, *pins = ENCODERS[encoder]
    root = Path.home() / '.cache/huggingface/hub' / ('models--' + model.replace('/', '--'))
    data = []
    for name, pin in zip(('model.safetensors', 'config.json', 'tokenizer.json'), pins):
        path = (root / 'snapshots' / revision / name).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 160 * 1024**2:
            raise ValueError('Unexpected cache file')
        with path.open('rb') as stream:
            raw = stream.read(160 * 1024**2 + 1)
        if hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError('Cache identity mismatch')
        data.append(raw)
    return data


def _tokens(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not 1 <= len(ids) <= 224:
        raise ValueError('Invalid content token count')
    return [tokenizer.token_to_id('[CLS]'), *ids, tokenizer.token_to_id('[SEP]')]


def _embed(encoder, prompts):
    import torch
    from safetensors.torch import load
    from tokenizers import Tokenizer
    from transformers import BertConfig, BertModel

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    weights, config, vocabulary = _snapshot(encoder)
    tokenizer = Tokenizer.from_buffer(vocabulary)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    tokens = [_tokens(tokenizer, prompt) for prompt in prompts]
    model = BertModel(BertConfig.from_dict(json.loads(config)), add_pooling_layer=False).float()
    state = load(weights)
    # The unused BERT pooler and static positions are not part of sentence pooling.
    for key in ('pooler.dense.weight', 'pooler.dense.bias', 'embeddings.position_ids'):
        state.pop(key, None)
    model.load_state_dict(state, strict=True)
    del state, weights
    model.eval()
    outputs = []
    with torch.inference_mode():
        # shortcut: eight prompts per forward; remeasure memory before raising the batch size.
        for start in range(0, len(tokens), 8):
            group = tokens[start:start + 8]
            width = max(map(len, group))
            ids = torch.tensor([item + [0] * (width - len(item)) for item in group])
            mask = torch.arange(width)[None, :] < torch.tensor(list(map(len, group)))[:, None]
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            if encoder == 'minilm':
                pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            else:
                pooled = hidden[:, 0]
            outputs.append(pooled)
        vectors = torch.cat(outputs)
        if vectors.shape != (len(prompts), 384) or vectors.dtype != torch.float32:
            raise ValueError('Unexpected encoder output')
        if not torch.isfinite(vectors).all() or (vectors.norm(dim=1) < 1e-8).any():
            raise ValueError('Invalid encoder output')
        vectors = torch.nn.functional.normalize(vectors, dim=1)
        return [(part @ part.T).clamp(-1, 1).tolist() for part in vectors.split(100)]


def _summary(matrix, encoder):
    n = len(matrix)
    if n < 2 or any(len(row) != n for row in matrix):
        raise ValueError('Invalid cosine matrix')
    pairs = []
    nearest = [-1.0] * n
    for i, j in combinations(range(n), 2):
        score = matrix[i][j]
        if not -1 <= score <= 1:
            raise ValueError('Invalid cosine')
        pairs.append((score, i + 1, j + 1))
        nearest[i] = max(nearest[i], score)
        nearest[j] = max(nearest[j], score)
    result = {
        'pairs': len(pairs), 'mean_nearest_cosine': round(math.fsum(nearest) / n, 6),
        'closest': [[i, j, round(s, 6)] for s, i, j in sorted(pairs, reverse=True)[:3]],
    }
    if encoder == 'minilm':
        result['review_pairs'] = sum(0.80 <= s < 0.86 for s, _, _ in pairs)
        result['reject_pairs'] = sum(s >= 0.86 for s, _, _ in pairs)
    return result


def _compute(encoder):
    drafts = [quality._load(batch) for batch in ('001', '002')]
    matrices = _embed(encoder, [row['prompt'] for _, rows in drafts for row in rows])
    if len(matrices) != 2 or any(len(matrix) != 100 for matrix in matrices):
        raise ValueError('Incomplete embedding batch')
    name, revision, weights, _, _ = ENCODERS[encoder]
    result = {'schema': 'wae.semantic.v1', 'encoder': encoder, 'model': name, 'revision': revision,
              'weights_sha256': weights, 'device': 'cpu', 'dtype': 'float32', 'admitted': False,
              'novelty': 'unverified', 'scope': 'within_batch_prompts'}
    for i, batch in enumerate(('001', '002')):
        result[batch] = {'draft_sha256': drafts[i][0], **_summary(matrices[i], encoder)}
    return result


def score(encoder='minilm'):
    if type(encoder) is not str or encoder not in ENCODERS:
        raise ValueError('Unknown encoder')
    # Keep optional imports, offline flags and thread settings out of the shared VRV process.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    try:
        child = subprocess.run(
            [sys.executable, '-B', '-c',
             ('from unified_test_harness.plugins.wae_semantic_plugin import _compute; '
              'import sys,json;print(json.dumps(_compute(sys.argv[1]),allow_nan=False))'), encoder],
            env=env, cwd=Path(__file__).resolve().parents[2], stdin=subprocess.DEVNULL,
            capture_output=True, timeout=120, check=True,
        )
        return quality._decode(child.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ValueError('Local semantic scoring unavailable') from None


def _verify(value):
    if not isinstance(value, dict) or value.get('schema') != 'wae.semantic.v1':
        raise ValueError('Invalid semantic report')
    expected = score(value.get('encoder'))
    if json.dumps(value, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError('Semantic report does not match replay')
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--encoder', choices=ENCODERS, default='minilm')
    args = parser.parse_args(argv)
    try:
        result = score(args.encoder)
    except ValueError:
        print(json.dumps({'error': 'semantic_scoring_unavailable'}))
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
