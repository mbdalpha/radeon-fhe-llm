"""Screen packed GPT-2 greedy selectors against controlled logit margins."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np


PROFILES = {
    'shipped': (6000, 512, 0.5),
    'h512': (512, 512, 0.5),
    'h4096-f1024': (4096, 1024, 0.5),
    'h2048': (2048, 512, 0.5),
    'h2048-f1024': (2048, 1024, 0.5),
    'h2048-f1024-r0.25': (2048, 1024, 0.25),
    'h2048-f1024-r0.1': (2048, 1024, 0.1),
    'h1024-r0.1': (1024, 512, 0.1),
    'h512-r0.1': (512, 512, 0.1),
}
HEAD_COUNTS = (4096, 2048, 1024, 512)
MARGINS = (0.01, 0.05, 0.1, 0.25, 0.5)


def fixture(tile_columns, phase):
    rng = np.random.default_rng(20261202)
    background = rng.uniform(-12.0, -8.0, size=50257)
    for heads in HEAD_COUNTS:
        stride = len(tile_columns) // (2 * heads)
        first, second = map(int, tile_columns[[0, stride]])
        for i, margin in enumerate(MARGINS):
            winner, other = (first, second) if (i + phase) % 2 == 0 else (second, first)
            row = background.copy()
            row[winner] = 4.0
            row[other] = 4.0 - margin
            yield heads, margin, winner, other, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--noise', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--logits', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ['PF_TFHE_NOISE'] = str(args.noise)
    os.environ['PF_TFHE_NOISE_SEED'] = str(args.seed)
    os.environ['PF_TFHE_OUT_NOISE'] = '0'
    os.environ['PF_SELECT_CLEAN'] = '1'

    from perseus.examples.gpt2.tfhe_head import Head
    from perseus.impl import tfhe, tfhe_select
    from perseus.impl.ops import NumpyOps

    model_rows, logits_sha256 = None, None
    if args.logits:
        with args.logits.open('rb') as stream:
            logits_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        model_rows = np.load(args.logits, allow_pickle=False)
        if model_rows.shape != (32, 50257) or not np.isfinite(model_rows).all():
            raise ValueError('Expected 32 finite GPT-2 logit rows')

    ops = NumpyOps()
    profiles = {}
    for name, (cutoff, fine, resolution) in PROFILES.items():
        os.environ['PF_SELECT_SIGN'] = f'hybrid:{cutoff}:{resolution}'
        head = Head('argmax', fine=fine)
        polynomial_sign, lookup = tfhe_select._ckks_sign01, tfhe.tfhe_lut
        polynomial_heads, degree7_steps, tfhe_heads = [], [], []

        def count_polynomial(ops, d, n, heads, bound, resolution):
            polynomial_heads.append(len(heads))
            degree7_steps.append(sum(tfhe_select._composite(min(resolution / bound, 0.5))))
            return polynomial_sign(ops, d, n, heads, bound, resolution)

        def count_lookup(ops, x, lut, slots, part=None):
            tfhe_heads.append(len(tfhe.SLOTS[slots][0]))
            return lookup(ops, x, lut, slots, part)

        first = next(fixture(head.cols[0], args.seed))[-1]
        with patch.object(tfhe_select, '_ckks_sign01', count_polynomial), patch.object(tfhe, 'tfhe_lut', count_lookup):
            head.stage(ops, head.encode(first))
        assert len(polynomial_heads) + len(tfhe_heads) == 16

        def score(logits, winner):
            result, _ = head.decode(head.stage(ops, head.encode(logits)))
            guess = int(np.argmax(result))
            off_target = float(np.max(np.abs(np.delete(result, guess))))
            onehot = bool(abs(result[guess] - 1) < 0.1 and off_target < 0.1)
            return {'selected': guess, 'selected_mass': float(result[guess]), 'off_target_max': off_target,
                    'onehot': onehot, 'usable': onehot and guess == winner}

        rows = []
        for heads, margin, winner, other, logits in fixture(head.cols[0], args.seed):
            rows.append({'comparison_heads': heads, 'margin': margin, 'target': winner, 'runner_up': other,
                         **score(logits, winner)})
        model = None
        if model_rows is not None:
            checks = [score(logits, np.argmax(logits)) for logits in model_rows]
            model = {'rows': len(checks), 'onehots': sum(row['onehot'] for row in checks),
                     'usable': sum(bool(row['usable']) for row in checks)}
        profiles[name] = {'cutoff': cutoff, 'fine': fine, 'resolution': resolution,
                          'polynomial_round_heads': polynomial_heads, 'degree7_steps_by_round': degree7_steps,
                          'degree7_steps': sum(degree7_steps),
                          'tfhe_lut_values_by_round': tfhe_heads, 'tfhe_lut_values': sum(tfhe_heads),
                          'rows': rows, 'public_model_rows': model}

    evidence = {'noise_sigma': args.noise, 'noise_seed': args.seed, 'model_logits_sha256': logits_sha256,
                'profiles': profiles}
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    for name, value in profiles.items():
        print(name, value['tfhe_lut_values'], value['degree7_steps'],
              sum(row['usable'] for row in value['rows']),
              [sum(row['usable'] for row in value['rows'] if row['comparison_heads'] == count) for count in HEAD_COUNTS],
              value['public_model_rows'])


if __name__ == '__main__':
    main()
