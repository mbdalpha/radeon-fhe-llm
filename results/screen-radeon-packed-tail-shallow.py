"""Screen comparison depth after the trained vocabulary prefix."""

import argparse
import json
from math import comb
from pathlib import Path
import runpy
import struct

import numpy as np
from numpy.polynomial.chebyshev import chebval

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('scores', type=Path)
cli.add_argument('--head', type=Path, required=True)
args = cli.parse_args()

root = Path(__file__).resolve().parent
replay = runpy.run_path(str(root / 'replay-radeon-packed-tail.py'))
polynomials = runpy.run_path(str(root / 'screen-radeon-hierarchical-selector.py'))
width, vocabulary, candidates = 1024, 50277, 32
with open(args.head, 'rb') as head:
    assert struct.unpack('<4sII', head.read(12)) == (b'RCH1', width, vocabulary)
embedding = np.memmap(args.head, dtype='<f4', mode='r', offset=12 + 4 * width, shape=(vocabulary, width))


def boost(degree):
    out = np.zeros(degree + 1)
    for k in range(1, degree + 1, 2):
        wave = k if k % 4 == 1 else -k
        out[k] = (4 / np.pi) * (1 - k / (degree + 1)) / wave
    return out


def polish(values, degree):
    if degree == 15:
        return chebval(values, polynomials['POLISH'])
    # Odd monotone integral of (1-x*x)^m, normalized at x=1.
    m = (degree - 1) // 2
    powers = np.zeros(degree + 1)
    for k in range(m + 1):
        powers[2*k+1] = (-1)**k * comb(m, k) / (2*k + 1)
    return np.polynomial.polynomial.polyval(values, powers) / sum(powers)


def load(split, rows):
    cases = []
    for original in rows:
        winner = original.argmax()
        for stress in (0., 6e-6):
            scores = original.astype(float) + stress
            scores[winner] -= 2 * stress
            assert scores.argmax() == winner
            values, prefix = replay['prefix'](scores, polynomials, candidates)
            assert values.argmax() == winner % candidates
            prefix = prefix[:vocabulary]
            # Exact L1 for a positive winner weight and other near-zero weights.
            mass = np.sum(abs(prefix[:vocabulary // candidates * candidates].reshape(-1, candidates)), axis=0)
            tail = prefix[len(prefix) // candidates * candidates:]
            mass[:len(tail)] += abs(tail)
            mass[winner % candidates] -= abs(prefix[winner])
            tied = np.stack([np.einsum('t,tv->v', prefix[c::candidates], embedding[c::candidates], dtype=float)
                            for c in range(candidates)])
            diff = values[:, None] - values[None, :]
            cases.append((split, diff, tied, embedding[winner].astype(float), mass, prefix[winner], winner % candidates))
    return cases


with np.load(args.scores, allow_pickle=False) as archive:
    cases = load('calibration', archive['calibration']) + load('heldout', archive['heldout'])
splits, diffs, heads, targets, mass, winner_weights, winners = (np.asarray(items) for items in zip(*cases, strict=True))
rows = np.arange(len(cases))


def summarize(masks):
    l1 = np.einsum('tc,tc->t', abs(masks), mass) + abs(masks[rows, winners] * winner_weights - 1)
    error = np.max(abs(np.einsum('tc,tcv->tv', masks, heads) - targets), axis=1)
    winners_ok = masks.argmax(axis=1) == winners
    passes = (l1 < 2e-4) & (error < 2e-6) & winners_ok
    output = {}
    for name in ('calibration', 'heldout'):
        subset = splits == name
        output[name] = {'passed': int(sum(passes[subset])), 'cases': int(sum(subset)),
                        'max_l1': float(max(l1[subset])), 'max_embedding_error': float(max(error[subset])),
                        'winners': int(sum(winners_ok[subset]))}
    return output


def record(output, configuration, a, required_second_depth):
    entry_level = 13 - required_second_depth
    output.append({'configuration': configuration, 'modeled_levels_after_second_refresh': entry_level,
                   'fits_two_refresh_and_three_output_levels': entry_level >= 3,
                   **summarize(a)})


output = []
choices = [(31, 31), (31, 63), (63, 31), (63, 63), (31, 127), (127, 31), (63, 127), (127, 63)]
for gain in (64, 128, 192, 224, 256, 288, 320, 336, 352):
    x = diffs * gain
    if np.max(abs(x)) > 1:
        continue
    x[:, np.arange(candidates), np.arange(candidates)] = -0.75
    for ds in choices:
        boosted = chebval(chebval(x, boost(ds[0])), boost(ds[1]))
        for degree in (7, 15, 31):
            losses = (1 + polish(boosted, degree)) / 2
            for power in (1, 2):
                packed = np.prod(1 - losses**power, axis=1)
                for name, strength, mask in (
                    ('none', 0, packed), ('square', 1, packed**2),
                    ('normalize', 1, packed * (2 - packed.sum(axis=1, keepdims=True))),
                    ('smoothstep', 2, packed**2 * (3 - 2*packed)),
                ):
                    depth = degree.bit_length() + power - 1 + 5 + strength
                    record(output, {'gain': gain, 'boost_degrees': ds, 'polish_degree': degree,
                                    'loss_power': power, 'mask_finish': name}, mask, depth)
# Existing configuration starts with a projected zero loss on the diagonal.
loss = replay['polynomial'](diffs * 64, 2, 2, polynomials)
loss[:, np.arange(candidates), np.arange(candidates)] = 0
baseline = np.prod(1 - loss**2, axis=1)
print(json.dumps({'scope': 'Float64 replay after the actual polynomial prefix, full tied embedding and full mask L1. Short schedules assume two refreshes restoring level 13 and a final mask merge that can accept level three.',
                  'baseline': summarize(baseline**2 * (3 - 2*baseline)), 'arms': output}, indent=2))
