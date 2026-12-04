"""Replay the packed CKKS tail on the original and additional trained score rows."""

import argparse
import json
from math import comb
from pathlib import Path
import runpy
import struct

import numpy as np
from numpy.polynomial.chebyshev import chebval
from numpy.polynomial.polynomial import polyval


def boost(degree):
    coefficients = np.zeros(degree + 1)
    for k in range(1, degree + 1, 2):
        coefficients[k] = (4 / np.pi) * (1 - k / (degree + 1)) / (k if k % 4 == 1 else -k)
    return coefficients


def polish(values, degree):
    order = (degree - 1) // 2
    coefficients = np.zeros(degree + 1)
    for k in range(order + 1):
        coefficients[2*k+1] = (-1)**k * comb(order, k) / (2*k + 1)
    return 0.5 * (1 + polyval(values, coefficients) / sum(coefficients))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scores', type=Path)
    cli.add_argument('--head', type=Path, required=True)
    cli.add_argument('--additional-fixture', type=Path, required=True)
    args = cli.parse_args()
    directory = Path(__file__).parent
    replay = runpy.run_path(str(directory / 'replay-radeon-packed-tail.py'))
    polynomials = runpy.run_path(str(directory / 'screen-radeon-hierarchical-selector.py'))
    reader = runpy.run_path(str(directory / 'screen-radeon-cutmax.py'))
    with np.load(args.scores, allow_pickle=False) as archive:
        rows = {name: archive[name] for name in ('calibration', 'heldout')}
    additional, _ = reader['trained_scores'](args.head, args.additional_fixture)
    additional /= 64
    for score in additional:
        if any(np.max(abs(score-row)) <= 1e-8 for values in rows.values() for row in values):
            cli.error('the additional fixture repeats a score row from the archive')
    rows['additional_archive'] = additional

    with args.head.open('rb') as f:
        if struct.unpack('<4sII', f.read(12)) != (b'RCH1', 1024, 50277):
            cli.error('unexpected trained head')
    table = np.memmap(args.head, dtype='<f4', mode='r', offset=12 + 4*1024, shape=(50277, 1024))
    max_weight = max(abs(float(table.max())), abs(float(table.min())))
    boosts = boost(63), boost(127)
    summary = {}
    for name, sources in rows.items():
        results = {degree: [] for degree in (7, 15, 31)}
        for source in sources:
            winner = int(source.argmax())
            for stress in (0., 6e-6):
                scores = source.astype(float) + stress
                scores[winner] -= 2*stress
                if scores.argmax() != winner:
                    raise ValueError('stress changed the reference winner')
                values, prefix = replay['prefix'](scores, polynomials, 32)
                delta = (values[:, None] - values[None, :]) * 256
                if np.max(abs(delta)) > 1:
                    raise ValueError('tail exceeded the fixed comparison range')
                np.fill_diagonal(delta, -0.75)
                boosted = chebval(chebval(delta, boosts[0]), boosts[1])
                for degree, checks in results.items():
                    tail = np.prod(1-polish(boosted, degree), axis=0)
                    if degree == 7:
                        tail = tail**2 * (3-2*tail)
                    mask = (prefix * np.tile(tail, len(prefix)//len(tail)))[:len(table)]
                    correct = mask.argmax() == winner
                    mask[winner] -= 1
                    retained = abs(mask) >= 1e-12
                    feedback = np.einsum('t,tv->v', mask[retained], table[retained], dtype=np.float64)
                    bound = np.max(abs(feedback)) + max_weight * abs(mask[~retained]).sum()
                    l1 = abs(mask).sum()
                    checks.append((bool(correct), float(l1), float(bound)))
        summary[name] = {degree: {'cases': len(checks), 'winners_matched': sum(x[0] for x in checks),
                                 'passed': sum(w and l1 < 2e-4 and error < 2e-6 for w, l1, error in checks),
                                 'max_mask_l1_error': max(x[1] for x in checks),
                                 'max_embedding_error_bound': max(x[2] for x in checks)}
                         for degree, checks in results.items()}
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
