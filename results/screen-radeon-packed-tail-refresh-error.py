"""Bound packed-tail feedback error from one perturbed refresh."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

import numpy as np


SLOTS = 32768
CANDIDATES = 32
VOCABULARY = 50277
WIDTH = 1024
MASK_TOLERANCE = 2e-4
FEEDBACK_TOLERANCE = 2e-6
REFRESH_ERRORS = (0., 5e-8, 1e-7, 5e-7, 1e-6, 3e-6, 7e-6, 1e-5, 2e-5, 5e-5, 1e-4, 3e-4, 1e-3)


def product_disk(values, noise):
    center = np.ones(values.shape[1:])
    radius = np.zeros_like(center)
    for value in values:
        radius = abs(value) * radius + noise * (abs(center) + radius)
        center *= value
    return center, radius


def finish(center, radius, method):
    if method == 'square':
        return center**2, 2 * abs(center) * radius + radius**2
    return (center**2 * (3 - 2 * center),
            6 * abs(center * (1 - center)) * radius + 3 * abs(1 - 2 * center) * radius**2 + 2 * radius**3)


def refresh_input(scores, polynomials, replay):
    final_scores, prefix = replay['prefix'](scores, polynomials, CANDIDATES)
    differences = (final_scores[:, None] - final_scores[None, :]) * 64.
    loss = replay['polynomial'](differences, 2, 2, polynomials)
    np.fill_diagonal(loss, 0.)
    factors = 1 - loss**2
    # Four row offsets remain distinct after the independent slot errors.
    # Group rows 0, 4, ... as well as shifts starting at rows 1, 2, and 3.
    partitions = [np.roll(factors, -phase, axis=0).reshape(8, 4, CANDIDATES).prod(axis=1)
                  for phase in range(4)]
    return np.stack(partitions, axis=1), prefix[:VOCABULARY]


def inspect_perturbations(values, noise, center, radius):
    # Check deterministic sampled points against the complex-disc bound.
    rng = np.random.default_rng(42)
    points = [np.prod(values + sign * noise, axis=0) for sign in (-1, 1)]
    directions = np.exp(2j * np.pi * rng.random((8, *values.shape)))
    points.extend(np.prod(values[None, :, :] + noise * directions, axis=1))
    for point in points:
        if np.any(abs(point - center) > radius + 1e-14):
            raise AssertionError('product escapes the computed radius')
    return points


def replay_case(scores, embedding, polynomials, replay):
    winner = int(scores.argmax())
    values, prefix = refresh_input(scores, polynomials, replay)
    columns = np.arange(VOCABULARY) % CANDIDATES
    folded_embedding = np.asarray([np.einsum('t,tv->v', prefix[column::CANDIDATES], embedding[column::CANDIDATES],
                                             dtype=np.float64) for column in range(CANDIDATES)])
    folded_absolute_embedding = np.asarray([np.einsum('t,tv->v', abs(prefix[column::CANDIDATES]),
                                                      abs(embedding[column::CANDIDATES]), dtype=np.float64)
                                           for column in range(CANDIDATES)])
    target = embedding[winner]
    result = []
    for noise in REFRESH_ERRORS:
        center, product_radius = product_disk(values, noise)
        points = inspect_perturbations(values, noise, center, product_radius)
        arms = {}
        for method in ('square', 'smoothstep'):
            centers, radii = finish(center, product_radius, method)
            if any(np.any(abs(finish(point, 0., method)[0] - centers) > radii + 1e-14) for point in points):
                raise AssertionError('terminal polynomial escapes the computed radius')
            mask = centers[0]
            mask_radius = np.max(abs(centers - mask) + radii, axis=0)
            mask_error = prefix * mask[columns]
            mask_error[winner] -= 1.
            mask_bound = np.sum(abs(mask_error) + abs(prefix) * mask_radius[columns])
            feedback = mask @ folded_embedding - target
            feedback_bound = np.max(abs(feedback) + mask_radius @ folded_absolute_embedding)
            lower = prefix[winner] * mask[winner % CANDIDATES] - abs(prefix[winner]) * mask_radius[winner % CANDIDATES]
            upper = prefix * mask[columns] + abs(prefix) * mask_radius[columns]
            upper[winner] = -np.inf
            passed = lower > upper.max() and mask_bound <= MASK_TOLERANCE and feedback_bound <= FEEDBACK_TOLERANCE
            arms[method] = {'passed': bool(passed), 'max_embedding_error': float(feedback_bound),
                            'mask_l1_error': float(mask_bound), 'winner_bound_positive': bool(lower > upper.max())}
        result.append({'refresh_slot_error': noise, **arms})
    return result


def aggregate(rows):
    outputs = []
    for grouped in zip(*rows, strict=True):
        row = {'refresh_slot_error': grouped[0]['refresh_slot_error']}
        for name in ('square', 'smoothstep'):
            arms = [item[name] for item in grouped]
            row[name] = {'cases': len(arms), 'passed': sum(arm['passed'] for arm in arms),
                         'winners_guaranteed': sum(arm['winner_bound_positive'] for arm in arms),
                         'max_embedding_error_bound': max(arm['max_embedding_error'] for arm in arms),
                         'max_mask_l1_error_bound': max(arm['mask_l1_error'] for arm in arms)}
        outputs.append(row)
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scores', type=Path)
    p.add_argument('--head', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    replay = runpy.run_path(str(root / 'replay-radeon-packed-tail.py'))
    polynomials = runpy.run_path(str(root / 'screen-radeon-hierarchical-selector.py'))
    with args.head.open('rb') as f:
        if struct.unpack('<4sII', f.read(12)) != (b'RCH1', WIDTH, VOCABULARY):
            p.error('unexpected trained head')
    embedding = np.memmap(args.head, dtype='<f4', mode='r', offset=12 + 4 * WIDTH, shape=(VOCABULARY, WIDTH))
    outputs = {}
    with np.load(args.scores, allow_pickle=False) as archive:
        for split in ('calibration', 'heldout'):
            cases = []
            for source in archive[split]:
                winner = source.argmax()
                for stress in (0., 6e-6):
                    scores = source.astype(np.float64) + stress
                    scores[winner] -= 2 * stress
                    if scores.argmax() != winner:
                        raise ValueError('stress changed the reference winner')
                    cases.append(replay_case(scores, embedding, polynomials, replay))
            outputs[split] = aggregate(cases)
    print(json.dumps({
        'scope': 'Float64 upper bound with arbitrary complex additive error in each slot at the last packed-tail refresh. The existing approximate prefix, other operations, and earlier refresh values are replayed without ciphertext noise. The input archives cover six calibration and four held-out rows, each replayed alone and with 6e-6 per-score stress. The calculation covers all four row partitions and checks ten deterministic complex perturbations per case and error budget.',
        'archive_sha256': sha256(args.scores.read_bytes()).hexdigest(),
        'feedback_maximum_absolute_error_limit': FEEDBACK_TOLERANCE,
        'mask_l1_limit': MASK_TOLERANCE,
        'last_refresh_row_partitions_checked': 4,
        'additional_modeled_levels_for_smoothstep': 1,
        'results': outputs,
    }, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
