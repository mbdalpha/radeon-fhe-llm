"""Replay the current polynomial prefix with a packed 128-candidate suffix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

import numpy as np
from numpy.polynomial.chebyshev import chebval


SLOTS = 32768
VOCABULARY = 50277
WIDTH = 1024
GAINS = (128,) * 8 + (256,) * 4 + (512,) * 3 + (128,)
BOOSTS = (1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2)


class ComparisonRangeError(ValueError):
    pass


def polynomial(values, boosts, polishes, model):
    if np.max(np.abs(values)) > 1:
        raise ComparisonRangeError('comparison input leaves [-1, 1]')
    for _ in range(boosts):
        values = chebval(values, model['BOOST'])
    for _ in range(polishes):
        values = chebval(values, model['POLISH'])
    return (1 + values) * 0.5


def prefix(scores, model, candidates):
    paired = np.zeros(2 * SLOTS)
    paired[:VOCABULARY] = scores
    left, right = paired.reshape(2, SLOTS)
    valid = VOCABULARY - SLOTS
    gate = np.ones(SLOTS)
    gate[:valid] = polynomial((left[:valid] - right[:valid]) * GAINS[0], BOOSTS[0], 2, model)
    values = right + gate * (left - right)
    weights = np.concatenate((gate, 1 - gate))
    for index in range(1, prefix_waves(candidates)):
        values, factor = fold(values, index, model)
        weights *= np.tile(factor, len(weights) // len(factor))
    assert len(values) == candidates
    return values, weights


def fold(values, index, model):
    left, right = np.split(values, 2)
    delta = left - right
    gate = polynomial(delta * GAINS[index], BOOSTS[index], 2, model)
    return right + gate * delta, np.concatenate((gate, 1 - gate))


def suffix(values, model, gain, name):
    differences = (values[:, None] - values[None, :]) * gain
    boosts, polishes = (3, 1) if name == 'product' else (2, 2)
    losses = polynomial(differences, boosts, polishes, model)
    np.fill_diagonal(losses, 0.)
    if name == 'product':
        return np.prod(1 - losses, axis=0)
    return np.prod(1 - losses**2, axis=0)**2


def stat(full_mask, winner, embedding):
    error = full_mask[:VOCABULARY].copy()
    error[winner] -= 1.
    # Contract with the tied embedding without materializing a float64 copy of the head.
    feedback = np.einsum('i,ij->j', error, embedding, dtype=np.float64)
    mask_l1 = float(np.sum(np.abs(error)))
    embedding_error = float(np.max(np.abs(feedback)))
    mask_winner = int(np.argmax(full_mask[:VOCABULARY]))
    return {'winner_matches': mask_winner == winner, 'mask_l1_error': mask_l1,
            'embedding_error': embedding_error, 'passed': mask_winner == winner
            and mask_l1 <= 2e-4 and embedding_error <= 2e-6}


def replay(scores, embedding, model, gain, candidates):
    winner = int(scores.argmax())
    try:
        values, weights = prefix(scores, model, candidates)
    except ComparisonRangeError:
        return {'prefix_in_range': False, 'prefix_kept_score_winner': False}
    expected_tail = winner % candidates
    tail_reference = np.eye(1, candidates, expected_tail).ravel()
    def tile(small):
        return weights * np.tile(small, len(weights) // len(small))
    out = {'prefix_in_range': True, 'exact_tail': stat(tile(tail_reference), winner, embedding),
           'prefix_kept_score_winner': int(values.argmax()) == expected_tail}
    serial = weights.copy()
    rest = values.copy()
    try:
        for index in range(prefix_waves(candidates), len(GAINS)):
            rest, factor = fold(rest, index, model)
            serial *= np.tile(factor, len(serial) // len(factor))
    except ComparisonRangeError:
        pass
    else:
        out['serial'] = stat(serial, winner, embedding)
    for mask in ('product', 'squared_loss_product'):
        try:
            tail = suffix(values, model, gain, mask)
        except ComparisonRangeError:
            continue
        out[mask] = {**stat(tile(tail), winner, embedding), 'suffix_winner_matches': int(tail.argmax()) == expected_tail,
                     'max_abs_mask_difference_from_exact_tail': float(np.max(np.abs(tail - tail_reference)))}
    return out


def summarize(rows, arm):
    values = [row[arm] for row in rows if arm in row]
    result = {'cases': len(rows), 'cases_in_polynomial_range': len(values), 'full_mask_winners_matched': sum(row['winner_matches'] for row in values),
              'passed': sum(row['passed'] for row in values),
              'max_full_mask_l1_error': max((row['mask_l1_error'] for row in values), default=None),
              'max_feedback_embedding_error': max((row['embedding_error'] for row in values), default=None)}
    if values and 'suffix_winner_matches' in values[0]:
        result['suffix_winners_matched'] = sum(row['suffix_winner_matches'] for row in values)
        result['max_absolute_suffix_mask_difference'] = max(row['max_abs_mask_difference_from_exact_tail'] for row in values)
    return result


def prefix_waves(candidates):
    return len(GAINS) - (candidates.bit_length() - 1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scores', type=Path)
    cli.add_argument('--head', type=Path, required=True)
    cli.add_argument('--polynomials', type=Path, required=True)
    cli.add_argument('--candidates', type=int, choices=(32, 128), required=True)
    args = cli.parse_args()
    model = runpy.run_path(str(args.polynomials))
    with args.head.open('rb') as f:
        if struct.unpack('<4sII', f.read(12)) != (b'RCH1', WIDTH, VOCABULARY):
            cli.error('unexpected trained head')
    embedding = np.memmap(args.head, dtype='<f4', mode='r', offset=12 + 4 * WIDTH, shape=(VOCABULARY, WIDTH))
    with np.load(args.scores, allow_pickle=False) as archive:
        scored = {split: archive[split] for split in ('calibration', 'heldout')}
    outputs = {}
    for split, rows in scored.items():
        results = []
        for original in rows:
            winner = original.argmax()
            for epsilon in (0., 6e-6):
                values = original.astype(np.float64) + epsilon
                values[winner] -= 2 * epsilon
                if values.argmax() != winner:
                    raise ValueError('stress changed the reference winner')
                results.append(replay(values, embedding, model, gain=64., candidates=args.candidates))
        outputs[split] = {'prefix_in_range': sum(row['prefix_in_range'] for row in results),
                          'prefix_kept_score_winner': sum(row['prefix_kept_score_winner'] for row in results),
                          **{arm: summarize(results, arm) for arm in
                             ('serial', 'exact_tail', 'product', 'squared_loss_product')}}
    print(json.dumps({
        'scope': 'Float64 replay of the current polynomial prefix with the remaining waves replaced by a single packed comparison stage. Both arms include the complete prefix mask and all tied-embedding coefficients. The exact-tail control forces the correct surviving lane. Ciphertext noise, device time, and refresh schedules are unmeasured.',
        'archive_sha256': sha256(args.scores.read_bytes()).hexdigest(), 'candidates': args.candidates,
        'serial_prefix_waves': prefix_waves(args.candidates),
        'mask_l1_limit': 2e-4, 'embedding_error_limit': 2e-6, 'max_input_score_stress': 6e-6,
        'outputs': outputs,
    }, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
