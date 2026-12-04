"""Check shallow comparison polynomials through the packed selector and feedback."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebval, chebvander
from scipy.optimize import linprog


def plateau_fit(polish, degree, plateau_start):
    x = np.unique(np.r_[np.linspace(0.0, 1.0, 513), plateau_start])
    columns = np.arange(1, degree+1, 2)
    basis = chebvander(x, degree)[:, columns]
    transition = x < plateau_start
    target = chebval(chebval(x[transition], polish), polish)
    transition_errors = np.full(len(target), 0.12)
    high = basis[~transition]
    low = basis[transition]
    zeros = np.zeros(len(x))
    physical = np.column_stack((basis, zeros))
    plateau = np.column_stack((high, -np.ones(len(high))))
    plateau_lower = np.column_stack((-high, -np.ones(len(high))))
    transition_upper = np.column_stack((low, np.zeros(len(low))))
    derivative = np.r_[columns * (-1.0)**((columns-1)//2), 0.0]
    slope = float(chebval(0., chebder(polish)))**2
    limits = np.r_[np.ones(len(x)), zeros, np.ones(len(high)), -np.ones(len(high)),
                   target + transition_errors, -target + transition_errors, slope * 1.01, -slope * 0.99]
    solution = linprog(np.r_[np.zeros(len(columns)), 1.0], A_ub=np.vstack(
        (physical, -physical, plateau, plateau_lower, transition_upper, -transition_upper, derivative, -derivative)),
        b_ub=limits, bounds=[(None, None)]*len(columns)+[(0, None)], method='highs')
    if not solution.success:
        raise ValueError(f'No degree-{degree} plateau fit at {plateau_start}: {solution.message}')
    coefficients = np.zeros(degree+1)
    coefficients[columns] = solution.x[:-1]
    verification = np.linspace(0., 1., 32769)
    values = chebval(verification, coefficients)
    return coefficients, {
        'transition_start': plateau_start,
        'dense_plateau_error': float(max(abs(1-values[verification >= plateau_start]))),
        'dense_range': [float(values.min()), float(values.max())],
    }


def full_selector(scores, gates, boosts, polynomials, tail_polynomial, head, head_bound, stages, replacement):
    slots, vocabulary = 32768, len(scores)
    winner = int(scores.argmax())
    padded = np.zeros(2 * slots)
    padded[:vocabulary] = scores
    left, right = padded.reshape(2, slots)
    valid = vocabulary - slots
    max_error, max_gain = 0.0, 0.0

    def compare(delta, stage):
        nonlocal max_gain
        x = gates[stage] * delta
        max_gain = max(max_gain, float(max(abs(x))))
        if max_gain > 1:
            raise ValueError('comparison outside supported range')
        for _ in range(boosts[stage]):
            x = chebval(x, polynomials['BOOST'])
        if stage in stages:
            x = chebval(x, replacement)
        else:
            x = chebval(chebval(x, polynomials['POLISH']), polynomials['POLISH'])
        return (1 + x) * 0.5

    try:
        lane = np.ones(slots)
        lane[:valid] = compare(left[:valid] - right[:valid], 0)
        values = right + lane*(left-right)
        reference = left.copy()
        reference[:valid] = np.maximum(left[:valid], right[:valid])
        max_error = float(np.max(abs(values-reference)))
        mask = np.concatenate((lane, 1-lane))
        for stage in range(1, 11):
            a, b = values.reshape(2, -1)
            gate = compare(a-b, stage)
            values = b + gate*(a-b)
            reference = reference.reshape(2, -1).max(axis=0)
            max_error = max(max_error, float(np.max(abs(values-reference))))
            mask *= np.tile(np.concatenate((gate, 1-gate)), len(mask)//(2*len(gate)))
        assert len(values) == 32
        differences = (values[:, None]-values[None, :])*256
        if np.max(abs(differences)) > 1:
            return None
        np.fill_diagonal(differences, -0.75)
        tail = np.prod(1-tail_polynomial(differences), axis=0)
        mask *= np.tile(tail, len(mask)//len(tail))
    except ValueError:
        return None

    matched = int(mask.argmax()) == winner
    mask[winner] -= 1
    mask_l1 = float(np.sum(abs(mask)))
    errors = mask[:vocabulary]
    retained = abs(errors) >= 1e-12
    embedding_error = float(np.max(abs(np.einsum('t,tv->v', errors[retained], head[retained], dtype=np.float64))))
    embedding_error += float(abs(errors[~retained]).sum()) * head_bound
    return {'matched': matched, 'mask_l1': mask_l1, 'embedding_error_bound': embedding_error,
            'maximum_score_error': max_error, 'maximum_scaled_difference': max_gain,
            'passed': matched and mask_l1 < 2e-4 and embedding_error < 2e-6 and max_error < 2e-5}


def summarize(rows):
    in_domain = [r for r in rows if r is not None]
    return {'cases': len(rows), 'in_domain': len(in_domain), 'passed': sum(r['passed'] for r in in_domain),
            **{name: max((r[name] for r in in_domain), default=None) for name in
               ('mask_l1', 'embedding_error_bound', 'maximum_score_error', 'maximum_scaled_difference')}}


def write_prefix_fixture(path, cases, replay, polynomials):
    # Taking one residue class modulo 64 preserves all opposite-half pairs
    # within the tested slice of the 16,384 survivors after fold one.
    rows = []
    for split in ('heldout', 'additional_archive'):
        def margin(scores):
            highest = np.partition(scores, -2)[-2:]
            return float(highest[1]-highest[0])

        scores = min(cases[split], key=margin)
        winner = int(scores.argmax())
        padded = np.zeros(65536)
        padded[:len(scores)] = scores
        left, right = padded.reshape(2, 32768)
        valid = len(scores) - len(left)
        gate = np.ones(len(left))
        delta = left[:valid] - right[:valid]
        gate[:valid] = replay['polynomial'](128*delta, 1, 2, polynomials)
        after_lane = right + gate*(left-right)
        after_first, _ = replay['fold'](after_lane, 1, polynomials)
        indices = after_first[winner % 64::64]
        expected = (winner % len(after_first)) // 64
        if indices.argmax() != expected or len(indices) != 256:
            raise ValueError('reduced test fixture lost the trained winner before the checked folds')
        rows.append({'split': split, 'scores': indices.tolist(), 'winner': expected})
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', type=Path)
    parser.add_argument('--additional-scores', type=Path, required=True)
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--results', type=Path, default=Path(__file__).parent)
    parser.add_argument('--prefix-fixture', type=Path)
    args = parser.parse_args()
    prior = json.loads((args.results / 'radeon-combined-polish.json').read_text())
    measured = json.loads((args.results / 'radeon-short-comparisons-device.json').read_text())
    plan = runpy.run_path(str(args.results / 'plan-radeon-selector-refresh.py'))['schedule']
    hierarchy = runpy.run_path(str(args.results / 'screen-radeon-hierarchical-selector.py'))
    tails = runpy.run_path(str(args.results / 'screen-radeon-packed-tail-precision.py'))
    b1, b2 = tails['boost'](63), tails['boost'](127)

    def packed_tail(x):
        return tails['polish'](chebval(chebval(x, b1), b2), 31)

    vocabulary, width = 50277, 1024
    with args.head.open('rb') as f:
        if struct.unpack('<4sII', f.read(12)) != (b'RCH1', width, vocabulary):
            parser.error('unexpected tied-embedding table')
    head = np.memmap(args.head, dtype='<f4', mode='r', offset=12+4*width, shape=(vocabulary, width))
    bound = max(abs(float(head.max())), abs(float(head.min())))
    with np.load(args.scores, allow_pickle=False) as archive, np.load(args.additional_scores, allow_pickle=False) as extra:
        scored = {name: archive[name] for name in ('calibration', 'heldout')}
        scored['additional_archive'] = extra['heldout']
    cases = {}
    seen = []
    repeated_rows = {}
    for split, vectors in scored.items():
        cases[split] = []
        repeated_rows[split] = 0
        for original in vectors:
            if original.shape != (vocabulary,) or not np.isfinite(original).all():
                parser.error('score arrays must contain finite full-vocabulary rows')
            if any(np.max(abs(original-other)) < 1e-8 for other in seen):
                repeated_rows[split] += 1
                continue
            seen.append(original)
            winner = original.argmax()
            for amplitude in (0., 6e-6):
                scores = original.astype(float) + amplitude
                scores[winner] -= 2*amplitude
                if scores.argmax() != winner:
                    parser.error('stress changed the reference winner')
                cases[split].append(scores)

    if args.prefix_fixture:
        replay = runpy.run_path(str(args.results / 'replay-radeon-packed-tail.py'))
        write_prefix_fixture(args.prefix_fixture, cases, replay, hierarchy)
    arms = [('baseline', (), None, None),
            ('least_squares', (4,), np.array(prior['combined_chebyshev_coefficients']), None)]
    for start in (0.50, 0.65, 0.78):
        coefficients, stats = plateau_fit(hierarchy['POLISH'], 31, start)
        arms.append(('bounded_plateau', (4,), coefficients, stats))
        arms.append(('bounded_plateau', (2, 4), coefficients, stats))
    gain = measured['comparison_gains_by_stage']
    boost = measured['comparison_boosts_by_stage']
    output = []
    for name, stages, coefficients, stats in arms:
        depths = [(5,) if stage in stages else (4, 4) for stage in range(11)]
        counts = plan(boost[:11], allow_early=False if not stages else True, polish_depths_by_stage=depths)
        scopes = {}
        for split, vectors in cases.items():
            scopes[split] = summarize([
                full_selector(row, gain, boost, hierarchy, packed_tail, head, bound, stages, coefficients)
                for row in vectors
            ])
        output.append({'arm': name, 'replacement_stages': stages, 'polynomial': None if coefficients is None else coefficients.tolist(),
                       'fit': stats, 'checks': scopes, 'modeled_wide_refreshes': counts['full_context_refreshes'],
                       'modeled_sparse_refreshes': counts['sparse_context_refreshes']+2,
                       'early_refresh_stages': counts['early_fold_stages']})
    print(json.dumps({'scope': 'Trained float64 replay and CKKS level accounting. No encrypted execution.',
                      'archive_sha256': sha256(args.scores.read_bytes()).hexdigest(),
                      'additional_archive_sha256': sha256(args.additional_scores.read_bytes()).hexdigest(),
                      'head_sha256': sha256(args.head.read_bytes()).hexdigest(),
                      'repeated_rows_skipped': repeated_rows,
                      'arms': output}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
