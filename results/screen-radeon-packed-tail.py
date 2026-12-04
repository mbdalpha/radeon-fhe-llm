"""Screen one packed comparison matrix for a suffix of the trained selector."""

import argparse
from hashlib import sha256
import json
from math import ceil, sqrt
from pathlib import Path
import runpy
import struct

import numpy as np
from numpy.polynomial.chebyshev import chebval


SIZES = (8, 16, 32, 64, 128)
SLOTS = 32768
LIMIT = 2e-6
MASK_LIMIT = 2e-4


def reduce_prefix(scores, token_ids, size):
    while scores.shape[1] > size:
        left, right = np.split(scores, 2, axis=-1)
        left_id, right_id = np.split(token_ids, 2, axis=-1)
        take_left = left >= right
        scores = np.where(take_left, left, right)
        token_ids = np.where(take_left, left_id, right_id)
    return scores, token_ids


def chebyshev_indicator(losses, high, doublings):
    """Normalize T_d on [1/2, high] to equal one at zero losses."""
    low = 0.5
    origin = (high + low) / (high - low)
    values = (1 - 2 * losses / (high + low))
    for _ in range(doublings):
        origin = 2 * origin**2 - 1
        values = (1 + 1 / origin) * values**2 - 1 / origin
    return values**2


def summarize(masks, expected, embedding, target, valid, calibration):
    message = np.einsum('bi,bij->bj', masks, embedding)
    feedback = np.max(np.abs(message - target), axis=-1)
    mask_error = np.sum(np.abs(masks - expected), axis=-1)
    matches = masks.argmax(axis=-1) == expected.argmax(axis=-1)
    passed = valid & matches & (mask_error <= MASK_LIMIT) & (feedback <= LIMIT)
    def per_split(rows):
        return {
            'cases': int(rows.sum()),
            'within_polynomial_range': int((valid & rows).sum()),
            'winner_matches': int((valid & matches & rows).sum()),
            'passed': int((passed & rows).sum()),
            'max_mask_l1_error_in_range': float(np.max(mask_error[valid & rows], initial=0)),
            'max_embedding_error_in_range': float(np.max(feedback[valid & rows], initial=0)),
        }
    return {'calibration': per_split(calibration), 'heldout': per_split(~calibration)}


def screen(size, scores, tokens, embedding, winners, calibration, polynomials, public_range):
    scores, tokens = reduce_prefix(scores, tokens, size)
    differences = scores[:, :, None] - scores[:, None, :]
    expected = tokens == winners[:, None]
    assert np.all(expected.sum(axis=1) == 1)
    embeds = embedding[tokens].astype(np.float64)
    repeated_target = embedding[winners].astype(np.float64)
    peak = np.max(np.abs(differences[calibration]))
    width = size.bit_length() - 1
    configs = []
    ranges = [('uniform', public_range), ('fit_1_125', 1.125 * peak),
              ('fit_1_5', 1.5 * peak), ('fit_2', 2 * peak)]
    for range_name, half_range in ranges:
        gain = 1. / half_range
        gained = differences * gain
        valid = np.max(np.abs(gained), axis=(1, 2)) <= 1.
        values = np.where(valid[:, None, None], gained, 0.)
        for boosts in range(1, 5):
            values = chebval(values, polynomials['BOOST'])
            if np.max(np.abs(values)) > 1:
                raise ValueError('boost leaves the polynomial interval')
            polished = values
            for polishes in range(1, 3):
                polished = chebval(polished, polynomials['POLISH'])
                losses = (1. + polished) * 0.5
                identity = np.arange(size)
                losses[:, identity, identity] = 0.
                squared = losses**2
                summed = squared.sum(axis=1)
                rank_in_range = np.max(summed, axis=1) <= size
                arms = [
                    ('product', width, np.prod(1. - losses, axis=1), valid),
                    ('squared_loss_product', width + 2, np.prod(1. - squared, axis=1)**2, valid),
                ]
                for doublings in (4, 5, 6, 7):
                    rank = chebyshev_indicator(np.where(rank_in_range[:, None], summed, 0.), size, doublings)
                    arms.append((f'loss_sum_degree_{2 ** (doublings+1)}', doublings + 2, rank, valid & rank_in_range))
                for name, mask_depth, masks, applicable in arms:
                    assert np.all(np.isfinite(masks))
                    stats = summarize(masks, expected, embeds, repeated_target, applicable, calibration)
                    configs.append({'mask': name, 'gain': float(gain), 'range': range_name, 'boosts': boosts,
                                    'polishes': polishes, 'mask_multiplicative_depth': mask_depth,
                                    'modeled_total_multiplicative_depth': 6 * boosts + 4 * polishes + mask_depth,
                                    **stats})
    models = sorted({item['mask'] for item in configs})
    def calibration_order(row):
        return (-row['calibration']['passed'], row['modeled_total_multiplicative_depth'],
                -row['calibration']['within_polynomial_range'], row['calibration']['max_embedding_error_in_range'])
    uniform = [row for row in configs if row['range'] == 'uniform']
    return {'candidates': size, 'packed_comparisons_including_diagonal': size**2,
            'slot_layout_check': slot_layout(size, polynomials['grouped_peer_rotations']),
            'uniform': [min((row for row in uniform if row['mask'] == model), key=calibration_order)
                        for model in models],
            'one_ciphertext_at_degree_65536': size**2 <= SLOTS,
            'best_by_mask': [min((row for row in configs if row['mask'] == model), key=calibration_order)
                             for model in models]}


def slot_layout(size, transpose):
    slots = np.arange(SLOTS)
    row = slots // size % size
    column = slots % size
    peer_offsets = (column - row) * (size - 1)
    permutation = np.random.default_rng(42).permutation(size)
    candidates = permutation[column]
    peers, rotations = transpose(candidates, peer_offsets, size, size - 1)
    np.testing.assert_array_equal(peers, permutation[row])
    mask = (candidates >= peers).astype(np.int64)
    for shift in range(size.bit_length() - 1):
        mask *= np.roll(mask, -(size << shift))
    np.testing.assert_array_equal(mask, candidates == max(permutation))
    result = {'checked_physical_slots': len(slots), 'transpose_rotations': rotations,
              'transpose_plaintext_diagonals': 2 * size - 1, 'reduction_rotations': size.bit_length() - 1}
    if size == 32:
        result['using_existing_width_1024_projection_rotations'] = reused_rotations(size)
    return result


def reused_rotations(size):
    period = size**2
    stride = size - 1
    baby_step = ceil(sqrt(2 * size - 1))
    babies = [i * stride for i in range(1, baby_step)]
    giants = sorted({((i // baby_step) * baby_step) * stride for i in range(1 - size, size)} - {0})
    allowed = {*range(1, 32), *range(32, 1024, 32)}
    periodic = np.tile(np.random.default_rng(42).permutation(period), SLOTS // period)
    total = 0
    for offset in babies + giants:
        high, low = divmod(offset % period, 32)
        high *= 32
        parts = [part for part in (high, low) if part]
        assert all(part in allowed for part in parts)
        composed = periodic
        for part in parts:
            composed = np.roll(composed, -part)
        np.testing.assert_array_equal(composed, np.roll(periodic, -offset))
        total += len(parts)
    return {'composed_transpose_rotations': total, 'physical_slots_checked_per_rotation': len(periodic)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--polynomials', type=Path, required=True)
    parser.add_argument('--max-size', type=int, default=max(SIZES), choices=SIZES)
    args = parser.parse_args()
    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    trials = fixture['trials']
    scores = np.asarray([case['tail_scores'] for case in trials], dtype=np.float64)
    tokens = np.asarray([case['token_by_slot'] for case in trials], dtype=np.int64)
    winners = np.asarray([case['token_by_slot'][case['expected_slot']] for case in trials], dtype=np.int64)
    calibration = np.asarray([case['split'] == 'calibration' for case in trials])
    with args.head.open('rb') as f:
        tag, width, vocabulary = struct.unpack('<4sII', f.read(12))
    if (tag, width, vocabulary) != (b'RCH1', 1024, 50277) or np.any((tokens < 0) | (tokens >= vocabulary)):
        parser.error('unexpected trained head or token IDs')
    embedding = np.memmap(args.head, dtype='<f4', mode='r', offset=12 + 4 * width, shape=(vocabulary, width))
    polys = runpy.run_path(str(args.polynomials))
    result = [screen(size, scores, tokens, embedding, winners, calibration, polys, fixture['signed_half_range'])
              for size in SIZES if size <= args.max_size]
    print(json.dumps({'scope': 'Float64 replay after an ideal exact comparison prefix. All candidate pairs in a suffix share one polynomial. Slot indexing is checked on periodic vectors. No encryption, device time, or refresh count was measured.',
                      'fixture_sha256': sha256(raw).hexdigest(), 'source_sha256': fixture['source_sha256'],
                      'embedding_max_error_limit': LIMIT, 'mask_l1_limit': MASK_LIMIT, 'boards': result},
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
