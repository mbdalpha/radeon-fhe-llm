"""Screen one Lattigo blind rotation for each sign in the vocabulary tail."""

import argparse
from hashlib import sha256
import json
from math import ceil, isfinite, log2
from pathlib import Path
from random import Random


SLOTS = 256
Q0 = 8796090007553
WEIGHT = 192
SCORE_ERROR = 6e-6
DEGREES = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
# The constant term rounds to nearest. The other coefficients can advance
# another cell when Lattigo moves a nonzero even index to the next odd one.
FORCED_ODD_ERROR = 0.5 + 1.5 * WEIGHT
NEAREST_ODD_ERROR = 0.5 + WEIGHT
ROUNDING = (('force_odd', FORCED_ODD_ERROR), ('nearest_odd', NEAREST_ODD_ERROR))


def halve(row):
    half = len(row) // 2
    return zip(row[:half], row[half:], strict=True)


def prefix_survivors(case, waves):
    row = list(zip(case['tail_scores'], range(SLOTS), strict=True))
    for _ in range(waves):
        row = [max(left, right) for left, right in halve(row)]
    scores, source_positions = zip(*row, strict=True)
    return {'tail_scores': scores, 'expected_slot': source_positions.index(case['expected_slot'])}


def fit_ranges(calibration):
    rows = [case['tail_scores'] for case in calibration]
    ranges = []
    while len(rows[0]) > 1:
        peak = max(abs(left - right) for row in rows for left, right in halve(row))
        ranges.append(2.0 ** ceil(log2(2 * peak)))
        rows = [[max(left, right) for left, right in halve(row)] for row in rows]
    return ranges


def classify(case, ranges, degree, phase_error):
    values = case['tail_scores']
    winner = case['expected_slot']
    states = [(value - SCORE_ERROR, value + SCORE_ERROR, i == winner)
              for i, value in enumerate(values)]
    for half_range in ranges:
        # Lattigo's sign LUT covers [-N/2, N/2] rotation cells. Map scores
        # in [-half_range, half_range] to that interval before rounding.
        guard = phase_error * (2 * half_range) / degree
        folded = []
        for left, right in halve(states):
            left_low, left_high, left_correct = left
            right_low, right_high, right_correct = right
            delta_low, delta_high = left_low - right_high, left_high - right_low
            if delta_low <= -half_range + guard or delta_high >= half_range - guard:
                return 'outside_lut_range'
            choices = [value for value, possible in ((left, delta_high >= -guard),
                                                     (right, delta_low <= guard)) if possible]
            folded.append((min(value[0] for value in choices), max(value[1] for value in choices),
                           all(value[2] for value in choices)))
        states = folded
    return 'winner_certified' if states[0][2] else 'winner_ambiguous'


def switch_residue(residue, modulus):
    return ((2 * residue * modulus + Q0) // (2 * Q0)) % modulus


def force_odd(residue, modulus):
    rounded = switch_residue(residue, modulus)
    return rounded ^ 1 if rounded != 0 and rounded % 2 == 0 else rounded


def nearest_odd(residue, modulus):
    scaled = residue * modulus
    return (2 * (scaled // (2 * Q0)) + 1) % modulus


def centered(value, modulus):
    return (value + modulus // 2) % modulus - modulus // 2


def exact_winner_comparisons(case):
    winner = case['expected_slot']
    subset = [(score, i == winner) for i, score in enumerate(case['tail_scores'])]
    while len(subset) > 1:
        pairs = list(halve(subset))
        [pair] = [(first, second) for first, second in pairs if first[1] or second[1]]
        yield abs(pair[0][0] - pair[1][0])
        subset = [max(first, second) for first, second in pairs]


def rounding_replay(stressed, ranges):
    half_range, gap = min(((half_range, gap) for case in stressed
                           for half_range, gap in zip(ranges, exact_winner_comparisons(case), strict=True)),
                          key=lambda pair: pair[1] / pair[0])
    phase = round(Q0 * gap / (4 * half_range))
    secret = (1, -1) * (WEIGHT // 2)
    # The negacyclic sample at index zero reverses and negates every
    # nonconstant coefficient of a. Here residues arrive in secret order.
    weights = (secret[0], *(-value for value in secret[1:]))
    rng = Random(23)
    samples = []
    for _ in range(256):
        mask = [rng.randrange(Q0) for _ in weights]
        constant = (phase - sum(a * s for a, s in zip(mask, weights, strict=True))) % Q0
        assert (constant + sum(a * s for a, s in zip(mask, weights, strict=True))) % Q0 == phase
        samples.append((constant, mask))

    rows = []
    for degree in DEGREES:
        modulus = 2 * degree
        expected_cells = phase * modulus / Q0
        row = {'degree': degree, 'ideal_positive_phase_cells': expected_cells}
        for switch, bound in ((force_odd, FORCED_ODD_ERROR), (nearest_odd, NEAREST_ODD_ERROR)):
            observed = [centered(switch_residue(constant, modulus) + sum(
                switch(residue, modulus) * key for residue, key in zip(mask, weights, strict=True)), modulus)
                        for constant, mask in samples]
            max_error = max(abs(value - expected_cells) for value in observed)
            assert max_error <= bound
            assert max(abs(value) for value in observed) < degree / 2
            row[switch.__name__] = {
                'negative_phases': sum(value < 0 for value in observed),
                'zero_phases': observed.count(0),
                'maximum_absolute_error_cells': max_error,
            }
        rows.append(row)
    return {'samples_per_degree': len(samples), 'seed': 23, 'smallest_normalized_gap': gap / half_range,
            'half_range': half_range, 'degrees': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path, help='private fixed-point tail fixture')
    args = parser.parse_args()
    raw_fixture = args.fixture.read_bytes()
    fixture = json.loads(raw_fixture)
    trials = fixture['trials']
    for case in trials:
        scores = case['tail_scores']
        if len(scores) != SLOTS or not all(isfinite(score) for score in scores):
            parser.error('expected 256 finite scores in every row')
        if scores.index(max(scores)) != case['expected_slot']:
            parser.error('fixture winner differs from the plaintext score row')
    original = [case for case in trials if case['adversarial_score_shift'] == 0]
    calibration = [case for case in original if case['split'] == 'calibration']
    heldout = [case for case in original if case['split'] == 'heldout']
    ranges = fit_ranges(calibration)
    uniform = [fixture['signed_half_range']] * len(ranges)
    reports = []
    for degree in DEGREES:
        row = {'degree': degree}
        for mode, phase_error in ROUNDING:
            row[mode] = {}
            for name, gain in (('uniform', uniform), ('per_wave', ranges)):
                for split, cases in (('calibration', calibration), ('heldout', heldout)):
                    outcomes = [classify(case, gain, degree, phase_error) for case in cases]
                    row[mode].setdefault(name, {})[split] = {
                        outcome: outcomes.count(outcome) for outcome in
                        ('winner_certified', 'winner_ambiguous', 'outside_lut_range')
                    }
        reports.append(row)
    suffixes = []
    for waves in range(1, len(ranges) + 1):
        prefix_waves = len(ranges) - waves
        cal = [prefix_survivors(case, prefix_waves) for case in calibration]
        hold = [prefix_survivors(case, prefix_waves) for case in heldout]
        suffix = {'switched_comparisons': (1 << waves) - 1}
        for mode, phase_error in ROUNDING:
            selected = None
            for degree in DEGREES:
                outcomes = [classify(case, ranges[-waves:], degree, phase_error) for case in cal]
                if outcomes.count('winner_certified') == len(cal):
                    selected = {'degree': degree, 'heldout_certified': sum(
                        classify(case, ranges[-waves:], degree, phase_error) == 'winner_certified'
                        for case in hold
                    )}
                    break
            suffix[mode] = selected
        suffixes.append(suffix)
    print(json.dumps({
        'scope': 'Integer modulus switching of synthetic RLWE coefficients and plaintext interval bounds for a single blind rotation per sign. The input fixture has an ideal eight-wave prefix; suffix checks fold additional waves exactly. No CKKS transforms, key switching, FHE evaluation, or device time were measured.',
        'fixture_sha256': sha256(raw_fixture).hexdigest(),
        'source_sha256': fixture['source_sha256'],
        'model_q0': Q0,
        'ternary_secret_weight': WEIGHT,
        'absolute_input_error_per_score': SCORE_ERROR,
        'absolute_phase_error_bound_cells': {'force_odd': FORCED_ODD_ERROR, 'nearest_odd': NEAREST_ODD_ERROR},
        'calibration_rows': len(calibration),
        'heldout_rows': len(heldout),
        'uniform_half_range': uniform[0],
        'per_wave_half_ranges': ranges,
        'interval_results': reports,
        'smallest_degree_certified_on_calibration_per_wave_ranges': suffixes,
        'coefficient_rounding_replay': rounding_replay(
            [case for case in trials if case['adversarial_score_shift'] == SCORE_ERROR], ranges),
    }, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
