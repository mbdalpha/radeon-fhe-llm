"""Screen a signed fixed-point comparator on trained Radeon vocabulary scores."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


VOCABULARY = 50_277
LANE = 32_768
VALID_PAIRS = VOCABULARY - LANE
BITS = range(6, 17)
INPUT_ERRORS = (0.0, 6e-6)


def pad_lanes(values):
    return np.pad(values, ((0, 0), (0, 2 * LANE - VOCABULARY)))


def fit_half_ranges(scores):
    current = pad_lanes(scores)
    ranges = []
    while current.shape[1] > 1:
        width = current.shape[1]
        left, right = np.split(current, 2, axis=1)
        if width == 2 * LANE:
            compared_left, compared_right = left[:, :VALID_PAIRS], right[:, :VALID_PAIRS]
        else:
            compared_left, compared_right = left, right
        peak = max(float(np.max(np.abs(compared_left - compared_right))), 1e-12)
        # Round twice the calibration peak up to a power of two.
        ranges.append(2.0 ** math.ceil(math.log2(2 * peak)))
        current = np.maximum(left, right)
        if width == 2 * LANE:
            current[:, VALID_PAIRS:] = left[:, VALID_PAIRS:]
    return ranges


def check(scores, half_ranges, bits, error):
    """Track a conservative interval over all possible winners of each subtree."""
    low, high = pad_lanes(scores - error), pad_lanes(scores + error)
    expected = scores.argmax(axis=1)
    correct = np.arange(2 * LANE)[None, :] == expected[:, None]
    range_ok = np.ones(len(scores), dtype=bool)
    for wave, half_range in enumerate(half_ranges):
        low_left, low_right = np.split(low, 2, axis=1)
        high_left, high_right = np.split(high, 2, axis=1)
        correct_left, correct_right = np.split(correct, 2, axis=1)
        delta_low = low_left - high_right
        delta_high = high_left - low_right
        half_step = half_range / (1 << bits)
        # The signed range is [-half_range, half_range). Use a symmetric
        # guard to keep rounding away from either endpoint.
        guard = half_range - half_step
        active = VALID_PAIRS if wave == 0 else low_left.shape[1]
        above_lower_bound = np.min(delta_low[:, :active], axis=1) > -guard
        below_upper_bound = np.max(delta_high[:, :active], axis=1) < guard
        range_ok &= above_lower_bound & below_upper_bound
        left_possible = delta_high >= -half_step
        right_possible = delta_low <= half_step
        if wave == 0:
            # The deployed lane mask forces the left side in padded pairs.
            left_possible[:, VALID_PAIRS:] = True
            right_possible[:, VALID_PAIRS:] = False
        low = np.minimum(np.where(left_possible, low_left, np.inf),
                         np.where(right_possible, low_right, np.inf))
        high = np.maximum(np.where(left_possible, high_left, -np.inf),
                          np.where(right_possible, high_right, -np.inf))
        correct = ((~left_possible | correct_left) & (~right_possible | correct_right))
    return range_ok, range_ok & correct[:, 0]


def evaluate(scales, calibration, heldout):
    cases = []
    for error in INPUT_ERRORS:
        rows = []
        for bits in BITS:
            fit_range, fit_winner = check(calibration, scales, bits, error)
            heldout_range, heldout_winner = check(heldout, scales, bits, error)
            rows.append({
                "comparison_bits": bits,
                "calibration_range_passed": int(fit_range.sum()),
                "calibration_winner_guaranteed": int(fit_winner.sum()),
                "heldout_range_passed": int(heldout_range.sum()),
                "heldout_winner_guaranteed": int(heldout_winner.sum()),
            })
        selected = next((row for row in rows if row["calibration_winner_guaranteed"] == len(calibration)), None)
        cases.append({
            "input_error_bound_per_score": error,
            "minimum_width_selected_on_calibration": selected,
            "width_sweep": rows,
        })
    return cases


def minimum_gap(scores):
    top = np.partition(scores, -2, axis=1)[:, -2:]
    return float(np.min(top[:, 1] - top[:, 0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="NPZ with calibration and heldout arrays")
    args = parser.parse_args()
    with np.load(args.scores, allow_pickle=False) as archive:
        calibration, heldout = (np.asarray(archive[name], dtype=np.float64) for name in ("calibration", "heldout"))
    for values in (calibration, heldout):
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != VOCABULARY or not np.isfinite(values).all():
            parser.error(f"each split must contain finite rows of {VOCABULARY} scores")
    per_wave = fit_half_ranges(calibration)
    uniform = [max(per_wave)] * len(per_wave)
    print(json.dumps({
        "scope": "Plaintext interval bounds on a 16-wave, opposite-half tournament with ideal exact selection after each sign. Includes nearest rounding and bounded error on input scores. Excludes later ciphertext errors, conversion, masking, and latency.",
        "archive_sha256": sha256(args.scores.read_bytes()).hexdigest(),
        "vocabulary": VOCABULARY,
        "calibration_rows": len(calibration),
        "heldout_rows": len(heldout),
        "minimum_score_gap": {"calibration": minimum_gap(calibration), "heldout": minimum_gap(heldout)},
        "valid_comparisons_per_wave": [VALID_PAIRS, *[LANE >> wave for wave in range(1, len(per_wave))]],
        "uniform_signed_half_range": uniform[0],
        "per_wave_signed_half_ranges": per_wave,
        "uniform_comparison": evaluate(uniform, calibration, heldout),
        "per_wave_comparison": evaluate(per_wave, calibration, heldout),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
