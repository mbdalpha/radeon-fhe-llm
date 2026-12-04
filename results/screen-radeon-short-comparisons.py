"""Replay the Radeon opposite-half comparisons with fixed public gain schedules."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from numpy.polynomial.chebyshev import chebval


SLOTS = 32768
WIDTH = 50277
MASK_LIMIT = 2e-4
SCORE_LIMIT = 2e-5


def screen(scores, gains, boost_counts, boost, polish, polish_by_stage=None):
    if polish_by_stage is None:
        polish_by_stage = [(polish, polish)] * len(gains)
    padded = np.zeros(2 * SLOTS)
    padded[:WIDTH] = scores
    left, right = padded.reshape(2, SLOTS)
    valid = WIDTH - SLOTS
    gates = []
    bounds = []
    stage_errors = []

    def compare(delta, stage):
        x = delta * gains[stage]
        bounds.append(float(np.max(np.abs(x))))
        if bounds[-1] > 1:
            return None
        coefficients_by_step = [boost] * boost_counts[stage] + list(polish_by_stage[stage])
        for coefficients in coefficients_by_step:
            x = chebval(x, coefficients)
        return (1 + x) / 2

    paired = compare(left[:valid] - right[:valid], 0)
    if paired is None:
        return False, bounds, None
    lane_gate = np.ones(SLOTS)
    lane_gate[:valid] = paired
    value = right + lane_gate * (left - right)
    reference = left.copy()
    reference[:valid] = np.maximum(left[:valid], right[:valid])
    stage_errors.append(float(np.max(np.abs(value - reference))))

    for stage in range(1, len(gains)):
        half = len(value) // 2
        delta = value[:half] - value[half:]
        gate = compare(delta, stage)
        if gate is None:
            return False, bounds, None
        gates.append(np.concatenate([gate, 1 - gate]))
        value = value[half:] + gate * delta
        reference = np.maximum(reference[:half], reference[half:])
        stage_errors.append(float(np.max(np.abs(value - reference))))

    group = np.ones(SLOTS)
    for gate in gates:
        group *= np.tile(gate, SLOTS // len(gate))
    mask = np.concatenate([lane_gate * group, (1 - lane_gate) * group])
    winner = int(scores.argmax())
    mask_error = np.abs(mask)
    mask_error[winner] = abs(1 - mask[winner])
    selected = int(mask.argmax())
    error = float(mask_error.sum())
    max_stage_error = max(stage_errors)
    passed = selected == winner and error < MASK_LIMIT and max_stage_error < SCORE_LIMIT
    return passed, bounds, {
        "token": selected,
        "expected": winner,
        "mask_l1": error,
        "max_stage_error": max_stage_error,
        "worst_score_stage": stage_errors.index(max_stage_error),
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    args = parser.parse_args()
    results = Path(__file__).parent
    vocab = runpy.run_path(str(results / "screen-radeon-cutmax.py"))
    polynomials = runpy.run_path(str(results / "screen-radeon-hierarchical-selector.py"))
    reference = json.loads((results / "radeon-full-vocab-plaintext.json").read_text())
    hashes = {name: vocab["HEAD"]["digest"](getattr(args, name)) for name in ("head", "fixture")}
    for name in hashes:
        if hashes[name] != reference["inputs"][f"{name}_sha256"]:
            parser.error(f"unexpected public {name} digest")
    scores, _ = vocab["trained_scores"](args.head, args.fixture)
    scores /= 64
    np.testing.assert_array_equal(
        scores.argmax(axis=1), reference["plaintext_head_check"]["greedy_ids_within_tested_rows"]
    )
    baseline = (128,) * 16
    full = (2,) * 16
    early_boost = (1,) * 15 + (2,)
    taper = (128,) * 8 + (256,) * 4 + (512,) * 3 + (128,)
    aggressive = (128,) * 3 + (256,) * 6 + (512,) * 6 + (128,)
    keep_wide_scores = (1, 1, 2, 2, 2) + (1,) * 10 + (2,)
    plans = [
        ("current", baseline, full),
        ("one-boost", baseline, (1,) * 16),
        ("first-8-one-boost", baseline, (1,) * 8 + (2,) * 8),
        ("first-15-one-boost", baseline, early_boost),
        ("first-15-one-boost-late-gain", aggressive, early_boost),
        ("first-15-one-boost-bounded-gain", taper, early_boost),
        ("bounded-gain-keep-wide-precision", taper, keep_wide_scores),
    ]
    rows = []
    for epsilon in (0, 3e-6, 6e-6):
        for name, gains, boosts in plans:
            passed, out_of_range, max_bounds, cases = 0, 0, [0.0] * 16, []
            for row in scores:
                stressed = row + epsilon
                stressed[int(row.argmax())] -= 2 * epsilon
                if row.argmax() != stressed.argmax():
                    raise ValueError("stress changed the plaintext winner")
                ok, bounds, details = screen(
                    stressed, gains, boosts, polynomials["BOOST"], polynomials["POLISH"]
                )
                max_bounds[:len(bounds)] = np.maximum(max_bounds[:len(bounds)], bounds).tolist()
                passed += ok
                out_of_range += details is None
                cases.append(details)
            rows.append({
                "plan": name,
                "per_logit_stress": epsilon,
                "passed": passed,
                "out_of_range": out_of_range,
                "gains_by_stage": gains,
                "boosts_by_stage": boosts,
                "max_gained_difference_by_stage": max_bounds,
                "cases": cases,
            })
    print(json.dumps({
        "scope": "Float64 comparisons on six public trained score rows. The stress lowers the winning "
                 "logit and raises all others. No simulated refresh, rescale or encryption noise.",
        "inputs": hashes,
        "mask_l1_limit": MASK_LIMIT,
        "max_stage_error_limit": SCORE_LIMIT,
        "arms": rows,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
