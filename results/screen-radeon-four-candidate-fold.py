"""Replay paired and four-candidate encrypted selector circuit shapes in float64."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from numpy.polynomial.chebyshev import chebval


SLOTS = 32768
VOCABULARY = 50277
GAIN = 128
MASK_GATE = 2e-4
SCORE_GATE = 2e-5
DEFAULT_COMPARISON = (GAIN, 2, 2)
CALIBRATED_PROFILE = (
    (128, 2, 1), (128, 2, 1), (128, 2, 1),
    (128, 1, 2), (128, 1, 2), (128, 1, 2),
    (256, 1, 2), (256, 1, 2), (128, 2, 2),
)


def packed_peer_differences(values):
    quarter = len(values) // 4
    periodic = np.tile(values, 2)
    neighbors = periodic - np.roll(periodic, -quarter)
    opposites = periodic - np.roll(periodic, -2 * quarter)
    neighbors[len(values):] = opposites[len(values):]
    return neighbors


def paired_group_weights(signs):
    ab, bc, cd, da, ac, bd = signs[:6]
    ad = 1 - da
    return np.array([
        ab * (ad + cd * (ac - ad)),
        (1 - ab) * (bd + cd * (bc - bd)),
        cd * ((1 - bc) + ab * (bc - ac)),
        (1 - cd) * ((1 - bd) + ab * (bd - ad)),
    ])


def all_pairs_weights(signs):
    ab, bc, cd, da, ac, bd = signs[:6]
    return np.array([
        ab * ac * (1 - da),
        (1 - ab) * bc * bd,
        (1 - ac) * (1 - bc) * cd,
        da * (1 - bd) * (1 - cd),
    ])


def verify_packing():
    for slots in (4, 16, 512, SLOTS // 2):
        scores = np.random.default_rng(slots).uniform(-1, 1, slots)
        a, b, c, d = scores.reshape(4, -1)
        expected = np.array([a - b, b - c, c - d, d - a, a - c, b - d, c - a, d - b]).ravel()
        np.testing.assert_array_equal(packed_peer_differences(scores), expected)
    for winner in range(4):
        group = np.arange(4, dtype=float)
        group[winner] = 9
        hard_signs = (packed_peer_differences(group) > 0).astype(float).reshape(8, 1)
        np.testing.assert_array_equal(paired_group_weights(hard_signs).ravel(), np.eye(4)[winner])
    uniform_tie = np.full((8, 1), 0.5)
    np.testing.assert_array_equal(paired_group_weights(uniform_tie), np.full((4, 1), 0.25))
    np.testing.assert_array_equal(all_pairs_weights(uniform_tie), np.full((4, 1), 0.125))


def gate(delta, boost, polish, comparison_parameters=DEFAULT_COMPARISON):
    gain, boosts, polishes = comparison_parameters
    comparison = delta * gain
    peak = float(np.max(np.abs(comparison)))
    if peak > 1:
        raise ValueError(f"comparison input exceeds the polynomial interval: {peak}")
    for coefficients in (boost,) * boosts + (polish,) * polishes:
        comparison = chebval(comparison, coefficients)
    return (1 + comparison) / 2, peak


def tournament(scores, schedule, boost, polish, group_weights, profile=None):
    if profile is None:
        profile = (DEFAULT_COMPARISON,) * (len(schedule) + 1)
    lanes = np.zeros(2 * SLOTS)
    lanes[:VOCABULARY] = scores
    left, right = lanes.reshape(2, SLOTS)
    pairs = VOCABULARY - SLOTS
    left_lane = np.ones(SLOTS)
    left_lane[:pairs], peak = gate(left[:pairs] - right[:pairs], boost, polish, profile[0])
    values = right + left_lane * (left - right)
    exact = left.copy()
    exact[:pairs] = np.maximum(exact[:pairs], right[:pairs])
    max_score_error = float(np.max(np.abs(values - exact)))
    max_mass_error = 0.0
    widths = [SLOTS]
    gates = []
    for arity, comparison_parameters in zip(schedule, profile[1:], strict=True):
        if arity == 2:
            a, b = values.reshape(2, -1)
            first, bound = gate(a - b, boost, polish, comparison_parameters)
            weights = np.array([first, 1 - first])
            width = len(values)
        else:
            deltas = packed_peer_differences(values)
            signs, bound = gate(deltas, boost, polish, comparison_parameters)
            weights = group_weights(signs.reshape(8, -1))
            width = len(deltas)
        if width > SLOTS:
            raise ValueError("one comparison wave exceeds the CKKS slot budget")
        widths.append(width)
        values = (values.reshape(arity, -1) * weights).sum(axis=0)
        exact = exact.reshape(arity, -1).max(axis=0)
        peak = max(peak, bound)
        max_score_error = max(max_score_error, float(np.max(np.abs(values - exact))))
        max_mass_error = max(max_mass_error, float(np.max(np.abs(weights.sum(axis=0) - 1))))
        gates.append(weights.ravel())
    products = np.ones(SLOTS)
    for weights in gates:
        products *= np.tile(weights, SLOTS // len(weights))
    mask = np.concatenate((products * left_lane, products * (1 - left_lane)))
    winner = int(scores.argmax())
    selected = int(mask.argmax())
    mask[winner] -= 1
    error = float(np.abs(mask).sum())
    return {
        "expected_token": winner,
        "selected_token": selected,
        "mask_l1_error": error,
        "max_stage_score_error": max_score_error,
        "max_group_weight_mass_error": max_mass_error,
        "max_gained_difference": peak,
        "comparison_widths": widths,
        "passed": winner == selected and error < MASK_GATE and max_score_error < SCORE_GATE,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--calibrated", action="store_true", help="replay the shorter four-candidate comparison profile")
    args = parser.parse_args()
    results = Path(__file__).parent
    vocab = runpy.run_path(str(results / "screen-radeon-cutmax.py"))
    polynomials = runpy.run_path(str(results / "screen-radeon-hierarchical-selector.py"))
    control = runpy.run_path(str(results / "screen-radeon-short-comparisons.py"))
    prior = json.loads((results / "radeon-full-vocab-plaintext.json").read_text())
    hashes = {name: vocab["HEAD"]["digest"](getattr(args, name)) for name in ("head", "fixture")}
    if any(hashes[name] != prior["inputs"][f"{name}_sha256"] for name in hashes):
        parser.error("the public head and fixture must match the published hashes")
    trained, _ = vocab["trained_scores"](args.head, args.fixture)
    trained /= 64
    np.testing.assert_array_equal(
        trained.argmax(axis=1), prior["plaintext_head_check"]["greedy_ids_within_tested_rows"]
    )
    verify_packing()
    boost, polish = polynomials["BOOST"], polynomials["POLISH"]
    arms = [
        ("binary", (2,) * 15, paired_group_weights, None),
        ("four-candidate-pair-bracket", (2,) + (4,) * 7, paired_group_weights, None),
        ("four-candidate-peer-product", (2,) + (4,) * 7, all_pairs_weights, None),
    ]
    if args.calibrated:
        arms = [("four-candidate-calibrated", (2,) + (4,) * 7, paired_group_weights, CALIBRATED_PROFILE)]
    reported = []
    for epsilon in (0, 3e-6, 6e-6):
        for name, schedule, group_weights, profile in arms:
            rows = []
            for row in trained:
                stressed = row + epsilon
                stressed[int(row.argmax())] -= 2 * epsilon
                if row.argmax() != stressed.argmax():
                    raise ValueError("stress changed the reference winner")
                rows.append(tournament(stressed, schedule, boost, polish, group_weights, profile))
                if name == "binary":
                    _, _, reference = control["screen"](stressed, (GAIN,) * 16, (2,) * 16, boost, polish)
                    np.testing.assert_allclose(rows[-1]["mask_l1_error"], reference["mask_l1"], rtol=0, atol=1e-12)
                    np.testing.assert_allclose(rows[-1]["max_stage_score_error"], reference["max_stage_error"], rtol=0, atol=1e-12)
            arm = {
                "layout": name,
                "per_logit_stress": epsilon,
                "fold_arities": schedule,
                "comparison_waves": 1 + len(schedule),
                "passed_rows": sum(row["passed"] for row in rows),
                "rows": rows,
            }
            if profile:
                arm["comparison_profile"] = [
                    {"gain": gain, "boosts": boosts, "polishes": polishes}
                    for gain, boosts, polishes in profile
                ]
            reported.append(arm)
    print(json.dumps({
        "scope": "Float64 comparison waves on six trained public vocabulary rows. "
                 "CKKS encryption, refresh, rescale and timing are outside the replay.",
        "vocabulary": VOCABULARY,
        "inputs": hashes,
        "mask_l1_limit": MASK_GATE,
        "max_stage_score_limit": SCORE_GATE,
        "packing_verified_at_widths": [4, 16, 512, SLOTS // 2],
        "four_equal_scores_total_weight": {"pair_bracket": 1, "peer_product": 0.5},
        "arms": reported,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
