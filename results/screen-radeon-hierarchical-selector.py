"""Screen full-vocabulary selection with packed groups and approximate comparisons."""

import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np
from numpy.polynomial.chebyshev import chebval

HERE = Path(__file__).parent
SLOTS = 32768
VOCABULARY = 50277
FLOOR = -0.5
SCHEDULES = {
    "binary": (2,) * 15,
    "hierarchy_small_groups": (2, 2, 4, 8, 16, 16),
    "hierarchy_large_groups": (2, 2, 4, 16, 128),
}
BOOST = np.zeros(64)
for degree in range(1, len(BOOST), 2):
    BOOST[degree] = (4 / math.pi) * (1 - degree / len(BOOST)) * (-1)**((degree - 1) // 2) / degree
POLISH = np.array([
    0, 41409225, 0, -10735725, 0, 3864861, 0, -1254825,
    0, 325325, 0, -61425, 0, 7425, 0, -429,
]) / 2**25


def grid(values):
    return np.rint(values * 2**35) / 2**35


def step(delta, boost_count):
    for coefficients in [BOOST] * boost_count + [POLISH] * 2:
        delta = grid(chebval(delta, coefficients))
    return grid((1 + delta) / 2)


def reduce_lane_pairs(scores, boost_count):
    packed = np.full((2, SLOTS), FLOOR)
    packed.reshape(-1)[:VOCABULARY] = scores
    gate = step(grid(packed[0] - packed[1]), boost_count)
    gate[VOCABULARY - SLOTS:] = 1
    return grid(gate * packed[0] + (1 - gate) * packed[1]), gate


def compare_groups(values, arity, boost_count, normalize_scores):
    groups = values.reshape(-1, arity)
    differences = grid(groups[:, :, None] - groups[:, None, :])
    diagonal = np.arange(arity)
    differences[:, diagonal, diagonal] = 0.25
    gates = step(differences, boost_count)
    while gates.shape[-1] > 1:
        gates = grid(gates[:, :, ::2] * gates[:, :, 1::2])
    weights = gates[:, :, 0]
    totals = weights.sum(axis=-1, keepdims=True)
    if normalize_scores:
        weights = grid(weights / totals)
    return grid((weights * groups).sum(axis=-1)), weights, float(totals.min())


def screen(scores, schedule, boost_count, offset, normalize_scores):
    values, left_gate = reduce_lane_pairs(scores, boost_count)
    values += offset
    layers = []
    min_totals = []
    for arity in schedule:
        values, weights, min_total = compare_groups(values, arity, boost_count, normalize_scores)
        layers.append(weights)
        min_totals.append(min_total)
    result = np.ones(1)
    for weights in reversed(layers):
        result = grid(result[:, None] * weights).ravel()
    mask = np.concatenate((grid(result * left_gate), grid(result * (1 - left_gate))))[:VOCABULARY]
    expected = int(np.argmax(scores))
    error = np.abs(mask)
    error[expected] = abs(1 - mask[expected])
    return {
        "expected": expected, "found": int(np.argmax(mask)),
        "smallest_group_weight_sum": min(min_totals),
        "mask_l1_error": float(error.sum()),
        "winner_weight": float(mask[expected]),
        "maximum_score_absolute_error": float(abs(values[0] - offset - scores[expected])),
    }


def grouped_peer_rotations(values, offset, arity, stride):
    """Apply the peer transpose with baby-step giant-step rotations."""
    width = math.ceil(math.sqrt(2 * arity - 1))
    groups = {}
    babies = {0: values}
    for difference in range(1 - arity, arity):
        giant, baby = divmod(difference, width)
        giant *= width * stride
        if baby not in babies:
            babies[baby] = np.roll(values, -baby * stride)
        mask = np.roll(offset == difference * stride, giant)
        product = babies[baby] * mask
        if giant not in groups:
            groups[giant] = product
        else:
            groups[giant] += product
    result = sum(np.roll(value, -shift) for shift, value in groups.items())
    rotations = len(babies) - 1 + sum(shift != 0 for shift in groups)
    return result, rotations


def transpose_check(schedule):
    child_width = 1
    details = []
    for arity in schedule:
        parent_width = child_width * arity
        n = np.arange(SLOTS)
        if child_width == 1:
            # One leaf per child leaves only room for a swapped peer.
            expected = n ^ 1
            lifted = np.where(n % 2 == 0, np.roll(n, -1), np.roll(n, 1))
            shifts = grouped_shifts = 2
        else:
            assert child_width % arity == 0
            child = (n % parent_width) // child_width
            peer = n % arity
            offset = (peer - child) * (child_width - 1)
            batch = (n // parent_width) * parent_width
            position = (n % child_width) // arity
            expected = batch + peer * child_width + position * arity + child
            np.testing.assert_array_equal(expected[expected], n)
            lifted = np.zeros(SLOTS, dtype=int)
            for difference in range(1-arity, arity):
                shift = difference * (child_width - 1)
                lifted += (offset == shift) * np.roll(n, -shift)
            shifts = 2 * (arity - 1)
            grouped, grouped_shifts = grouped_peer_rotations(n, offset, arity, child_width - 1)
            np.testing.assert_array_equal(grouped, expected)
        np.testing.assert_array_equal(lifted, expected)
        assert np.all(expected // parent_width == n // parent_width)
        details.append({
            "child_width": child_width, "arity": arity,
            "direct_peer_rotations": shifts, "grouped_peer_rotations": grouped_shifts,
        })
        child_width = parent_width
    return details


def synthetic():
    generator = np.random.default_rng(1086)
    for gap, winner in [(0.01, 1024), (0.00147, 32767), (0.000023, 32768), (0.00001, VOCABULARY-1)]:
        scores = generator.uniform(-0.49, 0.12, VOCABULARY)
        scores[winner] = 0.24
        scores[(winner+8191) % VOCABULARY] = 0.24 - gap
        yield f"margin_{gap:.6g}", scores
    scores = generator.uniform(-0.49, -0.30, VOCABULARY)
    scores[128:144] = -0.25
    scores[32767] = -0.23
    scores[32768] = -0.24
    yield "negative_tied_losers", scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    rows = list(synthetic())
    if bool(args.head) != bool(args.fixture):
        parser.error("--head and --fixture must be set together")
    inputs = None
    if args.head:
        prior = json.loads((HERE / "radeon-full-vocab-plaintext.json").read_text())
        model = runpy.run_path(str(HERE / "screen-radeon-cutmax.py"))
        hashes = {name: model["HEAD"]["digest"](getattr(args, name)) for name in ("head", "fixture")}
        if any(hashes[name] != prior["inputs"][f"{name}_sha256"] for name in hashes):
            parser.error("the trained fixture and head must match the published digests")
        scores, _ = model["trained_scores"](args.head, args.fixture)
        winners = scores.argmax(axis=-1)
        np.testing.assert_array_equal(winners, prior["plaintext_head_check"]["greedy_ids_within_tested_rows"])
        rows.extend((f"trained_{i}", values / 64) for i, values in enumerate(scores, 1))
        inputs = {**hashes, "public_logit_divisor": 64}
    configurations = [
        ("binary", "shifted", 4, 0.5, False),
        ("hierarchy_small_groups", "shifted", 4, 0.5, False),
        ("hierarchy_large_groups", "signed", 4, 0, False),
        ("hierarchy_large_groups", "shifted", 4, 0.5, False),
        ("hierarchy_large_groups", "normalized", 4, 0.5, True),
        ("hierarchy_large_groups", "shifted", 2, 0.5, False),
    ]
    report = []
    for name, scores in rows:
        top_two = np.partition(scores, -2)[-2:]
        if not (scores.min() > FLOOR and scores.max() <= -FLOOR):
            raise ValueError(f"{name} falls outside the public comparison range")
        results = []
        for layout, strategy, boosts, shift, normalize_scores in configurations:
            measurements = screen(scores, SCHEDULES[layout], boosts, shift, normalize_scores)
            results.append({"layout": layout, "strategy": strategy, "boosts": boosts, **measurements})
        report.append({"case": name, "margin": float(top_two[1] - top_two[0]), "results": results})
    print(json.dumps({
        "scope": "Full-vocabulary plaintext screen with rounding at polynomial and reduction boundaries. No ciphertext noise or timing.",
        "vocabulary": VOCABULARY, "fractional_bits": 35, "inputs": inputs,
        "peer_layout_checks": {name: transpose_check(schedule) for name, schedule in SCHEDULES.items()},
        "comparison_waves_including_lane_pair": {name: 1 + len(schedule) for name, schedule in SCHEDULES.items()},
        "cases": report,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
