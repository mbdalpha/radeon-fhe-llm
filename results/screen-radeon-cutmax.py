#!/usr/bin/env python3
"""Screen floating-point CutMax on packed Radeon vocabulary scores."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).parent
HEAD = runpy.run_path(str(HERE / "screen-radeon-encrypted-vocab.py"))
N = HEAD["VOCABULARY"]
SLOTS = HEAD["RING"] // 2
PROFILES = ((19, 27), (19, 5), (11, 5))


def controlled_scores(margin):
    rng = np.random.default_rng(832)
    scores = np.clip(rng.normal(-0.15, 0.3, (4, N)), -1.7, 1.3)
    margins = (0.25, 0.01, margin, 1e-5)
    for row, gap in zip(scores, margins):
        row[SLOTS], row[SLOTS - 1] = 1.7, 1.7 - gap
    return scores


def trained_scores(head_path, fixture_path):
    gain, table = HEAD["head_arrays"](head_path)
    hidden = HEAD["final_hidden"](fixture_path)
    scores = np.empty((len(hidden), N))
    weight_bound = 0.0
    for start in range(0, N, 1024):
        window = slice(start, min(start + 1024, N))
        weights = table[window].astype(np.float64)
        weight_bound = max(weight_bound, float(np.max(np.abs(weights))))
        scores[:, window] = (hidden * gain) @ weights.T
    return scores, weight_bound


def screen(scores, p, c):
    rows = len(scores)
    target = np.argmax(scores, axis=1)
    indices = np.arange(rows)
    valid = np.arange(2 * SLOTS) < N
    packed = np.zeros((rows, 2 * SLOTS))
    packed[:, valid] = scores
    packed[:, ~valid] = 64
    steps = []
    for iteration in range(1, 7):
        active = packed[:, valid]
        centered = active - active.mean(axis=1, keepdims=True)
        variance = np.mean(centered**2, axis=1, keepdims=True)
        shifted = 1 + centered / (c * np.sqrt(variance))
        power = shifted**p
        packed[:, valid] = power
        packed[:, ~valid] = 0
        mask = packed / packed.sum(axis=1, keepdims=True)
        chosen = np.argmax(mask, axis=1)
        off_target = np.abs(mask)
        off_target[indices, target] = 0
        l1 = off_target.sum(axis=1) + np.abs(1 - mask[indices, target])
        steps.append({
            "iteration": iteration,
            "matching_argmaxes": int(np.count_nonzero(chosen == target)),
            "mask_l1_error_by_row": l1.tolist(),
            "max_shift_magnitude": float(np.max(np.abs(shifted))),
            "max_unscaled_power_magnitude": float(np.max(np.abs(power))),
            "variance_min": float(np.min(variance)),
            "variance_max": float(np.max(variance)),
        })
    return {"odd_power": p, "normalization_divisor": c, "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if bool(args.head) != bool(args.fixture):
        parser.error("--head and --fixture must be used together")
    reference = json.loads((HERE / "radeon-full-vocab-plaintext.json").read_text())
    head_check = reference["plaintext_head_check"]
    inputs = {}
    if args.head:
        for name in ("head", "fixture"):
            actual = HEAD["digest"](getattr(args, name))
            if actual != reference["inputs"][f"{name}_sha256"]:
                parser.error(f"{name} must match the published fixture digest")
            inputs[name] = actual
        scores, weight_bound = trained_scores(args.head, args.fixture)
        np.testing.assert_array_equal(np.argmax(scores, axis=1), head_check["greedy_ids_within_tested_rows"])
    else:
        scores = controlled_scores(head_check["minimum_unnormalized_top_two_margin"])
        weight_bound = None
    largest = np.partition(scores, -2, axis=1)[:, -2:]
    print(json.dumps({
        "scope": "Floating-point CutMax with exact variance square roots and normalization.",
        "inputs": inputs,
        "scores_in_each_row": N,
        "padding_excluded": 2 * SLOTS - N,
        "top_two_margins": (largest[:, 1] - largest[:, 0]).tolist(),
        "max_tied_embedding_weight_magnitude": weight_bound,
        "profiles": [screen(scores, p, c) for p, c in PROFILES],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
