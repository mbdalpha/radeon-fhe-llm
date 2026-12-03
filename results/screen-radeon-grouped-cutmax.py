#!/usr/bin/env python3
"""Explore fixed-scale CutMax on groups and their weighted finalists."""

import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
RANGE = runpy.run_path(str(HERE / "screen-radeon-cutmax-range.py"))
N = RANGE["N"]
Q = RANGE["round_grid"]


def cut(values, valid, power, divisor, rounds, bits, sharpen):
    count = valid.sum(axis=-1, keepdims=True)
    cap = 1 + np.sqrt(count - 1) / divisor
    largest_power = 0.0
    min_moment = math.inf
    for step in range(rounds):
        mean = Q(values.sum(axis=-1, keepdims=True) / count, bits)
        center = Q(np.where(valid, 8 * (values - mean), 0), bits)
        energy = Q(center * center, bits).sum(axis=-1, keepdims=True)
        min_moment = min(min_moment, float(energy.min()))
        if np.any(energy <= 0):
            return None, {"stop": step + 1, "zero_energies": int(np.count_nonzero(energy <= 0))}
        base = Q(np.where(valid, (1 + center * (np.sqrt(count / energy) / divisor)) / cap, 0), bits)
        values = base.copy()
        for bit in bin(power)[3:]:
            values = Q(values * values, bits)
            if bit == "1":
                values = Q(values * base, bits)
        largest_power = max(largest_power, float(np.max(np.abs(values))))
    if sharpen:
        values = Q(values * values, bits)
        values = Q(values * values, bits)
    total = values.sum(axis=-1, keepdims=True)
    if np.any(total <= 0):
        return None, {"stop": rounds, "nonpositive_weight_sums": int(np.count_nonzero(total <= 0))}
    return Q(values / total, bits), {
        "rounds": rounds, "max_power": largest_power, "min_group_energy": min_moment,
    }


def group_result(scores, group_size, power, divisor, local_rounds, global_rounds, bits, sharpen):
    rows = len(scores)
    count = math.ceil(N / group_size)
    valid = (np.arange(count * group_size) < N).reshape(1, count, group_size)
    grouped = np.zeros((rows, count, group_size))
    grouped.reshape(rows, -1)[:, :N] = scores
    local, local_data = cut(grouped, valid, power, divisor, local_rounds, bits, sharpen)
    if local is None:
        return {"local": local_data}
    best = scores.argmax(axis=-1)
    exact_group_winner = np.where(valid, grouped, -np.inf).max(axis=-1)
    finalists = Q(local * grouped, bits).sum(axis=-1)
    all_groups = np.ones_like(finalists, dtype=bool)
    global_mask, global_data = cut(finalists, all_groups, power, divisor, global_rounds, bits, sharpen)
    if global_mask is None:
        return {"local": local_data, "global": global_data}
    exact_finalist_mask, exact_data = cut(exact_group_winner, all_groups, power, divisor, global_rounds, bits, sharpen)
    true_group = best // group_size
    predicted_group = global_mask.argmax(axis=-1)
    control = (
        {"group_matches": int(np.count_nonzero(exact_finalist_mask.argmax(axis=-1) == true_group))}
        if exact_finalist_mask is not None else exact_data
    )
    weights = Q(local * global_mask[..., None], bits).reshape(rows, -1)[:, :N]
    error = np.abs(weights)
    error[np.arange(rows), best] = np.abs(1 - weights[np.arange(rows), best])
    winner_group_mask = local[np.arange(rows), true_group]
    winner_group_error = np.abs(winner_group_mask)
    winning_slots = best % group_size
    winner_group_error[np.arange(rows), winning_slots] = np.abs(1 - winner_group_mask[np.arange(rows), winning_slots])
    return {
        "local": local_data,
        "global": global_data,
        "matching_winners": int(np.count_nonzero(weights.argmax(axis=-1) == best)),
        "weighted_finalist_group_matches": int(np.count_nonzero(predicted_group == true_group)),
        "exact_finalist_control": control,
        "exact_group_control_l1_by_row": winner_group_error.sum(axis=-1).tolist(),
        "mask_l1_by_row": error.sum(axis=-1).tolist(),
        "largest_finalist_score_error": float(np.max(np.abs(finalists - exact_group_winner))),
    }


def main():
    prior = json.loads((HERE / "radeon-full-vocab-plaintext.json").read_text())
    gap = prior["plaintext_head_check"]["minimum_unnormalized_top_two_margin"]
    scores, margins = RANGE["cohort"](gap, 311, np.array([0.24, 0.28, 0.32, 0.38, 0.29, 0.33, 0.27, 0.36]))
    for row in (2, 3, 6, 7):
        scores[row, scores[row] > 1.3] = 0.1
        scores[row, 16000] = 1.7
        scores[row, 16001] = 1.7 - margins[row]
    records = []
    profiles = (
        (128, 9, 9, 4, 4, False), (128, 11, 15, 5, 5, False),
        (256, 9, 15, 5, 5, False), (512, 7, 9, 6, 6, False),
        (128, 9, 9, 8, 4, False), (128, 9, 9, 12, 4, False),
        (128, 9, 9, 4, 4, True), (128, 9, 9, 8, 4, True),
        (128, 9, 9, 12, 4, True), (128, 9, 9, 12, 6, True),
    )
    for group, power, divisor, local_rounds, global_rounds, sharpen in profiles:
        records.append({
            "group": group, "power": power, "divisor": divisor,
            "local_rounds": local_rounds, "global_rounds": global_rounds,
            "sharpening_power": 4 if sharpen else 1,
            "results": group_result(scores, group, power, divisor, local_rounds, global_rounds, 35, sharpen),
        })
    fixed_point = ((1 - 1 / (9 * math.sqrt(100))) / (1 + math.sqrt(100) / 9)) ** 9
    print(json.dumps({
        "scope": "Eight synthetic rows with grouped CutMax, exact square roots and division, and fixed-grid products.",
        "vocabulary": N, "fractional_bits": 35, "margins": margins,
        "ideal_one_hot_l1_after_one_round_101_slots": 2 * 100 * fixed_point / (1 + 100 * fixed_point),
        "profiles": records,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
