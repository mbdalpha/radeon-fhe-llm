#!/usr/bin/env python3
"""Screen public CutMax scaling in exact and fixed-grid arithmetic."""

import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).parent
CUTMAX = runpy.run_path(str(HERE / "screen-radeon-cutmax.py"))
N, SLOTS = CUTMAX["N"], CUTMAX["SLOTS"]
ROUNDS, ODD_POWER, DIVISOR = 6, 19, 27
UNIVERSAL_CAP = 1 + np.sqrt(N - 1) / DIVISOR


def round_grid(values, bits):
    if bits is None:
        return values
    return np.ldexp(np.rint(np.ldexp(values, bits)), -bits)


def power19(base, bits):
    square = round_grid(base * base, bits)
    cube = round_grid(base * square, bits)
    for _ in range(3):
        square = round_grid(square * square, bits)
    return round_grid(cube * square, bits)


def energy(values, bits, amplifier):
    centered = round_grid(amplifier * (values - round_grid(values.mean(axis=1, keepdims=True), bits)), bits)
    return centered, round_grid(centered * centered, bits).sum(axis=1, keepdims=True)


def calibrate(scores, amplifiers):
    values = scores
    caps, energy_divisors = [], []
    for amplifier in amplifiers:
        centered, sum_squared = energy(values, None, amplifier)
        energy_divisors.append(math.exp2(math.ceil(math.log2(float(np.max(sum_squared)) * 1.125))))
        shift = 1 + centered * ((np.sqrt(N) / DIVISOR) / np.sqrt(sum_squared))
        observed_cap = math.ceil(float(np.max(np.abs(shift))) * 18) / 16
        cap = min(observed_cap, UNIVERSAL_CAP)
        caps.append(cap)
        values = power19(shift / cap, None)
    return caps, energy_divisors


def replay(scores, caps, divisors, amplifiers, bits):
    target = np.argmax(scores, axis=1)
    rows = np.arange(len(scores))
    values = round_grid(scores, bits)
    finished = []
    for iteration, (cap, divisor, amplifier) in enumerate(zip(caps, divisors, amplifiers, strict=True), 1):
        centered, sum_squared = energy(values, bits, amplifier)
        scaled = round_grid(sum_squared / divisor, bits)
        if np.any(scaled == 0):
            return {"steps": finished, "stop": {"iteration": iteration, "reason": "zero normalized energy",
                                               "rows": int(np.count_nonzero(scaled == 0))}}
        gain = np.sqrt(N / divisor) / DIVISOR
        shift = round_grid((1 + centered * (gain / np.sqrt(scaled))) / cap, bits)
        values = power19(shift, bits)
        total = values.sum(axis=1, keepdims=True)
        if np.any(total <= 0):
            return {"steps": finished, "stop": {"iteration": iteration, "reason": "nonpositive mass before normalization",
                                               "rows": int(np.count_nonzero(total <= 0))}}
        mask = values / total
        errors = np.abs(mask)
        errors[rows, target] = np.abs(1 - mask[rows, target])
        finished.append({
            "iteration": iteration,
            "matching_argmaxes": int(np.count_nonzero(np.argmax(mask, axis=1) == target)),
            "mask_l1_by_row": errors.sum(axis=1).tolist(),
            "max_power_input": float(np.max(np.abs(shift))),
            "max_power_output": float(np.max(np.abs(values))),
            "min_normalized_energy": float(np.min(scaled)),
            "max_normalized_energy": float(np.max(scaled)),
            "max_squared_input": float(np.max(centered * centered)),
        })
    return {"steps": finished, "stop": None}


def cohort(margin, seed, sigma):
    rng = np.random.default_rng(seed)
    margins = (0.25, 0.01, margin, 1e-5, 0.25, 0.01, margin, 1e-5)
    scores = np.clip(rng.normal(-0.15, sigma[:, None], (len(sigma), N)), -1.7, 1.3)
    for index, (row, gap) in enumerate(zip(scores, margins)):
        winner, runner_up = (SLOTS, SLOTS - 1) if index % 2 == 0 else (N - 1, 0)
        row[winner], row[runner_up] = 1.7, 1.7 - gap
    return scores, margins


def main():
    prior = json.loads((HERE / "radeon-full-vocab-plaintext.json").read_text())
    margin = prior["plaintext_head_check"]["minimum_unnormalized_top_two_margin"]
    unamplified = [1] * ROUNDS
    caps, divisors = calibrate(CUTMAX["controlled_scores"](margin), unamplified)
    scores, margins = cohort(margin, 311, np.array([0.24, 0.28, 0.32, 0.38, 0.29, 0.33, 0.27, 0.36]))
    exact = replay(scores, caps, divisors, unamplified, None)
    unscaled = CUTMAX["screen"](scores, ODD_POWER, DIVISOR)
    for current, reference in zip(exact["steps"], unscaled["steps"], strict=True):
        np.testing.assert_allclose(current["mask_l1_by_row"], reference["mask_l1_error_by_row"], rtol=0, atol=1e-8)
    broad, _ = cohort(margin, 9281, np.array([0.21, 0.24, 0.26, 0.28, 0.33, 0.37, 0.39, 0.41]))
    amplifiers = [1, 8, 8, 8, 8, 8]
    broad_caps, broad_divisors = calibrate(broad, amplifiers)
    profiles = {
        "universal_cap_35_bits": replay(scores, [UNIVERSAL_CAP] * ROUNDS, divisors, unamplified, 35),
        "calibrated_cap_mean_variance_35_bits": replay(scores, caps, [N] * ROUNDS, unamplified, 35),
        "calibrated_cap_squared_sum_35_bits": replay(scores, caps, divisors, unamplified, 35),
        "calibrated_cap_squared_sum_27_bits": replay(scores, caps, divisors, unamplified, 27),
        "broad_calibration_amplified_35_bits": replay(scores, broad_caps, broad_divisors, amplifiers, 35),
        "broad_calibration_amplified_27_bits": replay(scores, broad_caps, broad_divisors, amplifiers, 27),
    }
    print(json.dumps({
        "scope": "Synthetic holdout with exact reciprocal and square root. Rounded operations model a fixed grid.",
        "scores_in_each_row": N,
        "holdout_margins": margins,
        "calibration_rows": 4,
        "odd_power": ODD_POWER,
        "normalization_divisor": DIVISOR,
        "universal_power_input_cap": UNIVERSAL_CAP,
        "calibrated_power_input_caps": caps,
        "squared_sum_divisors": divisors,
        "broad_calibration_rows": len(broad),
        "broad_power_input_caps": broad_caps,
        "broad_squared_sum_divisors": broad_divisors,
        "broad_center_amplifiers": amplifiers,
        "exact_scaled_reference": exact,
        "profiles": profiles,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
