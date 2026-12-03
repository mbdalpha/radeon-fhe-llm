#!/usr/bin/env python3
"""Verify the paired embedding feedback layout with public model weights."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np


HEAD = runpy.run_path(str(Path(__file__).with_name("screen-radeon-encrypted-vocab.py")))
WIDTH, VOCABULARY, BABY = (HEAD[key] for key in ("WIDTH", "VOCABULARY", "BABY"))
SLOTS = 32768


def paired_feedback(inputs, embeddings):
    """Replay the nonzero slot products of the baby and giant steps."""
    shifts = np.arange(WIDTH).reshape(-1, BABY)
    baby, giant = shifts % BABY, shifts[:, :1]
    packed = {}
    for token, value in inputs:
        index, component = token % SLOTS, token // SLOTS
        packed[index] = packed.get(index, 0j) + (value if component == 0 else 1j * value)
    output = np.zeros(SLOTS, dtype=np.complex128)
    for index, value in packed.items():
        after_baby = (index - baby) % SLOTS
        after_giant = (after_baby - giant) % SLOTS
        channel = after_giant % WIDTH
        real = embeddings[index, channel].astype(np.float64)
        imaginary = embeddings[index + SLOTS, channel].astype(np.float64) if index + SLOTS < VOCABULARY else 0
        np.add.at(output, after_giant, value * (real - 1j * imaginary) / 2)
    return 2 * output.real.reshape(-1, WIDTH).sum(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    args = parser.parse_args()
    _, embeddings = HEAD["head_arrays"](args.head)
    inputs = {
        "first_token": [(0, 1)],
        "last_first_lane_token": [(SLOTS - 1, 1)],
        "first_second_lane_token": [(SLOTS, 1)],
        "last_token": [(VOCABULARY - 1, 1)],
        "paired_mass_at_same_slot": [(1023, 0.875), (SLOTS + 1023, 0.125)],
        "signed_mass_across_tiles": [(0, -0.02), (WIDTH + 1, 0.03), (VOCABULARY - 1, 0.99)],
        "padding_only": [(VOCABULARY, 1), (2 * SLOTS - 1, 1)],
    }
    checked = {}
    for name, masses in inputs.items():
        expected = np.zeros(WIDTH)
        for token, value in masses:
            if token < VOCABULARY:
                expected += value * embeddings[token].astype(np.float64)
        predicted = paired_feedback(masses, embeddings)
        np.testing.assert_allclose(predicted, expected, rtol=2e-15, atol=2e-15)
        checked[name] = float(np.max(np.abs(predicted - expected)))
    print(json.dumps({
        "scope": "Plaintext replay of packed feedback slot products on the public tied embedding table.",
        "checked_values": len(checked) * WIDTH,
        "max_absolute_error_by_case": checked,
        "modeled_geometry": {
            "slots": SLOTS,
            "diagonal_groups": WIDTH // BABY,
            "baby_rotations": BABY - 1,
            "giant_rotations": WIDTH // BABY - 1,
            "tile_sum_rotations": (SLOTS // WIDTH - 1).bit_length(),
            "conjugations": 1,
        },
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
