#!/usr/bin/env python3
"""Verify the replicated layout for two packed selector moments."""

import json

import numpy as np


def main():
    slots, vocabulary, sparse = 32768, 50277, 1024
    ids = np.arange(vocabulary, dtype=np.int64)
    scores = (17 * ids * ids + 23 * ids + 7) % 1031 - 515
    lanes = np.zeros((2, slots), dtype=np.int64)
    lanes.reshape(-1)[:vocabulary] = scores
    packed = lanes.sum(axis=0).astype(np.complex128)
    packed += 1j * np.square(lanes).sum(axis=0)
    rotations = slots.bit_length() - 1
    for bit in range(rotations):
        packed += np.roll(packed, -(1 << bit))
    expected = complex(scores.sum(), np.square(scores).sum())
    np.testing.assert_array_equal(packed, np.full(slots, expected))
    np.testing.assert_array_equal(np.tile(packed[:sparse], slots // sparse), packed)
    if np.array_equal(np.tile(lanes[0, :sparse], slots // sparse), lanes[0]):
        raise ValueError("the dense control must vary across sparse tiles")
    print(json.dumps({
        "scope": "Exact plaintext rotation layout for two packed vocabulary moments.",
        "vocabulary": vocabulary,
        "slots": slots,
        "sparse_slots": sparse,
        "rotations_for_paired_moments": rotations,
        "replicated_score_sum": int(expected.real),
        "replicated_squared_score_sum": int(expected.imag),
        "nonperiodic_score_control_rejected": True,
    }, indent=2))


if __name__ == "__main__":
    main()
