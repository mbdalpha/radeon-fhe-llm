#!/usr/bin/env python3
"""Check per-block scan offsets against the trained recurrence without encryption."""

import argparse
import json
from pathlib import Path

import numpy as np

from screen_radeon_scan_balance import channels

WINDOW = 32
STEPS = 3 * WINDOW + 1


def simulate(inputs, decay, gain, direct, offsets):
    injection = 1 - decay
    latest = injection / decay**WINDOW
    earliest_readout = np.maximum(np.abs(gain) * decay, np.abs(direct) * decay / injection)
    state_scale = np.ones_like(decay)
    nonzero = earliest_readout > 0
    exponent = np.rint((np.log2(earliest_readout[nonzero]) - np.log2(latest[nonzero])) / 2)
    state_scale[nonzero] = np.exp2(np.maximum(0, exponent))
    phase = offsets.copy()
    running = np.zeros_like(decay)
    checkpoint = np.zeros_like(decay)
    saved = np.zeros(len(offsets), dtype=bool)
    native = np.zeros_like(decay)
    largest_hidden_error = 0.0
    largest_readout_error = 0.0
    largest_checkpoint_error = 0.0
    renewals = []
    for projected in inputs:
        renewals.append(int(np.count_nonzero(saved)))
        running[saved] = checkpoint[saved] * state_scale[saved]
        power = decay ** (phase[:, None] + 1)
        input_factor = state_scale * injection / power
        weighted = input_factor * projected
        running += weighted
        physical_state = running * power / state_scale
        result = gain * physical_state + direct / input_factor * weighted

        native = decay * native + injection * projected
        reference = gain * native + direct * projected
        hidden_gap = np.abs(physical_state - native)
        largest_hidden_error = max(largest_hidden_error, float(np.max(hidden_gap)))
        largest_readout_error = max(largest_readout_error, float(np.max(np.abs(result - reference))))
        saved = phase == WINDOW - 1
        checkpoint[saved] = physical_state[saved]
        if np.any(saved):
            largest_checkpoint_error = max(largest_checkpoint_error, float(np.max(hidden_gap[saved])))
        phase = (phase + 1) % WINDOW

    positions = np.arange(2, len(inputs) + 1)
    expected = ((positions[:, None] - 1 + offsets) % WINDOW == 0).sum(axis=1)
    np.testing.assert_array_equal(renewals, np.concatenate(([0], expected)))
    steady = renewals[WINDOW:3 * WINDOW]
    return {
        "offsets_by_block": offsets.tolist(),
        "max_abs_state_error": largest_hidden_error,
        "max_abs_readout_error": largest_readout_error,
        "max_abs_checkpoint_error": largest_checkpoint_error,
        "first_steady_state_cycle_positions": [WINDOW + 1, 2 * WINDOW],
        "first_steady_state_cycle_renewals": steady[:WINDOW],
        "steady_state_cycle_totals": [sum(steady[:WINDOW]), sum(steady[WINDOW:])],
        "peak_renewals_per_position": max(steady),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="directory with the 24 weights-only blocks")
    args = parser.parse_args()
    trained = np.asarray(list(channels(args.model))).reshape(24, 1024, 5)
    block_ids, channel_ids = trained[..., 0], trained[..., 1]
    decay, gain, direct = (trained[..., i] for i in range(2, 5))
    positions = np.arange(1, STEPS + 1)[:, None, None]
    inputs = 0.7 * np.sin(0.13 * positions + 0.17 * block_ids + 0.27 * channel_ids)
    inputs += 0.2 * np.cos(0.31 * positions - 0.19 * block_ids + 0.11 * channel_ids)
    offsets = np.arange(len(trained)) * WINDOW // len(trained)
    aligned = simulate(inputs, decay, gain, direct, np.zeros(len(trained), dtype=int))
    staggered = simulate(inputs, decay, gain, direct, offsets)
    for arm in (aligned, staggered):
        assert arm["steady_state_cycle_totals"] == [len(trained)] * 2
        assert max(arm["max_abs_state_error"], arm["max_abs_readout_error"],
                   arm["max_abs_checkpoint_error"]) < 1e-12
    assert aligned["peak_renewals_per_position"] == len(trained)
    assert staggered["peak_renewals_per_position"] == 1
    print(json.dumps({
        "trained_channels": int(decay.size),
        "positions_simulated": STEPS,
        "window": WINDOW,
        "input_scope": "Deterministic bounded projection values with trained scan coefficients. Float64 only.",
        "aligned": aligned,
        "staggered": staggered,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
