"""Screen the lane comparison before a full-width encrypted run."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).parent
SLOTS = 32768
VOCABULARY = 50277
PROFILES = [(1, 4), (64, 2), (96, 2), (128, 2), (160, 2)]


def compare(scores, winner, runner, input_error, step, grid):
    observed = scores.copy()
    observed[winner] -= input_error
    observed[runner] += input_error
    valid_pairs = VOCABULARY - SLOTS
    left = observed[:SLOTS]
    right = np.pad(observed[SLOTS:], (0, SLOTS - valid_pairs))
    expected = scores[:SLOTS].copy()
    expected[:valid_pairs] = np.maximum(expected[:valid_pairs], scores[SLOTS:])
    delta = left[:valid_pairs] - right[:valid_pairs]
    results = []
    for gain, boosts in PROFILES:
        maximum_input = float(np.abs(gain * delta).max())
        if maximum_input > 1:
            results.append({"gain": gain, "boosts": boosts, "maximum_comparison_input": maximum_input,
                            "within_comparison_domain": False})
            continue
        gate = np.ones(SLOTS)
        gate[:valid_pairs] = step(grid(gain * delta), boosts)
        maxima = grid(right + gate * (left - right))
        column = int(maxima.argmax())
        token = column + (SLOTS if gate[column] < 0.5 else 0)
        results.append({
            "gain": gain, "boosts": boosts, "maximum_comparison_input": maximum_input,
            "within_comparison_domain": True, "token": token,
            "winner_weight": float(gate[winner % SLOTS] if winner < SLOTS else 1 - gate[winner % SLOTS]),
            "max_pair_value_error": float(np.abs(maxima - expected).max()),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    args = parser.parse_args()
    raw = args.fixture.read_bytes()
    if len(raw) != 8 + VOCABULARY * 8 or raw[:4] != b"RVS1" or int.from_bytes(raw[4:8], "little") != VOCABULARY:
        parser.error("expected a full vocabulary RVS1 score vector")
    scores = np.frombuffer(raw, dtype="<f8", offset=8)
    if not np.all(np.isfinite(scores)):
        parser.error("all scores must be finite")
    runner, winner = (int(token) for token in np.argsort(scores)[-2:])
    opposite_lane = winner ^ SLOTS
    if opposite_lane >= VOCABULARY or opposite_lane == runner:
        parser.error("the pair stress test needs a different valid token in the opposite lane")
    paired = scores.copy()
    paired[runner], paired[opposite_lane] = scores[opposite_lane], scores[runner]

    refresh = json.loads((HERE / "radeon-paired-selector-refresh-gain.json").read_text())
    digest = hashlib.sha256(raw).hexdigest()
    if digest != refresh["fixture_sha256"]:
        parser.error("the stress bound comes from a different score vector")
    error = next(arm["max_absolute_error"] for arm in refresh["arms"] if arm["gain"] == 32)
    circuit = runpy.run_path(str(HERE / "screen-radeon-hierarchical-selector.py"))
    cases = []
    for name, row, competing_token in (("trained", scores, runner), ("leaders_paired", paired, opposite_lane)):
        for amount in (0.0, error):
            cases.append({
                "name": name, "winner": winner, "runner": competing_token,
                "opposing_perturbation_on_top_two": amount,
                "profiles": compare(row, winner, competing_token, amount, circuit["step"], circuit["grid"]),
            })
    print(json.dumps({
        "scope": "Rounded plaintext lane comparison. The stress case moves the runner-up to the winning column in the opposite lane.",
        "fixture_sha256": digest, "valid_pair_count": VOCABULARY - SLOTS,
        "unpaired_slot_count": 2 * SLOTS - VOCABULARY,
        "top_two_margin": float(scores[winner] - scores[runner]), "cases": cases,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
