"""Measure plaintext coefficient headroom for a paired CKKS vocabulary refresh."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import struct

import numpy as np

HERE = Path(__file__).parent
LOG_MESSAGE_RATIO = 8
LOG_DEFAULT_SCALE = 35
DISCRIMINATION_MARGIN = 1e-5
NORMALIZING_DIVISOR = 64
GAINS = (1, 2, 4, 8, 16, 32, 64, 128)


def slot_indices(degree):
    power = 1
    indices = np.empty(degree // 2, dtype=np.int64)
    for i in range(len(indices)):
        indices[i] = (power - 1) // 2
        power = (power * 5) % (2 * degree)
    return indices


def coefficients(slots, indices, untwist):
    samples = np.empty(2 * len(slots), dtype=complex)
    samples[indices] = slots
    samples[len(samples) - 1 - indices] = np.conj(slots)
    values = np.fft.fft(samples) * untwist / len(samples)
    if np.max(np.abs(values.imag)) > 1e-12:
        raise ArithmeticError("the CKKS coefficient transform should be real")
    return values.real


def verify_embedding():
    degree = 32
    indices = slot_indices(degree)
    roots = np.exp(2j * np.pi * (2 * indices + 1) / (2 * degree))
    expected = np.arange(degree, dtype=float) / degree - 0.3
    encoded = np.polynomial.polynomial.polyval(roots, expected)
    untwist = np.exp(-1j * np.pi * np.arange(degree) / degree)
    np.testing.assert_allclose(coefficients(encoded, indices, untwist), expected, atol=1e-13, rtol=0)


def analyse(values, slots, q0, observed_error):
    scores = values / NORMALIZING_DIVISOR
    padded = np.zeros(2 * slots)
    padded[:len(scores)] = scores
    packed = padded[:slots] + 1j * padded[slots:]
    margin = float(np.diff(np.partition(scores, -2)[-2:])[0])
    output_error_budget = (margin - DISCRIMINATION_MARGIN) / 2
    quiet_gain = next((gain for gain in GAINS if observed_error / gain < output_error_budget), None)
    degree = 2 * slots
    indices = slot_indices(degree)
    untwist = np.exp(-1j * np.pi * np.arange(degree) / degree)
    nominal_limit = q0 / (2 ** (LOG_MESSAGE_RATIO + LOG_DEFAULT_SCALE))
    centre = scores.mean()
    strategies = {
        "uncentred": packed,
        "shared_mean_subtracted": packed - (centre + 1j * centre),
        "lane_means_subtracted": packed - packed.mean(),
    }
    caps = []
    for name, lanes in strategies.items():
        clear_coefficients = coefficients(lanes, indices, untwist)
        maximum = float(np.max(np.abs(clear_coefficients)))
        candidates = [gain for gain in GAINS if maximum * gain < nominal_limit]
        caps.append({
            "strategy": name,
            "max_clear_coefficient": maximum,
            "max_nominal_gain_in_sweep": max(candidates, default=None),
            "coefficients_above_nominal_range_at_gain_32": int(np.count_nonzero(np.abs(clear_coefficients) * 32 > nominal_limit)),
            "estimated_gain_fits_nominal_range": quiet_gain is not None and quiet_gain in candidates,
        })
    return {
        "winner": int(scores.argmax()),
        "comparison_margin": margin,
        "comparison_error_budget_per_logit": output_error_budget,
        "gain_needed_under_constant_error_assumption": quiet_gain,
        "strategies": caps,
    }


def perturb_selector(values, observed_error):
    selector = runpy.run_path(str(HERE / "screen-radeon-hierarchical-selector.py"))
    schedule = selector["SCHEDULES"]["hierarchy_large_groups"]
    winner = int(values.argmax())
    trials = []
    for gain in (None, 1, 16, 32):
        epsilon = 0 if gain is None else observed_error / gain
        modified = values + epsilon
        modified[winner] -= 2 * epsilon
        for boosts in (2, 4):
            result = selector["screen"](modified, schedule, boosts, 0.5, False)
            match = result["found"] == winner
            trials.append({
                "assumed_gain": gain, "perturbation_per_logit": epsilon, "boost_stages": boosts,
                "selected_token": result["found"], "matches_original": match,
                "mask_l1_error_when_matching_original": result["mask_l1_error"] if match else None,
            })
    return {
        "scope": "A plaintext stress test on one trained score row. An imposed perturbation lowers the reference winner and raises every other logit. Post-gain noise is a conditional calculation from the synthetic real refresh measurement.",
        "reference_winner": winner, "cases": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--probe-out", type=Path)
    args = parser.parse_args()
    prior = json.loads((HERE / "radeon-full-vocab-plaintext.json").read_text())
    refresh = json.loads((HERE / "radeon-selector-refresh.json").read_text())
    wide = refresh["wide_radeon_diagnostic_repeat"]
    geometry = refresh["production_geometry"]["geometries"][-1]
    slots = geometry["slots"]
    q0 = int(geometry["bootstrap_exposure"]["q"][0])
    model = runpy.run_path(str(HERE / "screen-radeon-cutmax.py"))
    hashes = {name: model["HEAD"]["digest"](getattr(args, name)) for name in ("head", "fixture")}
    if any(hashes[name] != prior["inputs"][f"{name}_sha256"] for name in hashes):
        parser.error("the fixtures must match the published digests")
    verify_embedding()
    scores, _ = model["trained_scores"](args.head, args.fixture)
    np.testing.assert_array_equal(scores.argmax(axis=-1), prior["plaintext_head_check"]["greedy_ids_within_tested_rows"])
    observed = wide["max_absolute_error"]
    cases = [analyse(values, slots, q0, observed) for values in scores]
    tightest = min(range(len(cases)), key=lambda index: cases[index]["comparison_margin"])
    chosen_scores = np.asarray(scores[tightest] / NORMALIZING_DIVISOR, dtype="<f8")
    probe = struct.pack("<4sI", b"RVS1", len(chosen_scores)) + chosen_scores.tobytes()
    if args.probe_out:
        args.probe_out.write_bytes(probe)
    print(json.dumps({
        "scope": "Plaintext coefficient headroom for two score lanes packed in one complex ciphertext. The gain estimate assumes unchanged absolute refresh error and uses a separate synthetic real-slot measurement.",
        "inputs": hashes, "slots": slots, "q0": str(q0),
        "log_default_scale": LOG_DEFAULT_SCALE, "log_message_ratio": LOG_MESSAGE_RATIO,
        "public_logit_divisor": NORMALIZING_DIVISOR, "discrimination_margin": DISCRIMINATION_MARGIN,
        "synthetic_real_refresh_max_error": observed, "gain_sweep": GAINS, "cases": cases,
        "tightest_fixture_row": tightest, "probe_sha256": hashlib.sha256(probe).hexdigest(),
        "tightest_fixture_stress": perturb_selector(chosen_scores, observed),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
