"""Bound the effect of paired-refresh perturbations on trained normalization inputs."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import struct

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebval

RMS_EPSILON = 1e-5
INTERMEDIATE_GATE = 2e-5


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_norms(path):
    """Read both normalization records and their gains without loading dense weights."""
    with path.open("rb") as stream:
        tag, width, hidden, sequences, steps = struct.unpack("<4sIIII", stream.read(20))
        if (width, hidden, sequences, steps) != (1024, 4096, 0, 0) or tag not in (b"RCW1", b"RCW2"):
            raise ValueError(f"{path.name} has an unexpected weight header")
        specs = []
        for _ in range(2):
            count, lower, upper = struct.unpack("<Idd", stream.read(20))
            if count not in (4, 8, 16, 32) or not 0 < lower < upper:
                raise ValueError(f"{path.name} has an invalid normalization record")
            specs.append((lower, upper, np.frombuffer(stream.read(8 * count), dtype="<f8")))
        stream.seek(16 * width * width, 1)
        time_gain = np.frombuffer(stream.read(8 * width), dtype="<f8")
        stream.seek(8 * (7 * width + 3 * width * hidden), 1)
        channel_gain = np.frombuffer(stream.read(8 * width), dtype="<f8")
        return tag == b"RCW2", specs, (time_gain, channel_gain)


def formula(site, spec, gain, fit, residual_level):
    lower, upper, coefficients = spec
    depth = 3 + (len(coefficients) - 1).bit_length()
    if site == "time":
        fitted = len(coefficients) > 16 and fit["fits"]
    else:
        fitted = residual_level - depth < 6
        if fitted and not fit["fits"]:
            raise ValueError("the channel evaluator requires its fitted polynomial")
    if fitted:
        amplitude = fit["amplitude"]
        alpha = amplitude**2
        bias = fit["bias"]
        if abs(bias - ((RMS_EPSILON - lower) * gain.size * alpha - 1)) > 1e-12:
            raise ValueError("variance bias does not match the model interval")
        if gain.size * alpha * (upper - lower) > 2 + 1e-12:
            raise ValueError("fitted variance scale exceeds the intended interval")
        return np.array(fit["coefficients"]), alpha, bias, amplitude * gain, "fitted"
    span = upper - lower
    return coefficients, 2 / (span * gain.size), (2 * RMS_EPSILON - lower - upper) / span, gain, "original"


def sensitivity(x, expected, coefficients, alpha, bias, gain, stress):
    s = alpha * float(x @ x) + bias
    derivative = coefficients
    taylor = []
    for order in range(len(coefficients)):
        taylor.append(float(chebval(s, derivative)) / math.factorial(order))
        derivative = chebder(derivative)
    constant = taylor[0]
    weighted = x * gain
    y = constant * weighted
    reference_error = float(np.max(np.abs(y - expected)))
    if reference_error > 2e-7:
        raise ValueError(f"normalization does not match archived values: {reference_error:.3g}")

    gains = np.abs(gain)
    weights = np.abs(weighted)
    absolute_input_sum = float(np.sum(np.abs(x)))
    series = np.abs(taylor)
    series[0] = 0

    def bound(epsilon):
        radius = alpha * (2 * epsilon * absolute_input_sum + x.size * epsilon * epsilon)
        polynomial_change = float(np.polynomial.polynomial.polyval(radius, series))
        delta = gains * epsilon * abs(constant) + (weights + gains * epsilon) * polynomial_change
        return float(np.max(delta)), radius

    # Pick a deterministic witness from the most sensitive Jacobian row.
    common = 2 * alpha * taylor[1] * weighted
    diagonal = gain * constant
    row_size = np.abs(common) * (absolute_input_sum - np.abs(x)) + np.abs(diagonal + common * x)
    worst = int(np.argmax(row_size))
    row = common[worst] * x
    row[worst] += diagonal[worst]

    def evaluate(values):
        return gain * values * chebval(alpha * np.sum(values * values) + bias, coefficients)

    lower, upper = 0.0, stress[-1] * 64
    for _ in range(45):
        middle = (lower + upper) / 2
        predicted, radius = bound(middle)
        if predicted <= INTERMEDIATE_GATE and abs(s) + radius <= 1 + 1e-12:
            lower = middle
        else:
            upper = middle
    cases = []
    for epsilon in stress:
        upper_error, radius = bound(epsilon)
        real = evaluate(x + epsilon * np.sign(row))
        imaginary = evaluate(x + 1j * epsilon * np.sign(row))
        observed = float(max(np.max(np.abs(real - y)), np.max(np.abs(imaginary - y))))
        if observed > upper_error * (1 + 2e-6) + 1e-12:
            raise ValueError(f"constructed direction exceeded bound: {observed:g} > {upper_error:g}")
        cases.append({
            "epsilon": epsilon, "bounded_output_difference": upper_error, "witness_output_difference": observed,
            "stays_in_configured_interval": abs(s) + radius <= 1 + 1e-12,
            "passes_conditional_bound": upper_error <= INTERMEDIATE_GATE and abs(s) + radius <= 1 + 1e-12,
            "witness_exceeds_gate": observed > INTERMEDIATE_GATE,
        })
    return {
        "polynomial_input": s, "reference_absolute_error": reference_error,
        "max_certified_epsilon_in_search_range": lower, "tests": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "activations", "activation-report", "oracle", "paired-device", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    oracle = json.loads(args.oracle.read_text())
    activation_report = json.loads(args.activation_report.read_text())
    manifest_path = args.export / "export.json"
    fits_path = args.export / "fits.json"
    if digest(manifest_path) != oracle["export_sha256"] or digest(fits_path) != oracle["fits_sha256"]:
        raise ValueError("export or normalization fits differ from the checked Radeon oracle")
    manifest = json.loads(manifest_path.read_text())
    if manifest["checkpoint_sha256"] != oracle["checkpoint_sha256"]:
        raise ValueError("the manifest describes a different trained model")
    prompt = oracle["prompt_token_ids"]
    if len(prompt) != 2 or activation_report["input_ids"] != prompt + oracle["generated_token_ids"][:-1]:
        raise ValueError("the archived activations do not use the checked prefill and continuation")
    paired = json.loads(args.paired_device.read_text())
    measured_input_gap = max(pair["max_difference"] for pair in paired["timed_pairs"])
    stress = [math.ldexp(measured_input_gap, -power) for power in range(10, -1, -1)]
    fits = {(f["block"], f["site"]): f for f in json.loads(fits_path.read_text())}
    parallel_blocks = set(oracle["parallel_blocks"])
    residual_level = oracle["residual_modulus_primes"] - 1
    sites = []

    with np.load(args.activations, allow_pickle=False) as archive:
        for block in range(24):
            name = f"pbd430a-block-{block:02d}.bin" if block else "pbd430a-block.bin"
            parallel, specs, gains = read_norms(args.export / "model" / name)
            if parallel != (block in parallel_blocks):
                raise ValueError(f"parallel normalization mismatch in block {block}")
            vectors = archive[f"block_{block}_wider"]
            if vectors.shape != (len(activation_report["input_ids"]), 6, 1024) or not np.isfinite(vectors).all():
                raise ValueError(f"invalid trained archive in block {block}")
            for index, (site, source, output, eligible) in enumerate((
                ("time", 0, 1, block > 0),
                ("channel", 3, 4, not parallel),
            )):
                if not eligible:
                    continue
                params = formula(site, specs[index], gains[index], fits[block, site], residual_level)
                cases = [sensitivity(vector[source], vector[output], *params[:-1], stress) for vector in vectors[:len(prompt)]]
                sites.append({"block": block, "site": site, "normalization": params[-1], "positions": cases})

    if len(sites) != 35:
        raise ValueError("normalization sites differ from the 70-refresh prefill schedule")
    rows = []
    for i, epsilon in enumerate(stress):
        bound_pass = [site for site in sites if all(row["tests"][i]["passes_conditional_bound"] for row in site["positions"])]
        witness_fail = [site for site in sites if any(row["tests"][i]["witness_exceeds_gate"] for row in site["positions"])]
        rows.append({"epsilon": epsilon, "sites_passing_conditional_bound": len(bound_pass),
                     "sites_with_constructed_violation": len(witness_fail)})
    limits = [
        {"block": site["block"], "site": site["site"], "normalization": site["normalization"],
         "conditional_input_error_limit": min(p["max_certified_epsilon_in_search_range"] for p in site["positions"]),
         "worst_constructed_output_difference_at_smallest_radius": max(
             p["tests"][0]["witness_output_difference"] for p in site["positions"]
         )}
        for site in sites
    ]
    limits.sort(key=lambda row: row["conditional_input_error_limit"])
    summary = {
        "scope": "Conditional float64 sensitivity bounds at the normalization input on the two-token trained public prefill. The input perturbation limit is a scenario, not a CKKS guarantee. Bounds exclude errors from encrypted evaluation and subsequent layers.",
        "checkpoint_sha256": oracle["checkpoint_sha256"], "export_sha256": digest(manifest_path),
        "fits_sha256": digest(fits_path), "archived_activations_sha256": digest(args.activations),
        "paired_device_report_sha256": digest(args.paired_device), "prompt_positions": len(prompt),
        "scheduled_normalization_pairs": len(sites), "intermediate_gate": INTERMEDIATE_GATE,
        "max_paired_device_difference": measured_input_gap,
        "maximum_normalization_reference_error": max(p["reference_absolute_error"] for row in sites for p in row["positions"]),
        "input_error_limit_for_all_sites": limits[0]["conditional_input_error_limit"],
        "best_site_input_error_limit": limits[-1]["conditional_input_error_limit"],
        "screen": rows, "sites_ordered_by_conditional_input_error_limit": limits,
    }
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
