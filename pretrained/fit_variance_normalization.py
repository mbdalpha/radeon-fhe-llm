"""Fit variance polynomials from the metadata for an exported checkpoint."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


WIDTH = 1024
BLOCKS = 24
TARGET_ERROR = 5e-5
DEGREES = (3, 7, 15, 31)


def inspect_norm(norm):
    lower, upper = norm["mean_square_plus_epsilon_interval"]
    if not math.isfinite(lower) or not math.isfinite(upper) or not 0 < lower < upper:
        raise ValueError("the calibration interval must have positive finite bounds in increasing order")
    amplitude = math.floor(math.sqrt(2.0 / ((upper - lower) * WIDTH)))
    if amplitude < 1:
        return {"amplitude": amplitude, "fits": False, "reason": "interval exceeds width two"}
    slot_factor = WIDTH * amplitude**2
    transformed_upper = -1.0 + slot_factor * (upper - lower)
    if transformed_upper > 1.0 + 1e-12:
        raise ValueError("the calibration interval exceeds the Chebyshev input domain")
    points = np.linspace(-1.0, transformed_upper, 8193)

    def exact_factor(t):
        return 1.0 / (amplitude * np.sqrt(lower + (t + 1.0) / slot_factor))

    exact = exact_factor(points)
    method = "expanded"
    for degree in DEGREES:
        coefficients = np.polynomial.chebyshev.chebinterpolate(exact_factor, degree)
        fitted = np.polynomial.chebyshev.chebval(points, coefficients)
        error = float(np.max(np.abs(fitted / exact - 1.0)))
        if error <= TARGET_ERROR:
            break
    if error > TARGET_ERROR:
        # A small change to the fit interval can redistribute approximation
        # error. Bound the coefficient norm when converting back to [-1, 1].
        max_norm = 2.0 * np.sum(np.abs(coefficients))
        for fit_upper in (0.99, 0.98, 0.97, 0.96, 0.95, 0.92, 0.9, 0.85, 0.8):
            if fit_upper < transformed_upper:
                break
            polynomial = np.polynomial.Chebyshev.interpolate(
                exact_factor, degree, domain=(-1.0, fit_upper)
            )
            candidate = polynomial.convert(domain=(-1.0, 1.0)).coef
            fitted = np.polynomial.chebyshev.chebval(points, candidate)
            candidate_error = float(np.max(np.abs(fitted / exact - 1.0)))
            if np.sum(np.abs(candidate)) <= max_norm and candidate_error < error:
                coefficients, error = candidate, candidate_error
                method = f"fit upper {fit_upper:g}"
            if error <= TARGET_ERROR:
                break
    return {
        "amplitude": amplitude,
        "bias": (1e-5 - lower) * slot_factor - 1.0,
        "degree": degree,
        "method": method,
        "coefficients": coefficients.tolist(),
        "coefficient_l1": float(np.sum(np.abs(coefficients))),
        "old_degree": norm["degree"],
        "calibration_error": error,
        "fits": error <= TARGET_ERROR,
        "span_factor": 2.0 / (transformed_upper + 1.0),
        "previous_levels": 3 + norm["degree"].bit_length(),
        "candidate_levels": 2 + degree.bit_length(),
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path("pretrained/work/full"),
                        help="directory with metadata from export_block.py --layers 24")
    parser.add_argument("--first-block", type=int, default=0, help="first zero-based block to include")
    parser.add_argument("--last-block", type=int, default=BLOCKS - 1, help="last zero-based block to include")
    args = parser.parse_args()
    if not 0 <= args.first_block <= args.last_block < BLOCKS:
        parser.error(f"choose consecutive block indices between 0 and {BLOCKS - 1}")
    rows = []
    source = None
    for index in range(args.first_block, args.last_block + 1):
        name = f"pbd430a-block-{index:02d}.json" if index else "pbd430a-block.json"
        path = args.fixtures / name
        data = json.loads(path.read_text())
        if data["block_index"] != index:
            raise ValueError(f"{path.name}: expected block {index}")
        provenance = data["checkpoint_sha256"], data["calibration_corpus_sha256"]
        if source is None:
            source = provenance
        if provenance != source:
            raise ValueError(f"{path.name}: checkpoint or calibration corpus differs from block 0")
        for site, norm in zip(("time", "channel"), data["norms"], strict=True):
            if norm["site"] != f"{site}_mix":
                raise ValueError(f"{path.name}: expected {site} normalization metadata")
            rows.append({"block": index - args.first_block, "site": site, **inspect_norm(norm)})
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
