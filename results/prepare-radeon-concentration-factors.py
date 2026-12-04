"""Export plaintext comparison gates for the encrypted mask-product check."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from numpy.polynomial.chebyshev import chebval


HERE = Path(__file__).parent
SLOTS = 32768
VOCABULARY = 50277


def export_factors(scores, profile, planner, polynomials):
    gains = profile["comparison_gains_by_stage"]
    boosts = profile["comparison_boosts_by_stage"]
    plan = planner["schedule"](boosts, allow_early=False)
    boost, polish = polynomials["BOOST"], polynomials["POLISH"]

    def compare(delta, stage):
        value = delta * gains[stage]
        if np.max(np.abs(value)) > 1:
            raise ValueError("input is outside the comparison polynomial interval")
        for coefficients in [boost] * boosts[stage] + [polish] * 2:
            value = chebval(value, coefficients)
        return (1 + value) * .5

    valid_right = VOCABULARY - SLOTS
    left, right = np.pad(scores, (0, 2 * SLOTS - VOCABULARY)).reshape(2, SLOTS)
    lane_gate = np.ones(SLOTS)
    lane_gate[:valid_right] = compare(left[:valid_right] - right[:valid_right], 0)
    value = right + lane_gate * (left - right)
    first_level, _ = planner["compare"](11, boosts[0], 6)
    factors = [{"level": first_level - 1, "weights": lane_gate.tolist()}]
    for stage, row in enumerate(plan["stages"][1:], 1):
        left, right = value.reshape(2, -1)
        delta = left - right
        gate = compare(delta, stage)
        before = 12 if row["input_refresh"] else row["input_level"]
        level, _ = planner["compare"](before, boosts[stage], 5)
        factors.append({"level": level, "weights": np.concatenate((gate, 1 - gate)).tolist()})
        value = right + gate * delta
    return {"winner": int(scores.argmax()), "factors": factors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="NPZ archive with a heldout array of normalized scores")
    parser.add_argument("output", type=Path)
    parser.add_argument("row", type=int, choices=(0, 1))
    args = parser.parse_args()
    profile = json.loads((HERE / "radeon-short-comparisons-device.json").read_text())
    planner = runpy.run_path(str(HERE / "plan-radeon-selector-refresh.py"))
    polynomials = runpy.run_path(str(HERE / "screen-radeon-hierarchical-selector.py"))
    with np.load(args.archive, allow_pickle=False) as archive:
        source = archive["heldout"][args.row]
    if source.shape != (VOCABULARY,) or not np.isfinite(source).all():
        raise ValueError("the score row must contain 50,277 finite normalized values")
    winner = int(source.argmax())
    stressed = source + 6e-6
    stressed[winner] -= 12e-6
    if stressed.argmax() != winner:
        raise ValueError("the perturbation changed the reference winner")
    result = export_factors(stressed, profile, planner, polynomials)
    args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
