"""Screen a degree-31 replacement for two comparison polynomials."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from numpy.polynomial.chebyshev import chebfit, chebval


HERE = Path(__file__).parent
REPLACEMENT_STAGE = 4
PER_LOGIT_STRESS = (0., 3e-6, 6e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="NPZ archive with calibration and heldout score arrays")
    args = parser.parse_args()
    shorter = json.loads((HERE / "radeon-short-comparisons-device.json").read_text())
    gains = shorter["comparison_gains_by_stage"]
    boosts = shorter["comparison_boosts_by_stage"]
    polys = runpy.run_path(str(HERE / "screen-radeon-hierarchical-selector.py"))
    boost, polish = polys["BOOST"], polys["POLISH"]
    screen = runpy.run_path(str(HERE / "screen-radeon-short-comparisons.py"))["screen"]
    planner = runpy.run_path(str(HERE / "plan-radeon-selector-refresh.py"))["schedule"]
    nodes = np.cos(np.pi * (np.arange(512) + .5) / 512)
    combined = chebfit(nodes, chebval(chebval(nodes, polish), polish), list(range(1, 32, 2)))
    measured_counts = planner(boosts, allow_early=False)
    for key in ("full_context_refreshes", "sparse_context_refreshes"):
        if measured_counts[key] != shorter[key]:
            raise ValueError(f"selector planner baseline differs from measured {key}")

    arms = []
    with np.load(args.scores, allow_pickle=False) as archive:
        rows = {name: archive[name] for name in ("calibration", "heldout")}
    if any(values.ndim != 2 or values.shape[1] != 50277 or not np.isfinite(values).all()
           for values in rows.values()):
        raise ValueError("the archive must contain finite rows of 50,277 normalized scores")
    for stages in ((), (REPLACEMENT_STAGE,), tuple(range(len(boosts)))):
        composition = [(combined,) if i in stages else (polish, polish) for i in range(len(boosts))]
        depths = [tuple((len(poly) - 1).bit_length() for poly in stage) for stage in composition]
        plan = planner(boosts, allow_early=True, polish_depths_by_stage=depths)
        passed, worst_score, worst_mask = 0, 0., 0.
        for values in rows.values():
            for source in values:
                winner = int(source.argmax())
                for epsilon in PER_LOGIT_STRESS:
                    stressed = source + epsilon
                    stressed[winner] -= 2 * epsilon
                    if stressed.argmax() != winner:
                        raise ValueError("the perturbation changed the reference winner")
                    ok, _, detail = screen(stressed, gains, boosts, boost, polish, composition)
                    if detail is None:
                        raise ValueError("a comparison exceeded the fixed polynomial domain")
                    passed += ok
                    worst_score = max(worst_score, detail["max_stage_error"])
                    worst_mask = max(worst_mask, detail["mask_l1"])
        arms.append({
            "replacement_stages": stages,
            "cases_passed": passed,
            "worst_stage_score_absolute_error": worst_score,
            "worst_mask_l1_error": worst_mask,
            "planned_wide_refreshes": plan["full_context_refreshes"],
            "planned_sparse_refreshes": plan["sparse_context_refreshes"],
            "early_fold_stages": plan["early_fold_stages"],
        })
    print(json.dumps({
        "scope": "Float64 score replay and CKKS level accounting.",
        "score_archive_sha256": hashlib.sha256(args.scores.read_bytes()).hexdigest(),
        "rows_by_split": {name: len(values) for name, values in rows.items()},
        "per_logit_stress": PER_LOGIT_STRESS,
        "reference_chebyshev_coefficients": polish.tolist(),
        "combined_chebyshev_coefficients": combined.tolist(),
        "arms": arms,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
