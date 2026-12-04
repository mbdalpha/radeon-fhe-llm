"""Choose per-fold comparison depths before opening the held-out results."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np


ROOT = Path(__file__).parent
REPLAY = runpy.run_path(str(ROOT / "screen-radeon-router-score-replay.py"))
LEVELS = runpy.run_path(str(ROOT / "plan-radeon-routed-refreshes.py"))
FOLDS = 8
BASELINE = (2,) * FOLDS
CALIBRATION_MASK_LIMIT = 3e-5


def choose(scores, gains, coefficients, level_cost):
    winner = np.eye(scores.shape[1], dtype=bool)[scores.argmax(axis=1)]
    qualified = []
    for schedule in itertools.product((1, 2), repeat=FOLDS):
        mask, _, peaks = REPLAY["tournament"](scores, schedule, *coefficients, gains)
        error = float(np.max(np.sum(np.abs(mask - winner), axis=1)))
        if np.max(peaks) <= 1 + 1e-12 and error <= CALIBRATION_MASK_LIMIT:
            cost, output_level = level_cost(schedule)
            if output_level >= 1:
                qualified.append(((cost, sum(schedule), error, schedule), mask))
    if not qualified:
        raise ValueError("no schedule met the calibration gate")
    (cost, _, error, schedule), mask = min(qualified, key=lambda match: match[0])
    return schedule, mask, {"qualified": len(qualified), "refreshes": cost, "maximum_mask_l1": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vectors", type=Path)
    args = parser.parse_args()
    prior = json.loads(args.replay.read_text())
    budget = json.loads(args.budget.read_text())
    digest = hashlib.sha256(args.scores.read_bytes()).hexdigest()
    if digest != prior["score_archive_sha256"]:
        raise ValueError("score archive differs from the gain-calibration input")
    polynomials = runpy.run_path(str(ROOT / "screen-radeon-hierarchical-selector.py"))
    coefficients = polynomials["POLISH"], polynomials["BOOST"]
    floor = prior["padding_score"]
    gains = tuple(prior["layouts"]["token_order"]["calibrated_two_boosts"][name]
                  for name in ("group_gains", "local_gains"))
    layout = REPLAY["build_layout"](np.arange(prior["vocabulary"]))
    with np.load(args.scores, allow_pickle=False) as archive:
        calibration = archive["calibration"]

        def group_cost(schedule):
            trial = LEVELS["routed"](schedule, BASELINE, "factored", 4, 5)
            calls = trial["refreshes"]
            return (calls["group_comparison_refreshes"] + calls["group_mask_level_restorations"],
                    trial["group_mask_level_before_broadcast"])

        packed = REPLAY["pack"](calibration, layout, floor)
        group_schedule, group_mask, group_report = choose(packed.max(axis=2), gains[0], coefficients, group_cost)
        local = np.einsum("rg,rgl->rl", group_mask, packed)
        exact_group = packed.max(axis=2).argmax(axis=1)
        expect = packed[np.arange(len(packed)), exact_group].argmax(axis=1)
        np.testing.assert_array_equal(local.argmax(axis=1), expect)

        def local_cost(schedule):
            trial = LEVELS["routed"](group_schedule, schedule, "factored", 4, 5)
            return trial["refreshes"]["local_comparison_refreshes"], trial["vocabulary_mask_level"]

        local_schedule, _, local_report = choose(local, gains[1], coefficients, local_cost)
        calibration_rows = REPLAY["replay"](calibration, layout, floor, group_schedule, coefficients, gains,
                                           local_boosts=local_schedule)
        if not all(row["passed"] for row in calibration_rows):
            raise ValueError("the combined masks did not meet the calibration gate")
        # Held-out scores are loaded only after both schedules have been fixed.
        holdout = archive["heldout"]

    def replay_input(values, oracle_offset=0):
        return REPLAY["replay"](values, layout, floor, group_schedule, coefficients, gains, oracle_offset,
                                local_boosts=local_schedule)

    checks = {"natural": replay_input(holdout)}
    for offset in REPLAY["HOLDOUT_SCORE_OFFSETS"][1:]:
        checks[f"token_{offset:g}"] = replay_input(REPLAY["lower_winner"](holdout, offset))
    checks["oracle_group"] = replay_input(holdout, REPLAY["HOLDOUT_GROUP_OFFSET"])
    planned = LEVELS["routed"](group_schedule, local_schedule, "factored", 4, 5)
    sparse = sum(planned["refreshes"].values()) - 1
    predicted = budget["reference_full_context_mean_seconds"] + sparse * budget["reference_sparse_context_mean_seconds"]
    result = {
        "scope": "Full-width float64 oracle routing with a CKKS level replay. The learned router and device latency are outside this check.",
        "score_archive_sha256": digest, "layout": "token_order",
        "schedules_screened_per_tournament": 2**FOLDS, "calibration_mask_l1_limit": CALIBRATION_MASK_LIMIT,
        "group_boosts": group_schedule, "local_boosts": local_schedule,
        "group_calibration": group_report, "local_calibration": local_report,
        "calibration_checked": len(calibration_rows),
        "heldout_checks": checks,
        "heldout_passed": {name: sum(row["passed"] for row in rows) for name, rows in checks.items()},
        "candidate_refresh_wall_seconds_at_reference_means": predicted,
        "level_replay": planned,
        "passes_holdout": all(row["passed"] for rows in checks.values() for row in rows),
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.vectors and result["passes_holdout"]:
        REPLAY["write_vectors"](args.vectors, holdout, floor, gains)
        fixture = json.loads(args.vectors.read_text())
        fixture.update(group_boosts=group_schedule, local_boosts=local_schedule)
        args.vectors.write_text(json.dumps(fixture, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
