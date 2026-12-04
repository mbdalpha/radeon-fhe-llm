"""Compare routed selector layouts on the archived trained score rows."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


ROOT = Path(__file__).resolve().parent
REPLAY = runpy.run_path(str(ROOT / "screen-radeon-router-score-replay.py"))
LEVELS = runpy.run_path(str(ROOT / "plan-radeon-routed-refreshes.py"))
POLYNOMIALS = runpy.run_path(str(ROOT / "screen-radeon-hierarchical-selector.py"))
COEFFICIENTS = POLYNOMIALS["POLISH"], POLYNOMIALS["BOOST"]
CALIBRATION_LIMIT = 3e-5
GEOMETRIES = (64, 128, 256)
RESERVES = tuple(product(range(4, 10), range(5, 10)))


def layout_for(vocabulary, groups):
    tokens = np.array_split(np.arange(vocabulary), groups)
    width = 1 << (len(tokens[0]) - 1).bit_length()
    layout = np.full((groups, width), vocabulary, dtype=np.int32)
    for row, ids in zip(layout, tokens, strict=True):
        row[:len(ids)] = ids
    return layout


def broadcast_shapes(groups, width):
    """Check both lanes of each full-width map against its source group."""
    slots = groups * width // 2
    output = np.arange(slots)
    relative_group = output // width
    direct_real = relative_group * width + relative_group
    direct_imag = direct_real + groups // 2
    np.testing.assert_array_equal(direct_real % groups, relative_group)
    np.testing.assert_array_equal(direct_imag % groups, relative_group + groups // 2)

    def diagonal_count(indices, rows, period):
        return int(np.unique((indices - rows) % period).size)

    direct = {"slots": [slots], "diagonals": [diagonal_count(
        np.concatenate((direct_real, direct_imag)), np.tile(output, 2), slots,
    )]}
    factored = []
    for small in (1 << k for k in range(1, groups.bit_length() - 1)):
        large = groups // small
        first_rows = np.arange(width * small)
        first_sources = first_rows - first_rows % small + first_rows // width % small
        base = output - (output // small % large) * small
        real = base + (relative_group // small) * small
        imag = real + (large // 2) * small
        np.testing.assert_array_equal(first_sources[real % first_rows.size] % groups, relative_group)
        np.testing.assert_array_equal(first_sources[imag % first_rows.size] % groups, relative_group + groups // 2)
        factored.append({"radices": [small, large], "slots": [int(first_rows.size), slots], "diagonals": [
            diagonal_count(first_sources, first_rows, first_rows.size),
            diagonal_count(np.concatenate((real, imag)), np.tile(output, 2), slots),
        ]})
    return {"direct": direct, "factored": min(factored, key=lambda row: (
        sum(row["diagonals"]), sum(a * b for a, b in zip(row["slots"], row["diagonals"], strict=True)),
    ))}


def trim_schedule(scores, gains, rank):
    """Lower one fold at a time using calibration scores only."""
    winner = np.eye(scores.shape[1], dtype=bool)[scores.argmax(axis=1)]

    def qualify(schedule):
        score = rank(schedule)
        if score is None:
            return None
        mask, _, peak = REPLAY["tournament"](scores, schedule, *COEFFICIENTS, gains)
        error = float(np.max(np.sum(np.abs(mask - winner), axis=1)))
        if np.max(peak) > 1 + 1e-12 or error > CALIBRATION_LIMIT:
            return None
        return (score, sum(schedule), error, schedule), mask

    schedule = (2,) * (scores.shape[1].bit_length() - 1)
    best = qualify(schedule)
    if best is None:
        return None
    while True:
        choices = [best]
        for i, boosts in enumerate(schedule):
            if boosts:
                candidate = qualify(schedule[:i] + (boosts - 1,) + schedule[i + 1:])
                if candidate is not None:
                    choices.append(candidate)
        best = min(choices, key=lambda candidate: candidate[0])
        if best[0][-1] == schedule:
            return schedule, best[1]
        schedule = best[0][-1]


def calibrate(scores, layout, floor, broadcast):
    packed = REPLAY["pack"](scores, layout, floor)
    gains = REPLAY["fit"](packed, 2, *COEFFICIENTS, None)
    width = layout.shape[1]
    baseline = (2,) * (width.bit_length() - 1)
    broadcast_level = {"direct": 3, "factored": 4}[broadcast]

    def best_plan(group, local):
        plans = []
        for group_reserve, local_reserve in RESERVES:
            row = LEVELS["routed"](group, local, broadcast, broadcast_level, group_reserve,
                                   local_reserve=local_reserve)
            if row["reply_level"] >= 0:
                plans.append((sum(row["refreshes"].values()), group_reserve, local_reserve, row))
        return min(plans, default=None)

    def rank_group(schedule):
        plan = best_plan(schedule, baseline)
        return plan[0] if plan else None

    group = trim_schedule(packed.max(axis=2), gains[0], rank_group)
    if group is None:
        return {"calibrated": False, "failed_stage": "group_schedule"}
    group_schedule, group_mask = group
    local = np.einsum("rg,rgl->rl", group_mask, packed)

    def rank_local(schedule):
        plan = best_plan(group_schedule, schedule)
        return plan[0] if plan else None

    selected = trim_schedule(local, gains[1], rank_local)
    if selected is None:
        return {"calibrated": False, "failed_stage": "local_schedule"}
    local_schedule, _ = selected
    calibration = REPLAY["replay"](scores, layout, floor, group_schedule, COEFFICIENTS, gains,
                                    local_boosts=local_schedule)
    if not all(row["passed"] for row in calibration):
        return {"calibrated": False, "failed_stage": "combined_mask"}
    _, group_reserve, local_reserve, plan = best_plan(group_schedule, local_schedule)
    return {"calibrated": True, "group_gains": gains[0], "local_gains": gains[1],
            "group_boosts": group_schedule, "local_boosts": local_schedule,
            "group_reserve": group_reserve, "local_reserve": local_reserve,
            "broadcast_input_level": broadcast_level, "level_replay": plan}


def check_holdout(scores, layout, floor, schedule):
    gains = schedule["group_gains"], schedule["local_gains"]
    tests = [("natural", scores, 0), ("oracle_group", scores, REPLAY["HOLDOUT_GROUP_OFFSET"])]
    for offset in REPLAY["HOLDOUT_SCORE_OFFSETS"][1:]:
        tests.append((f"token_{offset:g}", REPLAY["lower_winner"](scores, offset), 0))
    return {name: REPLAY["replay"](rows, layout, floor, schedule["group_boosts"], COEFFICIENTS,
                                    gains, group_offset, local_boosts=schedule["local_boosts"])
            for name, rows, group_offset in tests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prior = json.loads((ROOT / "radeon-router-score-replay.json").read_text())
    digest = hashlib.sha256(args.scores.read_bytes()).hexdigest()
    if digest != prior["score_archive_sha256"]:
        parser.error("score archive differs from the verified calibration and holdout archive")
    vocabulary, floor = prior["vocabulary"], prior["padding_score"]
    layouts = {groups: layout_for(vocabulary, groups) for groups in GEOMETRIES}
    np.testing.assert_array_equal(layouts[256], REPLAY["build_layout"](np.arange(vocabulary)))
    original_order = np.arange(vocabulary + 1)
    fixed_permutation = np.r_[np.random.default_rng(20261204).permutation(vocabulary), vocabulary]
    orders = {"token_order": original_order, "fixed_permutation": fixed_permutation}
    geometry = {}
    with np.load(args.scores, allow_pickle=False) as archive:
        calibration = archive["calibration"]
        for groups, layout in layouts.items():
            shapes = broadcast_shapes(*layout.shape)
            np.testing.assert_array_equal(np.sort(layout[layout != vocabulary]), original_order[:-1])
            schedules = {name: {kind: calibrate(calibration, order[layout], floor, kind) for kind in shapes}
                         for name, order in orders.items()}
            geometry[groups] = {"local_width": layout.shape[1], "broadcasts": shapes, "schedules": schedules}
        holdout = archive["heldout"]
    for groups, report in geometry.items():
        for order, schedules in report["schedules"].items():
            layout = orders[order][layouts[groups]]
            for schedule in schedules.values():
                if not schedule["calibrated"]:
                    continue
                rows = check_holdout(holdout, layout, floor, schedule)
                schedule["heldout_passed"] = {name: sum(row["passed"] for row in cases) for name, cases in rows.items()}
                schedule["passes_holdout"] = all(row["passed"] for cases in rows.values() for row in cases)
                schedule["max_heldout_mask_l1"] = max(
                    row["vocabulary_mask_l1_error"] for cases in rows.values() for row in cases
                )
                schedule["heldout_failures"] = {
                    name: {
                        "outside_interval": sum(not row["within_calibrated_interval"] for row in cases),
                        "mask_above_limit": sum(row["vocabulary_mask_l1_error"] >= REPLAY["ERROR_LIMIT"] for row in cases),
                        "wrong_mask_winner": sum(not row["mask_winner_matches_reference"] for row in cases),
                        "wrong_reply": sum(not row["reply_matches_reference"] for row in cases),
                    }
                    for name, cases in rows.items() if not all(row["passed"] for row in cases)
                }
    args.out.write_text(json.dumps({
        "scope": "Full-width broadcast index checks, float64 oracle routing with trained scores, and a CKKS level replay.",
        "score_archive_sha256": digest, "calibration_rows": len(calibration), "heldout_rows": len(holdout),
        "calibration_mask_l1_limit": CALIBRATION_LIMIT, "geometry": geometry,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
