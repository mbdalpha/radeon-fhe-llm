"""Plan CKKS refresh points for the measured Radeon vocabulary selector."""

import argparse
import json
from pathlib import Path
import re


BOOTSTRAP_LEVEL = 13
WIDE_SLOTS = 32768
SPARSE_SLOTS = 1024
BOOST_DEPTH = 6
POLISH_DEPTH = 4


def compare(level, boosts, reserve, polish_depths=(POLISH_DEPTH, POLISH_DEPTH)):
    depths = [BOOST_DEPTH] * boosts + list(polish_depths)
    refreshes = 0
    for index, depth in enumerate(depths):
        needed = depth + (reserve if index == len(depths) - 1 else 0)
        if level < needed:
            level = BOOTSTRAP_LEVEL
            refreshes += 1
        level -= depth
    return level, refreshes


def schedule(boosts, allow_early, polish_depths_by_stage=None, *, fold_levels=2):
    if polish_depths_by_stage is None:
        polish_depths_by_stage = [(POLISH_DEPTH, POLISH_DEPTH)] * len(boosts)
    if len(boosts) != len(polish_depths_by_stage):
        raise ValueError("the polish depths must cover every selector stage")
    weight, refreshes = compare(BOOTSTRAP_LEVEL - 2, boosts[0], 6, polish_depths_by_stage[0])
    level = min(weight - 1, BOOTSTRAP_LEVEL - 1) - 1
    lane = {
        "stage": 0, "active_slots": WIDE_SLOTS, "output_level": level,
        "input_refresh": True, "refreshes": refreshes + 1,
    }
    paths = {level: ((lane["refreshes"], 0), [], [lane])}
    for stage, count in enumerate(boosts[1:], 1):
        active_slots = WIDE_SLOTS >> (stage - 1)
        next_paths = {}
        for incoming, (prior_counts, prior_early, prior_rows) in paths.items():
            choices = (True,) if incoming < 3 else ((False, True) if allow_early else (False,))
            for input_refresh in choices:
                before = BOOTSTRAP_LEVEL - 1 if input_refresh else incoming
                weight, comparison_refreshes = compare(before, count, 5, polish_depths_by_stage[stage])
                remaining = min(before, weight) - fold_levels
                refreshes = comparison_refreshes + int(input_refresh)
                wide, sparse = prior_counts
                if active_slots > SPARSE_SLOTS:
                    wide += refreshes
                else:
                    sparse += refreshes
                early = [*prior_early, stage] if input_refresh and incoming >= 3 else prior_early
                previous = next_paths.get(remaining)
                if previous is not None and (wide, sparse, len(early), early) >= (
                    *previous[0], len(previous[1]), previous[1]
                ):
                    continue
                row = {
                    "stage": stage, "active_slots": active_slots, "input_level": incoming,
                    "output_level": remaining, "input_refresh": input_refresh, "refreshes": refreshes,
                }
                next_paths[remaining] = ((wide, sparse), early, [*prior_rows, row])
        paths = next_paths
    (wide, sparse), early, rows = min(paths.values(), key=lambda path: (*path[0], len(path[1]), path[1]))
    return {
        "full_context_refreshes": wide, "sparse_context_refreshes": sparse,
        "refreshes": wide + sparse, "early_fold_stages": early, "stages": rows,
    }


def check_counts(planned, measured):
    if not measured["passed"] or not measured["first_block_feedback"]["passed"]:
        raise ValueError("the measured selector and recurrent feedback must pass")
    for name in ("full_context_refreshes", "sparse_context_refreshes", "refreshes"):
        if planned[name] != measured[name]:
            raise ValueError(f"level replay differs from the measured {name}")
    if [row["refreshes"] for row in planned["stages"][1:]] != measured["fold_refreshes_by_stage"]:
        raise ValueError("level replay differs from measured refresh counts by fold")


def route_tail(plan, tail_slots):
    tail_refreshes = sum(row["refreshes"] for row in plan["stages"] if row["active_slots"] <= tail_slots)
    return {
        "wide_context_refreshes": plan["full_context_refreshes"],
        "sparse_context_refreshes": plan["sparse_context_refreshes"] - tail_refreshes,
        "tail_context_slots": tail_slots,
        "tail_context_refreshes": tail_refreshes,
    }


def packed_shallow_schedules(boosts, measured_tail):
    tail_refreshes = {check["refreshes"] for check in measured_tail["checks"] if check["arm"] == "packed-shallow"}
    if not measured_tail["passed"] or tail_refreshes != {2}:
        raise ValueError("the packed tail evidence must show two refreshes in every checked candidate")
    tail_slots = 32
    # Keep the lane comparison and the folds down to 32 slots.
    prefix = boosts[:(WIDE_SLOTS // tail_slots).bit_length()]
    variants = {
        "baseline": schedule(prefix, allow_early=False),
        "early": schedule(prefix, allow_early=True),
        "combined_polish": schedule(prefix, allow_early=True, polish_depths_by_stage=[
            (5,) if stage == 4 else (POLISH_DEPTH, POLISH_DEPTH) for stage in range(len(prefix))
        ]),
    }
    for plan in variants.values():
        plan["sparse_context_refreshes"] += 2
        plan["refreshes"] += 2
    return {
        "scope": "Modeled prefix refreshes with two sparse refreshes for the packed 32-candidate tail. The combined-polish arm changes the comparison polynomial at stage four.",
        "tail_slots": tail_slots,
        "tail_sparse_refreshes": 2,
        **variants,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    result_dir = Path(__file__).resolve().parent
    parser.add_argument("--control", type=Path, default=result_dir / "radeon-projected-recurrent-feedback.json")
    parser.add_argument("--shorter", type=Path, default=result_dir / "radeon-short-comparisons-device.json")
    parser.add_argument("--shorter-trace", type=Path, help="optional OpenCL test log for checking each fold's output level")
    parser.add_argument("--packed-shallow", action="store_true", help="plan the binary prefix ending at the packed 32-candidate tail")
    args = parser.parse_args()
    try:
        control = json.loads(args.control.read_text())
        shorter = json.loads(args.shorter.read_text())
        boosts = shorter["comparison_boosts_by_stage"]
        if len(boosts) != 16 or any(count not in (1, 2) for count in boosts):
            raise ValueError("the measured shorter profile must cover all 16 comparisons")
        original = schedule([2] * len(boosts), allow_early=False)
        measured = schedule(boosts, allow_early=False)
        check_counts(original, control)
        check_counts(measured, shorter)
        if args.shorter_trace:
            pairs = re.findall(r"folded to (\d+) active slots at level (\d+)", args.shorter_trace.read_text())
            actual = [tuple(map(int, pair)) for pair in pairs]
            expected = [(row["active_slots"] // 2, row["output_level"]) for row in measured["stages"][1:]]
            if actual != expected:
                raise ValueError("level replay differs from the measured output levels by fold")
        if args.packed_shallow:
            tail = json.loads((result_dir / "radeon-packed-tail-shallow-device.json").read_text())
            print(json.dumps(packed_shallow_schedules(boosts, tail), indent=2, allow_nan=False))
            return
        planned = schedule(boosts, allow_early=True)
        fused_fold_screen = schedule(boosts, allow_early=True, fold_levels=1)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Refresh planning failed. {error}\n")
    print(json.dumps({
        "scope": "Count refreshes from the CKKS level budget. The early, narrow-tail and one-level fold schedules are predictions.",
        "control_replay": original, "shorter_replay": measured, "early_refresh_plan": planned,
        "shorter_profile_with_narrow_tail": route_tail(measured, 32),
        "one_level_fold_screen": fused_fold_screen,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
