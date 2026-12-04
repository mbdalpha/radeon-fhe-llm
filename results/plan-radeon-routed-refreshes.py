"""Replay the routed tournament's CKKS levels and calculate a refresh-only budget."""

import argparse
import json
import math
from pathlib import Path


BOOT_LEVEL = 13
BOOST_DEPTH = 6
POLISH_DEPTH = 4


def product_level(levels):
    while len(levels) > 1:
        pairs = zip(levels[::2], levels[1::2])
        next_levels = [min(a, b) - 1 for a, b in pairs]
        if len(levels) % 2:
            next_levels.append(levels[-1])
        levels = next_levels
    return levels[0]


def tournament(boosts_by_fold, score_level, reserve):
    refreshes = []
    factors = []
    level = score_level
    for boosts in boosts_by_fold:
        calls = 0
        if level < 3:
            level = BOOT_LEVEL - 1
            calls += 1
        weights = level
        depths = [BOOST_DEPTH] * boosts + [POLISH_DEPTH] * 2
        for i, depth in enumerate(depths):
            needed = depth + (reserve if i == len(depths) - 1 else 0)
            if weights < needed:
                weights = BOOT_LEVEL
                calls += 1
            weights -= depth
        factors.append(weights)
        level = min(level, weights) - 2
        refreshes.append(calls)
    return product_level(factors), refreshes


def routed(group_boosts, local_boosts, layout, broadcast_level, reserve, *, local_reserve=5):
    level_cost = {"direct": 1, "factored": 2}[layout]
    group_level, group_calls = tournament(group_boosts, 0, reserve)
    restore = int(group_level < broadcast_level)
    gate_level = broadcast_level - level_cost
    local_level, local_calls = tournament(local_boosts, gate_level - 1, local_reserve)
    mask_level = min(gate_level, local_level) - 1
    return {
        "group_mask_level_before_broadcast": group_level,
        "local_mask_level": local_level,
        "vocabulary_mask_level": mask_level,
        "reply_level": mask_level - 1,
        "group_refreshes_by_fold": group_calls,
        "local_refreshes_by_fold": local_calls,
        "refreshes": {
            "paired_score_refreshes": 1,
            "group_comparison_refreshes": sum(group_calls),
            "group_mask_level_restorations": restore,
            "local_comparison_refreshes": sum(local_calls),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reduced", type=Path, required=True)
    parser.add_argument("--radeon", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reduced = json.loads(args.reduced.read_text())
    verified = 0
    for case in reduced["cases"]:
        count = reduced["group_count"].bit_length() - 1
        schedule = [case["boost_stages_per_comparison"]] * count
        expected = routed(schedule, schedule, case["broadcast_layout"], case["broadcast_input_level"],
                          case["group_comparison_reserve"])
        for field in ("group_mask_level_before_broadcast", "reply_level", "refreshes"):
            if expected[field] != case[field]:
                raise ValueError(f"{field} differs from the measured reduced-ring trace")
        verified += 1

    baseline = json.loads(args.radeon.read_text())
    wide_count = baseline["full_context_refreshes"]
    sparse_count = baseline["sparse_context_refreshes"]
    wide_seconds = baseline["full_context_refresh_seconds"]
    sparse_seconds = baseline["sparse_context_refresh_seconds"]
    wide = wide_seconds / wide_count
    sparse = sparse_seconds / sparse_count
    budget = (wide_seconds + sparse_seconds - wide) / sparse
    candidate = routed([2] * 8, [2] * 8, "factored", 4, 5)
    calls = candidate["refreshes"]
    predicted = calls["paired_score_refreshes"] * wide + (
        sum(calls.values()) - calls["paired_score_refreshes"]) * sparse
    result = {
        "scope": "Level replay and refresh-only calculation. The routed circuit has no measured Radeon timings.",
        "verified_reduced_ring_cases": verified,
        "reference_radeon_runs": 1,
        "reference_full_context_refreshes": wide_count,
        "reference_sparse_context_refreshes": sparse_count,
        "reference_full_context_mean_seconds": wide,
        "reference_sparse_context_mean_seconds": sparse,
        "reference_refresh_wall_seconds": wide_seconds + sparse_seconds,
        "reference_nonrefresh_wall_seconds": baseline["elapsed_seconds"] - wide_seconds - sparse_seconds,
        "candidate_two_boosts_every_fold": candidate,
        "candidate_refresh_wall_seconds_at_reference_means": predicted,
        "max_sparse_refreshes_to_match_reference_refresh_time_with_one_wide": math.floor(budget),
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
