"""Plan refresh counts and the mask depth budget for the calibrated four-candidate selector."""
import argparse
import json
from pathlib import Path


TOP_LEVEL = 13
MASK_LEVEL = 1
CAPACITY = 1 << (TOP_LEVEL - MASK_LEVEL)
SCORE_RESCALE = 2


def compare_paths(start, depths):
    """Minimum refreshes for each attainable comparison output level."""
    states = {start: (0, [])}
    for index, depth in enumerate(depths):
        next_states = {}
        for level, (calls, stages) in states.items():
            for refill in (False, True):
                available = TOP_LEVEL if refill else level
                if available < depth:
                    continue
                left = available - depth
                candidate = (calls + refill, [*stages, index] if refill else stages)
                if left not in next_states or candidate < next_states[left]:
                    next_states[left] = candidate
        states = next_states
    return states


def mask_size(level):
    # A factor at level b can descend at most b - MASK_LEVEL levels in
    # a binary multiplication tree. Charge the corresponding dyadic weight.
    return 1 << (TOP_LEVEL - level)


def schedule(profile, routing_depth):
    # The lane comparison uses the unchanged calibrated schedule. Its factor
    # retains level eight and the starting folded scores retain level seven.
    states = {(7, mask_size(8)): ((3, 0), [])}
    slots = 32768
    for stage, settings in enumerate(profile[1:], start=1):
        packed = stage > 1
        width = slots * (2 if packed else 1)
        route = routing_depth if packed else 0
        depths = [6] * settings["boosts"] + [4] * settings["polishes"]
        next_states = {}
        for (incoming, mask_used), (counts, prior) in states.items():
            for initial_refresh in (False, True):
                available = TOP_LEVEL - 1 if initial_refresh else incoming
                if available < SCORE_RESCALE:
                    continue
                for sign, (compare_refreshes, before_polynomial) in compare_paths(available - packed, depths).items():
                    factor = sign - route
                    score = min(available, factor) - SCORE_RESCALE
                    if score < 0:
                        continue
                    cost = mask_used + mask_size(factor)
                    if cost > CAPACITY:
                        continue
                    calls = compare_refreshes + initial_refresh
                    wide, sparse = counts
                    if width > 1024:
                        wide += calls
                    else:
                        sparse += calls
                    row = {
                        "wave": stage, "compare_slots": width, "input_level": incoming,
                        "score_level": score, "mask_factor_level": factor,
                        "input_refresh": initial_refresh, "refresh_before_polynomials": before_polynomial,
                        "refreshes": calls,
                    }
                    key = (score, cost)
                    if key not in next_states or (wide, sparse) < next_states[key][0]:
                        next_states[key] = ((wide, sparse), [*prior, row])
        states = next_states
        slots //= 4 if packed else 2
    (score, cost), ((wide, sparse), rows) = min(
        states.items(), key=lambda item: (*item[1][0], item[0][1], -item[0][0])
    )
    return {
        "wide": wide, "sparse": sparse, "refreshes": wide + sparse,
        "mask_tree_capacity_used": cost, "mask_tree_capacity": CAPACITY,
        "final_score_level": score, "stages": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", type=Path,
        default=Path(__file__).with_name("radeon-calibrated-four-candidate-screen.json"),
    )
    args = parser.parse_args()
    report = json.loads(args.profile.read_text())
    profiles = [arm["comparison_profile"] for arm in report["arms"]]
    if report["vocabulary"] != 50277 or any(arm["fold_arities"] != [2] + [4] * 7 for arm in report["arms"]):
        raise ValueError("the planner requires the calibrated 50,277-token packing")
    if not profiles or len(profiles[0]) != 9 or any(profile != profiles[0] for profile in profiles):
        raise ValueError("the calibrated input must provide the same nine waves in every arm")
    profile = profiles[0]
    if profile[0] != {"gain": 128, "boosts": 2, "polishes": 1}:
        raise ValueError("the planner requires the calibrated lane comparison")
    print(json.dumps({
        "scope": "Level and mask-tree calculation. These are predicted refresh counts for the full selector.",
        "reference_routing": schedule(profile, 4),
        "parallel_routing": schedule(profile, 3),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
