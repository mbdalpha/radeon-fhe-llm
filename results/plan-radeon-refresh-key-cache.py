"""Replay generated rotation-key cache traffic for the factored Radeon profile."""

import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path
import re
import runpy


RESULTS = Path(__file__).resolve().parent
MIB = 1 << 20
PLANNER = runpy.run_path(str(RESULTS / "plan-radeon-middle-refresh.py"))


def rotation_order(log_n, log_slots):
    max_slots, slots = 1 << (log_n - 1), 1 << log_slots
    offsets = [1 << shift for shift in range(log_slots, log_n - 1)]
    for encode in (True, False):
        for giants, babies, modulus in PLANNER["baseline_transform_factors"](log_slots, encode, max_slots):
            offsets.extend(sorted(babies - {0}))
            offsets.extend(sorted({index % modulus for index in giants} - {0}))
        if encode:
            offsets.append(-1)
            if slots < max_slots:
                offsets.append(slots)
    return offsets


def verify_reference(path):
    trace = path.read_text()
    if not re.search(r"^--- PASS: TestFactoredRefreshAccessOrder ", trace, flags=re.MULTILINE):
        raise ValueError("reference refresh test did not pass")
    checks = []
    for n, slots, fields in re.findall(r"rotation_trace (\d+) (\d+) (\[[\d,]+\])", trace):
        log_n, log_slots = int(n), int(slots)
        order = rotation_order(log_n, log_slots)
        modulus = 1 << (log_n + 1)
        galois = [modulus - 1 if shift == -1 else pow(5, shift, modulus) for shift in order]
        if galois != json.loads(fields):
            raise ValueError(f"lookup order differs from Lattigo for logN={log_n}, logSlots={log_slots}")
        checks.append({"ring_degree": 1 << log_n, "slots": 1 << log_slots, "rotation_lookups": len(galois)})
    if not any(row["ring_degree"] == 2 * row["slots"] for row in checks) or not any(
        row["ring_degree"] > 2 * row["slots"] for row in checks
    ):
        raise ValueError("a reference trace must include both sparse and full-width refreshes")
    return checks


def pinned_rotations(trace, sizes, budget):
    # All production key sizes are exact multiples of half a MiB. Keep the
    # highest repeat-expansion cost that fits and resolve ties by key order.
    unit = MIB // 2
    if any(size % unit for size in sizes.values()):
        raise ValueError("a rotation key is not a multiple of the cache capacity unit")
    counts = Counter(trace)
    capacity = budget // unit
    best = [(0, ())] * (capacity + 1)
    for key, count in sorted(counts.items()):
        size = sizes[key] // unit
        saved = (count - 1) * sizes[key]
        for room in range(capacity, size - 1, -1):
            benefit, keys = best[room - size]
            if benefit + saved > best[room][0]:
                best[room] = (benefit + saved, (*keys, key))
    return frozenset(best[capacity][1])


def replay(trace, sizes, budget, pinned=None):
    cache = OrderedDict()
    used = hits = misses = expanded = 0
    for key in trace:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
            continue
        misses += 1
        size = sizes[key]
        expanded += size
        if size > budget or (pinned is not None and key not in pinned):
            continue
        while used + size > budget:
            _, expired = cache.popitem(last=False)
            used -= expired
        cache[key] = size
        used += size
    return {"hits": hits, "expansions": misses, "generated_coefficient_bytes": expanded,
            "retained_generated_bytes_after_trace": used}


def plan(reference=None):
    tail = json.loads((RESULTS / "radeon-signed-bit-batch-timeout.json").read_text())
    schedule = list(zip(tail["model_refreshes_by_completed_selection"],
                        tail["selector_refreshes_by_completed_selection"], strict=True))
    wide, sparse = rotation_order(16, 15), rotation_order(16, 10)
    full_keys, full_ops = PLANNER["baseline_context"](15)
    sparse_keys, sparse_ops = PLANNER["baseline_context"](10)
    combined = PLANNER["merge_key_plans"](full_keys, sparse_keys)
    for order, keys, ops, extra in ((wide, full_keys, full_ops, 1), (sparse, sparse_keys, sparse_ops, 7)):
        if set(order) != set(keys) or len(order) != sum(ops[:2]) + extra:
            raise ValueError("rotation order and enrollment counts disagree")
    sizes = {key: PLANNER["key_bytes"](level) // 2 for key, level in combined.items()}
    expected_mapping = json.loads((RESULTS / "radeon-autonomous-wire-budget.json").read_text())[
        "autonomous"]["refresh_coefficient_mapping_bytes"] // 2
    if sum(sizes.values()) + PLANNER["key_bytes"](23) // 2 != expected_mapping:
        raise ValueError("generated-key byte counts disagree with the enrolled mapping")

    steady_model, (steady_wide, steady_sparse) = schedule[-1]
    steady = sparse * (steady_model + 1) + wide * steady_wide + sparse * steady_sparse
    observed_schedule = []
    for index, (model, (select_wide, select_sparse)) in enumerate(schedule):
        observed_schedule += sparse * (model + (index > 0)) + wide * select_wide + sparse * select_sparse
    workloads = {"six_sparse_refreshes": sparse * 6, "two_completed_selector_phases": observed_schedule}
    results = []
    for cache_mib in (0, 256, 512, 1024, 2048):
        budget = cache_mib * MIB
        pinned = pinned_rotations(steady, sizes, budget)
        pinned_bytes = sum(sizes[key] for key in pinned)
        if pinned_bytes > budget:
            raise ValueError("pinned rotation set exceeds the configured budget")
        results.append({"budget_mib": cache_mib, "pinned_rotations": sorted(pinned), "pinned_capacity_bytes": pinned_bytes,
                        "workloads": {name: {"rotation_lookups": len(trace), "lru": replay(trace, sizes, budget),
                                             "pinned": replay(trace, sizes, budget, pinned)}
                                      for name, trace in workloads.items()}})
    return {
        "scope": "Public rotation-order replay. Generated bytes count cache misses, with no transfer, allocation, or latency measurement.",
        "ring_degree": 65536,
        "rotation_lookups_per_refresh": {"wide": len(wide), "sparse": len(sparse)},
        "enrolled_rotation_keys": len(sizes),
        "pinned_plan_workload": {"model_refreshes": steady_model, "feedback_refreshes": 1,
                                 "selector_wide_refreshes": steady_wide, "selector_sparse_refreshes": steady_sparse},
        "cases": results,
        "reference_trace_checks": verify_reference(reference) if reference else [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="optional reduced-ring Lattigo test log")
    args = parser.parse_args()
    print(json.dumps(plan(args.reference), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
