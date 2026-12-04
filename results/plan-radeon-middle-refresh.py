"""Plan middle selector refreshes with the existing wide and sparse rotation keys."""

from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import runpy


RESULTS = Path(__file__).resolve().parent
RING_DEGREE = 65536
MAX_SLOTS = RING_DEGREE // 2
P_LIMBS = 5
DECODE_LEVEL = 15
ENCODE_LEVEL = 26
BASE_FACTORS = 3
# |Q| bits in execution order, rounded to the parameters' configured sizes.
DECODE_PRIME_BITS = (54, 27)
ENCODE_PRIME_BITS = (44, 44, 44)


def split_indices(diagonals, width):
    return {i // width * width for i in diagonals}, {i % width for i in diagonals}


def diagonal_indices(log_slots, count, encode, max_slots=MAX_SLOTS):
    sizes = []
    remaining = log_slots
    for factors in range(count, 0, -1):
        size = (remaining + factors - 1) // factors
        sizes.append(size)
        remaining -= size
    if not encode:
        sizes.reverse()

    slots, level = 1 << log_slots, log_slots

    def shift(at_level):
        return 1 << (at_level - 1 if encode else log_slots - at_level)

    for index, size in enumerate(sizes):
        repack = index == 0 and not encode and slots < max_slots
        modulus = 2 * slots if repack else slots
        step = shift(level)
        diagonals = {0, slots} if repack else {0, step, slots - step}
        first_merge = level if repack else level - 1
        for stage in range(first_merge, level - size, -1):
            step = shift(stage)
            diagonals |= {(i + delta) % modulus for i in diagonals for delta in (step, -step)}
        yield diagonals, repack
        level -= size


def baseline_transform_factors(log_slots, encode, max_slots=MAX_SLOTS):
    slots = 1 << log_slots
    transform_slots = 2 * slots if slots < max_slots else slots
    for diags, repack in diagonal_indices(log_slots, BASE_FACTORS, encode, max_slots):
        chosen_width = 1
        for bit in range(transform_slots.bit_length() - 1):
            width = 1 << bit
            giants, babies = split_indices(diags, width)
            left, right = len(babies) - 1, (len(giants) - 1) * 2
            if left == right and right:
                chosen_width = width
                break
            if left > right:
                chosen_width = width // 2
                break
        giants, babies = split_indices(diags, chosen_width)
        yield giants, babies, 2 * slots if repack else slots


def baseline_transform(log_slots, encode, scoped):
    slots = 1 << log_slots
    level = ENCODE_LEVEL if encode else DECODE_LEVEL
    uses = (26, 25, 24) if encode else (15, 15, 14)
    rotations = {slots: uses[-1] - 1 if scoped else level} if encode and slots < MAX_SLOTS else {}
    giant_count, baby_count = 0, 0
    for (giants, babies, modulus), use_level in zip(baseline_transform_factors(log_slots, encode), uses, strict=True):
        giant_count += len(giants - {0})
        baby_count += len(babies - {0})
        for key in {i % modulus for i in giants if i % modulus} | (babies - {0}):
            rotations[key] = max(rotations.get(key, -1), use_level if scoped else level)
    return rotations, giant_count, baby_count


def merge_key_plans(*plans):
    return {key: max(plan.get(key, -1) for plan in plans) for key in set().union(*plans)}


def baseline_context(log_slots, scoped=False):
    decode, dec_giants, dec_babies = baseline_transform(log_slots, False, scoped)
    encode, enc_giants, enc_babies = baseline_transform(log_slots, True, scoped)
    trace = {1 << n: ENCODE_LEVEL for n in range(log_slots, 15)}
    conjugation = {-1: 23 if scoped else ENCODE_LEVEL}
    keys = merge_key_plans(decode, encode, trace, conjugation)
    giants = dec_giants + enc_giants
    return keys, (giants, dec_babies + enc_babies, giants + 4 * BASE_FACTORS)


def key_bytes(level):
    digits = (level + P_LIMBS) // P_LIMBS
    return digits * (level + 1 + P_LIMBS) * RING_DEGREE * 16


def mapping_bytes(keys):
    return key_bytes(23) + sum(map(key_bytes, keys.values()))


def rotation_paths(keys, level):
    direct = sorted(i for i, current in keys.items() if i > 0 and current >= level)
    composed = {}
    for first, second in product(direct, repeat=2):
        combined = (first + second) % MAX_SLOTS
        composed.setdefault(combined, (first, second))
    return frozenset(direct + [0]), composed


def cheapest_split(primes, factors):
    """Choose positive factors per prime to maximize the minimum configured scale."""
    splits = [parts for parts in product(range(1, factors + 1), repeat=len(primes)) if sum(parts) == factors]
    return max(splits, key=lambda parts: min(bits / n for bits, n in zip(primes, parts, strict=True)))


def factor_options(diags, slots, level, direct, composed):
    for width in (1 << bit for bit in range(slots.bit_length())):
        groups, babies = split_indices(diags, width)
        groups.discard(0)
        babies.discard(0)
        missing = groups.union(babies) - direct
        if not missing <= composed.keys():
            continue
        additions = len(groups - direct) + len(babies - direct)
        # One ordinary CPU rotation precedes the existing switch when the key is missing.
        yield len(groups), len(babies) + additions, additions, {
            "width": width, "giants": sorted(groups), "babies": sorted(babies),
            "composed_rotations": {str(k): composed[k] for k in sorted(missing)}, "key_level": level,
        }


@lru_cache(maxsize=None)
def direction(log_slots, count, encode, key_items):
    direct, composed = rotation_paths(dict(key_items), ENCODE_LEVEL if encode else DECODE_LEVEL)
    level = ENCODE_LEVEL if encode else DECODE_LEVEL
    states = {(0, 0): (0, [])}
    for diags, _ in diagonal_indices(log_slots, count, encode):
        choices = list(factor_options(diags, 2 << log_slots, level, direct, composed))
        advance = {}
        for (gpu, added), (cpu, picked) in states.items():
            for n_gpu, n_cpu, n_added, option in choices:
                key = gpu + n_gpu, added + n_added
                total = cpu + n_cpu
                if key not in advance or total < advance[key][0]:
                    advance[key] = (total, picked + [option])
        states = advance
    return states


def designs(log_slots, key_items):
    # Sparse Trace and imag-to-real repack add CPU rotations. Both arms conjugate.
    extra_cpu = (15 - log_slots) + 1
    for dc, ec in product(range(2, 8), range(3, 8)):
        ds, es = cheapest_split(DECODE_PRIME_BITS, dc), cheapest_split(ENCODE_PRIME_BITS, ec)
        minimum_scale = min(min(b / n for b, n in zip(DECODE_PRIME_BITS, ds, strict=True)),
                            min(b / n for b, n in zip(ENCODE_PRIME_BITS, es, strict=True)))
        for ((g1, a1), (c1, decode)), ((g2, a2), (c2, encode)) in product(
            direction(log_slots, dc, False, key_items).items(),
            direction(log_slots, ec, True, key_items).items(),
        ):
            yield {
                "gpu_products": g1 + g2, "cpu_switches_excluding_common_conjugation": c1 + c2 + extra_cpu,
                "gpu_mod_downs": g1 + g2 + 2 * (dc + ec), "extra_ordinary_cpu_switches": a1 + a2,
                "trace_and_repack_cpu_rotations": extra_cpu,
                "encode": encode, "decode": decode, "minimum_configured_factor_scale_bits": minimum_scale,
                "encode_factors_per_prime": es, "decode_factors_per_prime": ds,
            }


def verify_plan(plan, log_slots, keys):
    """Check selected rows against the requested diagonals and Galois elements."""
    for name in ("encode", "decode"):
        factors = plan[name]
        for (diags, _), factor in zip(diagonal_indices(log_slots, len(factors), name == "encode"),
                                     factors, strict=True):
            giants, babies = split_indices(diags, factor["width"])
            if giants - {0} != set(factor["giants"]) or babies - {0} != set(factor["babies"]):
                raise ValueError("the plan changes a DFT factor's index groups")
            for rotation in (giants | babies) - {0}:
                key_level = factor["key_level"]
                if keys.get(rotation, -1) >= key_level:
                    continue
                route = factor["composed_rotations"][str(rotation)]
                if any(keys.get(key, -1) < key_level for key in route):
                    raise ValueError("a composed rotation needs a key outside the enrollment")
                modulus = 2 * RING_DEGREE
                if pow(5, route[0], modulus) * pow(5, route[1], modulus) % modulus != pow(5, rotation, modulus):
                    raise ValueError("a composed rotation implements the wrong automorphism")


def summarize(log_slots, key_items):
    def work(row):
        return row["gpu_products"] + row["cpu_switches_excluding_common_conjugation"]

    best = None
    strict = None
    same_factors = None
    adequate_scale = None
    combinations = strict_combinations = 0
    for row in designs(log_slots, key_items):
        combinations += 1
        if best is None or work(row) < work(best):
            best = row
        if len(row["encode"]) == len(row["decode"]) == BASE_FACTORS:
            if same_factors is None or work(row) < work(same_factors):
                same_factors = row
        if row["gpu_products"] <= 42 and row["cpu_switches_excluding_common_conjugation"] <= 34 and row["gpu_mod_downs"] <= 54:
            strict_combinations += 1
            if strict is None or work(row) < work(strict):
                strict = row
            if row["minimum_configured_factor_scale_bits"] >= 18 and (
                adequate_scale is None or work(row) < work(adequate_scale)
            ):
                adequate_scale = row
    for selected in (best, strict, same_factors, adequate_scale):
        if selected is not None:
            verify_plan(selected, log_slots, dict(key_items))
    return {
        "modeled_combinations_after_state_deduplication": combinations,
        "combinations_with_no_modeled_count_increase": strict_combinations,
        "fewest_switches": best, "fewest_switches_with_original_factor_counts": same_factors,
        "fewest_switches_under_all_counts": strict,
        "fewest_switches_under_all_counts_and_18_bit_factor_floor": adequate_scale,
    }


def main():
    full, full_ops = baseline_context(15)
    sparse, sparse_ops = baseline_context(10)
    keys = merge_key_plans(full, sparse)
    mapped_bytes = mapping_bytes(keys)
    archived = json.loads((RESULTS / "radeon-tail-refresh-plan.json").read_text())
    if mapped_bytes != archived["mapping_two_contexts_bytes"] or full_ops != (42, 34, 54) or sparse_ops != (22, 18, 34):
        raise ValueError("the modeled key enrollment or work counters differ from the published controls")
    replay = runpy.run_path(str(RESULTS / "plan-radeon-selector-refresh.py"))
    measured = json.loads((RESULTS / "radeon-short-comparisons-device.json").read_text())
    circuit = replay["schedule"](measured["comparison_boosts_by_stage"], False)
    replay["check_counts"](circuit, measured)
    scoped_keys = merge_key_plans(*(baseline_context(log_slots, scoped=True)[0] for log_slots in (15, 10)))
    if keys.keys() != scoped_keys.keys() or any(scoped_keys[key] > keys[key] for key in keys):
        raise ValueError("the per-factor scoping changed or raised a rotation key")
    candidates = {}
    for log_slots in range(11, 15):
        slots = 1 << log_slots
        fixed_rotations = {slots, -1} | {1 << x for x in range(log_slots, 15)}
        if any(keys.get(key, -1) < ENCODE_LEVEL for key in fixed_rotations):
            raise ValueError("the middle refresh cannot reuse keys for Trace or repacking")
        candidates[str(slots)] = {
            "modeled_baseline_wide_refreshes_covered_per_reply": sum(
                row["refreshes"] for row in circuit["stages"] if 1024 < row["active_slots"] <= slots),
            **summarize(log_slots, tuple(sorted(keys.items()))),
        }
    print(json.dumps({
        "scope": "Index and key-level model. Extra CPU rotations are counted with CPU baby switches. "
                 "The model excludes common conjugation and does not measure ciphertext precision or latency.",
        "same_expanded_key_mapping_bytes": mapped_bytes,
        "baseline_wide_operations": {"gpu_products": 42, "cpu_switches_excluding_common_conjugation": 34,
                                     "gpu_mod_downs": 54},
        "current_contexts_with_keys_scoped_to_each_factor": {
            "expanded_key_mapping_bytes": mapping_bytes(scoped_keys),
            "expanded_key_mapping_bytes_saved": mapped_bytes - mapping_bytes(scoped_keys),
            "rotation_keys_with_lower_levels": sum(scoped_keys[key] < keys[key] for key in keys),
        },
        "middle_widths": candidates,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
