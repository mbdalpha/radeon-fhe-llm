"""Verify tuned Radeon generation from the client and evaluator logs."""

import argparse
from collections import Counter
import json
import math
import re
from pathlib import Path
from typing import NamedTuple


TOKEN_IDS = [806, 369]
LAYERS = 24
VOCABULARY = 50_277
MAX_PROMPT_TOKENS = 32
SCAN_WINDOW = 4
BALANCED_SCAN_WINDOW = 32
PROMPT_CIPHERTEXT_BYTES = 14_680_590
REFRESHES_PER_REPLY = 71
STARTUP_BYTES = 5_721_140_373
PRODUCTS_PER_REFRESH = 36
COMPACT_STREAMING_BLOCKS = {4, 5, 6}
PACKED_ROTATION_BYTES = 3_145_880
PACKED_GROUPS_PER_BLOCK = 64
FACTORED_PACKED_STARTUP_BYTES = 4_562_967_349
FACTORED_PRODUCTS_PER_REFRESH = 22
FACTORED_MOD_DOWN_PER_REFRESH = 34


class Evaluation(NamedTuple):
    block: int
    sample: int
    width: int
    position: int


def evaluation_frames(prompt_length, replies):
    """Follow the evaluator's block-major prefill, then its single-token requests."""
    frame_widths = [prompt_length] + [1] * (replies - 1)
    position = 0
    for width in frame_widths:
        yield [Evaluation(block, sample, width, position + sample)
               for block in range(LAYERS) for sample in range(1, width + 1)]
        position += width


def token_ids(values):
    return type(values) is list and len(values) > 0 and all(type(i) is int and 0 <= i < VOCABULARY for i in values)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(log, prefix, pattern):
    for line in log.splitlines():
        if line.startswith(prefix):
            match = re.fullmatch(pattern, line)
            require(match is not None, f"invalid {prefix.strip()} record")
            yield match.groups()


def seconds(value):
    units = {"h": 3600, "m": 60, "s": 1, "ms": 1e-3, "µs": 1e-6, "ns": 1e-9}
    pairs = re.findall(r"(\d+(?:\.\d+)?)(ms|µs|ns|h|m|s)", value)
    require(pairs and "".join(amount + unit for amount, unit in pairs) == value, "invalid phase duration")
    return sum(float(amount) * units[unit] for amount, unit in pairs)


def verify(token_log, evaluator_log, compact=False, *, exact_time=False, packed_channel=False,
           parallel_plan=None, factored_bootstrap=False, scan_window=SCAN_WINDOW, scan_staggered=False,
           plan_input_checkpoint_pairing=False, static_scan_projection=False, compact_projection_cache=False):
    require(type(scan_window) is int and scan_window in (SCAN_WINDOW, BALANCED_SCAN_WINDOW),
            "scan window must be 4 or 32")
    balanced_scan = scan_window == BALANCED_SCAN_WINDOW
    require(not balanced_scan or exact_time, "the 32-position scan requires the exact-time profile")
    require(not scan_staggered or balanced_scan, "staggered renewal requires the 32-position scan")
    require(not static_scan_projection or (balanced_scan and not scan_staggered),
            "static scan projection requires aligned 32-position renewal")
    require(not compact_projection_cache or (exact_time and packed_channel),
            "compact projection archive verification requires compact time mixing and packed channels")
    require(not factored_bootstrap or (exact_time and packed_channel and parallel_plan is not None),
            "the factored bootstrap profile requires the exact-time and packed channel profiles and the generation oracle")
    require(not plan_input_checkpoint_pairing or factored_bootstrap,
            "input and checkpoint pairing requires the factored bootstrap profile")
    parallel = []
    expected_ids = TOKEN_IDS
    prompt_length = 1
    if parallel_plan is not None:
        require(exact_time and packed_channel, "parallel blocks require the exact-time and packed channel profiles")
        parallel = parallel_plan["parallel_blocks"]
        require(type(parallel) is list and parallel and all(type(i) is int and 0 <= i < LAYERS for i in parallel),
                "the generation oracle must identify the parallel model blocks")
        require(parallel == sorted(set(parallel)), "parallel blocks must be unique and in checkpoint order")
        expected_ids = parallel_plan["generated_token_ids"]
        require(token_ids(expected_ids), "the generation oracle must contain valid generated token IDs")
        prompt = parallel_plan["prompt_token_ids"]
        require(token_ids(prompt) and len(prompt) <= MAX_PROMPT_TOKENS,
                "the generation oracle must contain 1 to 32 valid prompt token IDs")
        prompt_length = len(prompt)
    replies = [json.loads(line) for line in token_log.splitlines()]
    ids = [row["token_id"] for row in replies]
    require(ids == expected_ids, "client tokens do not match the plaintext reference model")
    require(all(type(token) is int for token in ids), "a token ID is not an integer")
    margins = [row["logit_margin"] for row in replies]
    require(all(type(margin) in (float, int) and math.isfinite(margin) and margin > 0
                for margin in margins), "a greedy logit margin is invalid")

    batches = list(evaluation_frames(prompt_length, len(ids)))
    evaluations = [entry for batch in batches for entry in batch]
    offsets = [block * scan_window // LAYERS if scan_staggered else 0 for block in range(LAYERS)]
    scan_positions = [entry.position + offsets[entry.block] for entry in evaluations]
    block_records = [tuple(map(int, row)) for row in records(evaluator_log, "Evaluated encrypted block ",
                     r"Evaluated encrypted block (\d+) for sample (\d+)/(\d+) \((\d+) refreshes\)")]
    require([row[:3] for row in block_records] == [entry[:3] for entry in evaluations],
            "encrypted block and sample order or count differs")
    startup_bytes = STARTUP_BYTES
    refreshes_per_reply = REFRESHES_PER_REPLY
    require(not packed_channel or compact or exact_time, "packed channel requires a compact time-mix trace")
    if compact or exact_time:
        streaming_blocks = set() if exact_time else COMPACT_STREAMING_BLOCKS
        pattern = re.compile(r"Block (\d+) time mix uses (compact|streaming)")
        normalized = re.compile(r"Block (\d+) shares input normalization across both branches")
        archive = re.compile(r"Block (\d+) compact projection archives: (\d+) reused, (\d+) written")
        modes, shared, phases, cache_records = [], [], [], []
        for line in evaluator_log.splitlines():
            if match := pattern.fullmatch(line):
                modes.append((int(match[1]), match[2]))
            elif match := normalized.fullmatch(line):
                shared.append(int(match[1]))
            elif match := archive.fullmatch(line):
                cache_records.append(tuple(map(int, match.groups())))
            else:
                phases.append(line)
        expected = [(i, "streaming" if i in streaming_blocks else "compact") for i in range(LAYERS)]
        require(modes == expected * len(ids), "compact branch selection or order differs")
        require(shared == parallel * len(ids), "shared normalization block selection or order differs")
        counts = [1] + [3 if i in streaming_blocks else 2 for i in range(1, LAYERS)]
        for i in parallel:
            counts[i] -= 1
        renewal = [exact_time and entry.position > 1 and (position - 1) % scan_window == 0
                   for entry, position in zip(evaluations, scan_positions, strict=True)]
        expected_refreshes = [
            counts[entry.block] + renew for entry, renew in zip(evaluations, renewal, strict=True)
        ]
        require([row[3] for row in block_records] == expected_refreshes, "compact block refresh counts differ")
        evaluator_log = "\n".join(phases)
        startup_bytes = 4_626_932_477
    if exact_time:
        checkpoints, windows, stagger_records, static_records, encodes = [], [], [], [], []
        block_index = -1
        checkpoint_pattern = re.compile(r"Saved windowed scan checkpoint in block (\d+) for sample (\d+)/(\d+) at level (\d+)")
        window_pattern = re.compile(r"Compact scan window: (\d+) positions")
        stagger_pattern = re.compile(r"Compact scan staggering: (\d+) blocks")
        static_pattern = re.compile(r"Compact scan static projection: (\d+) blocks")
        encode_pattern = re.compile(r"Compact scan encoded (\d+) position projections in block (\d+)")
        for line in evaluator_log.splitlines():
            if line.startswith("Evaluated encrypted block "):
                block_index += 1
            elif line.startswith("Saved windowed scan checkpoint "):
                match = checkpoint_pattern.fullmatch(line)
                require(match is not None, "invalid saved checkpoint record")
                checkpoints.append((block_index, *map(int, match.groups())))
            elif line.startswith("Compact scan window:"):
                match = window_pattern.fullmatch(line)
                require(match is not None, "invalid compact scan window record")
                windows.append((block_index, int(match[1])))
            elif line.startswith("Compact scan staggering:"):
                match = stagger_pattern.fullmatch(line)
                require(match is not None, "invalid compact scan staggering record")
                stagger_records.append((block_index, int(match[1])))
            elif line.startswith("Compact scan static projection:"):
                match = static_pattern.fullmatch(line)
                require(match is not None, "invalid static scan projection record")
                static_records.append((block_index, int(match[1])))
            elif line.startswith("Compact scan encoded "):
                match = encode_pattern.fullmatch(line)
                require(match is not None, "invalid compact scan projection record")
                encodes.append((block_index, *map(int, match.groups())))
        require(windows == ([(-1, scan_window)] if balanced_scan else []),
                "evaluator scan window or selection order differs")
        require(stagger_records == ([(-1, LAYERS)] if scan_staggered else []),
                "evaluator scan staggering or block count differs")
        static_blocks = range(LAYERS - 1) if static_scan_projection else range(0)
        require(static_records == ([(-1, len(static_blocks))] if static_scan_projection else []),
                "evaluator static scan projection count or selection order differs")
        expected_encodes = [
            (index, 0 if entry.block in static_blocks else entry.width, entry.block)
            for index, entry in enumerate(evaluations) if entry.sample == entry.width
        ] if balanced_scan else []
        require(encodes == expected_encodes, "compact scan projection encoding counts or order differ")
        expected_checkpoints = [(index, *entry[:3], 3 if entry.block in static_blocks else 4)
                                for index, (entry, position) in enumerate(zip(evaluations, scan_positions, strict=True))
                                if position % scan_window == 0]
        require(checkpoints == expected_checkpoints, "windowed checkpoints differ from the renewal schedule")
    if packed_channel:
        startup_bytes += PACKED_ROTATION_BYTES
        expected_groups = len(evaluations) * PACKED_GROUPS_PER_BLOCK
        packed_groups = list(records(evaluator_log, "Packed channel ran ",
                                    r"Packed channel ran (\d+) OpenCL groups"))
        require(packed_groups == [(str(expected_groups),)], "packed channel group count differs")
    if compact_projection_cache:
        require([block for block, _, _ in cache_records] == list(range(LAYERS)) * len(ids),
                "compact projection archive block order or count differs")
        for index, (block, reused, written) in enumerate(cache_records):
            dynamic_input = balanced_scan and (not static_scan_projection or block == LAYERS - 1)
            expected = 3 if dynamic_input else 4
            require(reused + written == expected, "compact projection archive count differs for the block")
            require(index < LAYERS or written == 0, "a later reply regenerated compact projection archives")
    if factored_bootstrap:
        startup_bytes = FACTORED_PACKED_STARTUP_BYTES
    startup_bytes += (prompt_length - 1) * PROMPT_CIPHERTEXT_BYTES
    phase_records = list(records(evaluator_log, "Block ",
                                 r"Block (\d+) sample (\d+) phases (\S+) preparation, (\S+) refresh, (\S+) evaluation"))
    require([(int(block), int(sample)) for block, sample, *_ in phase_records] ==
            [(entry.block, entry.sample) for entry in evaluations], "block and sample timing order or count differs")
    frames = []
    pairing_plan = []
    start = 0
    extended = prompt_length > 1 or len(ids) != len(TOKEN_IDS)
    for i, (token, margin, batch) in enumerate(zip(ids, margins, batches, strict=True)):
        stop = start + len(batch)
        counts = [row[3] for row in block_records[start:stop]]
        refreshes = sum(counts)
        if not (compact or exact_time):
            require(refreshes == REFRESHES_PER_REPLY, f"unexpected refresh total for reply {i + 1}")
        times = [[seconds(value) for value in row[2:]] for row in phase_records[start:stop]]
        require(all(0 <= prep and 0 <= refresh <= evaluation and (refresh > 0) == (count > 0)
                    for (prep, refresh, evaluation), count in zip(times, counts, strict=True)),
                f"invalid phase timing for reply {i + 1}")
        preparation = round(sum(row[0] for entry, row in zip(batch, times, strict=True) if entry.sample == 1), 3)
        refresh = round(sum(row[1] for row in times), 3)
        evaluation = round(sum(row[2] for row in times), 3)
        frame = {"token_id": token, "blocks": LAYERS, "refreshes": refreshes,
                 "logit_margin": margin, "block_preparation_seconds": preparation,
                 "block_refresh_seconds": refresh, "block_evaluation_seconds": evaluation}
        if extended:
            frame["encrypted_positions"] = batch[0].width
        frames.append(frame)
        if plan_input_checkpoint_pairing:
            eligible = [entry for entry, renew in zip(batch, renewal[start:stop], strict=True)
                        if renew and entry.block != 0]
            pairing_plan.append({
                "reply": i + 1,
                "recorded_separate_refreshes": refreshes,
                "modeled_pairs": [{"block": entry.block, "position": entry.position} for entry in eligible],
                "minimum_refreshes_if_all_planned_pairs_pass": refreshes - len(eligible),
            })
        start = stop

    startup = list(records(evaluator_log, "Seeded request: ", r"Seeded request: (\d+) bytes"))
    require(startup == [(str(startup_bytes),)], "unexpected seeded request size")
    products = list(records(evaluator_log, "Radeon refresh products: ",
                            r"Radeon refresh products: (\d+) total, (\d+) two-worker; .+"))
    products_per_refresh = FACTORED_PRODUCTS_PER_REFRESH if factored_bootstrap else PRODUCTS_PER_REFRESH
    expected_products = str(sum(row["refreshes"] for row in frames) * products_per_refresh)
    require(products == [(expected_products, expected_products)], "Radeon key-switch product counts differ")
    result = {"frames": frames, "seeded_request_bytes": startup_bytes,
              "radeon_key_switch_products": int(expected_products)}
    if packed_channel:
        result["packed_channel_opencl_groups"] = expected_groups
    if parallel_plan is not None:
        result["parallel_blocks"] = parallel
    if factored_bootstrap:
        result["bootstrap_layout"] = "factored"
    if exact_time and (extended or balanced_scan):
        result["recurrent_checkpoints_saved"] = len(checkpoints)
    if balanced_scan:
        result["scan_window"] = scan_window
        result["recurrent_checkpoints_renewed"] = sum(renewal)
    if static_scan_projection:
        result["static_scan_projection_blocks"] = len(static_blocks)
        result["position_specific_projection_encodes"] = sum(count for _, count, _ in encodes)
    if compact_projection_cache:
        result["compact_projection_archives"] = {
            "reused": sum(reused for _, reused, _ in cache_records),
            "written": sum(written for _, _, written in cache_records),
        }
    if scan_staggered:
        by_position = Counter(entry.position for entry, renewed in zip(evaluations, renewal, strict=True) if renewed)
        result["scan_staggered"] = True
        result["peak_recurrent_renewals_per_position"] = max(by_position.values(), default=0)
    if plan_input_checkpoint_pairing:
        result["input_checkpoint_pairing_plan"] = {
            "scope": "Work-count model for pairing same-block input and checkpoint refreshes. The renewal arithmetic and latency require a separate device test.",
            "frames": pairing_plan,
        }
    return result


def verify_modulus_down(evaluator_log, layout, refreshes):
    measurements = list(records(
        evaluator_log, "Radeon modulus-down: ",
        r"Radeon modulus-down: (fused|staged), (\d+) conversions, (\d+) fallbacks, "
        r"(\d+) transfer bytes, (\S+) elapsed",
    ))
    require(len(measurements) == 1, "expected one GPU modulus-down measurement")
    mode, conversions, fallbacks, transferred, elapsed = measurements[0]
    require(mode == layout, "GPU modulus-down layout differs")
    require(int(conversions) == FACTORED_MOD_DOWN_PER_REFRESH * refreshes and int(fallbacks) == 0,
            "GPU modulus-down conversion or fallback count differs")
    duration = seconds(elapsed)
    require(int(transferred) > 0 and math.isfinite(duration) and duration > 0,
            "invalid GPU modulus-down transfer or timing measurement")
    return {"gpu_mod_down_layout": mode, "gpu_mod_down_conversions": int(conversions),
            "gpu_mod_down_fallbacks": int(fallbacks), "gpu_mod_down_transfer_bytes": int(transferred),
            "gpu_mod_down_elapsed_seconds": duration}


def verify_combined_mod_up(evaluator_log, refreshes):
    measurements = list(records(
        evaluator_log, "Radeon modulus-up: ",
        r"Radeon modulus-up: combined, (\d+) calls, (\d+) combined key switches, (\S+) elapsed",
    ))
    require(len(measurements) == 1, "expected one combined modulus-up measurement")
    calls, switches, elapsed = measurements[0]
    require(int(calls) == int(switches) == refreshes, "combined modulus-up count differs from the refresh count")
    duration = seconds(elapsed)
    require(math.isfinite(duration) and duration > 0, "invalid combined modulus-up duration")
    return {"combined_key_switches": int(switches), "modulus_up_seconds": duration}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client_tokens", type=Path)
    parser.add_argument("evaluator_log", type=Path)
    circuit = parser.add_mutually_exclusive_group()
    circuit.add_argument("--compact", action="store_true", help="verify the combined compact time-mix run")
    circuit.add_argument("--exact-time", action="store_true", help="verify compact time mixing in all 24 blocks")
    parser.add_argument("--packed-channel", action="store_true", help="verify the packed channel groups and extra rotation key")
    parser.add_argument("--parallel-plan", type=Path, help="verify shared normalization and tokens from the adapted-model oracle")
    parser.add_argument("--factored-bootstrap", action="store_true", help="verify the experimental factored refresh layout")
    parser.add_argument("--gpu-moddown", choices=("fused", "staged"), help="verify GPU modulus-down counts during factored refresh")
    parser.add_argument("--combined-modup", action="store_true", help="verify one combined modulus-up key switch per refresh")
    parser.add_argument("--scan-window", type=int, choices=(SCAN_WINDOW, BALANCED_SCAN_WINDOW), default=SCAN_WINDOW,
                        help="verify the selected recurrent checkpoint schedule")
    parser.add_argument("--scan-staggered", action="store_true", help="verify the block-specific 32-position offsets")
    parser.add_argument("--static-scan-projection", action="store_true", help="verify fixed time input weights in all nonfinal blocks")
    parser.add_argument("--compact-projection-cache", action="store_true", help="verify archive reuse across replies")
    parser.add_argument("--plan-input-checkpoint-pairing", action="store_true",
                        help="count potential pairs in a verified separate-refresh trace")
    args = parser.parse_args()
    if args.gpu_moddown and not args.factored_bootstrap:
        parser.error("--gpu-moddown requires --factored-bootstrap")
    try:
        evaluator_log = args.evaluator_log.read_text()
        result = verify(args.client_tokens.read_text(), evaluator_log,
                        args.compact, exact_time=args.exact_time, packed_channel=args.packed_channel,
                        parallel_plan=json.loads(args.parallel_plan.read_text()) if args.parallel_plan else None,
                        factored_bootstrap=args.factored_bootstrap, scan_window=args.scan_window,
                        scan_staggered=args.scan_staggered, plan_input_checkpoint_pairing=args.plan_input_checkpoint_pairing,
                        static_scan_projection=args.static_scan_projection, compact_projection_cache=args.compact_projection_cache)
        refreshes = sum(frame["refreshes"] for frame in result["frames"])
        if args.gpu_moddown:
            result.update(verify_modulus_down(evaluator_log, args.gpu_moddown, refreshes))
        if args.combined_modup:
            result.update(verify_combined_mod_up(evaluator_log, refreshes))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Verification failed. {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
