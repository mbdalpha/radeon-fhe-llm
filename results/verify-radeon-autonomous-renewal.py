"""Verify autonomous Radeon decoding through the paired checkpoint renewal."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy


RESULTS = Path(__file__).resolve().parent
PAIR_RECORD = "Paired compact block input with recurrent checkpoint"
BLOCK_RECORD = re.compile(r"Evaluated encrypted block (\d+) for sample (\d+)/(\d+) \((\d+) refreshes\)")
SAVE_RECORD = re.compile(r"Saved windowed scan checkpoint in block (\d+) for sample (\d+)/(\d+) at level (\d+)")


def compact_residual_key_profile():
    budget = json.loads((RESULTS / "radeon-compact-residual-key-budget.json").read_text())
    parameters = json.loads((RESULTS / "radeon-factored-moduli.json").read_text())["parameters"]
    residual = next(row["residual"] for row in parameters if row["name"] == "factored_14_prime")
    p_count = len(residual["p"])

    def row_headers(level):
        q_count = level + 1
        digits = (q_count + p_count - 1) // p_count
        # Each digit has two count fields, two polynomial headers, and their limb lengths.
        return digits * (32 + 8 * (q_count + p_count))

    lowered = len(budget["projection_only_offsets_lowered_to_compact_level"])
    header_savings = lowered * (row_headers(budget["legacy_projection_level"])
                                - row_headers(budget["compact_level"]))
    return {
        "seeded_request_bytes_saved": budget["seeded_coefficient_bytes_saved"] + header_savings,
        "residual_mapping_bytes": 2 * budget["candidate_seeded_residual_coefficient_bytes"],
    }


def verify_compact_residual_mapping(log, compact_residual_keys, *, ready):
    if not compact_residual_keys:
        return {}
    profile = compact_residual_key_profile()
    lines = log.splitlines()
    first_block = next((i for i, line in enumerate(lines) if BLOCK_RECORD.fullmatch(line)), len(lines))
    records = [(i, line) for i, line in enumerate(lines) if line.startswith("Radeon mapped residual keys:")]
    expected = f"Radeon mapped residual keys: {profile['residual_mapping_bytes']} bytes"
    if records and (len(records) != 1 or records[0][1] != expected or records[0][0] >= first_block):
        raise ValueError("the compact residual key mapping differs from the enrolled wire profile")
    if ready and not records:
        raise ValueError("the evaluator did not map the compact residual keys before block evaluation")
    return {"compact_residual_keys": {**profile, "mapping_verified": bool(records)}}


def request_wire_profile(small_channel_ring, *, compact_residual_keys=False):
    if compact_residual_keys and not small_channel_ring:
        raise ValueError("compact residual keys require the smaller channel ring")
    baseline = json.loads((RESULTS / "radeon-autonomous-wire-budget.json").read_text())["autonomous"]
    if not small_channel_ring:
        return baseline["total_request_bytes"], 0
    groups = json.loads((RESULTS / "radeon-channel-ring-keys.json").read_text())["key_groups"]
    profiles = json.loads((RESULTS / "radeon-factored-moduli.json").read_text())["parameters"]
    p_limbs, = {len(entry["residual"]["p"]) for entry in profiles if entry["residual"]["log_n"] == 16}
    wire_bytes = mapped_bytes = 0
    for group in groups:
        q_limbs = group["q_level"] + 1
        digits = (q_limbs + p_limbs - 1) // p_limbs
        component = digits * (q_limbs + p_limbs) * group["key_degree"] * 8
        wire_bytes += group["count"] * (32 + component)
        if group["key_degree"] == 32768:
            mapped_bytes += group["count"] * 2 * component
    if compact_residual_keys:
        wire_bytes -= compact_residual_key_profile()["seeded_request_bytes_saved"]
    return baseline["total_request_bytes"] + wire_bytes, mapped_bytes


def verify_channel_ring(log, small_channel_ring, *, ready):
    lines = log.splitlines()
    markers = [(i, line) for i, line in enumerate(lines) if line.startswith("Packed channel ring degree:")]
    mappings = [(i, line) for i, line in enumerate(lines) if line.startswith("Radeon mapped channel keys:")]
    if not small_channel_ring:
        if markers or mappings:
            raise ValueError("the evaluator used an unexpected smaller channel ring")
        return {}
    first_block = next((i for i, line in enumerate(lines) if BLOCK_RECORD.fullmatch(line)), len(lines))
    if markers and (len(markers) != 1 or markers[0][1] != "Packed channel ring degree: 32768" or
                    markers[0][0] >= first_block):
        raise ValueError("the smaller channel ring was not enrolled before block evaluation")
    if ready and not markers:
        raise ValueError("the evaluator did not report the smaller channel ring")
    _, mapped_bytes = request_wire_profile(small_channel_ring)
    if mappings and (len(mappings) != 1 or mappings[0][1] != f"Radeon mapped channel keys: {mapped_bytes} bytes" or
                     mappings[0][0] >= (markers[0][0] if markers else first_block)):
        raise ValueError("the smaller channel key mapping differs from the enrolled wire profile")
    report = {"packed_channel_ring_degree": 32768} if markers else {}
    if mappings:
        report["packed_channel_key_mapping_bytes"] = mapped_bytes
    return report


def verify_schedule(log, frames, parallel, window, paired, *, complete=True, next_evaluation=None):
    blocks, saves, pairs = [], [], []
    for line in log.splitlines():
        if match := BLOCK_RECORD.fullmatch(line):
            blocks.append(tuple(map(int, match.groups())))
        elif match := SAVE_RECORD.fullmatch(line):
            saves.append((len(blocks) - 1, *map(int, match.groups())))
        elif line == PAIR_RECORD:
            pairs.append(len(blocks))

    expected_blocks, expected_saves, expected_pairs = [], [], []
    refreshes_by_reply = []
    for frame in frames:
        refreshes = 0
        for entry in frame:
            renew = entry.position > 1 and (entry.position - 1) % window == 0
            pair = paired and renew and entry.block != 0
            count = 1 + (entry.block != 0) - (entry.block in parallel) + renew - pair
            index = len(expected_blocks)
            if entry.position % window == 0:
                expected_saves.append((index, *entry[:3], 4))
            if pair:
                expected_pairs.append(index)
            expected_blocks.append((*entry[:3], count))
            refreshes += count
        refreshes_by_reply.append(refreshes)

    if blocks != expected_blocks:
        raise ValueError("encrypted block or refresh counts differ from the renewal schedule")
    if saves != expected_saves:
        raise ValueError("saved checkpoint positions or levels differ from the renewal schedule")
    if (pairs[-1:] == [len(expected_blocks)] and paired and next_evaluation is not None
            and next_evaluation.block != 0 and next_evaluation.position > 1
            and (next_evaluation.position - 1) % window == 0):
        pairs.pop()
    if pairs != expected_pairs or (complete and paired and not pairs):
        raise ValueError("paired refresh markers differ from the renewal schedule")
    entries = [entry for frame in frames for entry in frame]
    return {
        "model_block_refreshes_by_reply": refreshes_by_reply,
        "recurrent_checkpoints_saved": len(saves),
        "paired_input_and_checkpoint_refreshes": [
            {"block": entries[index].block, "position": entries[index].position} for index in pairs
        ],
    }


def selector_refreshes(measured, selector_tail):
    if selector_tail == "serial":
        return measured["full_context_refreshes"], measured["sparse_context_refreshes"]
    variants = {
        "packed-shallow": "baseline",
        "packed-shallow-early": "early",
        "packed-shallow-bounded": "combined_polish",
    }
    if selector_tail not in variants:
        raise ValueError(f"unknown selector tail {selector_tail}")
    planner = runpy.run_path(str(RESULTS / "plan-radeon-selector-refresh.py"))
    boosts = measured["comparison_boosts_by_stage"]
    serial = planner["schedule"](boosts, allow_early=False)
    planner["check_counts"](serial, measured)
    tail = json.loads((RESULTS / "radeon-packed-tail-shallow-device.json").read_text())
    plan = planner["packed_shallow_schedules"](boosts, tail)[variants[selector_tail]]
    return plan["full_context_refreshes"], plan["sparse_context_refreshes"]


def verify_execution(oracle, fits_sha256, log, reply_count, paired, selector_tail="serial", *,
                     small_channel_ring=False, compact_residual_keys=False):
    if compact_residual_keys and selector_tail != "packed-shallow":
        raise ValueError("compact residual keys require packed-shallow selection")
    full = runpy.run_path(str(RESULTS / "verify-full-radeon.py"))
    autonomous = runpy.run_path(str(RESULTS / "verify-radeon-autonomous.py"))
    baseline = json.loads((RESULTS / "tuned-radeon-fused-moddown.json").read_text())
    selector = json.loads((RESULTS / "radeon-short-comparisons-device.json").read_text())
    wire_bytes, _ = request_wire_profile(small_channel_ring, compact_residual_keys=compact_residual_keys)
    expected = autonomous["verify_baseline"](oracle, baseline, fits_sha256, reply_count)
    parallel = oracle["parallel_blocks"]
    if parallel != baseline["parallel_blocks"]:
        raise ValueError("the oracle uses a different shared normalization schedule")
    prefix_count = len(oracle["prompt_token_ids"])
    trace = autonomous["verify_trace"](
        log, prefix_count, reply_count, require_feedback=True,
        selector_refreshes=selector_refreshes(selector, selector_tail),
    )
    errors = trace.pop("trace_errors")
    if errors:
        raise ValueError(errors[0])
    if trace["encrypted_client_request_bytes"] != [wire_bytes]:
        raise ValueError("the encrypted request size differs from the enrolled wire profile")

    frames = list(full["evaluation_frames"](prefix_count, reply_count))
    schedule = verify_schedule(log, frames, parallel, full["SCAN_WINDOW"], paired)
    model_refreshes = sum(schedule["model_block_refreshes_by_reply"])
    feedback_refreshes = trace["matched_encrypted_feedback_handoffs"]
    sparse_refreshes = sum(sparse for _, sparse in trace["wide_and_sparse_selection_refreshes_by_reply"])
    active_context_refreshes = model_refreshes + feedback_refreshes + sparse_refreshes
    products = active_context_refreshes * full["FACTORED_PRODUCTS_PER_REFRESH"]
    records = full["records"]
    if list(records(log, "Radeon refresh products: ", r"Radeon refresh products: (\d+) total, (\d+) two-worker; .+")) != [
        (str(products), str(products))
    ]:
        raise ValueError("GPU key-switch count differs from model, feedback, and sparse selector work")
    groups = trace["completed_block_evaluations"] * full["PACKED_GROUPS_PER_BLOCK"]
    if list(records(log, "Packed channel ran ", r"Packed channel ran (\d+) OpenCL groups")) != [(str(groups),)]:
        raise ValueError("GPU packed channel projection count differs from the scheduled blocks")

    phases = runpy.run_path(str(RESULTS / "summarize-radeon-autonomous.py"))["phase_times"]
    return {
        "selector_tail": selector_tail,
        "expected_token_ids": expected,
        "client_replies_verified": False,
        "fits_sha256": fits_sha256,
        "export_sha256": oracle["export_sha256"],
        **trace,
        **verify_channel_ring(log, small_channel_ring, ready=True),
        **verify_compact_residual_mapping(log, compact_residual_keys, ready=True),
        **schedule,
        "feedback_refreshes": feedback_refreshes,
        "selector_sparse_refreshes": sparse_refreshes,
        "model_context_refreshes": active_context_refreshes,
        "model_context_gpu_key_switch_products": products,
        "packed_channel_gpu_projection_groups": groups,
        **full["verify_modulus_down"](log, "fused", active_context_refreshes),
        **full["verify_combined_mod_up"](log, active_context_refreshes),
        "recorded_phases_by_reply": phases(log, full["LAYERS"], prefix_count, reply_count),
    }


def verify_run(oracle, fits_sha256, log, replies, reply_count, paired, selector_tail="serial", *,
               small_channel_ring=False, compact_residual_keys=False):
    report = verify_execution(
        oracle, fits_sha256, log, reply_count, paired, selector_tail, small_channel_ring=small_channel_ring,
        compact_residual_keys=compact_residual_keys)
    autonomous = runpy.run_path(str(RESULTS / "verify-radeon-autonomous.py"))
    reply_trace = {"trace_errors": []}
    observed = autonomous["verify_replies"](replies, report["expected_token_ids"], reply_trace)
    if reply_trace["trace_errors"]:
        raise ValueError(reply_trace["trace_errors"][0])
    return {**report, "observed_token_ids": observed, "client_replies_verified": True}


def verify_prefix(oracle, fits_sha256, log, reply_count, paired, selector_tail, *,
                  small_channel_ring=False, compact_residual_keys=False):
    if compact_residual_keys and selector_tail != "packed-shallow":
        raise ValueError("compact residual keys require packed-shallow selection")
    full = runpy.run_path(str(RESULTS / "verify-full-radeon.py"))
    autonomous = runpy.run_path(str(RESULTS / "verify-radeon-autonomous.py"))
    phases = runpy.run_path(str(RESULTS / "summarize-radeon-autonomous.py"))
    baseline = json.loads((RESULTS / "tuned-radeon-fused-moddown.json").read_text())
    selector = json.loads((RESULTS / "radeon-short-comparisons-device.json").read_text())
    wire_bytes, _ = request_wire_profile(small_channel_ring, compact_residual_keys=compact_residual_keys)
    autonomous["verify_baseline"](oracle, baseline, fits_sha256, reply_count)
    if oracle["parallel_blocks"] != baseline["parallel_blocks"]:
        raise ValueError("the oracle uses a different shared normalization schedule")
    positions = len(oracle["prompt_token_ids"])
    plan = list(full["evaluation_frames"](positions, reply_count))
    lines = log.splitlines()
    selections = [index for index, line in enumerate(lines) if line.startswith("Encrypted selection: ")]
    count = len(selections)
    if count >= reply_count:
        raise ValueError("use complete trace verification when every selection completed")
    if not count:
        raise ValueError("no complete encrypted selection to verify")
    split = selections[-1] + 1
    completed, partial = "\n".join(lines[:split]), "\n".join(lines[split:])
    trace = autonomous["verify_trace"](completed, positions, count, require_feedback=True,
                                       selector_refreshes=selector_refreshes(selector, selector_tail),
                                       require_modulus_down_summary=False)
    errors = trace.pop("trace_errors")
    if errors:
        raise ValueError(errors[0])
    if trace["encrypted_client_request_bytes"] != [wire_bytes]:
        raise ValueError("the encrypted request size differs from the enrolled wire profile")
    unfinished_blocks = list(full["records"](partial, "Evaluated encrypted block ", BLOCK_RECORD.pattern))
    next_frame = plan[count]
    tail = next_frame[:len(unfinished_blocks)]
    next_evaluation = next_frame[len(tail)] if len(tail) < len(next_frame) else None
    schedule = verify_schedule(log, [*plan[:count], tail], oracle["parallel_blocks"], full["SCAN_WINDOW"],
                               paired, complete=False, next_evaluation=next_evaluation)
    feedback = list(full["records"](partial, autonomous["FEEDBACK_PREFIX"], autonomous["FEEDBACK_PATTERN"].pattern))
    stages = autonomous["FEEDBACK_STAGES"]
    if (tuple(kind for kind, _ in feedback) != stages[:len(feedback)]
            or (unfinished_blocks and len(feedback) != len(stages))):
        raise ValueError("missing or out-of-order feedback at the unfinished reply")
    for index, (prior, current) in enumerate(zip(feedback, feedback[1:])):
        if (prior[1] == current[1]) != (index != 1):
            raise ValueError("ciphertext fingerprints differ from the pending feedback handoff")
    unfinished_phases = [phases["parse_block_phase"](line, full["records"], full["seconds"])
                         for line in partial.splitlines() if line.startswith("Block ") and " phases " in line]
    if [row[:2] for row in unfinished_phases] != [entry[:2] for entry in tail]:
        raise ValueError("unfinished block timings are missing or out of order")
    return {
        "selector_tail": selector_tail,
        "requested_replies": reply_count,
        "completed_evaluator_selections": count,
        "completed_block_evaluations": trace["completed_block_evaluations"] + len(tail),
        "block_evaluations_in_unfinished_reply": len(tail),
        "scheduled_block_evaluations": sum(map(len, plan)),
        "model_refreshes_by_completed_selection": schedule["model_block_refreshes_by_reply"][:-1],
        "model_refreshes_in_unfinished_reply": schedule["model_block_refreshes_by_reply"][-1],
        "recurrent_checkpoints_saved": schedule["recurrent_checkpoints_saved"],
        "paired_checkpoint_refreshes": len(schedule["paired_input_and_checkpoint_refreshes"]),
        "matched_encrypted_feedback_handoffs": trace["matched_encrypted_feedback_handoffs"] + (len(feedback) == len(stages)),
        "selector_refreshes_by_completed_selection": trace["wide_and_sparse_selection_refreshes_by_reply"],
        "recorded_phases_by_completed_selection": phases["phase_times"](completed, full["LAYERS"], positions, count),
        "recorded_block_phases_in_unfinished_reply": phases["block_totals"](unfinished_phases),
        "client_replies_verified": False,
        **verify_channel_ring(log, small_channel_ring, ready=True),
        **verify_compact_residual_mapping(log, compact_residual_keys, ready=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "fits", "trace"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    evidence = parser.add_mutually_exclusive_group(required=True)
    evidence.add_argument("--replies", type=Path, help="verify the client token records and evaluator trace")
    evidence.add_argument("--trace-only", action="store_true", help="verify evaluator work without claiming client token parity")
    evidence.add_argument("--trace-prefix", action="store_true", help="verify evaluator work in an interrupted capture")
    parser.add_argument("--reply-count", type=int, choices=(2, 4), default=4)
    parser.add_argument("--paired", action="store_true", help="require same-block refresh pairing at renewal")
    parser.add_argument("--small-channel-ring", action="store_true",
                        help="verify the degree-32,768 packed channels and extended key enrollment")
    parser.add_argument("--compact-residual-keys", action="store_true",
                        help="verify the compact residual evaluation key bundle")
    parser.add_argument("--selector-tail", choices=(
        "serial", "packed-shallow", "packed-shallow-early", "packed-shallow-bounded"
    ), default="serial")
    args = parser.parse_args()
    try:
        oracle = json.loads(args.oracle.read_text())
        fits = hashlib.sha256(args.fits.read_bytes()).hexdigest()
        log = args.trace.read_text()
        options = {"small_channel_ring": args.small_channel_ring, "compact_residual_keys": args.compact_residual_keys}
        if args.trace_prefix:
            report = verify_prefix(oracle, fits, log, args.reply_count, args.paired, args.selector_tail, **options)
        elif args.trace_only:
            report = verify_execution(oracle, fits, log, args.reply_count, args.paired, args.selector_tail, **options)
        else:
            report = verify_run(oracle, fits, log, args.replies.read_text(), args.reply_count, args.paired,
                                args.selector_tail, **options)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Radeon renewal verification failed. {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
