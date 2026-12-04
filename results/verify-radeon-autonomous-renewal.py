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


def verify_schedule(log, frames, parallel, window, paired):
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
    if pairs != expected_pairs or (paired and not pairs):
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


def verify_execution(oracle, fits_sha256, log, reply_count, paired, selector_tail="serial"):
    full = runpy.run_path(str(RESULTS / "verify-full-radeon.py"))
    autonomous = runpy.run_path(str(RESULTS / "verify-radeon-autonomous.py"))
    baseline = json.loads((RESULTS / "tuned-radeon-fused-moddown.json").read_text())
    selector = json.loads((RESULTS / "radeon-short-comparisons-device.json").read_text())
    budget = json.loads((RESULTS / "radeon-autonomous-wire-budget.json").read_text())["autonomous"]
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
    if trace["encrypted_client_request_bytes"] != [budget["total_request_bytes"]]:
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


def verify_run(oracle, fits_sha256, log, replies, reply_count, paired, selector_tail="serial"):
    report = verify_execution(oracle, fits_sha256, log, reply_count, paired, selector_tail)
    autonomous = runpy.run_path(str(RESULTS / "verify-radeon-autonomous.py"))
    reply_trace = {"trace_errors": []}
    observed = autonomous["verify_replies"](replies, report["expected_token_ids"], reply_trace)
    if reply_trace["trace_errors"]:
        raise ValueError(reply_trace["trace_errors"][0])
    return {**report, "observed_token_ids": observed, "client_replies_verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "fits", "trace"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    evidence = parser.add_mutually_exclusive_group(required=True)
    evidence.add_argument("--replies", type=Path, help="verify the client token records and evaluator trace")
    evidence.add_argument("--trace-only", action="store_true", help="verify evaluator work without claiming client token parity")
    parser.add_argument("--reply-count", type=int, choices=(2, 4), default=4)
    parser.add_argument("--paired", action="store_true", help="require same-block refresh pairing at renewal")
    parser.add_argument("--selector-tail", choices=(
        "serial", "packed-shallow", "packed-shallow-early", "packed-shallow-bounded"
    ), default="serial")
    args = parser.parse_args()
    try:
        oracle = json.loads(args.oracle.read_text())
        fits = hashlib.sha256(args.fits.read_bytes()).hexdigest()
        log = args.trace.read_text()
        if args.trace_only:
            report = verify_execution(oracle, fits, log, args.reply_count, args.paired, args.selector_tail)
        else:
            report = verify_run(oracle, fits, log, args.replies.read_text(), args.reply_count, args.paired, args.selector_tail)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Radeon renewal verification failed. {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
