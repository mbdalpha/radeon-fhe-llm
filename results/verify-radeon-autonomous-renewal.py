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


def verify_run(oracle, fits_sha256, log, replies, reply_count, paired):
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
        selector_refreshes=(selector["full_context_refreshes"], selector["sparse_context_refreshes"]),
    )
    observed = autonomous["verify_replies"](replies, expected, trace)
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
        "expected_token_ids": expected,
        "observed_token_ids": observed,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "fits", "trace", "replies"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reply-count", type=int, choices=(2, 4), default=4)
    parser.add_argument("--paired", action="store_true", help="require same-block refresh pairing at renewal")
    args = parser.parse_args()
    try:
        report = verify_run(
            json.loads(args.oracle.read_text()), hashlib.sha256(args.fits.read_bytes()).hexdigest(),
            args.trace.read_text(), args.replies.read_text(), args.reply_count, args.paired,
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Radeon renewal verification failed. {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
