"""Summarize a verified two-reply Radeon run or its completed prefill."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
from statistics import median


RESULTS = Path(__file__).resolve().parent
BLOCK_PHASE = (
    r"Block (\d+) sample (\d+) phases (\S+) preparation, (\S+) refresh, (\S+) evaluation"
)
BLOCK_COMPLETION = r"Evaluated encrypted block (\d+) for sample (\d+)/(\d+) \((\d+) refreshes\)"
PROJECTION_PHASE = r"Encrypted vocabulary: \d+ projection groups in (\S+)"
SELECTION_PHASE = r"Encrypted selection: (\d+) wide refreshes, (\d+) sparse refreshes in (\S+)"
SELECTOR_PROFILE_PREFIX = "Radeon selector refresh "
SELECTOR_WORK_FIELDS = (
    "gpu_products", "decomposition_ns", "packing_ns", "key_upload_ns",
    "product_transfer_kernel_readback_ns", "gpu_mod_downs", "mod_down_fallbacks", "mod_down_ns", "mod_up_ns",
)
SELECTOR_PROCESS_TOTALS = "cpu_ns", "major_faults", "storage_read_bytes"


def parse_block_phase(line, records, seconds):
    block, sample, prepare, refresh, evaluate = next(records(line, "Block ", BLOCK_PHASE))
    times = tuple(map(seconds, (prepare, refresh, evaluate)))
    if times[1] > times[2]:
        raise ValueError("a model refresh lasts longer than its block evaluation")
    return int(block), int(sample), *times


def block_totals(blocks):
    for previous, current in zip(blocks, blocks[1:]):
        if previous[0] == current[0] and previous[2] != current[2]:
            raise ValueError("a block reports different preparation timings for its input positions")
    return {
        "block_preparation_seconds": round(sum(p for _, sample, p, _, _ in blocks if sample == 1), 3),
        "block_refresh_seconds": round(sum(row[3] for row in blocks), 3),
        "block_evaluation_seconds_including_refresh": round(sum(row[4] for row in blocks), 3),
    }


def prefill_times(log, model_blocks, prefix_count, *, complete=True):
    full = runpy.run_path(str(RESULTS / "verify-full-radeon.py"))
    records, seconds = full["records"], full["seconds"]
    blocks, completed = [], []
    projection = None
    for line in log.splitlines():
        if line.startswith("Block ") and " phases " in line:
            blocks.append(parse_block_phase(line, records, seconds))
        elif line.startswith("Evaluated encrypted block "):
            event = next(records(line, "Evaluated encrypted block ", BLOCK_COMPLETION))
            completed.append(tuple(map(int, event)))
        elif line.startswith("Encrypted vocabulary: "):
            (duration,) = next(records(line, "Encrypted vocabulary: ", PROJECTION_PHASE))
            projection = seconds(duration)
            break
    expected = [(i, s) for i in range(model_blocks) for s in range(1, prefix_count + 1)]
    expected_completed = [(block, sample, prefix_count) for block, sample in expected]
    if not complete and projection is None:
        expected = expected[:len(blocks)]
        expected_completed = expected_completed[:len(completed)]
    if ([row[:2] for row in blocks] != expected
            or [row[:3] for row in completed] != expected_completed
            or len(completed) - len(blocks) not in (0, 1)):
        raise ValueError("prefill timings or completion records are missing or unordered")

    refresh_groups = {}
    for (_, _, _, count), (_, _, _, refresh, _) in zip(completed[:len(blocks)], blocks, strict=True):
        refresh_groups.setdefault(count, []).append(refresh)
    return {
        "scope": ("Completed encrypted model prefill. Selection, client reply verification, and setup are outside this report."
                  if complete else "Recorded encrypted prefill block work and timing records."),
        "model_blocks": model_blocks,
        "prompt_positions": prefix_count,
        "completed_block_evaluations": len(completed),
        **({} if complete else {"timed_block_evaluations": len(blocks)}),
        "refreshes": sum(row[3] for row in completed),
        **block_totals(blocks),
        "vocabulary_projection_seconds": projection,
        "timings_by_refresh_count": [
            {
                "refreshes_per_block_position": count,
                "block_evaluations": len(times),
                "median_refresh_seconds_per_position": round(median(times), 3),
                "median_seconds_per_refresh": round(median(times) / count, 3) if count else None,
            }
            for count, times in sorted(refresh_groups.items())
        ],
    }


def phase_times(log, model_blocks, prefix_count, reply_count):
    full = runpy.run_path(str(RESULTS / "verify-full-radeon.py"))
    records, seconds = full["records"], full["seconds"]
    replies = []
    blocks = []
    projection = None
    for line in log.splitlines():
        if line.startswith("Block ") and " phases " in line:
            if projection is not None:
                raise ValueError("a model phase appears after vocabulary projection")
            blocks.append(parse_block_phase(line, records, seconds))
        elif line.startswith("Encrypted vocabulary: "):
            if projection is not None:
                raise ValueError("a reply has two projection timings")
            (duration,) = next(records(line, "Encrypted vocabulary: ", PROJECTION_PHASE))
            projection = seconds(duration)
        elif line.startswith("Encrypted selection: "):
            _, _, duration = next(records(line, "Encrypted selection: ", SELECTION_PHASE))
            positions = prefix_count if not replies else 1
            expected = [(i, s) for i in range(model_blocks) for s in range(1, positions + 1)]
            if projection is None or [row[:2] for row in blocks] != expected:
                raise ValueError("a reply has missing or unordered model or projection timings")
            replies.append({
                "encrypted_model_positions": positions,
                **block_totals(blocks),
                "vocabulary_projection_seconds": projection,
                "selector_seconds": seconds(duration),
            })
            blocks.clear()
            projection = None
    if len(replies) != reply_count or blocks or projection is not None:
        raise ValueError("phase timings do not cover the expected completed replies")
    return replies


def selector_profile_totals(rows):
    result = {}
    for context in ("wide", "sparse"):
        group = [row for row in rows if row["context"] == context]
        if not group:
            continue
        processes = [row["process"] for row in group]
        result[context] = {
            "completed": sum(row["completed"] for row in group),
            "failed": sum(not row["completed"] for row in group),
            "wall_ns": sum(row["elapsed_ns"] for row in group),
            "max_refresh_ns": max(row["elapsed_ns"] for row in group),
            "work": {key: sum(row["work"][key] for row in group) for key in SELECTOR_WORK_FIELDS},
            "process": {
                **{key: sum(item[key] for item in processes)
                   for key in SELECTOR_PROCESS_TOTALS if all(key in item for item in processes)},
                "max_swap_bytes_after": max((item["swap_bytes_after"] for item in processes
                                             if "swap_bytes_after" in item), default=None),
            },
        }
    return result


def summarize_selector_refreshes(log):
    full = runpy.run_path(str(RESULTS / "verify-full-radeon.py"))
    replies, active = [], []
    for line in log.splitlines():
        if line.startswith(SELECTOR_PROFILE_PREFIX):
            row = json.loads(line[len(SELECTOR_PROFILE_PREFIX):])
            if not isinstance(row, dict) or not isinstance(row["work"], dict) or not isinstance(row["process"], dict):
                raise ValueError("refresh profile and counter groups must be objects")
            if (type(row["index"]) is not int or row["index"] != len(active) + 1
                    or row["context"] not in ("wide", "sparse")
                    or (active and active[-1]["context"] == "sparse" and row["context"] == "wide")
                    or type(row["completed"]) is not bool):
                raise ValueError("refresh profile has an invalid index, context or completion status")
            counts = [row["elapsed_ns"], row["input_level"], row["slots"],
                      *(row["work"][key] for key in SELECTOR_WORK_FIELDS), *row["process"].values()]
            if any(type(value) is not int or value < 0 for value in counts) or row["elapsed_ns"] == 0 or row["slots"] == 0:
                raise ValueError("refresh profile counters must be nonnegative and carry a duration and slot count")
            active.append(row)
        elif line.startswith("Encrypted selection: "):
            wide, sparse, duration = next(full["records"](line, "Encrypted selection: ", SELECTION_PHASE))
            totals = selector_profile_totals(active)
            completed = [totals.get(context, {}).get("completed", 0) for context in ("wide", "sparse")]
            if not active or completed != [int(wide), int(sparse)] or not all(row["completed"] for row in active):
                raise ValueError("refresh profile counts disagree with the completed selector")
            elapsed = full["seconds"](duration)
            refresh = sum(row["elapsed_ns"] for row in active) / 1e9
            if refresh > elapsed + 0.0005:
                raise ValueError("profiled refreshes exceed the selector wall time")
            replies.append({
                "selector_seconds": elapsed,
                "outside_refresh_seconds": round(max(0.0, elapsed - refresh), 6),
                "refreshes": totals,
            })
            active = []
    if not replies and not active:
        raise ValueError("the trace contains no selector refresh profiles")
    return {"completed_selectors": replies, "unfinished_selector": selector_profile_totals(active)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    for name in ("oracle", "fits", "replies"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--wall-seconds", type=float, help="optional wall time including startup and teardown")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prefill-positions", type=int,
                      help="report model prefill for this prompt length without reading client replies")
    mode.add_argument("--selector-refresh-profile", action="store_true", help="summarize opt-in per-refresh counters")
    args = parser.parse_args()
    if args.selector_refresh_profile:
        try:
            report = summarize_selector_refreshes(args.trace.read_text())
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.exit(1, f"Radeon selector profile validation failed. {error}\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if args.prefill_positions is not None:
        if args.prefill_positions < 1:
            parser.error("--prefill-positions must be positive")
        verifier = runpy.run_path(str(RESULTS / "verify-radeon-autonomous.py"))
        try:
            report = prefill_times(args.trace.read_text(), verifier["MODEL_BLOCKS"], args.prefill_positions)
        except (OSError, ValueError):
            parser.exit(1, "Radeon prefill validation failed. Check the model completion records and timings.\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if any(arg is None for arg in (args.oracle, args.fits, args.replies)):
        parser.error("--oracle, --fits, and --replies are required for reply verification")
    if args.wall_seconds is not None and (not math.isfinite(args.wall_seconds) or args.wall_seconds <= 0):
        parser.error("--wall-seconds must be finite and positive")

    verifier_path = RESULTS / "verify-radeon-autonomous.py"
    verifier = runpy.run_path(str(verifier_path))
    try:
        plan = json.loads(args.oracle.read_text())
        baseline = json.loads((RESULTS / "tuned-radeon-fused-moddown.json").read_text())
        selector = json.loads((RESULTS / "radeon-short-comparisons-device.json").read_text())
        fits_sha256 = hashlib.sha256(args.fits.read_bytes()).hexdigest()
        expected = verifier["verify_baseline"](plan, baseline, fits_sha256, 2)
        selector_refreshes = (selector["full_context_refreshes"], selector["sparse_context_refreshes"])
        log = args.trace.read_text()
        prefix_count = len(plan["prompt_token_ids"])
        trace = verifier["verify_trace"](
            log, prefix_count, len(expected), require_feedback=True, selector_refreshes=selector_refreshes,
        )
        observed = verifier["verify_replies"](args.replies.read_text(), expected, trace)
        if trace.pop("trace_errors"):
            raise ValueError("the trace or client replies failed the strict autonomous verification")
        phases = phase_times(log, verifier["MODEL_BLOCKS"], prefix_count, len(expected))
        covered = round(sum(
            p["block_preparation_seconds"] + p["block_evaluation_seconds_including_refresh"]
            + p["vocabulary_projection_seconds"] + p["selector_seconds"] for p in phases
        ), 3)
        if args.wall_seconds is not None:
            timed_records = trace["completed_block_evaluations"] + len(phases) * (verifier["MODEL_BLOCKS"] + 2)
            if covered > args.wall_seconds + 0.0005 * timed_records:
                raise ValueError("recorded phases exceed wall time after allowing for millisecond rounding")
    except (OSError, KeyError, TypeError, ValueError):
        parser.exit(1, "Radeon report validation failed. Check the input files and phase timings.")

    result = {
        "public_prompt_token_ids": plan["prompt_token_ids"],
        "expected_token_ids": expected,
        "observed_token_ids": observed,
        "export_sha256": plan["export_sha256"],
        "fits_sha256": fits_sha256,
        "trace_verifier_sha256": hashlib.sha256(verifier_path.read_bytes()).hexdigest(),
        **trace,
        "recorded_phases_by_reply": phases,
        "recorded_phase_seconds_excluding_setup_and_feedback": covered,
    }
    if args.wall_seconds is not None:
        result["wall_seconds_including_setup"] = args.wall_seconds
        result["wall_seconds_outside_recorded_phases"] = round(max(0, args.wall_seconds - covered), 3)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
