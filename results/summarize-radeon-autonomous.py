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
SELECTION_PHASE = r"Encrypted selection: \d+ wide refreshes, \d+ sparse refreshes in (\S+)"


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


def prefill_times(log, model_blocks, prefix_count):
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
    if [row[:2] for row in blocks] != expected or [row[:3] for row in completed] != expected_completed:
        raise ValueError("prefill timings or completion records are missing or unordered")

    refresh_groups = {}
    for (_, _, _, count), (_, _, _, refresh, _) in zip(completed, blocks, strict=True):
        refresh_groups.setdefault(count, []).append(refresh)
    return {
        "scope": "Completed encrypted model prefill. Selection, client reply verification, and setup are outside this report.",
        "model_blocks": model_blocks,
        "prompt_positions": prefix_count,
        "completed_block_evaluations": len(completed),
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
            (duration,) = next(records(line, "Encrypted selection: ", SELECTION_PHASE))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    for name in ("oracle", "fits", "replies"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--wall-seconds", type=float, help="optional wall time including startup and teardown")
    parser.add_argument("--prefill-positions", type=int,
                        help="report model prefill for this prompt length without reading client replies")
    args = parser.parse_args()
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
