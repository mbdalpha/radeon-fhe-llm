"""Check the ordered trace and token replies for the public autonomous Radeon run."""

import argparse
import hashlib
import json
from pathlib import Path
import re


RESULTS_DIR = Path(__file__).resolve().parent
MODEL_BLOCKS = 24
PROJECTION_GROUPS = 32
FEEDBACK_PREFIX = "Encrypted feedback ciphertext "
FEEDBACK_STAGES = ("selection", "refresh-input", "refresh-output", "block-input")
FEEDBACK_PATTERN = re.compile(r"^Encrypted feedback ciphertext ([a-z-]+) ([0-9a-f]{64})$")

TRACE_PATTERNS = (
    ("request", re.compile(r"^Seeded request: (\d+) bytes$")),
    ("expansion", re.compile(r"^Seeded expansion: residual ")),
    ("block", re.compile(r"^Evaluated encrypted block (\d+) for sample (\d+)/(\d+) \((\d+) refreshes\)$")),
    ("projection", re.compile(r"^Encrypted vocabulary: (\d+) projection groups in ")),
    ("selection", re.compile(r"^Encrypted selection: (\d+) wide refreshes, (\d+) sparse refreshes in ")),
    ("modulus-down", re.compile(r"^Radeon modulus-down: fused, (\d+) conversions, (\d+) fallbacks,")),
)


def verify_trace(log, prefix_count, reply_count, *, require_feedback=False, selector_refreshes=None,
                 require_modulus_down_summary=True):
    events = []
    errors = []
    for line in log.splitlines():
        if line.startswith(FEEDBACK_PREFIX):
            match = FEEDBACK_PATTERN.fullmatch(line)
            if match is None:
                errors.append("malformed encrypted feedback ciphertext record")
            else:
                events.append(("feedback", match.groups()))
            continue
        for kind, pattern in TRACE_PATTERNS:
            match = pattern.match(line)
            if match:
                events.append((kind, tuple(int(value) for value in match.groups())))
                break

    feedback = [values for kind, values in events if kind == "feedback"]
    expected = [("request", None), ("expansion", ())]
    for step in range(reply_count):
        positions = prefix_count if step == 0 else 1
        for block in range(MODEL_BLOCKS):
            expected.extend(("block", (block, sample, positions)) for sample in range(1, positions + 1))
        expected.extend((("projection", (PROJECTION_GROUPS,)), ("selection", None)))
        if step + 1 < reply_count and (require_feedback or feedback):
            expected.extend(("feedback", (stage,)) for stage in FEEDBACK_STAGES)
    if require_modulus_down_summary:
        expected.append(("modulus-down", None))

    for index, ((kind, values), (wanted, prefix)) in enumerate(zip(events, expected), start=1):
        if kind != wanted or (prefix is not None and values[:len(prefix)] != prefix):
            errors.append(f"event {index}: expected {wanted} {prefix}, got {kind} {values}")
            break
    if len(events) != len(expected):
        errors.append(f"expected {len(expected)} trace events, got {len(events)}")

    matched_feedback = 0
    for start in range(0, len(feedback), len(FEEDBACK_STAGES)):
        handoff = feedback[start:start + len(FEEDBACK_STAGES)]
        if tuple(stage for stage, _ in handoff) != FEEDBACK_STAGES:
            errors.append("incomplete or out-of-order encrypted feedback handoff")
            continue
        selected, refresh_input, refresh_output, block_input = (digest for _, digest in handoff)
        before_errors = len(errors)
        if selected != refresh_input:
            errors.append("the selected encrypted embedding differs from the refresh input")
        if refresh_input == refresh_output:
            errors.append("the refresh did not change the embedding ciphertext")
        if refresh_output != block_input:
            errors.append("the refreshed encrypted embedding differs from the first block input")
        if len(errors) == before_errors:
            matched_feedback += 1

    def values_for(kind):
        return [values for name, values in events if name == kind]

    requests, selections, conversions = (values_for(kind) for kind in ("request", "selection", "modulus-down"))
    if len(requests) != 1 or requests[0][0] <= 0:
        errors.append("expected one nonempty encrypted client request")
    if len(selections) != reply_count or any(wide <= 0 or sparse <= 0 for wide, sparse in selections):
        errors.append("both selector refresh contexts must run for each reply")
    if selector_refreshes is not None:
        wide, sparse = selector_refreshes
        if selections != [(wide, sparse)] * reply_count:
            errors.append(f"expected {wide} wide and {sparse} sparse selector refreshes for every reply")
    if require_modulus_down_summary and (len(conversions) != 1 or conversions[0][0] <= 0 or conversions[0][1] != 0):
        errors.append("the model refresh context must run GPU modulus-down without fallback")
    return {
        "checked_trace_events": len(events),
        "trace_errors": errors,
        "encrypted_client_requests": len(requests),
        "encrypted_client_request_bytes": [size for (size,) in requests],
        "completed_block_evaluations": len(values_for("block")),
        "expected_block_evaluations": MODEL_BLOCKS * (prefix_count + reply_count - 1),
        "matched_encrypted_feedback_handoffs": matched_feedback,
        "wide_and_sparse_selection_refreshes_by_reply": selections,
        "vocabulary_projection_groups_by_reply": [groups for (groups,) in values_for("projection")],
        "model_context_gpu_modulus_down": [
            {"conversions": count, "fallbacks": fallbacks} for count, fallbacks in conversions
        ],
    }


def verify_baseline(plan, baseline, fits_sha256, reply_count):
    keys = ("checkpoint_sha256", "adapter_sha256", "export_sha256", "client_head_sha256", "prompt_token_ids")
    if any(plan[key] != baseline[key] for key in keys) or fits_sha256 != baseline["fits_sha256"]:
        raise ValueError("the autonomous run must use the recorded trained export, fits, and public prompt")
    expected = plan["generated_token_ids"][:reply_count]
    if len(expected) != reply_count or expected != baseline["matched_reply_ids"][:reply_count]:
        raise ValueError("the oracle must agree with the recorded client-selection replies")
    return expected


def verify_replies(records, expected, trace):
    try:
        observed = [json.loads(line)["token_id"] for line in records.splitlines()]
    except (json.JSONDecodeError, KeyError, TypeError):
        trace["trace_errors"].append("client output did not contain reply token records")
        return []
    if any(type(token) is not int for token in observed) or observed != expected:
        trace["trace_errors"].append("reply tokens differ from the public reference")
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "fits", "trace", "replies"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--require-feedback", action="store_true",
        help="require ciphertext fingerprints for each encrypted feedback handoff",
    )
    parser.add_argument(
        "--selector-refreshes", type=int, nargs=2, metavar=("WIDE", "SPARSE"),
        help="require these refresh counts for each reply",
    )
    args = parser.parse_args()
    if args.selector_refreshes and any(count < 1 for count in args.selector_refreshes):
        parser.error("selector refresh counts must be positive")
    plan = json.loads(args.oracle.read_text())
    baseline = json.loads((RESULTS_DIR / "tuned-radeon-fused-moddown.json").read_text())
    fits_sha256 = hashlib.sha256(args.fits.read_bytes()).hexdigest()
    try:
        expected = verify_baseline(plan, baseline, fits_sha256, 2)
    except (KeyError, ValueError) as error:
        parser.exit(1, f"Radeon reference validation failed. {error}\n")
    trace = verify_trace(
        args.trace.read_text(), len(plan["prompt_token_ids"]), len(expected),
        require_feedback=args.require_feedback,
        selector_refreshes=args.selector_refreshes,
    )
    observed = verify_replies(args.replies.read_text(), expected, trace)
    print(json.dumps({
        "expected_token_ids": expected,
        "observed_token_ids": observed,
        **trace,
        "passed": not trace["trace_errors"],
    }, indent=2, allow_nan=False))
    if trace["trace_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
