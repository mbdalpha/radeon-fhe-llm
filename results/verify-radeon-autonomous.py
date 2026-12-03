"""Check the ordered trace and token replies for the public autonomous Radeon run."""

import argparse
import hashlib
import json
from pathlib import Path
import re


RESULTS_DIR = Path(__file__).resolve().parent
MODEL_BLOCKS = 24
PROJECTION_GROUPS = 32

TRACE_PATTERNS = (
    ("request", re.compile(r"^Seeded request: (\d+) bytes$")),
    ("expansion", re.compile(r"^Seeded expansion: residual ")),
    ("block", re.compile(r"^Evaluated encrypted block (\d+) for sample (\d+)/(\d+) \((\d+) refreshes\)$")),
    ("projection", re.compile(r"^Encrypted vocabulary: (\d+) projection groups in ")),
    ("selection", re.compile(r"^Encrypted selection: (\d+) wide refreshes, (\d+) sparse refreshes in ")),
    ("modulus-down", re.compile(r"^Radeon modulus-down: fused, (\d+) conversions, (\d+) fallbacks,")),
)


def verify_trace(log, prefix_count, reply_count):
    events = []
    for line in log.splitlines():
        for kind, pattern in TRACE_PATTERNS:
            match = pattern.match(line)
            if match:
                events.append((kind, tuple(int(value) for value in match.groups())))
                break

    expected = [("request", None), ("expansion", ())]
    for step in range(reply_count):
        positions = prefix_count if step == 0 else 1
        for block in range(MODEL_BLOCKS):
            expected.extend(("block", (block, sample, positions)) for sample in range(1, positions + 1))
        expected.extend((("projection", (PROJECTION_GROUPS,)), ("selection", None)))
    expected.append(("modulus-down", None))

    errors = []
    for index, ((kind, values), (wanted, prefix)) in enumerate(zip(events, expected), start=1):
        if kind != wanted or (prefix is not None and values[:len(prefix)] != prefix):
            errors.append(f"event {index}: expected {wanted} {prefix}, got {kind} {values}")
            break
    if len(events) != len(expected):
        errors.append(f"expected {len(expected)} trace events, got {len(events)}")

    def values_for(kind):
        return [values for name, values in events if name == kind]

    requests, selections, conversions = (values_for(kind) for kind in ("request", "selection", "modulus-down"))
    if len(requests) != 1 or requests[0][0] <= 0:
        errors.append("expected one nonempty encrypted client request")
    if len(selections) != reply_count or any(wide <= 0 or sparse <= 0 for wide, sparse in selections):
        errors.append("both selector refresh contexts must run for each reply")
    if len(conversions) != 1 or conversions[0][0] <= 0 or conversions[0][1] != 0:
        errors.append("the model refresh context must run GPU modulus-down without fallback")
    return {
        "checked_trace_events": len(events),
        "trace_errors": errors,
        "encrypted_client_requests": len(requests),
        "encrypted_client_request_bytes": [size for (size,) in requests],
        "completed_block_evaluations": len(values_for("block")),
        "expected_block_evaluations": MODEL_BLOCKS * (prefix_count + reply_count - 1),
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
    args = parser.parse_args()
    plan = json.loads(args.oracle.read_text())
    baseline = json.loads((RESULTS_DIR / "tuned-radeon-fused-moddown.json").read_text())
    fits_sha256 = hashlib.sha256(args.fits.read_bytes()).hexdigest()
    try:
        expected = verify_baseline(plan, baseline, fits_sha256, 2)
    except (KeyError, ValueError) as error:
        parser.exit(1, f"Radeon reference validation failed. {error}\n")
    trace = verify_trace(args.trace.read_text(), len(plan["prompt_token_ids"]), len(expected))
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
