"""Check an autonomous two-prompt session against the previously verified trained run."""

import argparse
import json
from pathlib import Path
import re
import runpy


def verify(log, replies, baseline, wire_plan, trace_spec):
    assert baseline["passed"]
    expected = baseline["expected_token_ids"]
    assert len(expected) == 2
    assert [json.loads(line)["token_ids"] for line in replies.splitlines()] == [expected, expected]
    headers = list(re.finditer(r"^Autonomous request (\d+) complete$", log, re.M))
    assert [event[1] for event in headers] == ["1", "2"]
    enrollment = re.findall(r"^Seeded request: (\d+) bytes$", log, re.M)
    reuse = re.findall(r"^Autonomous continuation: (\d+) bytes$", log, re.M)
    assert [int(size) for size in enrollment] == baseline["encrypted_client_request_bytes"]
    assert [int(size) for size in reuse] == [wire_plan["request_header_bytes"]+wire_plan["encrypted_input_bytes"]]
    bootstrap_count = re.findall(r"^Seeded expansion: residual ", log, re.M)
    assert len(bootstrap_count) == 1
    assert re.findall(r"^Radeon mapped (residual|refresh) keys: \d+ bytes$", log, re.M) == ["residual", "refresh"]
    segments = (log[:headers[0].start()], log[headers[0].end():headers[1].start()])
    assert "Seeded request:" in segments[0] and "Seeded expansion:" in segments[0]
    assert "Autonomous continuation:" in segments[1]
    expected_events = []
    feedback_names = trace_spec["FEEDBACK_STAGES"]
    for phase in (2, 1):
        for block in range(baseline["model_blocks"]):
            expected_events.extend(("block", (block, sample, phase)) for sample in range(1, phase+1))
        expected_events.extend((("projection", (32,)), ("selection", tuple(baseline["expected_wide_and_sparse_refreshes_per_reply"]))))
        if phase != 1:
            expected_events.extend(("feedback", (name,)) for name in feedback_names)
    handoffs = []
    for segment in segments:
        seen, fingerprints = [], []
        for line in segment.splitlines():
            if line.startswith(trace_spec["FEEDBACK_PREFIX"]):
                match = trace_spec["FEEDBACK_PATTERN"].fullmatch(line)
                assert match
                seen.append(("feedback", (match[1],)))
                fingerprints.append(match[2])
                continue
            for kind, pattern in trace_spec["TRACE_PATTERNS"]:
                match = pattern.match(line)
                if match and kind in ("block", "projection", "selection"):
                    values = tuple(map(int, match.groups()))
                    seen.append((kind, values[:3] if kind == "block" else values))
                    break
        assert seen == expected_events
        selected, refresh_input, refresh_output, next_input = fingerprints
        assert selected == refresh_input and refresh_output == next_input and refresh_output != refresh_input
        handoffs.append((selected, refresh_output))
    assert handoffs[0] != handoffs[1]
    conversions = re.findall(r"^Radeon modulus-down: fused, (\d+) conversions, (\d+) fallbacks,", log, re.M)
    expected_conversions = 2*baseline["model_context_gpu_modulus_down"][0]["conversions"]
    assert conversions == [(str(expected_conversions), "0")]
    return {
        "scope": "Two repeats of the verified public prompt within one autonomous session, with separate encrypted feedback on each request.",
        "device": baseline["device"], "ring_degree": baseline["ring_degree"], "model_blocks": baseline["model_blocks"],
        "observed_tokens_by_request": [expected, expected], "completed_encrypted_model_blocks": 2*baseline["completed_block_evaluations"],
        "matched_encrypted_feedback_handoffs": len(handoffs), "evaluation_key_enrollments": len(enrollment),
        "bytes_by_request": [int(enrollment[0]), int(reuse[0])],
        "model_gpu_modulus_down_conversions": expected_conversions, "model_gpu_modulus_down_fallbacks": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--replies", required=True, type=Path)
    parser.add_argument("--elapsed", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = Path(__file__).resolve().parent
    baseline = json.loads((results / "radeon-autonomous-full-instrumented.json").read_text())
    wire = json.loads((results / "radeon-autonomous-wire-budget.json").read_text())["autonomous"]
    trace = runpy.run_path(str(results / "verify-radeon-autonomous.py"))
    report = verify(args.log.read_text(), args.replies.read_text(), baseline, wire, trace)
    report["session_wall_seconds_including_key_setup"] = round(float(args.elapsed.read_text()))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
