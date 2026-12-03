"""Verify the encrypted prefill and subsequent state renewal in a trained block slice."""

import json
import re
import runpy
import sys
from pathlib import Path


root = Path(__file__).resolve().parents[1]
helpers = runpy.run_path(str(root / "results/verify-full-radeon.py"))
require, seconds = helpers["require"], helpers["seconds"]
run = Path(sys.argv[1])
export = json.loads((run / "export.json").read_text())
blocks = [row["block"] for row in export["blocks"]]
parallel = [i for i, row in enumerate(export["blocks"]) if row["parallel_branches"]]
require(blocks == [15, 16, 17] and parallel == [1, 2], "expected trained blocks 15 through 17")
log = (run / "session.log").read_text()

expected = []
for width, renewed in [(2, False), (1, False), (1, False), (1, True)]:
    expected.extend((block, sample, width, 1 + renewed) for block in range(3) for sample in range(1, width + 1))
rows = re.findall(r"^Evaluated encrypted block (\d+) for sample (\d+)/(\d+) \((\d+) refreshes\)$", log, re.M)
require([tuple(map(int, row)) for row in rows] == expected, "prefill, reply, or refresh schedule differs")
require(re.findall(r"^Block (\d+) time mix uses compact$", log, re.M) == ["0", "1", "2"] * 4,
        "time-mix schedule differs")
require(re.findall(r"^Block (\d+) shares input normalization across both branches$", log, re.M) == ["1", "2"] * 4,
        "shared normalization schedule differs")

checkpoints = re.findall(r"^Saved windowed scan checkpoint in block (\d+) for sample 1/1 at level (\d+)$", log, re.M)
require(checkpoints == [("0", "4"), ("1", "4"), ("2", "4")], "checkpoint positions or levels differ")
require(all(log.index("frame 2 matched") < row.start() < log.index("frame 3 matched")
            for row in re.finditer(r"^Saved windowed scan checkpoint ", log, re.M)),
        "the evaluator must save the checkpoint in reply 3")
matched = re.findall(r"frame (\d+) matched (\d+) hidden values within ([\d.e-]+)", log)
require([(int(reply), int(values)) for reply, values, _ in matched] == [(reply, 1024) for reply in range(1, 5)],
        "the client must check all four replies")
passed = re.findall(r"^--- PASS: TestSplitSessionCarriesState \(([\d.]+)s\)$", log, re.M)
require(len(passed) == 1, "the encrypted test did not pass")
require(re.findall(r"^Seeded request: (\d+) bytes$", log, re.M) == ["4577647939"], "unexpected startup size")
require(re.findall(r"^Packed channel ran (\d+) OpenCL groups$", log, re.M) == ["960"],
        "unexpected packed channel group count")
require(re.findall(r"^Radeon refresh products: (\d+) total, (\d+) two-worker;", log, re.M) == [("396", "396")],
        "unexpected Radeon key-switch product count")

phases = re.findall(r"^Block (\d+) sample (\d+) phases (\S+) preparation, (\S+) refresh, (\S+) evaluation$", log, re.M)
require([(int(block), int(sample)) for block, sample, *_ in phases] == [row[:2] for row in expected],
        "phase timings do not cover the expected block and sample sequence")
frames = []
start = 0
for width in (2, 1, 1, 1):
    stop = start + 3 * width
    phase = phases[start:stop]
    frames.append({
        "positions": width,
        "refreshes": sum(row[-1] for row in expected[start:stop]),
        "block_preparation_seconds": round(sum(seconds(prep) for _, sample, prep, _, _ in phase if sample == "1"), 3),
        "block_refresh_seconds": round(sum(seconds(refresh) for _, _, _, refresh, _ in phase), 3),
        "block_evaluation_seconds": round(sum(seconds(evaluation) for _, _, _, _, evaluation in phase), 3),
    })
    start = stop

print(json.dumps({
    "device": "RX 5700 XT",
    "bootstrap_layout": "factored",
    "ring_degree": 65536,
    "checkpoint_sha256": export["checkpoint_sha256"],
    "adapter_sha256": export["adapter_sha256"],
    "checkpoint_blocks": blocks,
    "prompt_positions": 2,
    "encrypted_replies": 4,
    "checked_output_values": 4096,
    "max_abs_error_printed": max(float(error) for _, _, error in matched),
    "refreshes_per_reply": [6, 3, 3, 6],
    "checkpoint_level_at_position_four": 4,
    "seeded_request_bytes": 4577647939,
    "packed_channel_opencl_groups": 960,
    "radeon_key_switch_products": 396,
    "session_seconds": float(passed[0]),
    "frames": frames,
}, indent=2, allow_nan=False))
