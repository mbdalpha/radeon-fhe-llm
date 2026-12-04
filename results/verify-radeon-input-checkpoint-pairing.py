"""Verify same-block input and checkpoint pairing after real Radeon split sessions."""

import json
from pathlib import Path
import re
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_arm(path, paired):
    log = Path(path).read_text()
    require("--- PASS: TestSplitSessionCarriesState " in log, "the trained encrypted session failed")
    checkpoints = re.findall(r"^Saved windowed scan checkpoint in block (\d+) for sample 1/1 at level (\d+)$", log, re.M)
    require(checkpoints == [("0", "4"), ("1", "4")], "expected two level-four checkpoints")
    frames = list(re.finditer(r"frame (\d+) matched (\d+) hidden values within ([\d.e+\-]+)", log))
    require(
        [frame.groups()[:2] for frame in frames] == [(str(index), "1024") for index in range(1, 6)],
        "missing client-verified frames",
    )
    pairs = list(re.finditer(r"^Paired compact block input with recurrent checkpoint$", log, re.M))
    require(len(pairs) == int(paired), "the candidate must pair exactly once and the control never")
    if paired:
        require(frames[3].end() < pairs[0].start() < frames[4].start(), "pairing was outside the renewal frame")

    evaluations = re.findall(r"^Evaluated encrypted block (\d+) for sample 1/1 \((\d+) refreshes\)$", log, re.M)
    expected = [("0", "0"), ("1", "1")] * 4 + [("0", "1"), ("1", "1" if paired else "2")]
    require(evaluations == expected, "refreshes differ from the expected block order or sites")
    refreshes = sum(int(count) for _, count in evaluations)
    require(
        re.findall(r"^Radeon refresh products: (\d+) total", log, re.M) == [str(22 * refreshes)],
        "Radeon key-switch count differs",
    )
    require(
        re.findall(r"^Radeon modulus-down: fused, (\d+) conversions, (\d+) fallbacks", log, re.M)
        == [(str(34 * refreshes), "0")],
        "unexpected Radeon conversions or fallback",
    )
    require(
        re.findall(r"^Radeon modulus-up: combined, (\d+) calls, (\d+) combined key switches", log, re.M)
        == [(str(refreshes), str(refreshes))],
        "combined modulus-up count differs",
    )
    return {
        "checked_values": sum(int(frame[2]) for frame in frames),
        "maximum_hidden_error": max(float(frame[3]) for frame in frames),
        "paired_input_and_checkpoint_refreshes": len(pairs),
        "refreshes_by_block_on_renewal_frame": [int(count) for _, count in evaluations[-2:]],
        "refreshes": refreshes,
        "gpu_key_switches": 22 * refreshes,
        "gpu_mod_down_conversions": 34 * refreshes,
        "gpu_mod_down_fallbacks": 0,
    }


if __name__ == "__main__":
    print(json.dumps({
        "device": "RX 5700 XT",
        "ring_degree": 65536,
        "trained_blocks": [16, 17],
        "first_checkpoint_renewal_frame": 5,
        "control": parse_arm(sys.argv[1], paired=False),
        "candidate": parse_arm(sys.argv[2], paired=True),
    }, indent=2, allow_nan=False))
