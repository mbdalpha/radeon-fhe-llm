import json
import re
import sys
from pathlib import Path


def check(log, windowed):
    assert re.search(r"^--- PASS: TestSplitSessionCarriesState ", log, re.M)
    assert re.search(r"^Seeded request: 5721140373 bytes$", log, re.M)
    frames, checks, checkpoints = [], [], []
    current = []
    for line in log.splitlines():
        if match := re.fullmatch(r"Evaluated encrypted block (\d+) for sample 1/1 \((\d+) refreshes\)", line):
            current.append(tuple(map(int, match.groups())))
        if match := re.fullmatch(r"Saved windowed scan checkpoint in block (\d+) for sample 1/1 at level (\d+)", line):
            block, level = map(int, match.groups())
            assert current and current[-1][0] == block
            checkpoints.append((len(frames) + 1, block, level))
        if match := re.search(r"frame (\d+) matched 1024 hidden values within ([\d.e-]+)$", line):
            assert int(match[1]) == len(frames) + 1 and 0 <= float(match[2]) < 5e-5
            assert [block for block, _ in current] == [0, 1]
            frames.append([refreshes for _, refreshes in current])
            checks.append(float(match[2]))
            current = []
    assert len(frames) == len(checks) == 5 and not current
    expected = [[2, 3], [2, 3], [2, 3], [2, 3] if windowed else [3, 4], [2, 3]]
    assert frames == expected, (frames, expected)
    assert checkpoints == ([(4, 0, 8), (4, 1, 8)] if windowed else [])
    refreshes = sum(sum(row) for row in frames)
    products = 36 * refreshes
    assert re.search(rf"^Radeon refresh products: {products} total, {products} two-worker;", log, re.M)
    return {"refreshes_per_reply": frames, "total_refreshes": refreshes,
            "radeon_key_switch_products": products, "max_reply_errors": checks,
            "saved_checkpoints": checkpoints, "hidden_values_checked": len(checks) * 1024}


if __name__ == "__main__":
    report = Path(sys.argv[1])
    windowed = check((report / "windowed.log").read_text(), True)
    streaming = check((report / "streaming.log").read_text(), False)
    power = [line.split() for line in (report / "power-samples.tsv").read_text().splitlines()]
    assert len(power) >= 40 and all(state == "active" for _, state in power)
    print(json.dumps({
        "scope": "Two separate five-reply encrypted sessions through the first two trained blocks.",
        "windowed": windowed,
        "streaming": streaming,
        "active_power_samples": len(power),
    }, indent=2))
