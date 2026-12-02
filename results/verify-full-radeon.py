"""Verify the tuned two-reply Radeon run from the client and evaluator logs."""

import argparse
import json
import math
import re
from pathlib import Path


TOKEN_IDS = [806, 369]
LAYERS = 24
REFRESHES_PER_REPLY = 71
STARTUP_BYTES = 5_721_140_373
PRODUCTS_PER_REFRESH = 36
COMPACT_STREAMING_BLOCKS = {4, 5, 6}
PACKED_ROTATION_BYTES = 3_145_880
PACKED_GROUPS_PER_BLOCK = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(log, prefix, pattern):
    for line in log.splitlines():
        if line.startswith(prefix):
            match = re.fullmatch(pattern, line)
            require(match is not None, f"invalid {prefix.strip()} record")
            yield match.groups()


def seconds(value):
    units = {"h": 3600, "m": 60, "s": 1, "ms": 1e-3, "µs": 1e-6, "ns": 1e-9}
    pairs = re.findall(r"(\d+(?:\.\d+)?)(ms|µs|ns|h|m|s)", value)
    require(pairs and "".join(amount + unit for amount, unit in pairs) == value, "invalid phase duration")
    return sum(float(amount) * units[unit] for amount, unit in pairs)


def verify(token_log, evaluator_log, compact=False, *, exact_time=False, packed_channel=False):
    replies = [json.loads(line) for line in token_log.splitlines()]
    ids = [row["token_id"] for row in replies]
    require(ids == TOKEN_IDS, "client tokens do not match the tuned native model")
    require(all(type(token) is int for token in ids), "a token ID is not an integer")
    margins = [row["logit_margin"] for row in replies]
    require(all(type(margin) in (float, int) and math.isfinite(margin) and margin > 0
                for margin in margins), "a greedy logit margin is invalid")

    block_records = list(records(evaluator_log, "Evaluated encrypted block ",
                                 r"Evaluated encrypted block (\d+) for sample 1/1 \((\d+) refreshes\)"))
    startup_bytes = STARTUP_BYTES
    refreshes_per_reply = REFRESHES_PER_REPLY
    require(not packed_channel or compact or exact_time, "packed channel requires a compact time-mix trace")
    if compact or exact_time:
        streaming_blocks = set() if exact_time else COMPACT_STREAMING_BLOCKS
        pattern = re.compile(r"Block (\d+) time mix uses (compact|streaming)")
        modes, phases = [], []
        for line in evaluator_log.splitlines():
            if match := pattern.fullmatch(line):
                modes.append((int(match[1]), match[2]))
            else:
                phases.append(line)
        expected = [(i, "streaming" if i in streaming_blocks else "compact") for i in range(LAYERS)]
        require(modes == expected * len(ids), "compact branch selection or order differs")
        counts = [1] + [3 if i in streaming_blocks else 2 for i in range(1, LAYERS)]
        require([int(count) for _, count in block_records] == counts * len(ids), "compact block refresh counts differ")
        evaluator_log = "\n".join(phases)
        startup_bytes = 4_626_932_477
        refreshes_per_reply = sum(counts)
    if packed_channel:
        startup_bytes += PACKED_ROTATION_BYTES
        expected_groups = LAYERS * len(ids) * PACKED_GROUPS_PER_BLOCK
        packed_groups = list(records(evaluator_log, "Packed channel ran ",
                                    r"Packed channel ran (\d+) OpenCL groups"))
        require(packed_groups == [(str(expected_groups),)], "packed channel group count differs")
    phase_records = list(records(evaluator_log, "Block ",
                                 r"Block (\d+) sample 1 phases (\S+) preparation, (\S+) refresh, (\S+) evaluation"))
    expected_order = list(range(LAYERS)) * len(ids)
    require([int(block) for block, _ in block_records] == expected_order, "encrypted block order or count differs")
    require([int(block) for block, *_ in phase_records] == expected_order, "block timing order or count differs")
    frames = []
    for i, (token, margin) in enumerate(zip(ids, margins, strict=True)):
        start, stop = i * LAYERS, (i + 1) * LAYERS
        refreshes = sum(int(count) for _, count in block_records[start:stop])
        require(refreshes == refreshes_per_reply, f"unexpected refresh total for reply {i + 1}")
        times = [[seconds(value) for value in row[1:]] for row in phase_records[start:stop]]
        require(all(0 <= prep and 0 < refresh <= evaluation for prep, refresh, evaluation in times),
                f"invalid phase timing for reply {i + 1}")
        preparation, refresh, evaluation = (round(sum(column), 3) for column in zip(*times, strict=True))
        frames.append({"token_id": token, "blocks": LAYERS, "refreshes": refreshes,
                       "logit_margin": margin, "block_preparation_seconds": preparation,
                       "block_refresh_seconds": refresh, "block_evaluation_seconds": evaluation})

    startup = list(records(evaluator_log, "Seeded request: ", r"Seeded request: (\d+) bytes"))
    require(startup == [(str(startup_bytes),)], "unexpected seeded request size")
    products = list(records(evaluator_log, "Radeon refresh products: ",
                            r"Radeon refresh products: (\d+) total, (\d+) two-worker; .+"))
    expected_products = str(sum(row["refreshes"] for row in frames) * PRODUCTS_PER_REFRESH)
    require(products == [(expected_products, expected_products)], "Radeon key-switch product counts differ")
    result = {"frames": frames, "seeded_request_bytes": startup_bytes,
              "radeon_key_switch_products": int(expected_products)}
    if packed_channel:
        result["packed_channel_opencl_groups"] = expected_groups
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client_tokens", type=Path)
    parser.add_argument("evaluator_log", type=Path)
    circuit = parser.add_mutually_exclusive_group()
    circuit.add_argument("--compact", action="store_true", help="verify the combined compact time-mix run")
    circuit.add_argument("--exact-time", action="store_true", help="verify compact time mixing in all 24 blocks")
    parser.add_argument("--packed-channel", action="store_true", help="verify the packed channel groups and extra rotation key")
    args = parser.parse_args()
    try:
        result = verify(args.client_tokens.read_text(), args.evaluator_log.read_text(),
                        args.compact, exact_time=args.exact_time, packed_channel=args.packed_channel)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Verification failed. {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
