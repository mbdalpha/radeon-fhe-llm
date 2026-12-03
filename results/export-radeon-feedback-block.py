"""Export a reference for the recurrent feedback handoff."""
import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np

from export_block import CM_FIELDS, EPSILON, TM_FIELDS, channel_mix, normalize, time_mix, write_fixture


def read_weights(path):
    with path.open("rb") as stream:
        magic, width, hidden, _, _ = struct.unpack("<4sIIII", stream.read(20))
        if (magic, width, hidden) != (b"RCW1", 1024, 4096):
            raise ValueError("the reference requires the sequential 1,024-wide first block")
        norms = []
        for _ in range(2):
            size, lower, upper = struct.unpack("<Idd", stream.read(20))
            coefficients = np.fromfile(stream, "<f8", count=size)
            grid = np.linspace(-1, 1, 8193)
            values = np.polynomial.chebyshev.chebval(grid, coefficients)
            inverse = 1 / np.sqrt(lower + (grid + 1) * (upper - lower) / 2)
            norms.append(((lower, upper), coefficients, float(max(np.abs(values/inverse - 1)))))
        shapes = {
            "win.weight": (width, width), "wout.weight": (width, width),
            "wk.weight": (hidden, width), "wr.weight": (hidden, width), "wv.weight": (width, hidden),
            **{name: (hidden,) for name in ("q0", "q1", "q2", "q3", "r0", "r1", "r2")},
        }

        def table(names):
            arrays = {}
            for name in names:
                shape = shapes.get(name, (width,))
                arrays[name] = np.fromfile(stream, "<f8", count=int(np.prod(shape))).reshape(shape)
            return arrays

        tm, cm = table(TM_FIELDS), table(CM_FIELDS)
        if stream.read(1):
            raise ValueError("unexpected data at end of first-block weights")
    return {"d_model": width, "d_ffn": hidden}, tm, cm, norms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", nargs="+", type=int, default=[510, 806])
    args = parser.parse_args()
    tokens = args.tokens
    if not 2 <= len(tokens) <= 5 or any(not 0 <= token < 50277 for token in tokens):
        parser.error("--tokens requires two to five IDs from the 50,277-token vocabulary")
    config, time_weights, channel_weights, norms = read_weights(args.weights)
    width = config["d_model"]
    with args.head.open("rb") as stream:
        if struct.unpack("<4sII", stream.read(12)) != (b"RCH1", width, 50277):
            raise ValueError("the reference requires the matching tied head")
    embeddings = np.memmap(args.head, mode="r", dtype="<f4", offset=12+4*width, shape=(50277, width))
    inputs = embeddings[tokens].astype(np.float64)
    time_norm, scan, residual = time_mix(inputs, time_weights)
    channel_norm = normalize(residual, channel_weights["g2"])
    output = residual + channel_mix(channel_norm, channel_weights)
    for values, (interval, _, _) in zip((inputs, residual), norms):
        variance = (values**2).mean(axis=-1) + EPSILON
        if not np.all((variance >= interval[0]) & (variance <= interval[1])):
            raise ValueError(f"the held-out sequence falls outside the normalization interval {interval}: {variance}")
    with args.weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    _, reset_scan, reset_residual = time_mix(inputs[1:], time_weights)
    reset_norm = normalize(reset_residual, channel_weights["g2"])
    reset_output = reset_residual + channel_mix(reset_norm, channel_weights)
    state_reset_error = {
        "max_absolute_scan": float(np.max(np.abs(scan[-1] - reset_scan[0]))),
        "max_absolute_output": float(np.max(np.abs(output[-1] - reset_output[0]))),
    }
    reference = (inputs, time_norm, scan, residual, channel_norm, output)
    write_fixture(args.out, config, time_weights, channel_weights, norms, [reference], {
        "block_index": 0, "source_weights_sha256": digest, "cases": [{"token_ids": tokens}],
        "state_reset_error": state_reset_error,
    })


if __name__ == "__main__":
    main()
