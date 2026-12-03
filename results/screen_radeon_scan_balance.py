#!/usr/bin/env python3
"""Screen dyadic scan factors on a complete Radeon weights export."""

import argparse
import json
import math
from pathlib import Path
import struct


HEADER = struct.Struct("<4sIIII")
NORMALIZATION = struct.Struct("<Idd")
WINDOWS = ((16, 0), (32, 0), (64, -3))


def channels(model):
    for block in range(24):
        name = f"pbd430a-block-{block:02d}.bin" if block else "pbd430a-block.bin"
        with (model / name).open("rb") as stream:
            tag, width, hidden, _, _ = HEADER.unpack(stream.read(HEADER.size))
            if tag not in (b"RCW1", b"RCW2") or (width, hidden) != (1024, 4096):
                raise ValueError(f"{name} is not a supported weights-only block")
            for _ in range(2):
                count, _, _ = NORMALIZATION.unpack(stream.read(NORMALIZATION.size))
                stream.seek(8 * count, 1)
            stream.seek(8 * (2 * width * width + 2 * width), 1)
            row = struct.Struct(f"<{width}d")
            decay, gain, direct = [row.unpack(stream.read(row.size)) for _ in range(3)]
        for channel, (a, g, d) in enumerate(zip(decay, gain, direct, strict=True)):
            if not (0 < a < 1 and math.isfinite(g) and math.isfinite(d)):
                raise ValueError(f"{name} has invalid scan coefficients in channel {channel}")
            yield block, channel, a, g, d


def endpoint_factors(a, gain, direct, window, minimum_exponent):
    # Projection factors grow with position. Readout factors shrink.
    projection = (1 - a) * a**-window
    readout = max(abs(gain) * a, abs(direct) * a / (1 - a))
    exponent = round((math.log2(readout) - math.log2(projection)) / 2) if readout else 0
    return projection, readout, 2.0**max(minimum_exponent, exponent)


def bounds(trained, window, minimum_exponent):
    factors = [(*endpoint_factors(a, g, d, window, minimum_exponent), block, channel)
               for block, channel, a, g, d in trained]
    original = max(factors, key=lambda row: max(row[0], row[1]))
    balanced = max(factors, key=lambda row: max(row[0] * row[2], row[1] / row[2]))
    return {
        "window": window,
        "minimum_state_exponent": minimum_exponent,
        "largest_original_factor": max(original[:2]),
        "original_peak_block": original[3],
        "original_peak_channel": original[4],
        "largest_balanced_projection_factor": max(p * s for p, _, s, *_ in factors),
        "largest_balanced_readout_factor": max(r / s for _, r, s, *_ in factors),
        "largest_balanced_factor": max(balanced[0] * balanced[2], balanced[1] / balanced[2]),
        "balanced_peak_block": balanced[3],
        "balanced_peak_channel": balanced[4],
        "minimum_state_scale": min(row[2] for row in factors),
        "maximum_state_scale": max(row[2] for row in factors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="directory with the 24 weights-only blocks")
    args = parser.parse_args()
    try:
        trained = list(channels(args.model))
        windows = [bounds(trained, size, minimum) for size, minimum in WINDOWS]
    except (OSError, ValueError, struct.error) as error:
        parser.exit(1, f"Scan coefficient screen failed. {error}\n")
    print(json.dumps({"trained_channels": len(trained), "windows": windows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
