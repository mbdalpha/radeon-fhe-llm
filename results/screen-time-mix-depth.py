"""Screen exact time-mix rewrites on the tuned fixtures and residual levels."""

import argparse
import json
import math
import struct
from pathlib import Path


def read_fixture(path, weights_path):
    with path.open("rb") as stream:
        magic, width, _, sequences, steps = struct.unpack("<4sIIII", stream.read(20))
        assert magic == b"RCB1" and width == 1024 and sequences > 0 and steps > 1
        degrees = []
        for _ in range(2):
            count, = struct.unpack("<I", stream.read(4))
            assert count in (4, 8, 16, 32)
            degrees.append(count - 1)
            stream.seek(8 * (2 + count), 1)

        # Sample three actual rows of W_in and skip the other dense weights.
        start = stream.tell()
        positions = (0, width // 2, width - 1)
        vector = struct.Struct(f"<{width}d")
        rows = {}
        for index in positions:
            stream.seek(start + vector.size * index)
            rows[index] = vector.unpack(stream.read(vector.size))
        stream.seek(start + 2 * vector.size * width)
        vectors = [vector.unpack(stream.read(vector.size)) for _ in range(8)]
        stream.seek(weights_path.stat().st_size)
        fixtures = []
        for _ in range(sequences):
            sequence = []
            for _ in range(steps):
                samples = [vector.unpack(stream.read(vector.size)) for _ in range(6)]
                sequence.append((samples[1], samples[2]))
            fixtures.append(sequence)
        assert not stream.read(1)
    return degrees[0], rows, vectors, fixtures


def compare_trained_arithmetic(rows, vectors, fixtures):
    _, mix, decay, gain, direct, p0, p1, p2 = vectors
    width = len(mix)
    zero = (0.0,) * width
    result = {
        "gate_values": 0, "projected_rows": 0, "gate_max_absolute_delta": 0.0,
        "shift_max_absolute_delta": 0.0, "reconstructed_projection_max_delta": 0.0,
    }
    for sequence in fixtures:
        previous_norm, previous_scan = zero, zero
        for normalized, scan in sequence:
            projected = tuple((s - a * old) / (1 - a) for s, a, old in zip(scan, decay, previous_scan, strict=True))
            for i, x in enumerate(projected):
                z = gain[i] * scan[i] + direct[i] * x
                folded = (gain[i] * (1 - decay[i]) + direct[i]) * x + gain[i] * decay[i] * previous_scan[i]
                expected = z * (p0[i] + z * (p1[i] + z * p2[i]))
                actual = p0[i] * folded + folded * folded * (p1[i] + p2[i] * folded)
                result["gate_max_absolute_delta"] = max(result["gate_max_absolute_delta"], abs(actual - expected))
            for i, row in rows.items():
                mixed = math.fsum(w * (m * current + (1 - m) * previous)
                                  for w, m, current, previous in zip(row, mix, normalized, previous_norm, strict=True))
                # The real part of (A - iB)(current + i previous) is A*current + B*previous.
                terms = [complex(w * m, -w * (1 - m)) * complex(current, previous)
                         for w, m, current, previous in zip(row, mix, normalized, previous_norm, strict=True)]
                folded = math.fsum(term.real for term in terms)
                result["shift_max_absolute_delta"] = max(result["shift_max_absolute_delta"], abs(folded - mixed))
                result["reconstructed_projection_max_delta"] = max(
                    result["reconstructed_projection_max_delta"], abs(mixed - projected[i])
                )
            result["gate_values"] += width
            result["projected_rows"] += len(rows)
            previous_norm, previous_scan = normalized, scan
    assert result["gate_max_absolute_delta"] < 1e-10
    assert result["shift_max_absolute_delta"] < 1e-10
    assert result["reconstructed_projection_max_delta"] < 1e-8
    return result


def schedule(tokens, max_level, norm_level, projection, output, shift, gate, fused_readout, paired):
    normalizes = scans = pairs = 0
    scan = None
    needed_normalized = projection + shift
    scan_minimum = output + gate + 1 + (not fused_readout)
    projected = projection - 1
    for _ in range(tokens):
        norm_refresh = norm_level < needed_normalized
        scan_refresh = scan is not None and scan < scan_minimum
        shared = paired and norm_refresh and scan_refresh
        normalizes += norm_refresh
        scans += scan_refresh
        pairs += shared
        if scan_refresh:
            scan = max_level - shared
        if shared:
            assert max_level - 1 >= needed_normalized
        readout_input = projected if scan is None else min(projected, scan)
        scan = readout_input - 1
        signal = scan if fused_readout else scan - 1
        if signal - gate < output:
            return None
    return {"projection": projection, "normalization_refreshes": normalizes,
            "scan_refreshes": scans, "paired_refreshes": pairs,
            "actual_refreshes": normalizes + scans - pairs,
            "projection_limb_steps": tokens * (projection + 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("fits", type=Path)
    parser.add_argument("parameters", type=Path)
    args = parser.parse_args()
    tuned, = [row for row in json.loads(args.parameters.read_bytes()) if row["residual"]["log_n"] == 16]
    max_level = len(tuned["residual"]["q"]) - 1
    assert max_level == 13
    tokens = 32
    fits = {row["block"]: row for row in json.loads(args.fits.read_bytes()) if row["site"] == "time"}
    assert set(fits) == set(range(24))
    # Each tuple gives the shift and gate depths, the readout and normalization
    # variants, the pairing flag, and the W_in levels to consider.
    variants = {
        "current": (1, 3, False, False, False, (10,)),
        "paired": (1, 3, False, False, True, (10,)),
        "fused_readout_and_balanced_gate": (1, 2, True, False, True, (8,)),
        "folded_shift": (0, 2, True, False, True, range(1, 11)),
        "folded_shift_and_time_variance_bias": (0, 2, True, True, True, range(1, 11)),
    }
    arithmetic = []
    summary = {label: [] for label in variants}
    checkpoint = None
    for index in range(24):
        name = "pbd430a-block.bin" if index == 0 else f"pbd430a-block-{index:02}.bin"
        path = args.reference / name
        meta = json.loads(path.with_suffix(".json").read_bytes())
        assert meta["block_index"] == index
        if checkpoint is None:
            checkpoint = meta["checkpoint_sha256"]
        assert meta["checkpoint_sha256"] == checkpoint
        degree, rows, vectors, fixtures = read_fixture(path, args.weights / name)
        norm, = [site for site in meta["norms"] if site["site"] == "time_mix"]
        assert degree == norm["degree"]
        fit = fits[index]
        if fit["fits"]:
            lo, hi = norm["mean_square_plus_epsilon_interval"]
            scale = 1024 * fit["amplitude"] ** 2
            assert abs(fit["bias"] - ((1e-5 - lo) * scale - 1)) <= 1e-12
            assert (hi - lo) * scale <= 2 + 1e-12
        arithmetic.append(compare_trained_arithmetic(rows, vectors, fixtures))
        for label, (shift, gate, fused, bias, pairs, projections) in variants.items():
            use_bias = bias and fit["fits"]
            norm_depth = ((len(fit["coefficients"]) - 1).bit_length() + 2
                          if use_bias else degree.bit_length() + 3)
            choices = [result for level in projections
                       if (result := schedule(tokens, max_level, max_level - norm_depth, level, 2,
                                              shift, gate, fused, pairs)) is not None]
            best = min(choices, key=lambda row: (row["actual_refreshes"], row["projection_limb_steps"]))
            summary[label].append({"block": index, "natural_normalized_level": max_level - norm_depth,
                                   "variance_bias": use_bias, **best})
    totals = {}
    for label, rows in summary.items():
        totals[label] = {key: sum(row[key] for row in rows) for key in
                         ("normalization_refreshes", "scan_refreshes", "paired_refreshes",
                          "actual_refreshes", "projection_limb_steps")}
    assert totals["current"]["actual_refreshes"] == 1008
    assert totals["paired"]["actual_refreshes"] == 768
    assert all(totals["fused_readout_and_balanced_gate"][key] == totals["paired"][key]
               for key in ("normalization_refreshes", "scan_refreshes", "paired_refreshes", "actual_refreshes"))
    print(json.dumps({
        "scope": "Floating-point identities on stored trained values and a CKKS level simulation for 32 tokens. The screen does not measure ciphertext error or wall time.",
        "checkpoint_sha256": checkpoint,
        "tokens": tokens,
        "checked_gate_values": sum(row["gate_values"] for row in arithmetic),
        "checked_projection_rows": sum(row["projected_rows"] for row in arithmetic),
        "max_gate_delta": max(row["gate_max_absolute_delta"] for row in arithmetic),
        "max_shift_delta": max(row["shift_max_absolute_delta"] for row in arithmetic),
        "max_projection_reconstruction_delta": max(row["reconstructed_projection_max_delta"] for row in arithmetic),
        "totals": totals,
        "by_block": summary,
    }, indent=2))


if __name__ == "__main__":
    main()
