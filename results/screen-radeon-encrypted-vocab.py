#!/usr/bin/env python3
"""Check plaintext head algebra and count candidate Radeon packing operations."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np


RING = 65536
WIDTH = 1024
VOCABULARY = 50277
BABY = 32
Q_LIMBS = 2
EPSILON = 1e-5
SLOT_COUNTS = (1024, 4096, 8192, 16384, 32768)


def needed(condition, message):
    if not condition:
        raise ValueError(message)


def head_arrays(path):
    header = struct.Struct("<4sII")
    with path.open("rb") as stream:
        magic, width, vocabulary = header.unpack(stream.read(header.size))
    needed((magic, width, vocabulary) == (b"RCH1", WIDTH, VOCABULARY), "unexpected vocabulary head")
    needed(path.stat().st_size == header.size + 4*width*(vocabulary+1), "unexpected vocabulary head bytes")
    gain = np.memmap(path, mode="r", dtype="<f4", offset=header.size, shape=(width,))
    table = np.memmap(path, mode="r", dtype="<f4", offset=header.size+4*width, shape=(vocabulary, width))
    return gain.astype(np.float64), table


def final_hidden(path):
    with path.open("rb") as stream:
        header = struct.Struct("<4sIIII")
        magic, width, hidden, sequences, steps = header.unpack(stream.read(header.size))
        needed(magic == b"RCB1" and width == WIDTH and hidden == 4*WIDTH
               and 1 <= sequences <= 8 and 1 <= steps <= 3, "unexpected final block fixture")
        for _ in range(2):
            count, = struct.unpack("<I", stream.read(4))
            needed(count in (4, 8, 16, 32), "unexpected normalization polynomial size")
            stream.seek(16 + 8*count, 1)
        stream.seek(8*(2*width**2 + 3*hidden*width + 9*width + 7*hidden), 1)
        words = sequences*steps*6*width
        needed(stream.tell() + 8*words == path.stat().st_size, "unexpected fixture sample bytes")
        data = np.frombuffer(stream.read(8*words), dtype="<f8").reshape(sequences*steps, 6, width)
    return data[:, 5]


def layouts():
    rows = []
    for slots in SLOT_COUNTS:
        tiles = math.ceil(VOCABULARY/slots)
        for lanes in (1, 2):
            projections = math.ceil(tiles/lanes)
            rows.append({
                "slots_per_ciphertext": slots,
                "real_logit_tiles": tiles,
                "tiles_per_projection": lanes,
                "projections": projections,
                "baby_rotations_if_upload_is_shared": BABY-1,
                "giant_rotations": projections*(WIDTH//BABY-1),
                "conjugations_to_extract_both_lanes": tiles//2 if lanes == 2 else 0,
                "opencl_groups": projections*WIDTH//BABY,
                "encoded_diagonal_bytes": projections*WIDTH*2*slots*Q_LIMBS*8,
                "modular_products_in_diagonal_kernels": projections*WIDTH*2*RING*Q_LIMBS,
                "opencl_rotation_buffer_bytes": 2*BABY*RING*Q_LIMBS*8,
                "opencl_diagonal_group_bytes": BABY*2*slots*Q_LIMBS*8,
            })
    return rows


def rotated_pairs(hidden, gain, table):
    checked = 0
    worst = 0.0
    for slots in (8192, 32768):
        for start in range(0, VOCABULARY, 2*slots):
            rows = {0, 1, WIDTH-1, WIDTH, slots//2, slots-1,
                    VOCABULARY-start-1, VOCABULARY-start-slots-1}
            for row in sorted(i for i in rows if 0 <= i < slots and start+i < VOCABULARY):
                left = table[start+row].astype(np.float64)
                right_index = start+slots+row
                right = (table[right_index].astype(np.float64) if right_index < VOCABULARY
                         else np.zeros(WIDTH))
                diagonals = (left + 1j*right) * gain
                actual = np.zeros(len(hidden), dtype=np.complex128)
                for offset in range(0, WIDTH, BABY):
                    columns = (row+offset+np.arange(BABY)) % WIDTH
                    actual += hidden[:, columns] @ diagonals[columns]
                expected = (hidden*gain) @ left + 1j*((hidden*gain) @ right)
                np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
                worst = max(worst, float(np.max(np.abs(actual-expected))))
                checked += len(hidden)
    return {"complex_values_checked": checked, "max_absolute_error": worst}


def greedy_math(hidden, gain, table, full):
    features = hidden*gain
    inverse_rms = 1/np.sqrt(np.mean(hidden*hidden, axis=-1, keepdims=True)+EPSILON)
    if full:
        chunks = [slice(start, min(start+1024, VOCABULARY)) for start in range(0, VOCABULARY, 1024)]
    else:
        samples = sorted({0, 1, 510, 7773, 806, 369, 273, 611, 999, 556, VOCABULARY-1,
                          *[i for step in (1024, 4096, 8192, 16384, 32768) for i in (step-1, step)]})
        chunks = [samples]
    ids = []
    control, numerator = [], []
    for selection in chunks:
        weights = table[selection].astype(np.float64)
        ids.extend(range(selection.start, selection.stop) if isinstance(selection, slice) else selection)
        control.append((features*inverse_rms) @ weights.T)
        numerator.append(hidden @ (weights*gain).T)
    control, numerator = (np.concatenate(parts, axis=1) for parts in (control, numerator))
    np.testing.assert_allclose(control, numerator*inverse_rms, rtol=2e-12, atol=2e-12)
    winners = np.argmax(control, axis=1)
    needed(np.array_equal(winners, np.argmax(numerator, axis=1)), "the common RMS factor changed the greedy winner")
    leading = np.partition(numerator, -2, axis=1)[:, -2:]
    return {"tested_vocabulary_rows": len(ids), "samples": len(hidden), "greedy_ids_within_tested_rows": [ids[i] for i in winners],
            "minimum_unnormalized_top_two_margin": float(np.min(leading[:, 1]-leading[:, 0])),
            "maximum_logit_rescaling_error": float(np.max(np.abs(control-numerator*inverse_rms)))}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--expected-head-sha256")
    parser.add_argument("--expected-fixture-sha256")
    parser.add_argument("--full-vocabulary", action="store_true")
    args = parser.parse_args()
    sources = {}
    if args.full_vocabulary:
        for name in ("head", "fixture"):
            actual = digest(getattr(args, name))
            needed(actual == getattr(args, f"expected_{name}_sha256"), f"unexpected {name} digest")
            sources[f"{name}_sha256"] = actual
    hidden = final_hidden(args.fixture)
    gain, table = head_arrays(args.head)
    print(json.dumps({
        "scope": "Plaintext head algebra and a logical ciphertext-packing count. "
                 "The work count covers projection and splitting only.",
        "inputs": sources,
        "ring_degree": RING, "hidden_size": WIDTH, "vocabulary": VOCABULARY,
        "q_limbs_for_head_projection": Q_LIMBS, "baby_step_size": BABY,
        "plaintext_head_check": greedy_math(hidden, gain, table, args.full_vocabulary),
        "packed_complex_plaintext_check": rotated_pairs(hidden, gain, table),
        "balanced_selector_rounds_for_full_vocabulary": (VOCABULARY-1).bit_length(),
        "packing_cases": layouts(),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
