"""Re-encode the normalization polynomials while preserving the original folded weights."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct

HEADER = struct.Struct("<4sIIII")
NORMALIZATION = struct.Struct("<Idd")
COEFFICIENT_COUNTS = (4, 8, 16, 32)


def circuit_levels(degree, site, fit):
    bits = degree.bit_length()
    if degree <= 15:
        return 3 + bits
    if fit["fits"]:
        return 2 + fit["degree"].bit_length()
    if site == "time":
        return 2 + bits
    return None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_block(source, destination, replacements, source_fits):
    with source.open("rb") as stream, destination.open("xb") as target:
        header = stream.read(HEADER.size)
        tag, width, hidden, sequences, steps = HEADER.unpack(header)
        if tag not in (b"RCW1", b"RCW2") or sequences or steps or not width or not hidden:
            raise ValueError(f"{source.name} isn't a weights-only block")
        target.write(header)
        for site, replacement, old_fit in zip(("time", "channel"), replacements, source_fits, strict=True):
            old_header = stream.read(NORMALIZATION.size)
            size, _, _ = NORMALIZATION.unpack(old_header)
            data = stream.read(8 * size)
            if size not in COEFFICIENT_COUNTS or len(data) != 8 * size:
                raise ValueError(f"{source.name} has invalid normalization coefficients")
            if replacement is None:
                target.write(old_header)
                target.write(data)
                continue
            coefficients = replacement["polynomial"]
            fit = replacement["variance_bias_fit"]
            widened_size = len(coefficients)
            if widened_size not in COEFFICIENT_COUNTS or widened_size != replacement["degree"] + 1:
                raise ValueError(f"{source.name} has an invalid replacement polynomial degree")
            if fit["fits"] and len(fit["coefficients"]) != fit["degree"] + 1:
                raise ValueError(f"{source.name} has invalid replacement variance-bias coefficients")
            if site == "channel" and not fit["fits"]:
                raise ValueError(f"{source.name} requires a valid channel variance-bias fit")
            old_depth = circuit_levels(size - 1, site, old_fit)
            new_depth = circuit_levels(widened_size - 1, site, fit)
            if old_depth is None or new_depth is None or new_depth != replacement["levels"] or new_depth > old_depth:
                raise ValueError(f"{source.name} changes the {site} normalization level budget")
            lower, upper = replacement["interval"]
            if not 0 < lower < upper or not math.isfinite(upper) or not all(map(math.isfinite, coefficients)):
                raise ValueError(f"{source.name} has an invalid replacement interval or coefficient")
            target.write(NORMALIZATION.pack(widened_size, lower, upper))
            target.write(struct.pack(f"<{widened_size}d", *coefficients))
        shutil.copyfileobj(stream, target, 4 << 20)


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exported", type=Path)
    parser.add_argument("ranges", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=23)
    args = parser.parse_args()
    if not 0 <= args.first <= args.last <= 23:
        parser.error("select an increasing range of block indices from 0 to 23")

    old = args.exported
    new = args.output
    manifest = json.loads((old / "export.json").read_text())
    rows = json.loads(args.ranges.read_text())["active_sites"]
    candidates = {(r["block"], r["site"]): r["candidate"] for r in rows}
    fits = json.loads((old / "fits.json").read_text())
    fits = {(r["block"], r["site"]): r for r in fits}
    selected = []
    fit_rows = []
    (new / "model").mkdir(parents=True)
    (new / "reference").mkdir()
    for block in range(args.first, args.last + 1):
        block_info = manifest["blocks"][block]
        if block_info["block"] != block:
            raise ValueError("the exporter needs the original complete checkpoint manifest")
        name = f"pbd430a-block-{block:02d}.bin" if block else "pbd430a-block.bin"
        source = old / "model" / name
        target = new / "model" / name
        if digest(source) != block_info["model_sha256"]:
            raise ValueError(f"source weight file hash differs for block {block}")
        replacements = []
        source_fits = []
        for site in ("time", "channel"):
            candidate = candidates.get((block, site))
            replacements.append(candidate)
            original = fits[block, site]
            source_fits.append(original)
            fit = original if candidate is None else candidate["variance_bias_fit"]
            fit_rows.append({**fit, "block": block, "site": site})
        export_block(source, target, replacements, source_fits)
        selected.append({**block_info, "model_sha256": digest(target)})
    if args.first == 0 and args.last == 23:
        shutil.copyfile(old / "reference/client-head.bin", new / "reference/client-head.bin")
    write_json(new / "fits.json", fit_rows)
    write_json(new / "export.json", {**manifest, "blocks": selected, "normalization_ranges_sha256": digest(args.ranges)})


if __name__ == "__main__":
    main()
