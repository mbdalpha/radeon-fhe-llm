#!/usr/bin/env python3
"""Measure fresh CKKS input frame sizes and client round-trip error for public HEAT prompts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from perseus import config
from perseus.client import Client, ClientSecret, contract_hash, pack_token_rows
from perseus.impl.layout import Dims


CASES = [(22, None), (50, None)] + [
    (level, drop) for level in (52, 54) for drop in (None, 8, 12, 16, 20, 24, 28, 32, 36)
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    args = parser.parse_args()

    cfg = config.plan_runtime(args.plan, "n32", base=config.preset("n32_gpt2_decode"))
    chain = cfg["chain.preset"]
    contract = contract_hash(cfg)
    reference = json.loads(Path(__file__).with_name("perseus-heat-cross-host.json").read_text())
    with args.embeddings.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    if chain != "n32sph" or contract != "0f2dc2586abe3a83" or digest != reference["embeddings_sha256"]:
        parser.error("expected the cross-host HEAT plan and embedding archive")

    dims = Dims.gpt2()
    with np.load(args.embeddings, allow_pickle=False) as archive:
        token_embeddings, position_embeddings = archive["wte"], archive["wpe"]
    rows = []
    for request in reference["requests"]:
        tokens = request["prompt_ids"] + request["expected_ids"][:-1]
        for position, token in enumerate(tokens):
            row = token_embeddings[token].astype(np.float64) + position_embeddings[position]
            rows.append(pack_token_rows([row], dims.N, dims.hid, dims.dim))
    features = np.zeros(dims.N, dtype=bool)
    features[np.arange(dims.dim) * (dims.N // dims.hid)] = True

    clients = [Client(ClientSecret.generate(chain=chain), chain=chain, complex=True) for _ in range(2)]
    cases = []
    for level, drop in CASES:
        sizes, errors, padded_errors = set(), [], []
        for client in clients:
            for row in rows:
                frame = client.encrypt(row, level, seeded=True, drop=drop)
                decoded, = client.decrypt(frame)
                error = np.abs(row - decoded)
                if not np.isfinite(error).all():
                    raise RuntimeError(f"non-finite decoded slot at level {level} and drop {drop}")
                sizes.add(len(frame))
                errors.append(float(error[features].max()))
                padded_errors.append(float(error[~features].max()))
        meta = clients[-1].frame_meta(frame)
        if meta["level"] != level or meta["deg"] != 1 or len(sizes) != 1:
            raise RuntimeError(f"unexpected wire metadata at level {level} and drop {drop}")
        cases.append({"level": level, "drop": drop, "frame_bytes": sizes.pop(), "rows": meta["rows"],
                      "scale": meta["nf"], "samples": len(errors), "max_feature_error": max(errors),
                      "max_padding_error": max(padded_errors)})
    print(json.dumps({"chain": chain, "contract": contract, "embeddings_sha256": digest,
                      "independent_client_keys": len(clients), "positions_per_key": len(rows),
                      "scope": "client encryption and decryption", "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
