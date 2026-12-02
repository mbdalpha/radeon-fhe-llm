"""Select GPT-2 tokens locally while Perseus evaluates encrypted embeddings."""

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np


VOCABULARY = 50257
MAX_POSITIONS = 16


def read_prompt(source, count):
    raw = source.read(4097)
    if len(raw) > 4096:
        raise ValueError("prompt exceeds 4096 bytes")
    tokens = json.loads(raw)
    if (not isinstance(tokens, list) or not tokens or count < 1
            or len(tokens) + count - 1 > MAX_POSITIONS
            or any(type(token) is not int or not 0 <= token < VOCABULARY for token in tokens)):
        raise ValueError("provide GPT-2 token IDs and a positive reply count within 16 input positions")
    return tokens


def generate(args, prompt):
    from perseus import config
    from perseus.client import Client, ClientSecret, Remote, contract_hash, pack_token_rows
    from perseus.examples.gpt2.head import decode_logits
    from perseus.impl.layout import Dims

    dims = Dims.gpt2()
    with np.load(args.embeddings, allow_pickle=False) as archive:
        wte, wpe = archive["wte"], archive["wpe"]
    if wte.shape != (VOCABULARY, dims.dim) or wpe.shape != (1024, dims.dim):
        raise ValueError("expected a GPT-2 small client.npz embedding archive")

    cfg = config.plan_runtime(args.plan, "n32", base=config.preset("n32_gpt2_decode"))
    crypto = Client(ClientSecret.generate(), chain=cfg["chain.preset"] or "n32", complex=True)
    started = time.monotonic()
    remote = Remote(str(args.socket), crypto, str(args.work), log=lambda message: print(message, file=sys.stderr))
    generated, sent, received, step_seconds = [], [], [], []
    input_count = len(prompt) + args.tokens - 1
    try:
        manifest = remote.handshake(contract_hash(cfg), tokens=input_count, argmax=False)
        level = manifest["input"]["level"]
        if manifest["n_layers"] != 12 or type(level) is not int or manifest["input"]["deg"] != 1:
            raise ValueError("evaluator manifest does not describe the 12-block GPT-2 decoder")
        keys = remote.provide_keys(threads=args.threads)
        if keys["ready"]["has_secret"] is not False:
            raise ValueError("evaluator session reports an unexpected secret key")
        ready = time.monotonic()
        decoder = SimpleNamespace(ops=SimpleNamespace(decrypt_slots_complex=lambda buf: crypto.decrypt(buf)[0]),
                                  dims=dims)
        for pos in range(input_count):
            step_start = time.monotonic()
            token = prompt[pos] if pos < len(prompt) else generated[-1]
            row = np.asarray(wte[token], dtype=np.float64) + wpe[pos]
            if not np.isfinite(row).all():
                raise ValueError("client embedding has non-finite values")
            frame = crypto.encrypt(pack_token_rows([row], dims.N, dims.hid, dims.dim), level, seeded=True)
            header, outputs = remote.run([frame], t=pos, argmax=False)
            if header.get("t") != pos or len(outputs) != 1:
                raise ValueError("expected one encrypted logit frame for the current position")
            sent.append(len(frame))
            received.append(len(outputs[0]))
            if pos + 1 == input_count:
                remote.close()
            if pos + 1 >= len(prompt):
                logits = decode_logits(decoder, outputs, VOCABULARY, dims.N)
                if logits.shape != (VOCABULARY,) or not np.isfinite(logits).all():
                    raise ValueError("decrypted logit frame has an invalid shape or non-finite values")
                generated.append(int(np.argmax(logits)))
            step_seconds.append(time.monotonic() - step_start)
    finally:
        remote.conn.close()

    return {"generated_ids": generated, "evaluator_blocks": manifest["n_layers"],
            "evaluator_has_secret": keys["ready"]["has_secret"], "setup_seconds": ready - started,
            "generation_seconds": time.monotonic() - ready, "position_seconds": step_seconds,
            "encrypted_request_bytes": sent, "encrypted_reply_bytes": received,
            "key_bundle_bytes": keys["info"]["bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not args.socket.is_absolute():
        parser.error("--socket must be an absolute Unix-domain socket path")
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        report = generate(args, read_prompt(sys.stdin.buffer, args.tokens))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
