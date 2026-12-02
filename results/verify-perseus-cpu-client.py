#!/usr/bin/env python3
"""Verify Perseus client cryptography and the generation CLI without a CUDA runtime."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from perseus import _pc, config
from perseus.client import Client, ClientSecret, bundle_info, contract_hash
from perseus.impl.layout import Dims, encode_bias_vector
from perseus.serve import accept, listen


def native_client(cfg):
    chain = cfg["chain.preset"] or "n32"
    return Client(ClientSecret.generate(chain=chain), chain=chain)


def manifest(client, cfg):
    nq, _, sparse_kp = client.prime_counts
    return {
        "chain": cfg["chain.preset"] or "n32",
        "contract": contract_hash(cfg),
        "params_hash": client.params_hash,
        "keys": [{
            "role": "rot", "step": 1, "galois": 5,
            "shape": {"q_top": 1, "ndig": 1, "nq": nq, "kp": sparse_kp},
        }],
        "spru": None,
        "pcmm_t": [],
        "ccmm": False,
        "public_key": True,
    }


def verify_crypto(path, cfg):
    owner = native_client(cfg)
    sender = native_client(cfg)
    values = np.array([0.125 + 0.25j, -0.5 + 0.125j, 0.625 - 0.25j])
    first = owner.encrypt(values, 0, seeded=True)
    assert first.startswith(b"PCCT") and first != owner.encrypt(values, 0, seeded=True)
    decoded, = owner.decrypt(first)
    np.testing.assert_allclose(decoded[:len(values)], values, atol=1e-8, rtol=0)

    spec = manifest(owner, cfg)
    stats = owner.keygen(json.dumps(spec), path, threads=2)
    info = bundle_info(path)
    assert stats["keys"] == 1 and info["entries"] == {"ksk": 1, "public_key": 1}
    assert info["contract"] == spec["contract"] and info["params_hash"] == spec["params_hash"]
    relation = owner.check_bundle(path)
    assert relation["keys"] == 1 and 0 < relation["max_err"] <= 45
    sender.load_public_key(path)
    decoded, = owner.decrypt(sender.encrypt(values, 0, public=True))
    np.testing.assert_allclose(decoded[:len(values)], values, atol=1e-8, rtol=0)


def verification_reply(sender, token, dims):
    scores = np.zeros(dims.N)
    scores[token] = 1.0
    encoded = encode_bias_vector(scores, dims.N, dims.hid, dims.N)
    return sender.encrypt(encoded, 0, public=True)


def verify_cli(plan, cfg, work, bundle):
    dims = Dims.gpt2()
    embeddings = work / "embeddings.npz"
    np.savez(embeddings, wte=np.zeros((50257, dims.dim), dtype=np.float32),
             wpe=np.zeros((1024, dims.dim), dtype=np.float32))
    socket = work / "verify.sock"
    cli = Path(__file__).resolve().parent.parent / "transformer/client_greedy.py"
    command = [sys.executable, cli, "--socket", socket, "--plan", plan, "--embeddings", embeddings,
               "--work", work / "client", "--tokens", "2", "--threads", "2", "--session-positions", "3"]
    sender = native_client(cfg)
    spec = manifest(sender, cfg)
    with closing(listen(str(socket))) as listener:
        listener.settimeout(35)
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
            try:
                child.stdin.write("[1,2]\n")
                child.stdin.flush()
                with closing(accept(listener)) as conn:
                    conn.sock.settimeout(35)
                    _, hello, _ = conn.recv("hello")
                    assert hello["contract"] == spec["contract"] and hello["params_hash"] == spec["params_hash"]
                    assert hello["tokens"] == 3 and hello["argmax"] is False
                    conn.send("manifest", spec=json.dumps(spec), input={"level": 0, "deg": 1}, n_layers=12,
                              request_protocol=hello["request_protocol"])
                    conn.recv_file(bundle, "bundle")
                    upload = bundle_info(bundle)["bytes"]
                    sender.load_public_key(bundle)
                    conn.send("ready", has_secret=False)
                    inputs, reports = set(), []
                    for request, replies in enumerate(((12, 13), (22, 23))):
                        if request:
                            child.stdin.write("[3,4]\n")
                            child.stdin.flush()
                        for position, token in enumerate((0, *replies)):
                            _, message, frames = conn.recv("run")
                            assert message["t"] == position and message["argmax"] is False
                            assert message.get("restart", False) is bool(request and position == 0)
                            frame, = frames
                            assert frame.startswith(b"PCCT") and frame not in inputs
                            inputs.add(frame)
                            conn.send("result", blobs=[verification_reply(sender, token, dims)], t=position)
                        report = json.loads(child.stdout.readline())
                        assert report["request"] == request + 1 and report["generated_ids"] == list(replies)
                        assert report["evaluator_has_secret"] is False
                        assert report["key_bundle_bytes"] == (upload if request == 0 else 0)
                        reports.append(report)
                    child.stdin.close()
                    conn.recv("bye")
                    framing = conn.received - upload - sum(r["request_wire_bytes"] for r in reports)
                    assert 0 < framing < 4096
                    assert child.wait(timeout=10) == 0
            finally:
                if child.poll() is None:
                    child.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    assert not hasattr(_pc, "Session"), "this check requires the CPU-only extension"
    plan = args.plan.resolve()
    cfg = config.plan_runtime(plan, "n32", base=config.preset("n32_gpt2_decode"))
    with TemporaryDirectory() as work:
        work = Path(work)
        bundle = work / "verify.pckb"
        verify_crypto(bundle, cfg)
        verify_cli(plan, cfg, work, bundle)
    print("CKKS round trip, rotation-key relation, and public-key encryption passed.")
    print("The client CLI decoded four synthetic logits replies across two requests and uploaded one bundle.")


if __name__ == "__main__":
    main()
