"""Select GPT-2 tokens locally while Perseus evaluates encrypted embeddings."""

import argparse
from contextlib import closing
from itertools import chain
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from heat_enrollment import load_profile
from resident_keys import KEY_PROTOCOL, valid_ticket


VOCABULARY = 50257
MAX_POSITIONS = 16
MAX_PROMPT_BYTES = 4096
SESSION_PROTOCOL = "greedy-session-v1"
HIDDEN_READOUT = "hidden-v1"


def read_prompt(source, count):
    return parse_prompt(source.read(MAX_PROMPT_BYTES + 1), count, MAX_POSITIONS)


def parse_prompt(raw, count, capacity):
    if len(raw) > MAX_PROMPT_BYTES:
        raise ValueError(f"prompt exceeds {MAX_PROMPT_BYTES} bytes")
    tokens = json.loads(raw)
    if (not isinstance(tokens, list) or not tokens or count < 1
            or len(tokens) + count - 1 > capacity
            or any(type(token) is not int or not 0 <= token < VOCABULARY for token in tokens)):
        raise ValueError(f"provide GPT-2 token IDs and a positive reply count within {capacity} input positions")
    return tokens


def read_requests(source, count, capacity):
    while raw := source.readline(MAX_PROMPT_BYTES + 1):
        yield parse_prompt(raw, count, capacity)


def local_logits(hidden, weights, gain, bias):
    centered = hidden - hidden.mean()
    normalized = centered / np.sqrt(np.mean(centered * centered) + 1e-5)
    return weights @ (normalized * gain + bias)


def open_session(args, crypto, contract, hello, readout, ticket=None, *, enrollment=None):
    from perseus.client import Remote

    started = time.monotonic()
    remote = Remote(str(args.socket), crypto, str(args.work), log=lambda message: print(message, file=sys.stderr))
    try:
        if ticket is not None:
            hello = {**hello, "resume_ticket": ticket}
        manifest = remote.handshake(contract, **hello)
        level = manifest["input"]["level"]
        if manifest["n_layers"] != 12 or type(level) is not int or manifest["input"]["deg"] != 1:
            raise ValueError("evaluator manifest does not describe the 12-block GPT-2 decoder")
        for field in ("request_protocol", "key_protocol"):
            if manifest.get(field) != hello.get(field):
                raise ValueError(f"evaluator does not match the requested {field}")
        if manifest.get("readout", "logits") != readout:
            raise ValueError("evaluator output does not match the selected client head")
        if enrollment is not None:
            enrollment.check_manifest(hello, manifest)
        if ticket is None and enrollment is None:
            keys = remote.provide_keys(threads=args.threads)
            bundle_bytes, ready = keys["info"]["bytes"], keys["ready"]
        else:
            _, ready, frames = remote.conn.recv("ready")
            if frames:
                raise ValueError("expected an empty resident session reply")
            bundle_bytes = 0
        if ready["has_secret"] is not False:
            raise ValueError("evaluator session reports an unexpected secret key")
        if enrollment is not None and ready.get("loaded_enrollment") != enrollment.bundle_sha256:
            raise ValueError("evaluator loaded a different key enrollment")
        if "key_protocol" in hello:
            returned = ready.get("resume_ticket")
            if (not valid_ticket(returned) or (ticket is not None and returned != ticket)
                    or ready.get("reused_evaluation_keys") is not (ticket is not None)):
                raise ValueError("evaluator reports an invalid resident session")
        return remote, manifest, bundle_bytes, ready.get("resume_ticket"), time.monotonic() - started
    except BaseException:
        remote.conn.close()
        raise


def generate(args, prompts):
    from perseus import config
    from perseus.client import Client, ClientSecret, contract_hash, pack_token_rows
    from perseus.examples.gpt2.head import decode_logits
    from perseus.impl.layout import Dims, decode_tokens

    first = next(prompts, None)
    if first is None:
        raise ValueError("provide at least one prompt")
    capacity = args.session_positions
    dims = Dims.gpt2()
    with np.load(args.embeddings, allow_pickle=False) as archive:
        wte, wpe = archive["wte"], archive["wpe"]
    if wte.shape != (VOCABULARY, dims.dim) or wpe.shape != (1024, dims.dim):
        raise ValueError("expected a GPT-2 small client.npz embedding archive")
    readout = "logits"
    if args.local_head is not None:
        with np.load(args.local_head, allow_pickle=False) as archive:
            gain, bias = (np.asarray(archive[name], dtype=np.float64) for name in ("gain", "bias"))
        if any(v.shape != (dims.dim,) or not np.isfinite(v).all() for v in (gain, bias)):
            raise ValueError("expected finite final LayerNorm gain and bias for GPT-2 small")
        head_weights = np.asarray(wte, dtype=np.float64)
        readout = HIDDEN_READOUT

    cfg = config.plan_runtime(args.plan, "n32", base=config.preset("n32_gpt2_decode"))
    chain_name = cfg["chain.preset"] or "n32"
    enrollment = None
    profile_path = getattr(args, "client_profile", None)
    if profile_path is None:
        secret = ClientSecret.generate()
    else:
        enrollment, key = load_profile(profile_path)
        secret = ClientSecret.from_bytes(key)
    crypto = Client(secret, chain=chain_name, complex=True)
    reconnect = getattr(args, "reconnect_each_request", False)
    hello = {"tokens": capacity or max(3, len(first) + args.tokens - 1), "argmax": False}
    if capacity is not None:
        hello["request_protocol"] = SESSION_PROTOCOL
    if args.local_head is not None:
        hello["readout"] = readout
    if reconnect or enrollment is not None:
        hello["key_protocol"] = KEY_PROTOCOL
    if enrollment is not None:
        hello["enrollment_id"] = enrollment.bundle_sha256
    contract = contract_hash(cfg)
    remote, manifest, bundle_bytes, ticket, setup = open_session(
        args, crypto, contract, hello, readout, enrollment=enrollment)
    try:
        level = manifest["input"]["level"]
        decoder = SimpleNamespace(ops=SimpleNamespace(decrypt_slots_complex=lambda buf: crypto.decrypt(buf)[0]),
                                  dims=dims)
        for request, prompt in enumerate(chain((first,), prompts)):
            if request and reconnect:
                remote.conn.close()
                remote, resumed, bundle_bytes, ticket, setup = open_session(
                    args, crypto, contract, hello, readout, ticket, enrollment=enrollment)
                if resumed != manifest:
                    raise ValueError("resident evaluator changed its manifest")
            generated, sent, received, step_seconds = [], [], [], []
            started = time.monotonic()
            sent_before, received_before = remote.conn.sent, remote.conn.received
            input_count = len(prompt) + args.tokens - 1
            for pos in range(input_count):
                step_start = time.monotonic()
                token = prompt[pos] if pos < len(prompt) else generated[-1]
                row = np.asarray(wte[token], dtype=np.float64) + wpe[pos]
                if not np.isfinite(row).all():
                    raise ValueError("client embedding has non-finite values")
                frame = crypto.encrypt(pack_token_rows([row], dims.N, dims.hid, dims.dim), level, seeded=True)
                meta = {"t": pos, "argmax": False}
                if request and not reconnect and pos == 0:
                    meta["restart"] = True
                header, outputs = remote.run([frame], **meta)
                if header.get("t") != pos or len(outputs) != 1:
                    raise ValueError("expected one encrypted frame for the current position")
                sent.append(len(frame))
                received.append(len(outputs[0]))
                if capacity is None and pos + 1 == input_count:
                    remote.close()
                if pos + 1 >= len(prompt):
                    if args.local_head is None:
                        logits = decode_logits(decoder, outputs, VOCABULARY, dims.N)
                    else:
                        slots = np.real(crypto.decrypt(outputs[0])[0])
                        hidden, = decode_tokens(slots, dims.N, dims.hid, dims.dim, 1)
                        logits = local_logits(hidden, head_weights, gain, bias)
                    if logits.shape != (VOCABULARY,) or not np.isfinite(logits).all():
                        raise ValueError("decoded logits have an invalid shape or non-finite values")
                    generated.append(int(np.argmax(logits)))
                step_seconds.append(time.monotonic() - step_start)
            report = {"generated_ids": generated, "evaluator_blocks": manifest["n_layers"],
                      "evaluator_has_secret": False, "setup_seconds": setup if request == 0 or reconnect else 0,
                      "generation_seconds": time.monotonic() - started, "position_seconds": step_seconds,
                      "encrypted_request_bytes": sent, "encrypted_reply_bytes": received,
                      "key_bundle_bytes": bundle_bytes if request == 0 or reconnect else 0}
            if capacity is not None:
                report.update(request=request + 1, request_wire_bytes=remote.conn.sent - sent_before,
                              reply_wire_bytes=remote.conn.received - received_before)
            if reconnect:
                report.update(reused_evaluation_keys=request > 0, setup_request_bytes=sent_before,
                              setup_reply_bytes=received_before)
            if enrollment is not None:
                report["used_enrolled_keys"] = True
                if request == 0:
                    report.update(setup_request_bytes=sent_before, setup_reply_bytes=received_before)
            yield report
        if capacity is not None:
            remote.close()
    finally:
        remote.conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--local-head", type=Path, help="final LayerNorm gain and bias archive for hidden-state replies")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--session-positions", type=int, choices=range(3, MAX_POSITIONS + 1), metavar="3..16",
                        help="read one JSON prompt per line and reuse the session up to this many positions per prompt")
    parser.add_argument("--reconnect-each-request", action="store_true",
                        help="open a fresh connection for each request with the evaluator's resident keys")
    parser.add_argument("--client-profile", type=Path, help="private HEAT enrollment profile")
    args = parser.parse_args()
    if not args.socket.is_absolute():
        parser.error("--socket must be an absolute Unix-domain socket path")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.local_head is not None and args.session_positions is None:
        parser.error("--local-head requires --session-positions")
    if args.reconnect_each_request and args.session_positions is None:
        parser.error("--reconnect-each-request requires --session-positions")
    if args.client_profile is not None and args.session_positions is None:
        parser.error("--client-profile requires --session-positions")
    try:
        source = sys.stdin.buffer
        if args.session_positions is None:
            prompts = iter((read_prompt(source, args.tokens),))
        else:
            prompts = read_requests(source, args.tokens, args.session_positions)
        with closing(generate(args, prompts)) as results:
            for report in results:
                print(json.dumps(report, allow_nan=False), flush=True)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
