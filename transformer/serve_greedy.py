"""Serve independent GPT-2 prompts on one Perseus evaluation-key session."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from perseus.serve import private_dir
from perseus.serve.gpt2_decode import Gpt2Handler
from perseus.serve.server import serve_one

from client_greedy import MAX_POSITIONS, SESSION_PROTOCOL
from heat_enrollment import FORMAT, scope, write_document
from resident_keys import serve_resident


class GreedyHandler(Gpt2Handler):
    readout = "logits"

    def manifest(self, hello):
        capacity = hello.get("tokens")
        if (type(capacity) is not int or not 3 <= capacity <= MAX_POSITIONS
                or hello.get("request_protocol") != SESSION_PROTOCOL or hello.get("argmax") is not False):
            raise ValueError("expected an independent-request session for 3 to 16 positions without encrypted argmax")
        self.capacity = capacity
        self.next_position = 0
        self.requests = 0
        return {**super().manifest(hello), "request_protocol": SESSION_PROTOCOL}

    def run(self, header, frames):
        pos = header.get("t")
        restart = header.get("restart", False)
        if (type(pos) is not int or not 0 <= pos < self.capacity or type(restart) is not bool
                or header.get("argmax") is not False or len(frames) != 1):
            raise ValueError("expected one encrypted embedding and a position within the session")
        if restart:
            if pos != 0 or self.next_position == 0:
                raise ValueError("a restart must begin a new request at position zero")
            # Restage every position-zero plaintext. PlannedRun passes zero for every KV input at t=0
            # and overwrites their registers before t=1, so the new prompt cannot read the old KV state.
            self.run_._staged = None
        elif pos != self.next_position:
            raise ValueError(f"expected position {self.next_position} or an explicit restart")

        result = super().run(header, frames)
        self.next_position = pos + 1
        if pos == 0:
            self.requests += 1
        return result

    def reset_request(self):
        # Position zero supplies empty input for every KV register.
        self.run_._staged = None
        self.next_position = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--resume-idle-seconds", type=int, choices=range(1, 601), metavar="1..600",
                        help="keep the evaluation keys loaded after a client disconnects")
    enrollment = parser.add_mutually_exclusive_group()
    enrollment.add_argument("--export-key-manifest", type=Path, help="write the key request and exit")
    enrollment.add_argument("--enrolled-keys", type=Path, help="directory with the installed evaluator bundle")
    parser.add_argument("--manifest-positions", type=int, choices=range(3, MAX_POSITIONS + 1), metavar="3..16",
                        default=8, help="position capacity for an exported key manifest")
    parser.set_defaults(chain="n32", layers=12, packing="cachemir_complex", key_layout="packed",
                        pt_rows=28, stc_cache=8)
    args = parser.parse_args()
    if args.export_key_manifest is not None:
        if args.socket is not None or args.resume_idle_seconds is not None:
            parser.error("--export-key-manifest runs without a socket")
    elif args.socket is None or not args.socket.is_absolute() or os.path.lexists(args.socket):
        parser.error("--socket must be a new absolute Unix-domain socket path")
    args.work_dir = private_dir(args.work_dir)
    handler = GreedyHandler(args)
    if args.export_key_manifest is not None:
        from perseus.client import contract_hash

        hello = {"tokens": args.manifest_positions, "argmax": False, "readout": handler.readout,
                 "request_protocol": SESSION_PROTOCOL, "contract": contract_hash(handler.run_.cfg)}
        write_document(args.export_key_manifest, {"format": FORMAT, "scope": scope(hello),
                                                  "manifest": handler.manifest(hello)})
        return
    try:
        with TemporaryDirectory(dir=args.work_dir) as work:
            if args.resume_idle_seconds is None and args.enrolled_keys is None:
                stats = serve_one(str(args.socket), handler, work)
            else:
                stats = serve_resident(str(args.socket), handler, work, args.resume_idle_seconds or 0,
                                       enrollment=args.enrolled_keys)
        print(f"[server] done: {dict(stats, requests=handler.requests)}", flush=True)
    finally:
        args.socket.unlink(missing_ok=True)
        if hasattr(handler.run_, "sess"):
            handler.run_.close()


if __name__ == "__main__":
    main()
