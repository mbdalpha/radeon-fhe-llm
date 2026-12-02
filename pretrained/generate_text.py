"""Read a UTF-8 prompt and decode replies from the local CKKS client."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream


ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_SHA256 = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
MAX_PROMPT_TOKENS = 32
CHECKPOINT_LAYERS = 24


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, default=ROOT / "ckks/radeon-ckks")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "pretrained/inputs/tokenizer.json")
    parser.add_argument("--head", type=Path, required=True)
    evaluator = parser.add_mutually_exclusive_group(required=True)
    evaluator.add_argument("--model-dir", type=Path, help="directory of the 24 weights-only blocks")
    evaluator.add_argument("--evaluator-launcher", type=Path, help="path to an executable launcher")
    parser.add_argument("--block-log-n", type=int, choices=(15, 16), default=15)
    parser.add_argument("--wide-channel-packing", action="store_true", help="send extra keys for 64-step paired projections")
    parser.add_argument("--gpu", default="RX 5700 XT")
    parser.add_argument("--tokens", type=int, default=2, help="number of tokens to generate (default: 2)")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    return args


def client_command(args):
    command = [
        str(args.client.absolute()), "-generate", str(args.tokens), "-head", str(args.head),
        "-block-log-n", str(args.block_log_n),
    ]
    if args.wide_channel_packing:
        command.append("-wide-channel-packing")
    if args.evaluator_launcher is not None:
        return command + ["-evaluator-launcher", str(args.evaluator_launcher.absolute())]

    command += ["-gpu", args.gpu, "-model", str(args.model_dir / "pbd430a-block.bin")]
    for index in range(1, CHECKPOINT_LAYERS):
        command += ["-model", str(args.model_dir / f"pbd430a-block-{index:02}.bin")]
    return command


def write_text(text):
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.buffer.flush()


def generate(args, tokenizer, prompt_ids):
    decoder = DecodeStream(skip_special_tokens=True)
    vocabulary_size = tokenizer.get_vocab_size()
    tokens = []
    emitted = 0
    with subprocess.Popen(
        client_command(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True,
    ) as client:
        try:
            with client.stdin:
                client.stdin.write(json.dumps(prompt_ids).encode("ascii") + b"\n")
            for line in client.stdout:
                if len(tokens) == args.tokens:
                    raise ValueError("generation client returned too many tokens")
                try:
                    record = json.loads(line)
                except ValueError as error:
                    raise ValueError("generation client returned an invalid token record") from error
                token = record.get("token_id") if isinstance(record, dict) else None
                if type(token) is not int:
                    raise ValueError("generation client returned an invalid token record")
                if not 0 <= token < vocabulary_size:
                    raise ValueError("generation client returned a token outside the checkpoint vocabulary")
                tokens.append(token)
                text = decoder.step(tokenizer, token)
                if text:
                    write_text(text)
                    emitted += len(text)

            status = client.wait()
            if status:
                return status if status > 0 else 128 - status
            if len(tokens) != args.tokens:
                raise ValueError(f"generation client returned {len(tokens)} of {args.tokens} tokens")
            # The last token can end midway through a UTF-8 character.
            tail = tokenizer.decode(tokens)[emitted:]
            if tail:
                write_text(tail)
            return 0
        finally:
            if client.poll() is None:
                try:
                    os.killpg(client.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def main():
    args = arguments()
    try:
        data = args.tokenizer.read_bytes()
        if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA256:
            raise ValueError("tokenizer does not match the checkpoint. Fetch it with pretrained/fetch.sh")
        tokenizer = Tokenizer.from_str(data.decode("utf-8"))
        prompt = sys.stdin.buffer.read().decode("utf-8")
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if not 1 <= len(prompt_ids) <= MAX_PROMPT_TOKENS:
            raise ValueError(f"provide 1 to {MAX_PROMPT_TOKENS} prompt tokens")
        return generate(args, tokenizer, prompt_ids)
    except (OSError, ValueError) as error:
        print(f"generate_text: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
