"""Instruction fine-tune the 405M polynomial FHE-SSM on public text."""

import argparse
from contextlib import nullcontext
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
CHAT_REPO = "HuggingFaceTB/smol-smoltalk"
CHAT_REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
SMOLTALK2_REPO = "HuggingFaceTB/smoltalk2"
SMOLTALK2_REVISION = "fc6cc2103c066455aade5d7fbb346039ae36ca5e"
INSTRUCTION_SOURCES = {
    "smol-smoltalk": ((CHAT_REPO, None, "train", CHAT_REVISION),),
    "smoltalk2": (
        (SMOLTALK2_REPO, "SFT", "tulu_3_sft_personas_instruction_following_no_think", SMOLTALK2_REVISION),
        (SMOLTALK2_REPO, "SFT", "OpenHermes_2.5_no_think", SMOLTALK2_REVISION),
    ),
}
TEXT_REPO = "Salesforce/wikitext"
TEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WEIGHTS_SHA256 = "3ec3f1d8b9b71e7eee38055a7621213991c6417a89576f1c02590963293e784b"
IGNORE = -100


def chat_example(tokenizer, messages, limit):
    tokens, labels = [], []
    end = tokenizer.token_to_id("<|endoftext|>")
    for turn in messages:
        role = turn["role"]
        if role not in ("system", "user", "assistant") or not isinstance(turn["content"], str):
            return None
        prefix = tokenizer.encode(f"{role.title()}:\n", add_special_tokens=False).ids
        text = turn["content"].strip()
        if role != "assistant":
            text += "\n\n"
        content = tokenizer.encode(text, add_special_tokens=False).ids
        tokens.extend(prefix)
        labels.extend([IGNORE] * len(prefix))
        if role == "assistant":
            content.append(end)
            labels.extend(content)
        else:
            labels.extend([IGNORE] * len(content))
        tokens.extend(content)
        if len(tokens) >= limit:
            break
    tokens, labels = tokens[:limit], labels[:limit]
    return (tokens, labels) if any(label != IGNORE for label in labels[1:]) else None


def chat_examples(rows, tokenizer, limit, excluded=()):
    excluded = set(excluded)
    for row in rows:
        messages = row["messages"]
        example = chat_example(tokenizer, messages, limit)
        if example is None:
            continue
        prompt = next((turn["content"] for turn in messages if turn["role"] == "user"), None)
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        normalized = " ".join(prompt.casefold().split())
        fingerprint = hashlib.sha256(normalized.encode()).hexdigest()
        if fingerprint not in excluded:
            yield fingerprint, example


def instruction_rows(load_dataset, sources):
    streams = (
        load_dataset(repo, config, revision=revision, split=split, streaming=True).shuffle(
            seed=20261201 + index, buffer_size=2048
        )
        for index, (repo, config, split, revision) in enumerate(sources)
    )
    yield from itertools.chain.from_iterable(zip(*streams))


def text_examples(rows, tokenizer, limit):
    window = []
    for row in rows:
        text = row["text"]
        if not text.strip():
            continue
        window.extend(tokenizer.encode(text + "\n", add_special_tokens=False).ids)
        while len(window) >= limit:
            yield (window[:limit], window[:limit])
            del window[:limit]


def batch_examples(examples, batch_size, pad, device):
    examples = iter(examples)
    while group := list(itertools.islice(examples, batch_size)):
        width = max(len(tokens) for tokens, _ in group) - 1
        tokens = [tokens[:-1] + [pad] * (width + 1 - len(tokens)) for tokens, _ in group]
        labels = [labels[1:] + [IGNORE] * (width + 1 - len(labels)) for _, labels in group]
        count = sum(sum(label != IGNORE for label in example) for example in labels)
        if count:
            yield torch.tensor(tokens, device=device), torch.tensor(labels, device=device), count


def loss_sum(model, tokens, labels):
    logits = model(tokens)
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=IGNORE, reduction="sum")


@torch.no_grad()
def evaluate(model, rows, batch_size, pad, device):
    model.eval()
    loss, scored = 0.0, 0
    for tokens, labels, count in batch_examples(rows, batch_size, pad, device):
        loss += float(loss_sum(model, tokens, labels))
        scored += count
    if not scored or not math.isfinite(loss):
        raise ValueError("evaluation did not produce finite loss on scored tokens")
    return {"scored_tokens": scored, "nll": loss / scored, "perplexity": math.exp(loss / scored)}


def load_model(root, device):
    source = root / "vendor/fhe-ssm/ml-eval"
    sys.path.insert(0, str(source))
    import train_fhe_native_ssm as upstream

    config = json.loads((root / "inputs/pbd430a_config.json").read_text())
    if config["nonlin"] != "poly" or config.get("block", "sequential") != "sequential":
        raise ValueError("the exporter requires sequential blocks with learned polynomial gates")
    upstream.CFG.update(config)
    weights = root / "inputs/pbd430a_weights.npz"
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("unexpected base-checkpoint SHA-256")
    model = upstream.build_model(torch)
    with np.load(weights, allow_pickle=False) as archive:
        if not np.array_equal(archive["emb.weight"], archive["head.weight"]):
            raise ValueError("the client readout must stay tied to the input embedding")
        model.load_state_dict({name: torch.from_numpy(archive[name]) for name in archive.files}, strict=True)
    return model.to(device), config


def write_checkpoint(model, config, directory):
    weights = directory / "pbd430a_weights.npz"
    pending = weights.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez(stream, **{name: value.detach().float().cpu().numpy() for name, value in model.state_dict().items()})
    pending.replace(weights)
    (directory / "pbd430a_config.json").write_text(json.dumps(config, indent=2) + "\n")
    with weights.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--eval-rows", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-minutes", type=float, default=50)
    parser.add_argument("--instruction-mix", choices=INSTRUCTION_SOURCES, default="smol-smoltalk")
    parser.add_argument("--text-replay-every", type=int, default=0,
                        help="use a WikiText training batch every N steps, or 0 to train on chats only")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    if (
        min(args.steps, args.batch, args.eval_rows) < 1
        or args.context < 2
        or not math.isfinite(args.lr) or args.lr <= 0
        or not math.isfinite(args.max_minutes) or args.max_minutes <= 0
        or args.text_replay_every < 0 or args.text_replay_every == 1
    ):
        parser.error("use positive finite settings, a context of at least two tokens, and a replay interval of 0 or at least 2")
    args.out.mkdir(parents=True, exist_ok=False)

    from datasets import load_dataset

    torch.manual_seed(20261201)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(str(args.root / "inputs/tokenizer.json"))
    pad = tokenizer.token_to_id("<|padding|>")
    model, config = load_model(args.root, device)
    if args.context > config["ctx"]:
        raise ValueError("training context exceeds the checkpoint's configured window")
    chat_test = load_dataset(CHAT_REPO, revision=CHAT_REVISION, split="test", streaming=True)
    test = list(itertools.islice(chat_examples(chat_test, tokenizer, args.context), args.eval_rows))
    if not test:
        raise ValueError("the instruction holdout contains no scorable conversation")
    del chat_test
    wiki = load_dataset(TEXT_REPO, "wikitext-103-raw-v1", revision=TEXT_REVISION, split="test", streaming=True)
    ordinary = list(itertools.islice(text_examples(wiki, tokenizer, args.context), args.eval_rows))
    holdout = [row for _, row in test]

    def measure():
        return {
            "assistant": evaluate(model, holdout, args.batch, pad, device),
            "wikitext": evaluate(model, ordinary, args.batch, pad, device),
        }

    baseline = measure()
    print(json.dumps({"baseline": baseline}, allow_nan=False), flush=True)
    sources = INSTRUCTION_SOURCES[args.instruction_mix]
    train = instruction_rows(load_dataset, sources)
    rows = (row for _, row in chat_examples(train, tokenizer, args.context, [key for key, _ in test]))
    chat_batches = batch_examples(rows, args.batch, pad, device)
    if args.text_replay_every:
        replay = load_dataset(TEXT_REPO, "wikitext-103-raw-v1", revision=TEXT_REVISION, split="train", streaming=True)
        replay = replay.shuffle(seed=20261201, buffer_size=2048)
        replay_batches = batch_examples(text_examples(replay, tokenizer, args.context), args.batch, pad, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32
    started = time.monotonic()
    model.train()
    steps = 0
    scored = {"assistant": 0, "wikitext": 0}
    for step in range(1, args.steps + 1):
        use_text = args.text_replay_every and step % args.text_replay_every == 0
        batch = next(replay_batches if use_text else chat_batches, None)
        if batch is None:
            break
        tokens, labels, count = batch
        optimizer.zero_grad(set_to_none=True)
        precision = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if bf16 else nullcontext()
        with precision:
            loss = loss_sum(model, tokens, labels) / count
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        steps = step
        scored["wikitext" if use_text else "assistant"] += count
        if steps == 1 or steps % 20 == 0:
            print(json.dumps({"step": steps, "loss": float(loss.detach()), "scored_training_tokens": sum(scored.values())},
                             allow_nan=False), flush=True)
        if time.monotonic() - started >= 60 * args.max_minutes:
            break
    if not steps:
        raise ValueError("the training split produced no scorable examples")
    tuned = measure()
    digest = write_checkpoint(model, config, args.out)
    report = {
        "baseline": baseline,
        "tuned": tuned,
        "steps": steps,
        "scored_training_tokens": sum(scored.values()),
        "scored_training_tokens_by_source": scored,
        "text_replay_every": args.text_replay_every,
        "context": args.context,
        "learning_rate": args.lr,
        "bf16_autocast": bf16,
        "training_dataset_revision": sources[0][3],
        "instruction_mix": args.instruction_mix,
        "instruction_sources": [dict(repo=repo, config=config, split=split, revision=revision)
                                for repo, config, split, revision in sources],
        "chat_evaluation_revision": CHAT_REVISION,
        "text_evaluation_revision": TEXT_REVISION,
        "weights_sha256": digest,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
