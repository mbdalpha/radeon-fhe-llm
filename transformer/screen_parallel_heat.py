"""Screen an affine warm start for parallel attention and MLP on folded HEAT."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2Config

from train_frozen_heat import read_tokens, reload_folded


@torch.inference_mode()
def fit(model, windows):
    states, samples, handles = {}, {}, []
    for i, block in enumerate(model.transformer.h):
        samples[i] = ([], [])

        def capture(_block, args, index=i):
            states[index] = args[0]

        def collect(_mlp, args, index=i):
            before = states.pop(index).reshape(-1, args[0].shape[-1])
            serial = args[0].reshape_as(before)
            samples[index][0].append(before.clone())
            samples[index][1].append(serial - before)

        handles.append(block.register_forward_pre_hook(capture))
        handles.append(block.mlp.register_forward_pre_hook(collect))
    for batch in windows.split(4):
        model.transformer(batch[:, :-1], use_cache=False)
    for handle in handles:
        handle.remove()
    fits = {}
    for i, (xs, ds) in samples.items():
        x, delta = torch.cat(xs).double(), torch.cat(ds).double()
        mu, mean_delta = x.mean(0), delta.mean(0)
        x -= mu
        delta -= mean_delta
        gram = x.T @ x
        ridge = 0.01 * gram.diagonal().mean()
        gram.diagonal().add_(ridge)
        transform = torch.linalg.solve(gram, x.T @ delta)
        fits[i] = (transform.float(), (mean_delta - mu @ transform).float())
    return fits


@torch.inference_mode()
def score(model, windows, reference=None):
    losses, labels, selected = 0.0, [], []
    for batch in windows.split(4):
        target = batch[:, 1:].reshape(-1)
        logits = model(batch[:, :-1], use_cache=False).logits.flatten(0, 1)
        losses += float(F.cross_entropy(logits, target, reduction='sum'))
        selected.append(logits.argmax(-1))
        labels.append(target)
    tokens, predictions = torch.cat(labels), torch.cat(selected)
    metrics = {'tokens': len(tokens), 'nll': losses / len(tokens),
               'perplexity': math.exp(losses / len(tokens)),
               'top1': float((tokens == predictions).float().mean())}
    if reference is not None:
        metrics['serial_top1_agreement'] = float((reference == predictions).float().mean())
    return metrics, predictions


@torch.inference_mode()
def score_parallel(model, windows, reference, fits, layers, calibrated):
    states, handles = {}, []
    for i in layers:
        block = model.transformer.h[i]
        proj = block.mlp.c_fc
        weight, bias = proj.weight.clone(), proj.bias.clone()
        transform, offset = fits[i]
        if calibrated:
            proj.weight.add_(transform @ weight)
            proj.bias.add_(offset @ weight)

        def capture(_block, args, index=i):
            states[index] = args[0]

        def parallel_input(_mlp, _args, index=i):
            return (states.pop(index),)

        handles.append(block.register_forward_pre_hook(capture))
        handles.append(block.mlp.register_forward_pre_hook(parallel_input))
        def restore(proj=proj, weight=weight, bias=bias):
            proj.weight.copy_(weight)
            proj.bias.copy_(bias)
        handles.append(restore)
    try:
        return score(model, windows, reference)[0]
    finally:
        for handle in handles:
            if callable(handle):
                handle()
            else:
                handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('base', 'checkpoint', 'data', 'out'):
        parser.add_argument(f'--{path}', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device('cpu')
    config = GPT2Config.from_pretrained(args.base, local_files_only=True)
    config._attn_implementation = 'sdpa'
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = reload_folded(config, args.checkpoint, range(12), device)
    rng = torch.Generator().manual_seed(877)
    train = read_tokens(tokenizer, args.data / 'train.parquet', device, 64)
    valid = read_tokens(tokenizer, args.data / 'validation.parquet', device, 64)[32:64]
    train = train[torch.randperm(len(train), generator=rng)[:32]]
    base, reference = score(model, valid)
    print('serial', base, flush=True)
    fits = fit(model, train)
    results = {'serial': base}
    for layers in (range(11, 12), range(9, 12), range(12)):
        for calibrated in (False, True):
            settings = 'affine' if calibrated else 'direct'
            key = f'{len(layers)}-parallel-{settings}'
            results[key] = score_parallel(model, valid, reference, fits, layers, calibrated)
            print(key, results[key], flush=True)
    args.out.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
