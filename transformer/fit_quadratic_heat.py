"""Fit the final HEAT MLP's per-channel quadratic on public calibration data."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2Config

from train_frozen_heat import read_tokens, reload_folded


@torch.inference_mode()
def fit_layers(model, windows, layers):
    moments = {}
    hooks = []

    def accumulate(total):
        def update(_module, inputs, outputs):
            x = inputs[0].flatten(0, 1).double()
            y = outputs.flatten(0, 1).double()
            x2 = x.square()
            total.add_(torch.stack((torch.full_like(x[0], x.shape[0]), x.sum(0), x2.sum(0),
                                    (x2 * x).sum(0), x2.square().sum(0), y.sum(0),
                                    (x * y).sum(0), (x2 * y).sum(0))))
        return update

    for index in layers:
        mlp = model.transformer.h[index].mlp
        total = torch.zeros(8, mlp.c_fc.nf, dtype=torch.float64, device=windows.device)
        moments[index] = total
        hooks.append(mlp.act.register_forward_hook(accumulate(total)))
    try:
        for batch in windows.split(4):
            model.transformer(batch[:, :-1], use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {index: solve(total) for index, total in moments.items()}


def solve(moments):
    count, x, x2, x3, x4, y, xy, x2y = moments
    gram = torch.stack((x4, x3, x2, x3, x2, x, x2, x, count), dim=-1).reshape(-1, 3, 3)
    norm = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-10).sqrt()
    gram = gram / norm.unsqueeze(-1) / norm.unsqueeze(-2)
    rhs = torch.stack((x2y, xy, y), dim=-1) / norm
    return (torch.linalg.solve(gram + 1e-8 * torch.eye(3, device=gram.device), rhs) / norm).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'checkpoint', 'train-data', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(877)
    cfg = GPT2Config.from_pretrained(args.base, local_files_only=True)
    cfg._attn_implementation = 'sdpa'
    device = torch.device('cpu')
    model = reload_folded(cfg, args.checkpoint, range(12), device)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    windows = read_tokens(tokenizer, args.train_data, device, 64)
    if len(windows) < 64:
        raise ValueError('expected at least 64 calibration windows')
    selected = windows[torch.randperm(len(windows))[:64]]
    coefficients = fit_layers(model, selected, (11,))[11]
    if coefficients.shape != (3072, 3) or not torch.isfinite(coefficients).all():
        raise ValueError('calibration produced an invalid coefficient table')
    with args.out.open('wb') as stream:
        np.save(stream, coefficients.contiguous().numpy().astype('<f4'), allow_pickle=False)


if __name__ == '__main__':
    main()
