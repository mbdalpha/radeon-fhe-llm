"""Distill a GPT-2 student that evaluates selected MLPs with one square each."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2Config

from fit_quadratic_heat import fit_layers
from train_frozen_heat import digest, evaluate, logits, read_tokens, reload_folded


VARIANTS = ('gelu-1', 'monic-1', 'gelu-3', 'monic-3')
PROJECTIONS = ('c_fc', 'c_proj')


class Monic(nn.Module):
    def forward(self, x):
        x = x.float()
        return x.square() + x


@torch.no_grad()
def install_monic(mlp, coefficients):
    a, b, c = coefficients.double().T
    scale = a.abs().sqrt()
    gain = a.sign()
    shift = (b / (gain * scale) - 1) / 2
    up, down = mlp.c_fc, mlp.c_proj
    down_weights = down.weight.double()
    down.bias.copy_(down.bias.double() + (c - gain * (shift.square() + shift)) @ down_weights)
    down.weight.copy_(down_weights * gain[:, None])
    up.weight.copy_(up.weight.double() * scale)
    up.bias.copy_(up.bias.double() * scale + shift)
    mlp.act = Monic()


def train(student, teacher, windows, args):
    opt = torch.optim.AdamW((p for p in student.parameters() if p.requires_grad), lr=args.lr, fused=True)
    rng = torch.Generator().manual_seed(args.seed)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(windows), (args.batch,), generator=rng).to(windows.device)
        batch = windows[indices]
        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            target = logits(teacher, batch).flatten(0, 1).div_(2.0).softmax(-1)
        with torch.autocast('cuda', torch.bfloat16):
            pred = logits(student, batch).flatten(0, 1)
            ce = F.cross_entropy(pred, batch[:, 1:].reshape(-1))
            kd = -(target * (pred / 2).log_softmax(-1)).sum(-1).mean() * 4
            loss = 0.3 * ce + 0.7 * kd
        if not bool(loss.isfinite()):
            raise RuntimeError(f'non-finite loss at step {step}')
        loss.backward()
        nn.utils.clip_grad_norm_(opt.param_groups[0]['params'], 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print('step', step, 'seconds', round(time.monotonic() - start, 1), 'ce', float(ce.detach()), flush=True)


def save_projections(student, layers, output):
    values = {}
    for index in layers:
        mlp = student.transformer.h[index].mlp
        for name in PROJECTIONS:
            projection = getattr(mlp, name)
            prefix = f'transformer.h.{index}.mlp.{name}'
            values[prefix + '.weight'] = projection.weight.detach().T.contiguous().cpu().numpy()
            values[prefix + '.bias'] = projection.bias.detach().cpu().numpy()
    with output.open('wb') as stream:
        np.savez(stream, **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'checkpoint', 'data', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--context', type=int, default=128)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--seed', type=int, default=877)
    parser.add_argument('--eval-windows', type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device('cuda')
    cfg = GPT2Config.from_pretrained(args.base, local_files_only=True)
    cfg._attn_implementation = 'sdpa'
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    teacher = reload_folded(cfg, args.checkpoint, range(12), device).requires_grad_(False)
    windows = {s: read_tokens(tokenizer, args.data / f'{s}.parquet', device, args.context)
               for s in ('train', 'validation', 'test')}
    valid, test = (windows[s][:args.eval_windows or None] for s in ('validation', 'test'))
    calibration = read_tokens(tokenizer, args.data / 'train.parquet', device, 64)
    picks = torch.randperm(len(calibration), generator=torch.Generator().manual_seed(args.seed))[:64].to(device)
    coefficients = fit_layers(teacher, calibration[picks], (9, 10, 11))
    if any(not c.isfinite().all() or (c[:, 0] == 0).any() for c in coefficients.values()):
        raise ValueError('invalid calibration coefficients')

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'checkpoint_sha256': digest(args.checkpoint),
        'data_sha256': {s: digest(args.data / f'{s}.parquet') for s in windows},
        'settings': {k: getattr(args, k) for k in ('steps', 'batch', 'context', 'lr', 'seed', 'eval_windows')},
        'baseline': {
            'validation': evaluate(teacher, teacher, valid, args.batch),
            'test': evaluate(teacher, teacher, test, args.batch),
        },
        'students': {},
    }
    for name in args.variants:
        activation, depth = name.split('-')
        layers = tuple(range(12 - int(depth), 12))
        student = copy.deepcopy(teacher)
        for index in layers:
            mlp = student.transformer.h[index].mlp
            mlp.requires_grad_(True)
            if activation == 'monic':
                install_monic(mlp, coefficients[index])
        before = evaluate(student, teacher, valid, args.batch)
        print(name, 'before', before, flush=True)
        train(student, teacher, windows['train'], args)
        result = {
            'layers': list(layers), 'activation': activation, 'before_validation': before,
            'validation': evaluate(student, teacher, valid, args.batch),
            'test': evaluate(student, teacher, test, args.batch),
        }
        out = args.out / (name + '.npz')
        save_projections(student, layers, out)
        result['projections_sha256'] = digest(out)
        report['students'][name] = result
        (args.out / 'quality.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(name, result, flush=True)
        del student


if __name__ == '__main__':
    main()
