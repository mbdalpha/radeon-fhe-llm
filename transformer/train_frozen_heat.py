"""Screen foldable LayerNorm replacements in a public HEAT GPT-2 checkpoint."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
import transformers
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel


VARIANTS = {
    'tuned': (),
    'late': tuple(range(6, 12)),
    'all': tuple(range(12)),
}
HEAT_SHA = 'fb7ad0c341cb381a88b6328012fc097ff016286c65002ccf5e67371f9be0a109'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_heat(config, path, device):
    model = GPT2LMHeadModel(config)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    source = checkpoint.get('model_state_dict', checkpoint)
    values = {}
    for key, target in model.state_dict().items():
        value = source[key]
        if key.endswith('.attn.c_proj.weight') or value.shape != target.shape:
            value = value.T.contiguous()
        if value.shape != target.shape:
            raise ValueError(f'{key}: {value.shape} != {target.shape}')
        values[key] = value
    model.load_state_dict(values, strict=True)
    return model.to(device).eval()


def read_tokens(tokenizer, path, device, block):
    rows = pq.read_table(path, columns=['text'])['text'].to_pylist()
    ids = tokenizer('\n'.join(rows), add_special_tokens=False, verbose=False).input_ids
    count = len(ids) // (block + 1)
    if count == 0:
        raise ValueError(f'No full {block + 1}-token windows in {path.name}')
    return torch.tensor(ids[:count * (block + 1)], device=device).view(count, block + 1)


class FrozenNorm(nn.Module):
    def __init__(self, layer, denominator):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias
        self.eps = layer.eps
        self.denominator = denominator
        self.mix = 0.0

    def forward(self, x):
        frozen = (x - x.mean(dim=-1, keepdim=True)) / self.denominator
        if self.mix:
            adaptive = F.layer_norm(x, (x.shape[-1],), eps=self.eps)
            frozen = frozen.lerp(adaptive, self.mix)
        return frozen * self.weight + self.bias


def sites(model, layers):
    for i in layers:
        block = model.transformer.h[i]
        yield f'{i}.ln_1', block, 'ln_1', block.attn.c_attn
        yield f'{i}.ln_2', block, 'ln_2', block.mlp.c_fc


@torch.inference_mode()
def calibrate(model, windows, batch):
    total = {name: 0.0 for name, *_ in sites(model, range(12))}
    handles = []

    def accumulate(name, eps):
        def hook(_module, inputs):
            x = inputs[0]
            total[name] += float((x.var(dim=-1, unbiased=False) + eps).log().sum())
        return hook

    for name, owner, attr, _ in sites(model, range(12)):
        layer = getattr(owner, attr)
        handles.append(layer.register_forward_pre_hook(accumulate(name, layer.eps)))
    for chunk in windows.split(batch):
        model.transformer(chunk[:, :-1], use_cache=False)
    for handle in handles:
        handle.remove()
    return {name: math.exp(log_variance / (2 * len(windows) * (windows.shape[1] - 1)))
            for name, log_variance in total.items()}


def logits(model, windows):
    return model(windows[:, :-1], use_cache=False).logits.float()


@torch.inference_mode()
def evaluate(model, teacher, windows, batch):
    nll, hits, agreement, tokens = 0.0, 0, 0, 0
    for chunk in windows.split(batch):
        predicted = logits(model, chunk).reshape(-1, model.config.vocab_size)
        expected = chunk[:, 1:].reshape(-1)
        nll += float(F.cross_entropy(predicted, expected, reduction='sum'))
        selected = predicted.argmax(-1)
        hits += int((selected == expected).sum())
        agreement += len(expected) if model is teacher else int((selected == logits(teacher, chunk).flatten(0, 1).argmax(-1)).sum())
        tokens += len(expected)
    if not math.isfinite(nll):
        raise RuntimeError('Non-finite held-out loss')
    return {'tokens': tokens, 'nll': nll / tokens, 'perplexity': math.exp(nll / tokens),
            'next_token_accuracy': hits / tokens, 'teacher_top1_agreement': agreement / tokens}


@torch.no_grad()
def fold(model, layers):
    for _, owner, attr, proj in sites(model, layers):
        norm = getattr(owner, attr)
        if norm.mix:
            raise ValueError('Normalization still depends on token variance')
        proj.bias.add_(norm.bias @ proj.weight)
        scaled = proj.weight * (norm.weight / norm.denominator)[:, None]
        proj.weight.copy_(scaled - scaled.mean(dim=0, keepdim=True))
        setattr(owner, attr, nn.Identity())


def train(teacher, windows, valid, scales, layers, args):
    student = copy.deepcopy(teacher).requires_grad_(True)
    norms = []
    for name, owner, attr, _ in sites(student, layers):
        replacement = FrozenNorm(getattr(owner, attr), scales[name])
        setattr(owner, attr, replacement)
        norms.append(replacement)
    before = evaluate(student, teacher, valid, args.batch)
    print('before', len(norms), before, flush=True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, fused=True)
    rng = torch.Generator(device='cpu').manual_seed(args.seed)
    anneal_steps = max(1, args.steps // 2)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        for norm in norms:
            norm.mix = max(0.0, 1.0 - step / anneal_steps)
        indices = torch.randint(len(windows), (args.batch,), generator=rng).to(windows.device)
        chunk = windows[indices]
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            target = logits(teacher, chunk).flatten(0, 1).div_(2.0).softmax(-1)
        with torch.autocast('cuda', torch.bfloat16):
            out = logits(student, chunk).flatten(0, 1)
            ce = F.cross_entropy(out, chunk[:, 1:].reshape(-1))
            logp = (out / 2.0).log_softmax(-1)
            kd = -(target * logp).sum(-1).mean() * 4.0
            loss = 0.3 * ce + 0.7 * kd
        if not bool(loss.isfinite()):
            raise RuntimeError(f'Non-finite training loss at step {step}')
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print('train', len(norms), step, round(time.monotonic() - start, 1), float(ce.detach()), flush=True)
    return student, before


def reload_folded(config, checkpoint, layers, device):
    model = GPT2LMHeadModel(config)
    for _, owner, attr, _ in sites(model, layers):
        setattr(owner, attr, nn.Identity())
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return model.to(device).eval()


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device('cuda')
    config = GPT2Config.from_pretrained(args.base, local_files_only=True)
    config._attn_implementation = 'sdpa'
    if digest(args.heat) != HEAT_SHA:
        raise ValueError('Unexpected public HEAT checkpoint digest')
    teacher = load_heat(config, args.heat, device).requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    windows = {s: read_tokens(tokenizer, args.data / f'{s}.parquet', device, args.context)
               for s in ('train', 'validation', 'test')}
    if args.limit_eval:
        for split in ('validation', 'test'):
            windows[split] = windows[split][:args.limit_eval]
    valid, test = windows['validation'], windows['test']
    train_data = windows['train']
    rng = torch.Generator().manual_seed(args.seed)
    picks = torch.randperm(len(train_data), generator=rng)[:args.calibration].to(device)
    scales = calibrate(teacher, train_data[picks], args.batch)
    report = {
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'transformers': transformers.__version__,
        'checkpoint_sha256': HEAT_SHA,
        'data_sha256': {s: digest(args.data / f'{s}.parquet') for s in windows},
        'settings': {k: getattr(args, k) for k in ('steps', 'batch', 'context', 'lr', 'seed', 'calibration', 'limit_eval')},
        'sampled_training_tokens_per_candidate': args.steps * args.batch * args.context,
        'calibration_scales': scales,
        'models': {'heat': {'validation': evaluate(teacher, teacher, valid, args.batch),
                            'test': evaluate(teacher, teacher, test, args.batch)}},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    print('heat', report['models']['heat'], flush=True)
    for variant in args.variants:
        layers = VARIANTS[variant]
        student, before = train(teacher, train_data, valid, scales, layers, args)
        after = evaluate(student, teacher, valid, args.batch)
        with torch.no_grad():
            expected = logits(student, valid[:args.batch])
        fold(student, layers)
        checkpoint = args.out / f'{variant}.pt'
        torch.save(student.state_dict(), checkpoint)
        del student
        reloaded = reload_folded(config, checkpoint, layers, device)
        with torch.no_grad():
            observed = logits(reloaded, valid[:args.batch])
            torch.testing.assert_close(observed, expected, atol=0.003, rtol=0.0002)
        folded_valid = evaluate(reloaded, teacher, valid, args.batch)
        if abs(after['nll'] - folded_valid['nll']) > 1e-4:
            raise RuntimeError('Folded validation loss differs from the training module')
        result = {'folded_blocks': layers, 'before_training_validation': before,
                  'after_training_validation': after, 'validation': folded_valid,
                  'test': evaluate(reloaded, teacher, test, args.batch),
                  'folded_logit_max_abs_difference': float((expected - observed).abs().max()),
                  'folded_logit_top1_agreement': float((expected.argmax(-1) == observed.argmax(-1)).float().mean()),
                  'folded_checkpoint_sha256': digest(checkpoint)}
        print(variant, result, flush=True)
        report['models'][variant] = result
        (args.out / 'quality.json').write_text(json.dumps(report, indent=2) + '\n')
        del reloaded


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'heat', 'data', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--context', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.00005)
    parser.add_argument('--seed', type=int, default=430)
    parser.add_argument('--calibration', type=int, default=128)
    parser.add_argument('--limit-eval', type=int, default=0)
    run(parser.parse_args())
