"""Fit reference-key softmax bounds and refit the remaining nonlinearities in folded HEAT GPT-2."""

import argparse
import json
from pathlib import Path

from fit_gpt2_decode_sink import fit_sink
import numpy as np
from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer, GPT2Config

import perseus.calibrate.approximations
from perseus.calibrate.engine import calibrate_model
from perseus.calibrate.registry import registered
from train_frozen_heat import digest, read_tokens, reload_folded


def collect_scores(model, windows, settings):
    softmax = registered()['softmax']
    collector = softmax.make_collector(settings)
    handles = []
    for i, block in enumerate(model.transformer.h):
        handles.extend(collector.attach(f'transformer.h.{i}.attn', block.attn))
    try:
        with torch.inference_mode():
            for batch in windows.split(8):
                model.transformer(batch, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return collector.finalize()


def sink_ranges(group):
    rows, positions, count = group
    valid = torch.arange(count) <= positions[:, None]
    centered = rows - rows[:, :1]
    return float(centered[valid].min()), float(centered[valid].max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'checkpoint', 'train_data', 'configs', 'preset', 'out', 'report'):
        parser.add_argument(f'--{name.replace("_", "-")}', type=Path, required=True)
    parser.add_argument('--context', type=int, choices=(16, 32, 64), default=32)
    parser.add_argument('--fit-windows', type=int, default=128)
    parser.add_argument('--holdout-windows', type=int, default=128)
    args = parser.parse_args()
    if args.fit_windows < 1 or args.holdout_windows < 1:
        parser.error('both window counts must be positive')
    torch.set_num_threads(2)
    torch.manual_seed(430)
    config = GPT2Config.from_pretrained(args.base, local_files_only=True)
    config._attn_implementation = 'eager'
    prior = json.loads(args.configs.read_text())
    layers = [i for i in range(config.n_layer) if prior['norm'][f'transformer.h.{i}.ln_1']['method'] == 'identity']
    model = reload_folded(config, args.checkpoint, layers, torch.device('cpu'))
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    windows = read_tokens(tokenizer, args.train_data, torch.device('cpu'), block=args.context)[:, :-1]
    count = args.fit_windows + args.holdout_windows
    if count > len(windows):
        parser.error(f'only {len(windows)} disjoint windows are available')
    random = torch.Generator().manual_seed(413)
    order = torch.randperm(len(windows), generator=random)[:count]
    calibration = windows[order[:args.fit_windows]]
    holdout = windows[order[args.fit_windows:]]

    preset = OmegaConf.load(args.preset)
    # The collector otherwise samples rows at random, which can miss a training extremum.
    preset.softmax.rows_per_batch = 8 * config.n_head * args.context
    training_scores = collect_scores(model, calibration, preset.softmax)
    held_scores = collect_scores(model, holdout, preset.softmax)
    report = {}
    for name, group in training_scores.items():
        low, high = sink_ranges(group)
        fitted = fit_sink(np.full(config.n_head, high), np.full(config.n_head, 1.5 * low),
                          prior['softmax'][name], args.context, 4.6, 1.5)
        prior['softmax'][name] = fitted
        held_low, held_high = sink_ranges(held_scores[name])
        report[name] = {'observed_training': [low, high], 'observed_holdout': [held_low, held_high],
                        'fit_bounds': [fitted['clip_lo'], fitted['clip_hi']],
                        'holdout_inside_fit': fitted['clip_lo'] <= held_low <= held_high <= fitted['clip_hi'],
                        'reciprocal_iterations': fitted['recip_iters_cheb']}
    del training_scores, held_scores
    del preset['softmax']
    seq = calibration.split(8)
    batches = iter(seq)
    settings = OmegaConf.create({'approximation': preset, 'n_calib_batches': len(seq)})
    other = calibrate_model(model, lambda: next(batches), settings)
    for key in ('norm', 'softgelu'):
        prior[key].update(other[key])
    prior['meta'] = {'model': 'folded-heat-gpt2', 'training_split_sha256': digest(args.train_data),
                     'sequence_length': args.context, 'calibration_windows': args.fit_windows,
                     'attention': 'centered-on-first-key'}
    args.out.write_text(json.dumps(prior, indent=2, allow_nan=False) + '\n')
    args.report.write_text(json.dumps({'settings': prior['meta'], 'holdout_windows': args.holdout_windows,
                                      'layers': report}, indent=2, allow_nan=False) + '\n')
    print('held-out range coverage', sum(x['holdout_inside_fit'] for x in report.values()), len(report), flush=True)


if __name__ == '__main__':
    main()
