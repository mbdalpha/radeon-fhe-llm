"""Fit Perseus polynomials on train split windows for folded HEAT GPT-2."""

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer, GPT2Config

import perseus.calibrate.approximations
from perseus.calibrate.engine import calibrate_model
from train_frozen_heat import digest, read_tokens, reload_folded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'checkpoint', 'train_data', 'configs', 'preset', 'out'):
        parser.add_argument(f'--{name.replace("_", "-")}', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(430)
    config = GPT2Config.from_pretrained(args.base, local_files_only=True)
    config._attn_implementation = 'eager'
    device = torch.device('cuda')
    prior = json.loads(args.configs.read_text())
    layers = [i for i in range(config.n_layer) if prior['norm'][f'transformer.h.{i}.ln_1']['method'] == 'identity']
    model = reload_folded(config, args.checkpoint, layers, device)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    windows = read_tokens(tokenizer, args.train_data, device, block=16)
    order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(413))[:128].to(device)
    batches = iter(windows[order, :-1].split(8))
    approximation = OmegaConf.load(args.preset)
    approximation.softmax.decode_window = 16
    approximation.softmax.init_q_lo = 0.0
    settings = OmegaConf.create({'approximation': approximation, 'n_calib_batches': 16})
    fitted = calibrate_model(model, lambda: next(batches), settings)
    if len(fitted['norm']) + len(layers) * 2 != len(prior['norm']):
        raise ValueError('Recalibration returned an unexpected set of normalization sites')
    for key in ('norm', 'softmax', 'softgelu'):
        prior[key].update(fitted[key])
    prior['meta'] = {'model': 'folded-heat-gpt2', 'training_split_sha256': digest(args.train_data),
                     'sequence_length': 16, 'calibration_windows': 128}
    args.out.write_text(json.dumps(prior, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
