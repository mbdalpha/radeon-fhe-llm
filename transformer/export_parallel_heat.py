"""Export an affine-calibrated final GPT-2 block with parallel attention and MLP."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2Config

from export_quadratic_heat import PROMPTS, digest, write_weights
from perseus.examples.gpt2.run_generate import greedy_reference
from perseus.examples.gpt2.weights import WPE, WTE, RawStore, block_names
from screen_parallel_heat import fit
from train_frozen_heat import read_tokens, reload_folded


@torch.inference_mode()
def export(args):
    config = GPT2Config.from_pretrained(args.base, local_files_only=True)
    config._attn_implementation = 'sdpa'
    layers = range(config.n_layer)
    layer = layers[-1]
    device = torch.device('cpu')
    model = reload_folded(config, args.checkpoint, layers, device)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    train = read_tokens(tokenizer, args.train_data, device, 64)
    if len(train) < 32:
        raise ValueError('The fit requires 32 training windows')
    selected = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(877))[:32]]
    transform, offset = fit(model, selected)[layer]

    block = model.transformer.h[layer]
    projection = block.mlp.c_fc
    names = block_names(layer)
    source = RawStore(str(args.weights))
    np.testing.assert_array_equal(projection.weight.detach().numpy().T, source.tensor(names['up_w']))
    np.testing.assert_array_equal(projection.bias.detach().numpy(), source.tensor(names['up_b']))
    projection.bias.add_(offset @ projection.weight)
    projection.weight.add_(transform @ projection.weight)
    replacements = {
        names['up_w']: projection.weight.detach().numpy().T,
        names['up_b']: projection.bias.detach().numpy(),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    weights = args.out / 'weights.bin.zip'
    configs = args.out / 'configs.json'
    if weights.resolve() == args.weights.resolve() or configs.resolve() == args.configs.resolve():
        raise ValueError('Use a separate output directory for the candidate')
    write_weights(args.weights, weights, replacements)
    doc = json.loads(args.configs.read_text())
    doc['parallel_mlp_layers'] = [layer]
    configs.write_text(json.dumps(doc, indent=2) + '\n')

    current = None

    def remember(_module, inputs):
        nonlocal current
        current = inputs[0]

    def use_residual(_module, _inputs):
        return (current,)

    with block.register_forward_pre_hook(remember), block.mlp.register_forward_pre_hook(use_residual):
        candidate = RawStore(str(weights))
        cases = {}
        for label, prompt in zip(('france', 'development'), PROMPTS, strict=True):
            packed = []
            ids = greedy_reference(candidate, prompt, 4, parallel_mlp_layers=[layer], capture_logits=packed.append)
            tokens = list(prompt)
            max_error, margins = 0.0, []
            for expected, raw_scores in zip(ids, packed, strict=True):
                out = model(torch.tensor([tokens]), use_cache=False).logits[0, -1].numpy()
                error = float(np.max(np.abs(raw_scores[-1] - out)))
                if int(out.argmax()) != expected or not np.isfinite(error) or error >= 1e-3:
                    raise ValueError(f'Packed export disagrees with PyTorch for {label} at position {len(tokens)}')
                max_error = max(max_error, error)
                top = np.partition(raw_scores[-1], -2)[-2:]
                margins.append(float(max(top) - min(top)))
                tokens.append(expected)
            cases[label] = {'prompt_ids': prompt, 'greedy_ids': ids,
                            'packed_max_logit_error': max_error, 'minimum_top2_margin': min(margins)}

    report = {'parallel_mlp_layers': [layer], 'base_weights_sha256': digest(args.weights),
              'checkpoint_sha256': digest(args.checkpoint), 'train_data_sha256': digest(args.train_data),
              'packed_weights_sha256': digest(weights), 'configs_sha256': digest(configs), 'cases': cases}
    (args.out / 'reference.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez(args.out / 'up-projection.npz', **replacements)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('base', 'checkpoint', 'train-data', 'weights', 'configs', 'out'):
        parser.add_argument(f'--{path}', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print(json.dumps(export(args)), flush=True)


if __name__ == '__main__':
    main()
