"""Compare the packed export with the trained PyTorch model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2Config

from distill_quadratic_heat import Monic
from perseus.examples.gpt2.run_generate import greedy_reference
from perseus.examples.gpt2.weights import RawStore
from train_frozen_heat import digest, reload_folded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'checkpoint', 'projections', 'candidate'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    export = json.loads((args.candidate / 'export.json').read_text())
    if digest(args.projections) != export['projections_sha256']:
        raise ValueError('projection digest differs from the packed export')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg = GPT2Config.from_pretrained(args.base, local_files_only=True)
    cfg._attn_implementation = 'sdpa'
    model = reload_folded(cfg, args.checkpoint, range(12), torch.device('cpu'))
    archive = RawStore(str(args.candidate / 'weights.bin.zip'))
    layers = export['layers']
    cases = []

    with torch.inference_mode(), np.load(args.projections, allow_pickle=False) as tensors:
        for index in layers:
            mlp = model.transformer.h[index].mlp
            for name in ('c_fc', 'c_proj'):
                module = getattr(mlp, name)
                prefix = f'transformer.h.{index}.mlp.{name}'
                module.weight.copy_(torch.from_numpy(tensors[prefix + '.weight'].T.copy()))
                module.bias.copy_(torch.from_numpy(tensors[prefix + '.bias'].copy()))
            mlp.act = Monic()
        for case in export['reference']:
            prompt = case['prompt_ids']
            past = list(prompt)
            logits = []
            for _ in range(4):
                scores = model(torch.tensor([past]), use_cache=False).logits[0, -1]
                logits.append(scores.numpy())
                past.append(int(scores.argmax()))
            observed = []
            ids = greedy_reference(archive, prompt, 4,
                                   mlp_activations={i: lambda x: x * x + x for i in layers},
                                   capture_logits=lambda rows: observed.append(rows[-1]))
            np.testing.assert_array_equal(past[len(prompt):], ids)
            np.testing.assert_array_equal(ids, case['generated_ids'])
            error = float(np.max(np.abs(np.asarray(logits) - np.asarray(observed))))
            if not np.isfinite(error) or error >= 0.003:
                raise RuntimeError(f'export changed logits, maximum absolute error {error}')
            cases.append({'prompt_ids': prompt, 'actual_ids': ids, 'max_logit_error': error})

    (args.candidate / 'torch-reference.json').write_text(json.dumps(cases, indent=2, allow_nan=False) + '\n')
    print(json.dumps(cases, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
