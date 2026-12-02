"""Export a verified, folded HEAT GPT-2 checkpoint for the Perseus decode driver."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from perseus.examples.gpt2.run_generate import greedy_reference
from perseus.examples.gpt2.weights import LNF, RawStore
from perseus.export import export_weights


PROMPT = 'The capital of France is'
HORIZON = 16


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'quality', 'checkpoint', 'configs', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--variant', choices=('late', 'all'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evidence = json.loads(args.quality.read_text())['models'][args.variant]
    if digest(args.checkpoint) != evidence['folded_checkpoint_sha256']:
        raise ValueError('Folded checkpoint digest does not match the quality results')
    config = GPT2Config.from_pretrained(args.base, local_files_only=True)
    config._name_or_path = 'openai-community/gpt2'
    model = GPT2LMHeadModel(config).eval()
    circuit = json.loads(args.configs.read_text())
    for index in evidence['folded_blocks']:
        block = model.transformer.h[index]
        for name in ('ln_1', 'ln_2'):
            setattr(block, name, nn.Identity())
            circuit['norm'][f'transformer.h.{index}.{name}'] = {'method': 'identity'}
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location='cpu'), strict=True)
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    prefix = tok.encode(PROMPT, add_special_tokens=False)
    with torch.inference_mode():
        output = model.generate(torch.tensor([prefix]), max_new_tokens=HORIZON-len(prefix),
                                pad_token_id=tok.eos_token_id, do_sample=False)[0]
        expected = model(output.unsqueeze(0), use_cache=False, output_hidden_states=True)
    if len(output) != HORIZON or not expected.logits.isfinite().all():
        raise ValueError('Expected 16 positions of finite plaintext logits')
    args.out.mkdir(parents=True, exist_ok=True)
    circuit_path = args.out / 'configs.json'
    circuit_path.write_text(json.dumps(circuit, indent=2) + '\n')
    archive = Path(export_weights(model, str(args.out), 'folded'))
    oracle = args.out / 'oracle'
    oracle.mkdir(exist_ok=True)
    (oracle / 'all_blocks_L00_T16.json').write_text(json.dumps({'inp': expected.hidden_states[0][0].tolist()}))
    (oracle / 'all_blocks_lm_head_steps_T16.json').write_text(json.dumps(
        {'steps': [{'logits': row} for row in expected.logits[0].tolist()]}))
    generated = output[len(prefix):].tolist()
    store = RawStore(str(archive))
    actual = greedy_reference(store, prefix, len(generated))
    if actual != generated:
        raise RuntimeError(f'Exported weights produced {actual}, expected {generated}')
    with np.load(archive.with_name('client.npz')) as embeddings:
        np.testing.assert_array_equal(embeddings['wte'][output.tolist()] + embeddings['wpe'][:HORIZON],
                                      expected.hidden_states[0][0].numpy())
    np.savez(archive.with_name('head.npz'), gain=store.tensor(LNF + '.weight'), bias=store.tensor(LNF + '.bias'))
    receipt = {'variant': args.variant, 'prompt_token_ids': prefix, 'matched_generated_token_ids': actual,
               'folded_norms': 2 * len(evidence['folded_blocks']), 'archive_sha256': digest(archive),
               'configs_sha256': digest(circuit_path)}
    (args.out / 'export.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(receipt, flush=True)


if __name__ == '__main__':
    main()
