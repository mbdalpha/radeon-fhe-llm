"""Fit projection subspaces on public text and check held-out greedy token parity."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from export_projection import ROOT, WEIGHTS_SHA256

sys.path.insert(0, str(ROOT / 'vendor' / 'fhe-ssm' / 'spec_decode'))
from plain_recurrent import RecurrentRef, load


PROMPTS = (
    'The capital of France is',
    'Physics explains why the Moon',
    'A small robot opened the door and',
)


class ProjectedWin(nn.Module):
    def __init__(self, encoder, decoder, center, bias):
        super().__init__()
        for name, value in (('encoder', encoder), ('decoder', decoder), ('center', center), ('bias', bias)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def forward(self, rows):
        return F.linear(F.linear(rows - self.center, self.encoder), self.decoder, self.bias)


def mixed_embeddings(model, ids):
    tm = model.blocks[0].tm
    inputs = model.emb(torch.tensor(ids)).double()
    normalized = inputs * torch.rsqrt(inputs.square().mean(dim=-1, keepdim=True) + 1e-5) * tm.g1
    previous = torch.cat((torch.zeros_like(normalized[:1]), normalized[:-1]))
    return (normalized * tm.mix + previous * (1 - tm.mix)).numpy()


def next_tokens(model, config, prefix, count, forced=None):
    recurrent = RecurrentRef(model, config, lanes=1)
    for token in prefix:
        logits = recurrent.step([token])
    predictions = []
    for step in range(count):
        predictions.append(int(logits.argmax(dim=-1).item()))
        if step + 1 < count:
            logits = recurrent.step([predictions[-1] if forced is None else forced[step]])
    return predictions


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT.parent / 'artifacts' / 'platos-key-latent-probe.json')
    parser.add_argument('--fixture', type=Path, help='export the smallest variant with full greedy parity')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    inputs = ROOT / 'inputs'
    with (inputs / 'pbd430a_weights.npz').open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != WEIGHTS_SHA256:
            raise ValueError('The model archive differs from the pinned HE checkpoint')
    tokenizer = Tokenizer.from_file(str(inputs / 'tokenizer.json'))
    corpus = (ROOT.parent / 'radeon' / 'tinyshakespeare.txt').read_bytes()
    calibration_ids = tokenizer.encode(corpus.decode()[:60000]).ids[:8192]
    model, config = load('pbd430a', str(inputs))
    model.eval()
    time_mix = model.blocks[0].tm
    original = time_mix.win
    matrix = original.weight.double().numpy()
    calibration = mixed_embeddings(model, calibration_ids)
    center = calibration.mean(axis=0)
    centered = calibration - center
    bias = matrix @ center
    count = 6
    references = []
    for prompt in PROMPTS:
        prefix = tokenizer.encode(prompt).ids
        predictions = next_tokens(model, config, prefix, count)
        references.append((prompt, prefix, predictions))
    held_out = np.concatenate([mixed_embeddings(model, prefix + tokens[:-1]) for _, prefix, tokens in references])
    expected = held_out @ matrix.T
    centered_output = centered @ matrix.T
    variants = []
    selected = None
    for space, vectors in (('input', centered), ('output', centered_output)):
        eigenvalues, components = np.linalg.eigh(vectors.T @ vectors)
        for rank in (256, 512):
            basis = components[:, -rank:]
            if space == 'input':
                encoder, decoder = basis.T, matrix @ basis
            else:
                encoder, decoder = basis.T @ matrix, basis
            projection = ProjectedWin(encoder, decoder, center, bias)
            time_mix.win = projection
            approximate = projection(torch.tensor(held_out, dtype=torch.float32)).double().numpy()
            error = np.linalg.norm(approximate - expected, axis=-1) / np.linalg.norm(expected, axis=-1)
            cases = []
            for prompt, prefix, tokens in references:
                predicts = next_tokens(model, config, prefix, count, forced=tokens)
                cases.append({
                    'prompt': prompt,
                    'predictions': predicts,
                    'matches': sum(left == right for left, right in zip(tokens, predicts)),
                })
            variant = {
                'pca_space': space, 'rank': rank, 'calibration_variance_retained': float(
                    eigenvalues[-rank:].sum() / eigenvalues.sum()),
                'held_out_relative_activation_error_median': float(np.median(error)),
                'held_out_relative_activation_error_max': float(error.max()),
                'greedy_matches': sum(case['matches'] for case in cases),
                'greedy_total': count * len(PROMPTS),
                'cases': cases,
            }
            variants.append(variant)
            criterion = (rank, np.median(error))
            if variant['greedy_matches'] == variant['greedy_total'] and (selected is None or criterion < selected[0]):
                selected = (criterion, variant, encoder, decoder)
            print(f"{space} rank {rank}: {variant['greedy_matches']}/{variant['greedy_total']} greedy matches, "
                  f"median relative activation error {np.median(error):.3%}", flush=True)
    time_mix.win = original
    report = {
        'checkpoint_sha256': WEIGHTS_SHA256,
        'projection': 'blocks.0.tm.win',
        'calibration_corpus_sha256': hashlib.sha256(corpus).hexdigest(),
        'calibration_tokens': len(calibration_ids),
        'held_out_activations': len(held_out),
        'evaluation': 'Greedy next-token comparisons using identical reference histories',
        'reference': [{'prompt': prompt, 'tokens': tokens, 'continuation': tokenizer.decode(tokens)}
                      for prompt, _, tokens in references],
        'variants': variants,
    }
    if selected is not None:
        _, variant, encoder, decoder = selected
        report['selected'] = {field: variant[field] for field in ('pca_space', 'rank')}
        if args.fixture:
            encoded = (held_out - center) @ encoder.T
            projected = encoded @ decoder.T + bias
            args.fixture.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.fixture.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                stream.write(struct.pack('<4sIII', b'RCK2', decoder.shape[0], len(held_out), decoder.shape[1]))
                for values in (decoder, bias, encoded, projected):
                    stream.write(np.asarray(values, dtype='<f8').tobytes())
            temporary.replace(args.fixture)
            report['packed_fixture_sha256'] = hashlib.sha256(args.fixture.read_bytes()).hexdigest()
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
