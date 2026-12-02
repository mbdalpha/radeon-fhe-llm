"""Fold a calibrated per-channel quadratic into the last GPT-2 MLP."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
from perseus.examples.gpt2.run_generate import greedy_reference
from perseus.examples.gpt2.weights import LNF, WPE, WTE, RawStore, block_names

LAYER = 11
PROMPTS = ([464, 3139, 286, 4881, 318], [5211, 345, 892])


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fold(source, coefficients):
    a, b, c = coefficients.T
    names = block_names(LAYER)
    up, up_bias, down, down_bias = (source.tensor(names[key]) for key in ('up_w', 'up_b', 'down_w', 'down_b'))
    scale = np.sqrt(np.abs(a))
    gain = np.sign(a)
    shift = (b / (gain * scale) - 1) / 2
    return {
        names['up_w']: up * scale[:, None],
        names['up_b']: up_bias * scale + shift,
        names['down_w']: down * gain,
        names['down_b']: down_bias + (c - gain * (shift**2 + shift)) @ down.T,
    }


def write_weights(source, output, replacements):
    with ZipFile(source) as source_file, ZipFile(output, 'w', compression=ZIP_STORED) as target:
        manifest, = (name for name in source_file.namelist() if name.endswith('manifest.json'))
        tensors = {entry['name']: entry for entry in json.loads(source_file.read(manifest))['tensors']}
        by_path = {}
        for name, value in replacements.items():
            info = tensors[name]
            assert list(value.shape) == info['shape'] and np.isfinite(value).all(), name
            by_path[info['path']] = np.asarray(value, dtype=info['dtype']).tobytes()
        for name in source_file.namelist():
            member = ZipInfo(name)
            if name in by_path:
                target.writestr(member, by_path[name])
            else:
                with source_file.open(name) as original, target.open(member, 'w') as destination:
                    shutil.copyfileobj(original, destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('weights', 'coefficients', 'configs', 'out'):
        p.add_argument('--' + key, required=True, type=Path)
    args = p.parse_args()
    coeff = np.load(args.coefficients, allow_pickle=False)
    if not isinstance(coeff, np.ndarray) or coeff.shape != (3072, 3) or coeff.dtype.kind != 'f':
        raise ValueError('expected a floating-point NumPy array with 3072 channels and three columns')
    if np.any(coeff[:, 0] == 0) or not np.isfinite(coeff).all():
        raise ValueError('expected finite coefficients and a nonzero quadratic term in each channel')
    coeff = coeff.astype(np.float64)
    weights = args.out / 'weights.bin.zip'
    if weights.resolve() == args.weights.resolve():
        raise ValueError('the export must use a different weights file')
    args.out.mkdir(parents=True, exist_ok=True)
    source = RawStore(str(args.weights))
    write_weights(args.weights, weights, fold(source, coeff))
    cfg = json.loads(args.configs.read_text())
    cfg['softgelu'][f'transformer.h.{LAYER}.mlp.act'] = {'method': 'monic'}
    cfg_path = args.out / 'configs.json'
    cfg_path.write_text(json.dumps(cfg, indent=2) + '\n')
    a, b, c = coeff.T
    original = {LAYER: lambda x: (a * x + b) * x + c}
    monic = {LAYER: lambda u: u * u + u}
    candidate = RawStore(str(weights))
    cases = []
    for prompt in PROMPTS:
        reference, observed = [], []
        expected = greedy_reference(source, prompt, 4, mlp_activations=original, capture_logits=reference.append)
        actual = greedy_reference(candidate, prompt, 4, mlp_activations=monic, capture_logits=observed.append)
        error = float(max(np.max(np.abs(x - y)) for x, y in zip(reference, observed, strict=True)))
        if actual != expected or not np.isfinite(error) or error >= 1e-3:
            raise RuntimeError(f'export changed exact generation, {expected=} {actual=} {error=}')
        cases.append({'prompt_ids': prompt, 'generated_ids': actual, 'max_logit_error': error})
    np.savez(args.out / 'head.npz', gain=source.tensor(LNF + '.weight'), bias=source.tensor(LNF + '.bias'))
    oracle = args.out / 'oracle'
    oracle.mkdir(exist_ok=True)
    prefix = PROMPTS[0]
    ids = list(prefix) + greedy_reference(candidate, prefix, 16-len(prefix), mlp_activations=monic)
    results = []
    greedy_reference(candidate, ids, 1, mlp_activations=monic, capture_logits=results.append)
    inputs = source.tensor(WTE)[ids] + source.tensor(WPE)[:len(ids)]
    (oracle / 'all_blocks_L00_T16.json').write_text(json.dumps({'inp': inputs.tolist()}, allow_nan=False))
    (oracle / 'all_blocks_lm_head_steps_T16.json').write_text(json.dumps(
        {'steps': [{'logits': row} for row in results[0].tolist()]}, allow_nan=False))
    result = {'layer': LAYER, 'weights_sha256': digest(weights), 'configs_sha256': digest(cfg_path),
              'coefficients_sha256': digest(args.coefficients), 'reference': cases}
    (args.out / 'export.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
