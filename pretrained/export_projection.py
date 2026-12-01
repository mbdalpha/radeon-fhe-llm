"""Export real input activations and weights from the pretrained FHE-SSM."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
WEIGHTS_SHA256 = '3ec3f1d8b9b71e7eee38055a7621213991c6417a89576f1c02590963293e784b'
PROMPTS = ('The most important thing to know about rivers is that',
           'The village was quiet after the storm.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'work' / 'pbd430a-win.bin')
    parser.add_argument('--time-mix', type=Path, help='also export consecutive first-block time-mix steps')
    args = parser.parse_args()
    root = ROOT / 'inputs'
    config = json.loads((root / 'pbd430a_config.json').read_text())
    weights = root / 'pbd430a_weights.npz'
    with weights.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != WEIGHTS_SHA256:
            raise ValueError('The model archive differs from the pinned HE checkpoint')
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    layer = 'blocks.0.tm.'
    with np.load(weights, allow_pickle=False) as archive:
        embedding = archive['emb.weight']
        gain = archive[layer + 'g1'].astype(np.float64)
        mix = archive[layer + 'mix'].astype(np.float64)
        matrix = archive[layer + 'win.weight'].astype(np.float64)
        if args.time_mix:
            other = {name: archive[layer + name].astype(np.float64)
                     for name in ('wout.weight', 'a_raw', 'c', 'dd', 'p0', 'p1', 'p2')}
    if gain.shape != (config['d_model'],) or mix.shape != gain.shape or matrix.shape != (len(gain), len(gain)):
        raise ValueError('Unexpected dimensions for first time-mix projection')

    cases = []
    inputs, outputs = [], []
    normalized_rows, state_rows, branch_rows = [], [], []
    if args.time_mix:
        decay = config['a_min'] + (config['a_max'] - config['a_min']) / (1 + np.exp(-other['a_raw']))
    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt).ids[:3]
        if len(ids) != 3:
            raise ValueError('The test prompts must cover at least three tokens')
        previous = np.zeros_like(gain)
        carry = np.zeros_like(gain)
        for position, token in enumerate(ids):
            value = embedding[token].astype(np.float64)
            normalized = value / np.sqrt(np.mean(value**2) + 1e-5) * gain
            mixed = mix * normalized + (1 - mix) * previous
            previous = normalized
            inputs.append(mixed)
            projected = matrix @ mixed
            outputs.append(projected)
            if args.time_mix:
                carry = decay * carry + (1 - decay) * projected
                z = other['c'] * carry + other['dd'] * projected
                gate = z * (other['p0'] + z * (other['p1'] + z * other['p2']))
                normalized_rows.append(normalized)
                state_rows.append(carry)
                branch_rows.append(config['alpha_res'] * (other['wout.weight'] @ gate))
            cases.append({'prompt': prompt, 'position': position, 'token_id': token})

    def write_arrays(stream):
        stream.write(struct.pack('<4sII', b'RCK1', len(gain), len(cases)))
        for values in (matrix, inputs, outputs):
            stream.write(np.asarray(values, dtype='<f8').tobytes())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        write_arrays(stream)
    tmp.replace(args.out)
    args.out.with_suffix('.json').write_text(json.dumps({
        'model': 'xelananv/fhe-ssm-pbd430a', 'revision': '1ebf0ef3259fdd570c6e582b03dc2e64e1891c2c',
        'checkpoint_sha256': WEIGHTS_SHA256, 'operation': layer + 'win.weight',
        'channels': len(gain), 'prompts': cases,
    }, indent=2) + '\n')
    print(f'Exported {matrix.shape} public weights and {len(cases)} real activation vectors to {args.out}')

    if args.time_mix:
        args.time_mix.parent.mkdir(parents=True, exist_ok=True)
        with args.time_mix.open('wb') as stream:
            stream.write(struct.pack('<4sIII', b'RCS1', len(gain), len(PROMPTS), 3))
            for value in (matrix, config['alpha_res'] * other['wout.weight'], mix, decay, other['c'], other['dd'],
                          other['p0'], other['p1'], other['p2'], normalized_rows, state_rows, branch_rows):
                stream.write(np.asarray(value, dtype='<f8').tobytes())
        print(f'Exported two real projections and {len(cases)} recurrent steps to {args.time_mix}')


if __name__ == '__main__':
    main()
