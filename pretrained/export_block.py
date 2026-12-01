"""Export trained CKKS block weights and separate reference fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from tokenizers import Tokenizer

from export_projection import PROMPTS, ROOT, WEIGHTS_SHA256


EPSILON = 1e-5
TM_FIELDS = ('win.weight', 'wout.weight', 'g1', 'mix', 'a_raw', 'c', 'dd', 'p0', 'p1', 'p2')
CM_FIELDS = ('wk.weight', 'wr.weight', 'wv.weight', 'g2', 'q0', 'q1', 'q2', 'q3', 'r0', 'r1', 'r2')


def mean_square(rows):
    return np.mean(rows * rows, axis=-1, keepdims=True)


def normalize(x, gain):
    return gain * x / np.sqrt(mean_square(x) + EPSILON)


def time_mix(inputs, tm):
    normalized = normalize(inputs, tm['g1'])
    previous = np.concatenate((np.zeros_like(normalized[:1]), normalized[:-1]))
    x = (normalized * tm['mix'] + previous * (1 - tm['mix'])) @ tm['win.weight'].T
    states = np.empty_like(x)
    carry = np.zeros_like(x[0])
    for i, current in enumerate(x):
        carry = tm['a_raw'] * carry + (1 - tm['a_raw']) * current
        states[i] = carry
    z = tm['c'] * states + tm['dd'] * x
    g = z * (tm['p0'] + z * (tm['p1'] + z * tm['p2']))
    return normalized, states, inputs + g @ tm['wout.weight'].T


def channel_mix(normalized, cm):
    k = normalized @ cm['wk.weight'].T
    r = normalized @ cm['wr.weight'].T
    act = cm['q0'] + k * (cm['q1'] + k * (cm['q2'] + k * cm['q3']))
    gate = cm['r0'] + r * (cm['r1'] + r * cm['r2'])
    return (act * gate) @ cm['wv.weight'].T


def greedy_reference(hidden, gain, head, tokenizer):
    logits = normalize(hidden, gain) @ head.T
    order = np.argsort(logits, axis=-1, kind='stable')[:, -2:]
    return [
        {'token_id': int(top), 'token': tokenizer.decode([int(top)]),
         'logit_margin': float(row[top] - row[runner_up])}
        for row, (runner_up, top) in zip(logits, order)
    ]


def fit_inverse_sqrt(rows):
    variances = mean_square(rows).ravel()
    lower = float(variances.min() * 0.9)
    upper = float(variances.max() * 1.1 + EPSILON)
    grid = np.linspace(-1, 1, 8193)

    def true_inverse(x):
        return 1 / np.sqrt((x + 1) * (upper - lower) / 2 + lower)

    for degree in (3, 7, 15, 31):
        coefficients = np.polynomial.chebyshev.chebinterpolate(true_inverse, degree)
        actual = np.polynomial.chebyshev.chebval(grid, coefficients)
        relative = np.max(np.abs(actual / true_inverse(grid) - 1))
        if relative < 5e-5:
            return (lower, upper), coefficients, float(relative)
    raise ValueError(f'No polynomial passed the calibration interval [{lower}, {upper}]')


def write_array(stream, values):
    stream.write(np.asarray(values, dtype='<f8').tobytes())


def write_head(path, gain, weights):
    vocabulary, width = weights.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        stream.write(struct.pack('<4sII', b'RCH1', width, vocabulary))
        for array in (gain, weights):
            stream.write(np.asarray(array, dtype='<f4').tobytes())
    temporary.replace(path)


def write_block(path, config, tm, cm, norms, tag, sequences, steps, examples=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        stream.write(struct.pack('<4sIIII', tag, config['d_model'], config['d_ffn'], sequences, steps))
        for interval, coefficients, _ in norms:
            stream.write(struct.pack('<I', len(coefficients)))
            write_array(stream, interval)
            write_array(stream, coefficients)
        for table, names in ((tm, TM_FIELDS), (cm, CM_FIELDS)):
            for name in names:
                write_array(stream, table[name])
        for sample in zip(*examples):
            write_array(stream, sample)
    temporary.replace(path)


def write_fixture(path, config, tm, cm, norms, batches, metadata):
    examples = [np.concatenate(rows) for rows in zip(*batches)]
    steps = len(batches[0][0])
    write_block(path, config, tm, cm, norms, b'RCB1', len(batches), steps, examples)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    path.with_suffix('.json').write_text(json.dumps({
        **metadata, 'fixture_sha256': digest,
        'norms': [{'site': site, 'mean_square_plus_epsilon_interval': interval,
                   'degree': len(coefficients) - 1, 'max_calibration_grid_relative_error': max_error,
                   'held_out_mean_square_plus_epsilon': (mean_square(rows).ravel() + EPSILON).tolist()}
                  for site, (interval, coefficients, max_error), rows
                  in zip(('time_mix', 'channel_mix'), norms, (examples[0], examples[3]))],
    }, indent=2, allow_nan=False) + '\n')
    print(f"Exported block {metadata['block_index']} and {len(batches) * steps} held-out states to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'work' / 'pbd430a-block.bin')
    parser.add_argument('--layers', type=int, default=1, help='export this many leading, consecutive blocks')
    parser.add_argument('--model-dir', type=Path, help='also write weights-only blocks to this directory')
    parser.add_argument('--head-out', type=Path, help='write the client readout; use --layers 0 for just the readout')
    parser.add_argument('--candidate', type=Path, help='fine-tuning output directory with weights, config, and metrics')
    args = parser.parse_args()
    if args.model_dir is not None and args.model_dir.resolve() == args.out.parent.resolve():
        parser.error('--model-dir and --out must use different directories')
    root = ROOT / 'inputs'
    checkpoint = args.candidate or root
    expected_digest = WEIGHTS_SHA256
    if args.candidate is not None:
        expected_digest = json.loads((checkpoint / 'metrics.json').read_text())['weights_sha256']
    config = json.loads((checkpoint / 'pbd430a_config.json').read_text())
    if not 0 <= args.layers <= config['n_layer'] or (args.layers == 0 and args.head_out is None):
        parser.error(f"--layers must be between 1 and {config['n_layer']}, or 0 with --head-out")
    weights = checkpoint / 'pbd430a_weights.npz'
    with weights.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected_digest:
            raise ValueError('The model archive differs from the expected checkpoint SHA-256')
    if args.head_out is not None:
        with np.load(weights, allow_pickle=False) as archive:
            head = archive['head.weight']
            if not np.array_equal(head, archive['emb.weight']):
                raise ValueError('The client vocabulary matrix must be tied to the input embedding')
            write_head(args.head_out, archive['g_out'], head)
    if args.layers == 0:
        return
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    corpus = (ROOT.parent / 'radeon' / 'tinyshakespeare.txt').read_bytes()
    calibration_ids = tokenizer.encode(corpus.decode()[:6000]).ids[:1024]
    steps = 3
    tokens = [tokenizer.encode(prompt).ids[:steps] for prompt in PROMPTS]
    if any(len(ids) != steps for ids in tokens):
        raise ValueError('A held-out prompt does not cover all steps')
    metadata = {
        'checkpoint_sha256': expected_digest,
        'calibration_corpus_sha256': hashlib.sha256(corpus).hexdigest(),
        'calibration_tokens': len(calibration_ids),
        'cases': [dict(prompt=prompt, token_ids=ids) for prompt, ids in zip(PROMPTS, tokens)],
    }

    with np.load(weights, allow_pickle=False) as archive:
        embedding = archive['emb.weight']
        calibration = embedding[calibration_ids].astype(np.float64)
        sequences = [embedding[ids].astype(np.float64) for ids in tokens]
        for layer in range(args.layers):
            prefix = f'blocks.{layer}.'
            tm = {name: archive[prefix + 'tm.' + name].astype(np.float64) for name in TM_FIELDS}
            cm = {name: archive[prefix + 'cm.' + name].astype(np.float64) for name in CM_FIELDS}
            tm['a_raw'] = config['a_min'] + (config['a_max'] - config['a_min']) / (1 + np.exp(-tm['a_raw']))
            tm['wout.weight'] *= config['alpha_res']
            _, _, residual = time_mix(calibration, tm)
            norms = (fit_inverse_sqrt(calibration), fit_inverse_sqrt(residual))
            batches = []
            for x in sequences:
                normalized, state, h = time_mix(x, tm)
                channel_input = normalize(h, cm['g2'])
                y = h + channel_mix(channel_input, cm)
                batches.append((x, normalized, state, h, channel_input, y))
            path = args.out if layer == 0 else args.out.with_stem(f'{args.out.stem}-{layer:02d}')
            block_metadata = {**metadata, 'block_index': layer}
            if layer + 1 == config['n_layer']:
                final_hidden = np.concatenate([batch[-1] for batch in batches])
                block_metadata['greedy_reference'] = greedy_reference(
                    final_hidden, archive['g_out'], archive['head.weight'], tokenizer
                )
            write_fixture(path, config, tm, cm, norms, batches, block_metadata)
            if args.model_dir is not None:
                write_block(args.model_dir / path.name, config, tm, cm, norms, b'RCW1', 0, 0)
            if layer + 1 < args.layers:
                sequences = [batch[-1] for batch in batches]
                calibration = residual + channel_mix(normalize(residual, cm['g2']), cm)


if __name__ == '__main__':
    main()
