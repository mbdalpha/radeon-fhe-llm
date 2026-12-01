"""Probe hidden-state distillation into the plaintext client head."""

import argparse
import hashlib
import json
import sys

import numpy as np
from tokenizers import Tokenizer

from export_block import CM_FIELDS, ROOT, TM_FIELDS, WEIGHTS_SHA256, channel_mix, normalize, time_mix


def score(rows, head, labels, teacher):
    nll, agreement, correct = 0.0, 0, 0
    for start in range(0, len(rows), 64):
        logits = rows[start:start + 64] @ head.T
        predictions = logits.argmax(axis=1)
        truth = labels[start:start + len(logits)]
        peaks = logits.max(axis=1)
        log_partition = peaks + np.log(np.exp(logits - peaks[:, None]).sum(axis=1))
        nll += float((log_partition - logits[np.arange(len(logits)), truth]).sum(dtype=np.float64))
        agreement += int(np.count_nonzero(predictions == teacher[start:start + len(logits)]))
        correct += int(np.count_nonzero(predictions == truth))
    return {'greedy_matches': agreement, 'gold_top1': correct, 'perplexity': float(np.exp(nll / len(rows)))}


def bridge(train, targets, held_out, ridge):
    train, targets, held_out = (np.asarray(rows, dtype=np.float64) for rows in (train, targets, held_out))
    center, offset = train.mean(axis=0), targets.mean(axis=0)
    x, y = train - center, targets - offset
    gram = x.T @ x
    diagonal = np.diag_indices_from(gram)
    gram[diagonal] += ridge * np.mean(gram[diagonal])
    mapping = np.linalg.solve(gram, x.T @ y)
    return ((held_out - center) @ mapping + offset).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=int, default=2048)
    parser.add_argument('--held-out', type=int, default=512)
    args = parser.parse_args()
    if args.train < 1 or args.held_out < 1:
        parser.error('--train and --held-out must be positive')
    root = ROOT / 'inputs'
    config = json.loads((root / 'pbd430a_config.json').read_text())
    checkpoint = root / 'pbd430a_weights.npz'
    with checkpoint.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != WEIGHTS_SHA256:
            raise ValueError('The model archive differs from the pinned HE checkpoint')
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    corpus = (ROOT.parent / 'radeon' / 'tinyshakespeare.txt').read_text()
    warmup = 32
    train = tokenizer.encode(corpus[:120000]).ids[:warmup + args.train]
    test = tokenizer.encode(corpus[-35000:]).ids[:warmup + args.held_out + 1]
    labels = np.asarray(test[warmup + 1:])
    train_ids, test_ids = train, test[:-1]
    if len(labels) != args.held_out or len(train) != warmup + args.train:
        parser.error('requested positions exceed the corpus segments')
    depths = (8, 12, 16, 20, config['n_layer'])
    references = {}
    with np.load(checkpoint, allow_pickle=False) as archive:
        embedding = archive['emb.weight']
        inputs = [embedding[ids].astype(np.float32) for ids in (train_ids, test_ids)]
        gain = archive['g_out'].astype(np.float32)
        head = archive['head.weight'].astype(np.float32)
        for layer in range(config['n_layer']):
            prefix = f'blocks.{layer}.'
            tm = {name: archive[prefix + 'tm.' + name].astype(np.float32) for name in TM_FIELDS}
            cm = {name: archive[prefix + 'cm.' + name].astype(np.float32) for name in CM_FIELDS}
            tm['a_raw'] = config['a_min'] + (config['a_max'] - config['a_min']) / (1 + np.exp(-tm['a_raw']))
            tm['wout.weight'] *= config['alpha_res']
            next_inputs = []
            for rows in inputs:
                _, _, residual = time_mix(rows, tm)
                next_inputs.append(residual + channel_mix(normalize(residual, cm['g2']), cm))
            inputs = next_inputs
            if layer + 1 in depths:
                references[layer + 1] = [rows[warmup:] for rows in inputs]
                print(f'Collected layer {layer + 1}', file=sys.stderr, flush=True)
    target_train, target_test = (normalize(rows, gain) for rows in references[depths[-1]])
    greedy = np.concatenate([(target_test[i:i + 64] @ head.T).argmax(axis=1) for i in range(0, len(target_test), 64)])
    result = {'train_positions': len(target_train), 'held_out_positions': len(target_test),
              'teacher': score(target_test, head, labels, greedy), 'head_probes': []}
    for depth in depths[:-1]:
        train_rows, test_rows = references[depth]
        baseline = normalize(test_rows, gain)
        distilled = bridge(normalize(train_rows, np.ones_like(gain)), target_train,
                           normalize(test_rows, np.ones_like(gain)), ridge=0.1)
        result['head_probes'].append({'blocks': depth, 'unchanged_head': score(baseline, head, labels, greedy),
                                      'distilled_head': score(distilled, head, labels, greedy)})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
