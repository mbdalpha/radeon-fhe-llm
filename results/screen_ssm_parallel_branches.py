"""Screen parallel branches in the tuned FHE-SSM on matched WikiText windows."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from export_block import CM_FIELDS, TM_FIELDS, channel_mix, normalize, time_mix


CONTEXT = 96
WARMUP = 16
FIT_WINDOWS = 8
RANK_WINDOWS = 4
VALIDATION_WINDOWS = 12
TEST_WINDOWS = 20
MAX_PERPLEXITY_RATIO = 1.05
MIN_TEACHER_AGREEMENT = 0.90


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def windows(path, tokenizer, count, exclude_first_test=False):
    text = '\n'.join(pq.read_table(path, columns=['text'])['text'].to_pylist())
    ids = np.asarray(tokenizer.encode(text, add_special_tokens=False).ids, dtype=np.int32)
    if len(ids) < count * (CONTEXT + 1):
        raise ValueError(f'{path.name} has too few tokens for disjoint windows')
    last_start = len(ids) - CONTEXT - 1
    starts = np.linspace(0, last_start, count, dtype=np.int64)
    if exclude_first_test:
        excluded = np.linspace(0, last_start, TEST_WINDOWS, dtype=np.int64)
        boundaries = np.linspace(0, last_start, 3 * TEST_WINDOWS - 2, dtype=np.int64)
        available = boundaries[np.min(np.abs(boundaries[:, None] - excluded), axis=1) > CONTEXT]
        if len(available) < count:
            raise ValueError('not enough windows disjoint from the initial test')
        starts = available[np.linspace(0, len(available)-1, count, dtype=np.int64)]
    tokens = ids[starts[:, None] + np.arange(CONTEXT + 1)]
    return tokens[:, :-1], tokens[:, 1:], starts.tolist()


def block(archive, config, layer):
    prefix = f'blocks.{layer}.'
    tm = {name: archive[prefix + 'tm.' + name].astype(np.float32, copy=False) for name in TM_FIELDS}
    cm = {name: archive[prefix + 'cm.' + name].astype(np.float32, copy=False) for name in CM_FIELDS}
    tm['a_raw'] = config['a_min'] + (config['a_max'] - config['a_min']) / (1 + np.exp(-tm['a_raw']))
    tm['wout.weight'] = tm['wout.weight'] * config['alpha_res']
    return tm, cm


def time_gate_features(rows, tm):
    batch, length, width = rows.shape
    unit = normalize(rows, tm['g1'])
    previous = np.concatenate((np.zeros_like(unit[:, :1]), unit[:, :-1]), axis=1)
    mixed = (unit * tm['mix'] + previous * (1 - tm['mix'])).reshape(-1, width)
    projection = (mixed @ tm['win.weight'].T).reshape(batch, length, width)
    carry = np.zeros_like(projection[:, 0])
    signals = np.empty_like(projection)
    for step in range(length):
        value = projection[:, step]
        carry = tm['a_raw'] * carry + (1 - tm['a_raw']) * value
        signals[:, step] = tm['c'] * carry + tm['dd'] * value
    gate = signals * (tm['p0'] + signals * (tm['p1'] + signals * tm['p2']))
    return gate


def time_residual(rows, tm):
    gate = time_gate_features(rows, tm)
    return rows + (gate.reshape(-1, rows.shape[-1]) @ tm['wout.weight'].T).reshape(rows.shape)


def channel_output(unit, cm):
    return channel_mix(unit.reshape(-1, unit.shape[-1]) * cm['g2'], cm).reshape(unit.shape)


def rms(array):
    return math.sqrt(float(np.mean(np.square(array, dtype=np.float64))))


def fit_maps(inputs, targets):
    x = inputs.reshape(-1, inputs.shape[-1]).astype(np.float64)
    y = targets.reshape(x.shape).astype(np.float64)
    energy = np.mean(x*x, axis=0)
    diagonal = ((x*y).mean(axis=0) + 0.1*energy.mean()) / (energy + 0.1*energy.mean())
    gram = x.T @ x
    diagonal_indices = np.diag_indices_from(gram)
    gram[diagonal_indices] += 0.1 * np.mean(gram[diagonal_indices])
    ridge = np.linalg.solve(gram, x.T @ (y - x)) + np.eye(x.shape[-1])
    return {'direct': None, 'diagonal': diagonal.astype(np.float32), 'ridge': ridge.astype(np.float32)}


def mapped(unit, mapping):
    if mapping is None:
        return unit
    if mapping.ndim == 1:
        return unit * mapping
    return (unit.reshape(-1, unit.shape[-1]) @ mapping).reshape(unit.shape)


def calibrate(rows, layers, fit_windows):
    maps, errors = [], []
    for index, (tm, cm) in enumerate(layers):
        residual = time_residual(rows, tm)
        x, y = normalize(rows, 1), normalize(residual, 1)
        if index == 0:
            np.testing.assert_allclose(residual[0], time_mix(rows[0], tm)[-1], atol=2e-6, rtol=2e-5)
        mapping = fit_maps(x[:fit_windows, WARMUP:], y[:fit_windows, WARMUP:])
        real = channel_output(y, cm)
        rank_target = real[fit_windows:, WARMUP:]
        rank_base = residual[fit_windows:, WARMUP:] + rank_target
        rank_inputs = x[fit_windows:, WARMUP:]
        errors.append({name: rms(channel_output(mapped(rank_inputs, value), cm)-rank_target) / rms(rank_base)
                       for name, value in mapping.items()})
        maps.append(mapping)
        rows = residual + real
        print(f'calibrated {index + 1}/{len(layers)}', file=sys.stderr, flush=True)
    return maps, errors


def ranking(errors, method):
    return sorted(range(len(errors)), key=lambda index: (errors[index][method], index))


def evaluate(rows, labels, layers, mode, selected, maps, head, gain, teacher=None):
    with np.errstate(over='ignore', invalid='ignore'):
        for index, (tm, cm) in enumerate(layers):
            h = time_residual(rows, tm)
            channel = mapped(normalize(rows, 1), maps[index][mode]) if index in selected else normalize(h, 1)
            rows = h + channel_output(channel, cm)
            if not np.isfinite(rows).all():
                return {'first_nonfinite_block': index}, None
    final = normalize(rows[:, WARMUP:], gain).reshape(-1, rows.shape[-1])
    labels = labels[:, WARMUP:].reshape(-1)
    guesses, loss = [], 0.0
    for start in range(0, len(final), 64):
        logits = final[start:start+64] @ head.T
        if not np.isfinite(logits).all():
            return {'nonfinite_logits': True}, None
        top = logits.max(axis=1)
        logsum = top + np.log(np.exp(logits - top[:, None]).sum(axis=1))
        correct = labels[start:start+len(logits)]
        loss += float(np.sum(logsum - logits[np.arange(len(logits)), correct], dtype=np.float64))
        guesses.append(logits.argmax(axis=1))
    predictions = np.concatenate(guesses)
    info = {'scored_tokens': len(labels), 'nll': loss/len(labels), 'perplexity': math.exp(loss/len(labels)),
            'gold_top1_count': int(np.count_nonzero(predictions == labels))}
    if teacher is not None:
        info['teacher_top1_matches'] = int(np.count_nonzero(predictions == teacher))
        info['teacher_top1_agreement'] = info['teacher_top1_matches']/len(labels)
    return info, predictions


def decision(metrics, baseline):
    return ('perplexity' in metrics and metrics['perplexity'] <= MAX_PERPLEXITY_RATIO * baseline['perplexity']
            and metrics['teacher_top1_agreement'] >= MIN_TEACHER_AGREEMENT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'tokenizer', 'train', 'validation', 'test', 'out', 'maps'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--more-calibration', action='store_true')
    args = parser.parse_args()
    weights = args.checkpoint/'pbd430a_weights.npz'
    fingerprint = sha256(weights)
    expected = json.loads((args.checkpoint/'metrics.json').read_text())['weights_sha256']
    if fingerprint != expected:
        raise ValueError('checkpoint archive digest differs from its training report')
    config = json.loads((args.checkpoint/'pbd430a_config.json').read_text())
    if config['n_layer'] != 24 or config['nonlin'] != 'poly':
        raise ValueError('expected a 24-layer sequential polynomial checkpoint')
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    paths = {'train': args.train, 'validation': args.validation, 'test': args.test}
    fit_windows = 64 if args.more_calibration else FIT_WINDOWS
    rank_windows = 16 if args.more_calibration else RANK_WINDOWS
    counts = {'train': fit_windows+rank_windows, 'validation': VALIDATION_WINDOWS,
              'test': 32 if args.more_calibration else TEST_WINDOWS}
    datasets = {name: windows(path, tokenizer, counts[name], args.more_calibration and name == 'test')
                for name, path in paths.items()}
    with np.load(weights, allow_pickle=False) as archive:
        model = [block(archive, config, index) for index in range(config['n_layer'])]
        embedding, head, gain = (archive[name].astype(np.float32, copy=False)
                                 for name in ('emb.weight', 'head.weight', 'g_out'))
    np.testing.assert_array_equal(embedding, head)
    maps, errors = calibrate(embedding[datasets['train'][0]], model, fit_windows)
    validation, labels, _ = datasets['validation']
    baseline, teacher = evaluate(embedding[validation], labels, model, None, set(), maps, head, gain)
    print(json.dumps({'validation_baseline': baseline}), flush=True)
    trials = []
    candidates = (('diagonal', 10), ('ridge', 6), ('ridge', 8), ('ridge', 10),
                  ('ridge', 12), ('ridge', 16)) if args.more_calibration else (
                      ('direct', 24), ('direct', 6), ('diagonal', 6), ('diagonal', 12),
                      ('ridge', 3), ('ridge', 6), ('ridge', 12), ('ridge', 24))
    for method, count in candidates:
        selected = sorted(ranking(errors, method)[:count])
        metrics, _ = evaluate(embedding[validation], labels, model, method, selected, maps, head, gain, teacher)
        trial = {'method': method, 'parallel_blocks': selected, 'validation': metrics,
                 'meets_validation_gate': decision(metrics, baseline)}
        trials.append(trial)
        print(json.dumps(trial, allow_nan=False), flush=True)
    passing = [trial for trial in trials if trial['meets_validation_gate']]
    margin = [trial for trial in passing if trial['validation']['teacher_top1_agreement'] >= 0.93
              and trial['validation']['perplexity'] <= 1.04 * baseline['perplexity']]
    eligible = (margin or passing) if args.more_calibration else passing
    if eligible:
        best = min(eligible, key=lambda x: (-len(x['parallel_blocks']), x['validation']['nll']))
    else:
        best = min((trial for trial in trials if 'nll' in trial['validation']), key=lambda x: x['validation']['nll'])
    test, labels, _ = datasets['test']
    test_base, test_teacher = evaluate(embedding[test], labels, model, None, set(), maps, head, gain)
    test_candidate, _ = evaluate(embedding[test], labels, model, best['method'], best['parallel_blocks'], maps,
                                 head, gain, test_teacher)
    test_trials = [{**best, 'test': test_candidate}]
    promote = best['meets_validation_gate'] and decision(test_candidate, test_base)
    if args.more_calibration and not promote and len(best['parallel_blocks']) > 6:
        fallback, = [trial for trial in trials if trial['method'] == 'ridge' and len(trial['parallel_blocks']) == 6]
        fallback_metrics, _ = evaluate(embedding[test], labels, model, fallback['method'], fallback['parallel_blocks'],
                                       maps, head, gain, test_teacher)
        test_trials.append({**fallback, 'test': fallback_metrics})
        if fallback['meets_validation_gate'] and decision(fallback_metrics, test_base):
            best, test_candidate, promote = fallback, fallback_metrics, True
    if promote:
        payload = {f'block_{i}': maps[i][best['method']] for i in best['parallel_blocks']
                   if maps[i][best['method']] is not None}
        np.savez(args.maps, **payload)
    report = {
        'checkpoint_sha256': fingerprint, 'tokenizer_sha256': sha256(args.tokenizer),
        'dataset': 'Salesforce/wikitext wikitext-2-raw-v1 b08601e04326c79dfdd32d625aee71d232d685c3',
        'splits': {name: {'sha256': sha256(path), 'windows': counts[name], 'starts': datasets[name][2]}
                   for name, path in paths.items()},
        'context_tokens': CONTEXT, 'unscored_context_tokens': WARMUP, 'calibration_fit_windows': fit_windows,
        'calibration_ranking_windows': rank_windows, 'train_ranking_relative_rms': errors,
        'gate': {'max_perplexity_ratio': MAX_PERPLEXITY_RATIO, 'min_teacher_top1_agreement': MIN_TEACHER_AGREEMENT},
        'validation_baseline': baseline, 'validation_trials': trials,
        'test_baseline': test_base, 'test_trial': {**best, 'test': test_candidate}, 'test_trials': test_trials,
        'promote_to_encrypted': promote,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'test_baseline': test_base, 'test_trial': report['test_trial'], 'promote_to_encrypted': promote}),
          flush=True)


if __name__ == '__main__':
    main()
