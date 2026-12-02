"""Compare affine channel calibration on teacher and adapted hidden states."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

import screen_ssm_parallel_branches as original
from export_ssm_parallel_branches import folded_projections


FIT_WINDOWS = 64
RANK_WINDOWS = 16
VALIDATION_WINDOWS = 32
TEST_WINDOWS = 64
VALIDATION_MAX_PERPLEXITY_RATIO = 1.04
VALIDATION_MIN_AGREEMENT = 0.92
TRIALS = (('teacher', 12), ('teacher', 16), ('teacher', 20), ('student', 12), ('student', 16))


def disjoint_windows(path, tokenizer, count, previous, seed):
    text = '\n'.join(pq.read_table(path, columns=['text'])['text'].to_pylist())
    tokens = np.asarray(tokenizer.encode(text, add_special_tokens=False).ids, dtype=np.int32)
    length = original.CONTEXT + 1
    cuts = np.linspace(0, len(tokens) - length + 1, count + 1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    starts = []
    for lower, upper in zip(cuts[:-1], cuts[1:], strict=True):
        eligible = np.arange(lower + length, upper - length)
        for used in previous:
            eligible = eligible[np.abs(eligible - used) >= length]
        if not len(eligible):
            raise ValueError(f'{path.name} has an interval with no disjoint window')
        starts.append(int(rng.choice(eligible)))
    assert all((b - a) >= length for a, b in zip(starts[:-1], starts[1:], strict=True))
    rows = tokens[np.asarray(starts)[:, None] + np.arange(length)]
    return rows[:, :-1], rows[:, 1:], starts


def fit_affine(unit, target):
    x = unit[:FIT_WINDOWS, original.WARMUP:].reshape(-1, unit.shape[-1]).astype(np.float64)
    y = target[:FIT_WINDOWS, original.WARMUP:].reshape(x.shape).astype(np.float64)
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x -= x_mean
    y -= y_mean
    gram = x.T @ x
    diagonal = np.diag_indices_from(gram)
    gram[diagonal] += 0.1 * np.mean(gram[diagonal])
    matrix = np.linalg.solve(gram, x.T @ (y - x)) + np.eye(x.shape[-1])
    return matrix, y_mean - x_mean @ matrix


def predict(unit, fit):
    matrix, bias = fit
    return original.mapped(unit, matrix.astype(unit.dtype)) + bias.astype(unit.dtype)


def channel_with_folded_bias(tm, cm, fit):
    return {key: value.astype(np.float32) for key, value in folded_projections(tm, cm, *fit)[1].items()}


def control_fit(rows, model):
    fits, errors = [], []
    for index, (tm, cm) in enumerate(model):
        residual = original.time_residual(rows, tm)
        unit = original.normalize(rows, 1)
        target = original.normalize(residual, 1)
        fit = fit_affine(unit, target)
        exact = original.channel_output(target, cm)
        rank_slice = (slice(FIT_WINDOWS, None), slice(original.WARMUP, None))
        rank_input = unit[rank_slice]
        estimated = original.channel_output(predict(rank_input, fit), cm)
        folded = original.channel_output(rank_input, channel_with_folded_bias(tm, cm, fit))
        np.testing.assert_allclose(folded, estimated, atol=1e-6, rtol=2e-4)
        errors.append(original.rms(estimated - exact[rank_slice]) / original.rms((residual + exact)[rank_slice]))
        fits.append(fit)
        rows = residual + exact
        print(f'teacher calibration {index+1}/{len(model)}', file=sys.stderr, flush=True)
    return fits, errors


def adapt_fit(rows, model, selected):
    fits = {}
    for index, (tm, cm) in enumerate(model):
        residual = original.time_residual(rows, tm)
        target = original.normalize(residual, 1)
        if index in selected:
            unit = original.normalize(rows, 1)
            fits[index] = fit_affine(unit, target)
            target = predict(unit, fits[index])
        rows = residual + original.channel_output(target, cm)
        if not np.isfinite(rows).all():
            raise ValueError(f'nonfinite student activations at block {index}')
    return fits


def rebuild_fit(rows, model, chosen):
    selected = set(chosen['parallel_blocks'])
    mode = chosen['name'].rsplit('_', 1)[0]
    if mode == 'student_affine':
        return adapt_fit(rows, model, selected)
    fits = {}
    for index, (tm, cm) in enumerate(model):
        residual = original.time_residual(rows, tm)
        target = original.normalize(residual, 1)
        if index in selected:
            fits[index] = fit_affine(original.normalize(rows, 1), target)
        rows = residual + original.channel_output(target, cm)
    return fits


def score_affine(rows, labels, model, fits, head, gain, teacher):
    applicable = [(tm, channel_with_folded_bias(tm, cm, fits[i]) if i in fits else cm)
                  for i, (tm, cm) in enumerate(model)]
    maps = [{'direct': None}] * len(model)
    return original.evaluate(rows, labels, applicable, 'direct', fits, maps, head, gain, teacher)[0]


def passes_validation(result, baseline):
    return (original.decision(result, baseline)
            and result['perplexity'] <= baseline['perplexity'] * VALIDATION_MAX_PERPLEXITY_RATIO
            and result['teacher_top1_agreement'] >= VALIDATION_MIN_AGREEMENT)


def sweep(train, model, score, baseline):
    fits, errors = control_fit(train, model)
    ranking = sorted(range(len(model)), key=lambda index: (errors[index], index))
    records = []
    for mode, count in TRIALS:
        selected = sorted(ranking[:count])
        candidate = {i: fits[i] for i in selected} if mode == 'teacher' else adapt_fit(train, model, selected)
        result = score(candidate)
        records.append({'name': f'{mode}_affine_{count}', 'method': 'affine', 'parallel_blocks': selected,
                        'validation': result, 'meets_validation_margin': passes_validation(result, baseline)})
        print(json.dumps(records[-1], allow_nan=False), flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'tokenizer', 'train', 'validation', 'test', 'previous', 'previous-maps', 'out', 'maps'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--validation-report', type=Path,
                        help='rebuild only the fit selected by a completed screen on these same inputs')
    args = parser.parse_args()
    archive_path = args.checkpoint/'pbd430a_weights.npz'
    previous = json.loads(args.previous.read_text())
    stock8 = previous['extended_quality_screen']
    fingerprint = original.sha256(archive_path)
    tokenizer_digest = original.sha256(args.tokenizer)
    if fingerprint != stock8['checkpoint_sha256'] or tokenizer_digest != stock8['tokenizer_sha256']:
        raise ValueError('baseline checkpoint or tokenizer does not match the previously verified model')
    if original.sha256(args.previous_maps) != previous['encrypted_recurrent_refresh_session']['adapter_sha256']:
        raise ValueError('the eight-block control maps differ from the encrypted experiment')
    config = json.loads((args.checkpoint/'pbd430a_config.json').read_text())
    if config['n_layer'] != 24 or config['nonlin'] != 'poly':
        raise ValueError('expected the trained twenty-four-block polynomial checkpoint')
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    paths = {'train': args.train, 'validation': args.validation, 'test': args.test}
    counts = {'train': FIT_WINDOWS+RANK_WINDOWS, 'validation': VALIDATION_WINDOWS, 'test': TEST_WINDOWS}
    seeds = {'train': 14620, 'validation': 14621, 'test': 14622}
    earlier = [previous['initial_quality_screen']['splits'], stock8['splits']]
    corpus_digests = {name: original.sha256(path) for name, path in paths.items()}
    if any(data[name]['sha256'] != digest for data in earlier for name, digest in corpus_digests.items()):
        raise ValueError('WikiText files differ from the previously verified model quality screen')
    excluded = {split: sorted({start for data in earlier for start in data[split]['starts']})
                for split in ('validation', 'test')}
    corpus = {name: disjoint_windows(path, tokenizer, counts[name], excluded.get(name, []), seeds[name])
              for name, path in paths.items()}
    splits = {name: {'sha256': corpus_digests[name], 'windows': counts[name], 'starts': corpus[name][2]}
              for name in paths}
    replay = json.loads(args.validation_report.read_text()) if args.validation_report else None
    if replay is not None:
        if (replay['checkpoint_sha256'], replay['tokenizer_sha256'], replay['splits']) != (fingerprint, tokenizer_digest, splits):
            raise ValueError('validation report uses a different model or token windows')
        if [row['name'] for row in replay['validation_trials']] != [f'{mode}_affine_{count}' for mode, count in TRIALS]:
            raise ValueError('validation report does not contain the five recorded layouts in order')
    with np.load(archive_path, allow_pickle=False) as archive:
        model = [original.block(archive, config, index) for index in range(config['n_layer'])]
        embed, head, gain = [archive[name].astype(np.float32, copy=False) for name in ('emb.weight','head.weight','g_out')]
    train = embed[corpus['train'][0]]
    validation, labels, _ = corpus['validation']
    val_rows = embed[validation]
    baseline, teacher = original.evaluate(val_rows, labels, model, None, set(), [], head, gain)
    reference_layers = set(stock8['test_trial']['parallel_blocks'])
    with np.load(args.previous_maps, allow_pickle=False) as archive:
        control_maps = [{'ridge': archive[f'block_{i}']} if i in reference_layers else {} for i in range(len(model))]
    val_ref, _ = original.evaluate(val_rows, labels, model, 'ridge', reference_layers, control_maps, head, gain, teacher)

    def score_validation(candidate):
        return score_affine(val_rows, labels, model, candidate, head, gain, teacher)

    records = replay['validation_trials'] if replay is not None else sweep(train, model, score_validation, baseline)
    if replay is not None:
        for row in records:
            result = row['validation']
            if (row['meets_validation_margin'] != passes_validation(result, baseline)
                    or ('nll' in result and result['scored_tokens'] != baseline['scored_tokens'])):
                raise ValueError('recorded trial does not match the validation gate')
    eligible = [row for row in records if row['meets_validation_margin']]
    if eligible:
        chosen = min(eligible, key=lambda row: (-len(row['parallel_blocks']), row['validation']['nll']))
    else:
        scored = [row for row in records if 'nll' in row['validation']]
        if not scored:
            raise ValueError('no layout produced finite validation logits')
        chosen = min(scored, key=lambda row: row['validation']['nll'])
    print(json.dumps({'selected_validation': chosen, 'completed_validation_arms': len(records)}), flush=True)
    candidate = rebuild_fit(train, model, chosen)
    repeat = score_validation(candidate)
    if (repeat['teacher_top1_matches'] != chosen['validation']['teacher_top1_matches']
            or abs(repeat['nll'] - chosen['validation']['nll']) > 1e-6):
        raise ValueError('rebuilt fit did not reproduce the selected validation result')
    print(json.dumps({'reproduced_validation': repeat}), flush=True)
    test, labels, _ = corpus['test']
    test_rows = embed[test]
    test_base, test_teacher = original.evaluate(test_rows, labels, model, None, set(), [], head, gain)
    test_ref, _ = original.evaluate(test_rows, labels, model, 'ridge', reference_layers, control_maps, head, gain, test_teacher)
    test_candidate = score_affine(test_rows, labels, model, candidate, head, gain, test_teacher)
    promote = (chosen['meets_validation_margin'] and len(candidate) >= 12 and original.decision(test_candidate, test_base)
               and test_candidate['perplexity'] <= 1.03 * test_ref['perplexity'])
    if promote:
        arrays = {}
        for index, (matrix, bias) in candidate.items():
            arrays[f'block_{index}'] = matrix
            arrays[f'block_{index}_bias'] = bias
        np.savez(args.maps, **arrays)
    report = {
        'checkpoint_sha256': fingerprint, 'tokenizer_sha256': tokenizer_digest,
        'context_tokens': original.CONTEXT, 'unscored_context_tokens': original.WARMUP,
        'fit_windows': FIT_WINDOWS, 'rank_windows': RANK_WINDOWS,
        'splits': splits,
        'validation_sweep_completed_arms': len(records), 'chosen_arm_validation_replay': repeat,
        'gate': {'validation_max_perplexity_ratio': VALIDATION_MAX_PERPLEXITY_RATIO,
                 'validation_min_teacher_agreement': VALIDATION_MIN_AGREEMENT,
                 'test_max_stock_perplexity_ratio': original.MAX_PERPLEXITY_RATIO,
                 'test_min_teacher_agreement': original.MIN_TEACHER_AGREEMENT,
                 'test_max_eight_block_perplexity_ratio': 1.03},
        'validation_baseline': baseline, 'validation_eight_block': val_ref, 'validation_trials': records,
        'test_baseline': test_base, 'test_eight_block': test_ref, 'test_trial': {**chosen, 'test': test_candidate},
        'promote_to_encrypted': promote,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'test_baseline': test_base, 'test_eight_block': test_ref, 'test_trial': report['test_trial'],
                      'promote_to_encrypted': promote}), flush=True)


if __name__ == '__main__':
    main()
