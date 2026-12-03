"""Check whether the adapted model can share normalization in more blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import screen_ssm_affine_normalization as affine
import screen_ssm_parallel_branches as original


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path, expected):
    actual = original.sha256(path)
    require(actual == expected, f'{path.name} differs from the verified input')
    return actual


def load_affine_maps(path, layers):
    with np.load(path, allow_pickle=False) as archive:
        return {i: (archive[f'block_{i}'], archive[f'block_{i}_bias']) for i in layers}


def fit_additions(rows, model, base_maps, additions, refit_suffix=False, fit_new=None):
    maps = dict(base_maps)
    train_layers = set(additions)
    if refit_suffix:
        train_layers.update(i for i in base_maps if i > additions[0])
    last = max(train_layers)
    for i, (tm, cm) in enumerate(model):
        residual = original.time_residual(rows, tm)
        target = original.normalize(residual, 1)
        if i not in base_maps and i not in train_layers:
            rows = residual + original.channel_output(target, cm)
            continue
        unit = original.normalize(rows, 1)
        if i in train_layers:
            initial = affine.fit_affine(unit, target)
            maps[i] = fit_new(unit, target, cm, initial) if fit_new is not None else initial
            if i == last:
                return maps
        mapped = original.mapped(unit, maps[i][0].astype(unit.dtype, copy=False))
        compiled = affine.channel_with_folded_bias(tm, cm, maps[i])
        rows = residual + original.channel_output(mapped, compiled)
        require(np.isfinite(rows).all(), f'nonfinite student activations at block {i}')
    raise ValueError('the last candidate block is outside the checkpoint')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'tokenizer', 'train', 'validation', 'test', 'previous', 'previous-maps',
                 'base', 'base-maps', 'out', 'maps'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    variation = parser.add_mutually_exclusive_group()
    variation.add_argument('--refit-from', type=Path, help='refit the suffix after the best rejected single fold')
    variation.add_argument('--channel-fit-from', type=Path, help='fit the best rejected single fold to channel outputs')
    args = parser.parse_args()
    base = json.loads(args.base.read_text())
    previous = json.loads(args.previous.read_text())
    eight = previous['extended_quality_screen']
    layout = base['test_trial']['parallel_blocks']
    gate = base['gate']
    require((gate['validation_max_perplexity_ratio'], gate['validation_min_teacher_agreement'],
             gate['test_max_stock_perplexity_ratio'], gate['test_min_teacher_agreement']) ==
            (affine.VALIDATION_MAX_PERPLEXITY_RATIO, affine.VALIDATION_MIN_AGREEMENT,
             original.MAX_PERPLEXITY_RATIO, original.MIN_TEACHER_AGREEMENT), 'published quality thresholds differ')
    require(len(layout) == 12 and base['promote_to_encrypted'], 'expected the verified 12-block layout')
    reference = next(trial for trial in base['validation_trials'] if trial['name'] == 'student_affine_16')
    additions = sorted(set(reference['parallel_blocks']) - set(layout))
    require(set(layout) <= set(reference['parallel_blocks']) and len(additions) == 4,
            'expected four candidates outside the 12-block layout')

    weights = args.checkpoint/'pbd430a_weights.npz'
    checkpoint = digest(weights, base['checkpoint_sha256'])
    tokenizer_digest = digest(args.tokenizer, base['tokenizer_sha256'])
    base_maps_digest = digest(args.base_maps, base['encrypted_split_session']['adapter_sha256'])
    digest(args.previous_maps, previous['encrypted_recurrent_refresh_session']['adapter_sha256'])
    paths = {name: getattr(args, name) for name in ('train', 'validation', 'test')}
    digests = {name: digest(path, base['splits'][name]['sha256']) for name, path in paths.items()}
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    earlier = [previous['initial_quality_screen']['splits'], eight['splits']]
    train, _, starts = affine.disjoint_windows(paths['train'], tokenizer,
        affine.FIT_WINDOWS + affine.RANK_WINDOWS, [], 14620)
    require(starts == base['splits']['train']['starts'], 'training windows differ from the checked calibration')
    excluded = sorted({start for data in earlier for start in data['validation']['starts']})
    val, labels, starts = affine.disjoint_windows(paths['validation'], tokenizer, affine.VALIDATION_WINDOWS, excluded, 14621)
    require(starts == base['splits']['validation']['starts'], 'validation windows differ from the published comparison')
    selections = [[i] for i in additions]
    selection_source_path = args.refit_from or args.channel_fit_from
    selection_source = None
    if selection_source_path is not None:
        selection_source = json.loads(selection_source_path.read_text())
        require(selection_source['promote_to_encrypted'] is False
                and selection_source['checkpoint_sha256'] == checkpoint
                and selection_source['base_adapter_sha256'] == base_maps_digest
                and selection_source['splits']['validation'] == base['splits']['validation'],
                'the alternate fit needs a rejected screen from the same model and validation windows')
        singles = [row for row in selection_source['validation_trials'] if len(row['added_blocks']) == 1]
        require([row['added_blocks'] for row in singles] == selections,
                'the previous screen did not score the same single folds')
        best = min(singles, key=lambda row: (-row['validation']['teacher_top1_matches'], row['validation']['nll']))
        selections = [best['added_blocks']]

    config = json.loads((args.checkpoint/'pbd430a_config.json').read_text())
    require(config['n_layer'] == 24 and config['nonlin'] == 'poly', 'expected a 24-block polynomial checkpoint')
    with np.load(weights, allow_pickle=False) as archive:
        model = [original.block(archive, config, i) for i in range(config['n_layer'])]
        embed, head, gain = [archive[name].astype(np.float32, copy=False) for name in ('emb.weight', 'head.weight', 'g_out')]
    train_rows, val_rows = embed[train], embed[val]
    maps = load_affine_maps(args.base_maps, layout)
    val_base, teacher = original.evaluate(val_rows, labels, model, None, set(), [], head, gain)
    val_twelve = affine.score_affine(val_rows, labels, model, maps, head, gain, teacher)
    checked = base['chosen_arm_validation_replay']
    require(val_twelve['teacher_top1_matches'] == checked['teacher_top1_matches'] and abs(val_twelve['nll'] - checked['nll']) <= 1e-6,
            'the 12-block control did not reproduce its validation result')

    def evaluate_additions(extra):
        fit_new = None
        fit_metrics = {}
        if args.channel_fit_from is not None:
            from channel_fit import refine

            def fit_new(unit, target, cm, initial):
                result, metrics = refine(unit, target, cm, initial, affine.FIT_WINDOWS, original.WARMUP)
                fit_metrics.update(metrics)
                return result

        fit = fit_additions(train_rows, model, maps, extra, refit_suffix=args.refit_from is not None, fit_new=fit_new)
        metrics = affine.score_affine(val_rows, labels, model, fit, head, gain, teacher)
        row = {'added_blocks': extra, 'parallel_blocks': sorted(fit), 'method': 'affine', 'validation': metrics,
               'meets_validation_margin': affine.passes_validation(metrics, val_base)}
        if fit_metrics:
            row['channel_fit'] = fit_metrics
        print(json.dumps(row, allow_nan=False), flush=True)
        return row, fit

    checked = [evaluate_additions(extra) for extra in selections]
    eligible = [(row, fit) for row, fit in checked if row['meets_validation_margin']]
    if len(eligible) >= 2:
        leading = sorted(eligible, key=lambda item: item[0]['validation']['nll'])[:2]
        pair = sorted(item[0]['added_blocks'][0] for item in leading)
        row, fit = evaluate_additions(pair)
        checked.append((row, fit))
        if row['meets_validation_margin']:
            eligible.append((row, fit))
    report = {
        'checkpoint_sha256': checkpoint, 'tokenizer_sha256': tokenizer_digest, 'base_adapter_sha256': base_maps_digest,
        'base_parallel_blocks': layout, 'gate': base['gate'], 'context_tokens': original.CONTEXT,
        'unscored_context_tokens': original.WARMUP, 'validation_baseline': val_base, 'validation_twelve_blocks': val_twelve,
        'splits': {name: base['splits'][name] for name in ('train', 'validation')},
        'validation_trials': [row for row, _ in checked], 'promote_to_encrypted': False,
    }
    if args.refit_from is not None:
        report['refit_source_sha256'] = original.sha256(args.refit_from)
        report['refitted_blocks'] = [i for i in layout if i > selections[0][0]]
    if args.channel_fit_from is not None:
        report['channel_fit_source_sha256'] = original.sha256(args.channel_fit_from)
    if eligible:
        chosen, fit = min(eligible, key=lambda item: (-len(item[0]['parallel_blocks']), item[0]['validation']['nll']))
        prior_splits = earlier + [base['splits']]
        if selection_source is not None and 'test' in selection_source['splits']:
            prior_splits.append(selection_source['splits'])
        exclusion = sorted({start for data in prior_splits for start in data['test']['starts']})
        test, labels, starts = affine.disjoint_windows(paths['test'], tokenizer, affine.TEST_WINDOWS, exclusion, 14623)
        test_rows = embed[test]
        test_base, test_teacher = original.evaluate(test_rows, labels, model, None, set(), [], head, gain)
        reference_layers = set(eight['test_trial']['parallel_blocks'])
        with np.load(args.previous_maps, allow_pickle=False) as archive:
            control = [{'ridge': archive[f'block_{i}']} if i in reference_layers else {} for i in range(len(model))]
        test_eight, _ = original.evaluate(test_rows, labels, model, 'ridge', reference_layers, control, head, gain, test_teacher)
        test_twelve = affine.score_affine(test_rows, labels, model, maps, head, gain, test_teacher)
        test_candidate = affine.score_affine(test_rows, labels, model, fit, head, gain, test_teacher)
        promote = (original.decision(test_candidate, test_base)
                   and test_candidate['perplexity'] <= test_eight['perplexity'] * base['gate']['test_max_eight_block_perplexity_ratio'])
        report['splits']['test'] = {'sha256': digests['test'], 'windows': len(starts), 'starts': starts}
        report.update(test_baseline=test_base, test_eight_block=test_eight, test_twelve_blocks=test_twelve,
                      test_trial={**chosen, 'test': test_candidate}, promote_to_encrypted=promote)
        if promote:
            arrays = {}
            for i, (matrix, bias) in sorted(fit.items()):
                arrays[f'block_{i}'] = matrix
                arrays[f'block_{i}_bias'] = bias
            np.savez(args.maps, **arrays)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'promote_to_encrypted': report['promote_to_encrypted']}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
