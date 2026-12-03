"""Fold a measured parallel-branch adaptation into weights-only CKKS fixtures."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from export_block import (
    CM_FIELDS, EPSILON, TM_FIELDS, channel_mix, fit_inverse_sqrt, mean_square, normalize,
    time_mix, write_block, write_fixture, write_head,
)
from export_projection import PROMPTS
from fit_variance_normalization import inspect_norm
from screen_ssm_parallel_branches import sha256


def load_block(archive, config, layer):
    prefix = f'blocks.{layer}.'
    tm = {name: archive[prefix + 'tm.' + name].astype(np.float64) for name in TM_FIELDS}
    cm = {name: archive[prefix + 'cm.' + name].astype(np.float64) for name in CM_FIELDS}
    tm['a_raw'] = config['a_min'] + (config['a_max'] - config['a_min']) / (1 + np.exp(-tm['a_raw']))
    tm['wout.weight'] *= config['alpha_res']
    return tm, cm


def folded_projections(tm, cm, mapping, bias=None):
    time, channel = dict(tm), dict(cm)
    time['win.weight'] = tm['win.weight'] * tm['g1']
    time['g1'] = np.ones_like(tm['g1'])
    for name, prefix, degree in (('wk.weight', 'q', 3), ('wr.weight', 'r', 2)):
        weight = cm[name] * cm['g2']
        if bias is not None:
            shift = weight @ bias
            coeffs = [cm[f'{prefix}{i}'] for i in range(degree + 1)]
            for power in range(degree):
                terms = [math.comb(k, power) * coeffs[k] * shift**(k - power)
                         for k in range(power, degree + 1)]
                channel[f'{prefix}{power}'] = sum(terms[1:], terms[0])
        if mapping is not None:
            weight = weight * mapping if mapping.ndim == 1 else weight @ mapping.T
        channel[name] = weight
    channel['g2'] = np.ones_like(cm['g2'])
    return time, channel


def states(rows, tm, cm, parallel):
    time_norm, scan, h = time_mix(rows, tm)
    channel_norm = time_norm if parallel else normalize(h, cm['g2'])
    return rows, time_norm, scan, h, channel_norm, h + channel_mix(channel_norm, cm)


def check_fold(rows, tm, cm, time, channel, mapping, bias=None):
    _, original_state, original_residual = time_mix(rows, tm)
    normalized = normalize(rows, 1)
    if mapping is not None:
        normalized = normalized * mapping if mapping.ndim == 1 else normalized @ mapping
    if bias is not None:
        normalized += bias
    expected = original_residual + channel_mix(normalized * cm['g2'], cm)
    _, _, state, residual, _, output = states(rows, time, channel, True)
    for actual, reference in ((state, original_state), (residual, original_residual), (output, expected)):
        np.testing.assert_allclose(actual, reference, rtol=3e-12, atol=3e-12)
    return float(np.max(np.abs(output - expected)))


def has_variance_fit(normalizer):
    interval, coefficients, _ = normalizer
    return inspect_norm({'mean_square_plus_epsilon_interval': interval, 'degree': len(coefficients) - 1})['fits']


def reference_reply(ids, archive, maps, config, candidate):
    rows = archive['emb.weight'][ids].astype(np.float64)
    selected = set(candidate['parallel_blocks'])
    for layer in range(config['n_layer']):
        tm, cm = load_block(archive, config, layer)
        _, _, residual = time_mix(rows, tm)
        if layer in selected:
            unit = normalize(rows, 1)
            if candidate['method'] != 'direct':
                mapping = maps[f'block_{layer}'].astype(np.float64)
                unit = unit * mapping if mapping.ndim == 1 else unit @ mapping
            if candidate['method'] == 'affine':
                unit += maps[f'block_{layer}_bias'].astype(np.float64)
            features = unit * cm['g2']
        else:
            features = normalize(residual, cm['g2'])
        rows = residual + channel_mix(features, cm)
    logits = normalize(rows[-1:], archive['g_out'])[0] @ archive['head.weight'].T
    best = logits.argsort()[-2:]
    margin = float(logits[best[-1]] - logits[best[-2]])
    if not np.isfinite(logits).all() or margin <= 0:
        raise ValueError('the plaintext reference is nonfinite or has a tied top choice')
    return int(best[-1]), margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'tokenizer', 'corpus', 'screen', 'maps', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--first-block', type=int, default=0)
    parser.add_argument('--last-block', type=int, default=23)
    parser.add_argument('--fixture-steps', type=int, choices=range(1, 6), default=3)
    parser.add_argument('--generation-prompt', type=Path, help='JSON array of public prompt token IDs for the full-model oracle')
    parser.add_argument('--generation-tokens', type=int, default=2, help='number of greedy replies in the full-model oracle')
    args = parser.parse_args()
    if not 0 <= args.first_block <= args.last_block < 24:
        parser.error('expected a consecutive range of zero-based blocks in [0, 23]')
    if args.generation_tokens < 1:
        parser.error('the generation oracle must contain at least one reply')
    quality = json.loads(args.screen.read_text())
    if not quality['promote_to_encrypted']:
        parser.error('the reported model candidate did not meet the plaintext quality gate')
    candidate = quality['test_trial']
    selected = set(candidate['parallel_blocks'])
    weights = args.checkpoint/'pbd430a_weights.npz'
    config = json.loads((args.checkpoint/'pbd430a_config.json').read_text())
    full_export = args.first_block == 0 and args.last_block + 1 == config['n_layer']
    if not full_export and (args.generation_prompt is not None or args.generation_tokens != 2):
        parser.error('a custom generation oracle requires an export of all model blocks')
    fingerprint = sha256(weights)
    if fingerprint != quality['checkpoint_sha256'] or sha256(args.tokenizer) != quality['tokenizer_sha256']:
        raise ValueError('the export inputs disagree with the quality report')
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    calibration_ids = tokenizer.encode(args.corpus.read_text()[:6000]).ids[:1024]
    tokens = [tokenizer.encode(prompt).ids[:args.fixture_steps] for prompt in PROMPTS]
    if any(len(ids) != args.fixture_steps for ids in tokens):
        raise ValueError('each reference prompt must cover every requested fixture step')
    metadata = {'checkpoint_sha256': fingerprint, 'calibration_corpus_sha256': sha256(args.corpus),
                'calibration_tokens': len(calibration_ids), 'adapter_sha256': sha256(args.maps),
                'cases': [dict(prompt=prompt, token_ids=ids) for prompt, ids in zip(PROMPTS, tokens)]}
    exported = []
    with np.load(weights, allow_pickle=False) as archive, np.load(args.maps, allow_pickle=False) as maps:
        embedding = archive['emb.weight']
        prefix = tokens[0][:1]
        if args.generation_prompt is not None:
            try:
                prefix = json.loads(args.generation_prompt.read_text())
            except (OSError, ValueError) as error:
                parser.error(f'cannot read the generation prompt as JSON ({error})')
            if (type(prefix) is not list or not 1 <= len(prefix) <= 32 or
                    any(type(i) is not int or not 0 <= i < len(embedding) for i in prefix)):
                parser.error('the generation prompt must contain 1 to 32 valid token IDs')
        calibration = embedding[calibration_ids].astype(np.float64)
        prompts = [embedding[ids].astype(np.float64) for ids in tokens]
        for layer in range(args.last_block + 1):
            tm, cm = load_block(archive, config, layer)
            parallel = layer in selected
            fold_error = 0.0
            if parallel:
                mapping = None if candidate['method'] == 'direct' else maps[f'block_{layer}'].astype(np.float64)
                bias = maps[f'block_{layer}_bias'].astype(np.float64) if candidate['method'] == 'affine' else None
                time, channel = folded_projections(tm, cm, mapping, bias)
                fold_error = max(check_fold(rows, tm, cm, time, channel, mapping, bias) for rows in prompts)
                tm, cm = time, channel
            calibrated = states(calibration, tm, cm, parallel)
            samples = [states(rows, tm, cm, parallel) for rows in prompts]
            if layer >= args.first_block:
                time_norm = fit_inverse_sqrt(calibration)
                channel_uses_time_interval = parallel and has_variance_fit(time_norm)
                channel_norm = time_norm if channel_uses_time_interval else fit_inverse_sqrt(calibrated[3])
                if parallel and not channel_uses_time_interval and not has_variance_fit(channel_norm):
                    raise ValueError(f'block {layer} has no compatible fit for its unused channel normalization record')
                norms = (time_norm, channel_norm)
                filename = 'pbd430a-block.bin' if layer == 0 else f'pbd430a-block-{layer:02d}.bin'
                public = args.out/'model'/filename
                reference = args.out/'reference'/filename
                write_block(public, config, tm, cm, norms, b'RCW2' if parallel else b'RCW1', 0, 0)
                info = {**metadata, 'block_index': layer, 'parallel_branches': parallel, 'max_fold_absolute_error': fold_error}
                write_fixture(reference, config, tm, cm, norms, samples, info)
                details = json.loads(reference.with_suffix('.json').read_text())
                if channel_uses_time_interval:
                    variances = np.concatenate([(mean_square(x[0]).ravel() + EPSILON) for x in samples])
                    details['norms'][1]['held_out_mean_square_plus_epsilon'] = variances.tolist()
                elif parallel:
                    details['norms'][1]['inactive_calibration_input'] = 'time_residual'
                reference.with_suffix('.json').write_text(json.dumps(details, indent=2, allow_nan=False) + '\n')
                block_report = {'block': layer, 'parallel_branches': parallel, 'max_fold_absolute_error': fold_error,
                                'model_sha256': sha256(public), 'fixture_sha256': details['fixture_sha256']}
                if parallel and not channel_uses_time_interval:
                    block_report['inactive_channel_calibration_input'] = 'time_residual'
                exported.append(block_report)
            calibration = calibrated[-1]
            prompts = [sample[-1] for sample in samples]
        write_head(args.out/'reference'/'client-head.bin', archive['g_out'], archive['head.weight'])
        if full_export:
            ids, margins = [], []
            for _ in range(args.generation_tokens):
                token, margin = reference_reply(prefix + ids, archive, maps, config, candidate)
                ids.append(token)
                margins.append(margin)
            (args.out/'generation-oracle.json').write_text(json.dumps({
                'checkpoint_sha256': fingerprint, 'adapter_sha256': metadata['adapter_sha256'],
                'parallel_blocks': sorted(selected), 'prompt_token_ids': prefix,
                'generated_token_ids': ids, 'plaintext_logit_margins': margins,
            }, indent=2, allow_nan=False) + '\n')
    (args.out/'export.json').write_text(json.dumps({'blocks': exported, 'adapter_sha256': metadata['adapter_sha256'],
                                                   'checkpoint_sha256': fingerprint}, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
