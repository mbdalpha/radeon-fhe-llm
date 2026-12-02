"""Compare Perseus's packed softmax against a float64 reference on short causal prefixes."""

import argparse
import json
import os
from pathlib import Path

from fit_gpt2_decode_sink import fit_sink
import numpy as np
from perseus.examples.gpt2.ref import softmax_exact, softmax_ref
from perseus.impl import attention, config, fake, layout
from perseus.impl.ops import FheOps
from perseus.impl.rt import Rt


def packed_softmax(scores, cfg, use_chebyshev):
    heads, keys = scores.shape
    fhe, inf = fake.make_fake(complex_payload=True)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    ops = rt.ops
    ops.sm_den_recip = ops.sm_periodic = ops.sm_fold = ops.hrs_pack = ops.hrs_cleanse = True
    ops.sm_periodic_general = ops.sm_gs_first = True
    ops.sm_cheb_gs = use_chebyshev
    ops.sm_head_pack = False
    ops.kv_lanes = True
    dims = rt.dims
    if cfg.ref_keys:
        scores = scores - scores[:, :1]
    values = np.zeros(dims.tH, dtype=np.complex128)
    alpha, _ = attention.sm_fold_affine(rt, cfg)
    for head, row in enumerate(scores):
        start = head * dims.t
        values[start:start + keys] = row * alpha
    ciphertext = fake.FakeCt(np.tile(values, dims.N // dims.tH), 34)
    with np.errstate(over='ignore', invalid='ignore'):
        result = attention.softmax_thor(rt, ciphertext, cfg, keys, folded=True).vec
    return np.vstack([result[h * dims.t:h * dims.t + keys].real for h in range(heads)])


def replay_failure(base):
    cfg = config.parse_softmax(base)
    scores = np.array([[-8.3], [3.1], [6.8]], dtype=np.float64)
    actual = packed_softmax(scores, cfg, use_chebyshev=False)
    with np.errstate(over='ignore', invalid='ignore'):
        reference = softmax_ref(scores, cfg, 1)
    finite = np.isfinite(reference)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_allclose(actual[finite], reference[finite], atol=1e-10)
    midpoint = (cfg.clip_hi + cfg.clip_lo) * 0.5
    scale = 2 ** (cfg.log2delta1 + cfg.log2delta2)
    poly = np.polynomial.Chebyshev(cfg.cheb_coeffs, domain=[cfg.cheb_a, cfg.cheb_b])
    denominator = poly((scores[:, 0] - midpoint) / scale) ** (2 ** cfg.log2delta1)
    seed = denominator * (cfg.init_alpha - cfg.init_beta * denominator)
    assert cfg.clip_lo <= scores[-1, 0] <= cfg.clip_hi
    assert seed[-1] < 0 and not finite[-1, 0]
    return {'scores': scores.ravel().tolist(), 'fitted_score_interval': [cfg.clip_lo, cfg.clip_hi],
            'first_denominator': denominator.tolist(), 'first_denominator_times_seed': seed.tolist(),
            'packed_finite': np.isfinite(actual[:, 0]).tolist(), 'scalar_finite': finite[:, 0].tolist()}


def check_bounded_fit(base):
    bound = config.parse_softmax(fit_sink(np.full(3, 32.0), np.full(3, -32.0), base,
                                          kmax=32, tau=4.6, margin=1.25))
    rng = np.random.default_rng(413)
    max_error = 0.0
    rows = 0
    for keys in range(1, 33):
        for trial in range(7):
            scores = rng.uniform(-16.0, 16.0, size=(3, keys))
            if trial == 0:
                scores[0, 0] = scores[1, -1] = -16.0
                scores[0, -1] = scores[1, 0] = 16.0
            actual = packed_softmax(scores, bound, use_chebyshev=True)
            if not np.isfinite(actual).all():
                raise RuntimeError(f'non-finite probability with {keys} keys')
            max_error = max(max_error, float(np.max(np.abs(actual - softmax_exact(scores)))))
            rows += len(scores)
    if max_error >= 0.003:
        raise RuntimeError(f'maximum probability error {max_error} exceeds tolerance')
    return {'rows': rows, 'keys': [1, 32], 'score_range': [-16, 16], 'seed': 413,
            'max_absolute_probability_error': max_error, 'reciprocal_iterations': list(map(int, bound.recip_iters_cheb))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('configs', type=Path)
    args = parser.parse_args()
    os.environ["SM_CHEB_GS"] = "0"
    base = json.loads(args.configs.read_text())['softmax']['transformer.h.0.attn']
    print(json.dumps({'inherited': replay_failure(base), 'bounded': check_bounded_fit(base)}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
