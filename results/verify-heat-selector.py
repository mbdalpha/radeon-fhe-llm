"""Compare a compiled public HEAT selector with plain and fresh-ciphertext replays."""

import json
import math
from pathlib import Path
import sys

import numpy as np
from perseus.examples.gpt2 import head, run_decode
from perseus.examples.gpt2.ref import cutmax_ref
from perseus.impl import fake, layout
from perseus.impl.driver import StreamedPlannedRun
from perseus.impl.ops import FheOps
from perseus.impl.rt import Rt


def clear_packed(input_slots, cfg, dims, vocab):
    fhe, interface = fake.make_fake(N=dims.N, hid=dims.hid, dim=dims.dim, H=dims.H,
                                    H_real=dims.H_real, E=dims.E, E_real=dims.E_real,
                                    complex_payload=True)
    runtime = Rt(FheOps(interface, fake.core, fhe.unit), dims)
    result = head.cutmax_argmax_packed(runtime, fake.FakeCt(input_slots.copy(), 34), vocab, cfg)
    return head.decode_z(runtime, [result], vocab, dims.N)


def selection(z, true_top):
    if not np.isfinite(z).all():
        return {'finite': False}
    error = z.copy()
    error[true_top] -= 1
    return {'finite': True, 'top1': int(np.argmax(z)), 'expected_mass': float(z[true_top]),
            'one_hot_l1': float(np.abs(error).sum())}


original_argmax = StreamedPlannedRun.argmax


def observed_argmax(run, pos):
    model = run.rec.model
    dims, vocab = model.rt.dims, model.vocab
    head_count = model.n_layers + 1
    tail = run.ct(run.reg_out[head_count - 1][0])
    raw = np.asarray(run.fhe.decrypt_slots_complex(tail))
    columns = layout.cutmax_tile_col_of_slot(np.arange(dims.N), dims.hid, dims.N)
    kept = dims.N + columns < vocab
    clean = raw.copy()
    clean.imag[~kept] = 0
    logits = np.concatenate((raw.real[np.argsort(columns)], raw.imag[np.argsort(columns)][:vocab - dims.N]))
    expected = int(np.argmax(logits))
    best_two = np.partition(logits, -2)[-2:]
    config = model.cfgs.cutmax
    with np.errstate(over='ignore', invalid='ignore'):
        scalar = selection(cutmax_ref(logits, config), expected)
        plain_raw = selection(clear_packed(raw, config, dims, vocab), expected)
        plain_clean = selection(clear_packed(clean, config, dims, vocab), expected)

    def decode_output(reg):
        output_slots = np.asarray(run.fhe.decrypt_slots_complex(run.ct(reg)))
        order = np.argsort(columns)
        return selection(np.concatenate((output_slots.real[order], output_slots.imag[order][:vocab - dims.N])), expected)

    compiled = run.classes[run.class_of[pos]]
    program = compiled['progs'][head_count]
    output = run.reg_out[head_count][0]
    bindings = list(zip(compiled['out'][head_count], run.reg_out[head_count], strict=True))
    comparisons = {}
    for label, slots in [('fresh_raw', raw), ('fresh_clean', clean)]:
        try:
            fresh = run.fhe.encrypt(slots, tail.level, tail.deg)
            program.run([fresh] + [None] * (len(program.inputs) - 1), bindings)
            comparisons[label] = {'scale_log2_delta': math.log2(fresh.nf / tail.nf), **decode_output(output)}
        except (ValueError, RuntimeError) as error:
            comparisons[label] = {'error_type': type(error).__name__}

    # Leave the normal output in its register for run_decode's own verification.
    selected = original_argmax(run, pos)
    result = {'position': pos, 'expected': expected, 'top_gap': float(best_two[-1] - best_two[-2]),
              'padding_abs_max': float(np.abs(raw.imag[~kept]).max()),
              'input_level': tail.level, 'input_degree': tail.deg, 'input_scale_log2': math.log2(tail.nf),
              'scalar': scalar, 'packed_raw': plain_raw, 'packed_clean': plain_clean,
              'gpu': decode_output(selected[0]), **comparisons}
    with Path('selector.jsonl').open('a') as stream:
        stream.write(json.dumps(result, allow_nan=False) + '\n')
    return selected


StreamedPlannedRun.argmax = observed_argmax
sys.exit(run_decode.main())
