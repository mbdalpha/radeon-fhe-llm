"""Exercise the hybrid selector in separate client and evaluator processes."""

import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from perseus import _pc
from perseus.examples.bert.planned import plan_config
from perseus.examples.gpt2 import tfhe_head
from perseus.examples.resnet.impl import ResnetPlanned
from perseus.examples.resnet.run import _twin
from perseus.serve import export_frame


EXPECTED_IDS = (7, 35433, 50120)


def wait_for(path):
    deadline = time.monotonic() + 210
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(path.name)
        time.sleep(0.1)


def write(path, data):
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_bytes(data)
    temp.replace(path)


def description(plan):
    args = SimpleNamespace(plan=str(plan.resolve()), set=[], k=40, L=1024, W=32.0, probes=8, fine=512,
                           minp=0.1, topp=0.9, twin_limit=50, twin_bts_out=32, capture=None)
    tfhe_head._plan_settings(args)
    return args


def evaluator(root, plan):
    args = description(plan)
    head = tfhe_head.Head('argmax', fine=args.fine)
    model = _twin(args, head)
    head.rt = model.rt
    work = root / 'evaluator-work'
    session = _pc.Session
    cfg = plan_config(args.plan)
    cfg['exec.use_graphs'] = False
    run = ResnetPlanned(model, tfhe_head._compile_dir(args.plan, str(work)), cfg,
                        _pc.KeySource.generate([], conj=True, layout='packed'), work_dir=str(work),
                        pt_rows=28, pool=256, stc_cache=64)
    run.tfhe_chunk = 4096
    reference = np.zeros(tfhe_head.VOCAB)
    reference[7] = 2.0
    run.prepare(reference)

    def served_session(config, keys, **kw):
        manifest = session.key_manifest(config, keys, **kw)
        assert json.loads(manifest)['tfhe'] is True
        write(root / 'manifest.json', json.dumps({'spec': manifest, 'inputs': run.in_metas[0]}).encode())
        wait_for(root / 'input-ready')
        evaluator_session = session.from_bundle(config, keys, root / 'keys.pckb', **kw)
        if evaluator_session.has_secret:
            raise RuntimeError('evaluator has a decryption key')
        return evaluator_session

    _pc.Session = served_session
    try:
        run.setup(reference)
    finally:
        _pc.Session = session
    position_seconds = []
    for case in range(len(EXPECTED_IDS)):
        inputs = [_pc.import_ct(run.sess, (root / f'input-{case}-{idx}.bin').read_bytes())
                  for idx, _ in enumerate(run.in_metas[0])]
        started = time.monotonic()
        output = run.run(x0=inputs)
        frames = [export_frame(run.sess, run.ct(reg), bound=2.0) for reg in output]
        position_seconds.append(time.monotonic() - started)
        for idx, frame in enumerate(frames):
            write(root / f'output-{case}-{idx}.bin', frame)
    try:
        run.fhe.decrypt_slots_complex(run.ct(output[0]))
    except (ValueError, RuntimeError) as error:
        if 'secret' not in str(error).lower():
            raise
    else:
        raise RuntimeError('evaluator decrypted a ciphertext')
    report = {'evaluator_has_secret': run.sess.has_secret or run.fhe.has_secret_key,
              'evaluator_uid': os.geteuid(),
              'tfhe_calls': run.sess.tfhe_stats()['calls'], 'reply_frames': len(frames),
              'evaluator_decryption_rejected': True, 'selector_seconds': position_seconds}
    write(root / 'report.json', json.dumps(report).encode())
    run.close()


def client(root, plan):
    args = description(plan)
    head = tfhe_head.Head('argmax', fine=args.fine)
    wait_for(root / 'manifest.json')
    manifest = json.loads((root / 'manifest.json').read_text())
    spec = json.loads(manifest['spec'])
    assert spec['tfhe'] and spec['contract'] == _pc.contract_hash(plan_config(args.plan))
    key = _pc.ClientSecret.generate(chain=spec['chain'])
    crypto = _pc.Client(key, chain=spec['chain'], complex=True)
    info = crypto.keygen(manifest['spec'], str(root / 'keys.pckb'), threads=2)
    (root / 'keys.pckb').chmod(0o644)
    rng = np.random.default_rng(16)
    for case, expected in enumerate(EXPECTED_IDS):
        logits = rng.normal(0, 0.6, tfhe_head.VOCAB)
        logits[expected] = 5.0
        for i, (values, (level, degree)) in enumerate(zip(head.encode(logits), manifest['inputs'], strict=True)):
            assert degree == 1
            write(root / f'input-{case}-{i}.bin', crypto.encrypt(values.astype(np.complex128), level, seeded=True))
    write(root / 'input-ready', b'')
    wait_for(root / 'report.json')
    report = json.loads((root / 'report.json').read_text())
    observed = []
    for case in range(len(EXPECTED_IDS)):
        out = [np.real(crypto.decrypt((root / f'output-{case}-{i}.bin').read_bytes())[0])
               for i in range(report['reply_frames'])]
        values, _ = head.decode(out)
        if not tfhe_head._check_onehot(values):
            raise RuntimeError(f'invalid one-hot for case {case}')
        observed.append(int(np.argmax(values)))
    if (report['evaluator_has_secret'] or report['evaluator_uid'] == os.geteuid()
            or not report['evaluator_decryption_rejected'] or report['tfhe_calls'] <= 0
            or tuple(observed) != EXPECTED_IDS):
        raise RuntimeError(f'encrypted hybrid selection failed: {observed} vs {EXPECTED_IDS}, {report}')
    print(json.dumps({**report, 'client_selected': observed, 'expected': EXPECTED_IDS,
                      'key_bundle_bytes': int(info['bytes']), 'valid_one_hots': len(observed)}, allow_nan=False))


if __name__ == '__main__':
    role, directory, source_plan = sys.argv[1:]
    {'client': client, 'evaluator': evaluator}[role](Path(directory), Path(source_plan))
