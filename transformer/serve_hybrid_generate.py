"""Send one encrypted prompt and return an encrypted GPT-2 continuation."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np


def require_shape(prompt, tokens):
    if type(prompt) is not int or type(tokens) is not int or not (1 <= prompt and 1 <= tokens and prompt + tokens <= 16):
        raise ValueError('The short-context plan expects a prompt and continuation within 16 positions')
    return prompt, tokens


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evaluate_request(run, rows, prompt_frames, tokens, import_frame, export_z):
    """The only prompt inputs are ciphertexts. Feedback stays in GPU registers."""
    for pos, frame in enumerate(prompt_frames):
        run.inputs[pos] = import_frame(frame)
        run.token(pos, rows, argmax=True)
    frames, token_seconds = [], []
    pos = len(prompt_frames) - 1
    for step in range(tokens):
        start = time.perf_counter()
        if step:
            entry = run.feedback(pos)
            pos += 1
            run.token(pos, rows, argmax=True, entry=entry, variant=run.FB_VARIANT)
        frames.append(export_z(run.argmax(pos)))
        token_seconds.append(time.perf_counter() - start)
    return frames, token_seconds


def generation_model(args):
    from perseus.impl import config, fake, fakecap
    from perseus.impl.layout import Dims
    from perseus.examples.gpt2 import env, weights
    from perseus.examples.gpt2.model import Gpt2Model

    dims = Dims.gpt2()
    over = {**env.plan_runtime(args.plan, 'n32'), 'GPT2_PACKING': 'cachemir_complex'}
    env.export_env(args.device, chain='n32', CKKS_COMPLEX='1', **over)
    fakecap.session_env(env.ENV, {'CKKS_COMPLEX': '1', **over}, 'n32', True)
    from perseus.examples.gpt2.tfhe_head import Sampler

    sampler = Sampler(str(args.selector_plan.resolve())) if args.selector_plan else None
    band, _ = fake.make_fake(N=dims.N, hid=dims.hid, dim=dims.dim, H=dims.H, H_real=dims.H_real,
                             E=dims.E, E_real=dims.E_real)
    rotations = set(band.loaded_rot_steps) | fakecap.GPT2_BAND | set(sampler.rotations() if sampler else ())
    _, interface = fakecap.make_session(dims, rotations)
    model = Gpt2Model(interface, weights.RawStore(args.weights), config.load_configs(args.configs),
                      core=fakecap.core, packing='cachemir_complex', kv_offload=False)
    model.sampler = sampler
    return model, dims


def serve(args, cfg, fingerprint):
    from perseus import _pc
    from perseus.examples.gpt2.run_generate import GenerateRun, GenRecorder
    from perseus.serve import export_frame
    from perseus.serve.server import serve_one

    class ServedGeneration(GenerateRun):
        def session_kwargs(self):
            kw = super().session_kwargs()
            return {**kw, 'tfhe': self.tfhe_chunk} if self.tfhe_chunk else kw

        def open_session(self, kw):
            return _pc.Session.from_bundle(self.cfg, self.keys, self.bundle, **kw)

        def input_ct(self, pos, rows, program):
            value = self.inputs.pop(pos)
            if value.level != program.inputs[0][1]:
                raise ValueError(f'Encrypted prompt position {pos} has an unexpected level')
            return value

    class Handler:
        generated = False

        def manifest(self, hello):
            self.prompt, self.tokens = require_shape(hello['prompt'], hello['tokens'])
            if hello['model'] != fingerprint:
                raise ValueError('Client and evaluator model fingerprints differ')
            model, dims = generation_model(args)
            self.rows = [np.zeros(dims.dim)] * max(3, self.prompt + self.tokens - 1)
            keys = _pc.KeySource.generate([], conj=True, layout='packed')
            run = ServedGeneration(GenRecorder(model, model.n_layers), args.plan, cfg, keys,
                                   work_dir=str(args.work / 'ref'), pt_rows=28, stc_cache=64)
            run.tfhe_chunk = 4096 if model.sampler is not None else 0
            run.inputs = {}
            run.prepare(self.rows, argmax=True)
            self.program = run
            spec = _pc.Session.key_manifest(cfg, keys, **run.session_kwargs())
            if json.loads(spec)['contract'] != hello['contract']:
                raise ValueError('The client and evaluator disagree on the plan contract')
            return {'spec': spec, 'level': int(run.progs[run.labels[0]].inputs[0][1])}

        def load(self, bundle):
            run = self.program
            run.bundle = bundle
            run.setup(self.rows, argmax=True)
            if run.sess.has_secret or run.fhe.has_secret_key:
                raise RuntimeError('The evaluator unexpectedly holds a decryption key')
            if args.cache_positions:
                run.precompute(self.rows, argmax=True)
                run.fhe.device_sync()
            return {'has_secret': False, 'model': fingerprint}

        def run(self, _metadata, frames):
            if self.generated or len(frames) != self.prompt:
                raise ValueError('This session accepts one complete encrypted prompt')
            self.generated = True
            run = self.program
            start = time.perf_counter()
            output, token_seconds = evaluate_request(
                run, self.rows, frames, self.tokens, lambda buf: _pc.import_ct(run.sess, buf),
                lambda reg: export_frame(run.sess, run.ct(reg), bound=4.0),
            )
            counters = run.sess.tfhe_stats() if run.tfhe_chunk else {}
            return {'token_seconds': token_seconds, 'evaluation_seconds': time.perf_counter() - start,
                    'generated_tokens': len(output), 'tfhe_calls': counters.get('calls', 0)}, output

    handler = Handler()
    try:
        serve_one(args.addr, handler, str(args.work / 'server'))
    finally:
        run = getattr(handler, 'program', None)
        if run is not None and getattr(run, 'sess', None) is not None:
            run.close()


def client(args, cfg, reference):
    from perseus.client import Client, ClientSecret, Remote, contract_hash, pack_token_rows
    from perseus.examples.gpt2.head import decode_z
    from perseus.impl.layout import Dims

    if args.embeddings is None or args.output is None:
        raise ValueError('The client requires --embeddings and --output')
    if args.prompt_ids is not None:
        ids = json.loads(args.prompt_ids)
        tokenizer = None
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    require_shape(len(ids), args.tokens)
    if sha256(args.embeddings) != reference['client_embeddings_sha256']:
        raise ValueError('Client embedding archive does not match the prepared model')
    with np.load(args.embeddings) as embeddings:
        wte = embeddings['wte']
        wpe = embeddings['wpe']
        if any(type(token) is not int or not 0 <= token < len(wte) for token in ids):
            raise ValueError('Invalid prompt token ID')
        rows = wte[ids] + wpe[:len(ids)]
        vocab = len(wte)
    dims = Dims.gpt2()
    chain = cfg['chain.preset'] or 'n32'
    secret = ClientSecret.generate(chain=chain)
    crypto = Client(secret, chain=chain, complex=True)
    remote = Remote(args.addr, crypto, str(args.work / 'client'))
    try:
        manifest = remote.handshake(contract_hash(cfg), prompt=len(ids), tokens=args.tokens,
                                    model=reference['packed_weights_sha256'])
        started = time.perf_counter()
        keys = remote.provide_keys(threads=2)
        if keys['ready']['has_secret'] or keys['ready']['model'] != reference['packed_weights_sha256']:
            raise RuntimeError('The evaluator reported an unexpected key or model state')
        setup_seconds = time.perf_counter() - started
        frames = [crypto.encrypt(pack_token_rows([row], dims.N, dims.hid, dims.dim),
                                 manifest['level'], seeded=True) for row in rows]
        start = time.perf_counter()
        stats, outputs = remote.run(frames)
        request_seconds = time.perf_counter() - start
        if len(outputs) != args.tokens:
            raise RuntimeError(f'Expected {args.tokens} encrypted replies, received {len(outputs)}')
        decoder = SimpleNamespace(ops=SimpleNamespace(decrypt_slots_complex=lambda buf: crypto.decrypt(buf)[0]), dims=dims)
        vectors = [decode_z(decoder, [frame], vocab, dims.N) for frame in outputs]
        if any(not np.isfinite(vector).all() for vector in vectors):
            raise RuntimeError('The decrypted token payload contains non-finite values')
        generated = [int(np.argmax(vector)) for vector in vectors]
    finally:
        remote.close()
    expected = next((case['greedy_ids'][:args.tokens] for case in reference['cases'].values()
                     if case['prompt_ids'] == ids and len(case['greedy_ids']) >= args.tokens), None)
    report = {
        'prompt': args.prompt, 'generated_ids': generated, 'expected_ids': expected,
        'exact_parity': None if expected is None else generated == expected,
        'continuation': tokenizer.decode(generated) if tokenizer else None, 'setup_seconds': setup_seconds,
        'evaluation_bundle_bytes': keys['info']['bytes'], 'evaluator_has_secret': keys['ready']['has_secret'],
        'request_seconds': request_seconds, 'request_frames': len(frames), 'response_frames': len(outputs),
        'sent_ciphertext_bytes': sum(map(len, frames)), 'received_ciphertext_bytes': sum(map(len, outputs)),
        'server': stats,
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(report['continuation'] if tokenizer else generated, flush=True)
    return 1 if report['exact_parity'] is False else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('server', 'client'))
    parser.add_argument('--addr', required=True, help='Private Unix-domain socket path')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--configs', type=Path)
    parser.add_argument('--selector-plan', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--cache-positions', action='store_true',
                        help='Precompute public position data during evaluator setup')
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--embeddings', type=Path)
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument('--prompt')
    prompt.add_argument('--prompt-ids')
    parser.add_argument('--tokens', type=int, default=4)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if ':' in args.addr or not Path(args.addr).is_absolute():
        parser.error('--addr must be an absolute Unix-domain socket path')
    if args.role == 'server' and (args.weights is None or args.configs is None):
        parser.error('server requires --weights and --configs')
    if args.role == 'client' and args.cache_positions:
        parser.error('--cache-positions applies to the evaluator')
    if args.role == 'client' and args.prompt_ids is None and (args.prompt is None or args.tokenizer is None):
        parser.error('client requires --prompt-ids or --prompt and --tokenizer')
    from perseus import config as pcfg

    reference = json.loads(args.reference.read_text())
    cfg = pcfg.plan_runtime(args.plan, 'n32', base=pcfg.preset('n32_gpt2_decode'))
    if args.role == 'server':
        fingerprint = sha256(args.weights)
        if fingerprint != reference['packed_weights_sha256']:
            raise ValueError('Evaluator weights do not match the prepared model')
        serve(args, cfg, fingerprint)
        return 0
    return client(args, cfg, reference)


if __name__ == '__main__':
    raise SystemExit(main())
