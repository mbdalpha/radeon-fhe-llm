"""Send one encrypted prompt and return an encrypted GPT-2 continuation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import hashlib
import json
from pathlib import Path
from queue import SimpleQueue
import sys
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


def evaluate_request(run, rows, prompt_frames, tokens, import_frame, export_z, emit):
    """The only prompt inputs are ciphertexts. Feedback stays in GPU registers."""
    for pos, frame in enumerate(prompt_frames):
        run.inputs[pos] = import_frame(frame)
        run.token(pos, rows, argmax=True)
    token_seconds = []
    pos = len(prompt_frames) - 1
    for step in range(tokens):
        start = time.perf_counter()
        if step:
            entry = run.feedback(pos)
            pos += 1
            run.token(pos, rows, argmax=True, entry=entry, variant=run.FB_VARIANT)
        frame = export_z(run.argmax(pos))
        token_seconds.append(time.perf_counter() - start)
        emit(frame)
    return token_seconds


def receive_batch(remote, frames, tokens):
    from perseus.serve import ProtocolError

    try:
        stats, outputs = remote.run(frames)
        finished = time.perf_counter()
        count = stats.get('generated_tokens')
        if type(count) is not int or count != tokens or len(outputs) != tokens or not all(outputs):
            raise ProtocolError('The evaluator returned an invalid batch of encrypted replies')
        return stats, outputs, finished
    finally:
        with suppress(OSError):
            remote.close()


def receive_stream(remote, frames, tokens, receive_token):
    from perseus.serve import ProtocolError

    arrivals = SimpleQueue()

    def read():
        try:
            remote.conn.send('run', blobs=frames, stream=True)
            for index in range(tokens):
                _, header, output = remote.conn.recv('token')
                sequence = header.get('index')
                if type(sequence) is not int or sequence != index or len(output) != 1 or not output[0]:
                    raise ProtocolError(f'Invalid encrypted reply at token index {index}')
                arrivals.put((output[0], time.perf_counter()))
            _, stats, extra = remote.conn.recv('result')
            count = stats.get('generated_tokens')
            if extra or type(count) is not int or count != tokens:
                raise ProtocolError('The evaluator returned an invalid final token count')
            return stats, time.perf_counter()
        finally:
            # Finish the wire session regardless of what the client decrypts.
            with suppress(OSError):
                remote.close()
            arrivals.put(None)

    with ThreadPoolExecutor(max_workers=1) as receiver:
        received = receiver.submit(read)
        for frame, arrival in iter(arrivals.get, None):
            receive_token(frame, arrival)
        return received.result()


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
            manifest = {'spec': spec, 'level': int(run.progs[run.labels[0]].inputs[0][1])}
            if args.stream:
                manifest['generation_stream'] = True
            return manifest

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

        def run(self, metadata, frames):
            output = []
            return self.run_stream(metadata, frames, output.append), output

        def run_stream(self, _metadata, frames, emit):
            if self.generated or len(frames) != self.prompt:
                raise ValueError('This session accepts one complete encrypted prompt')
            self.generated = True
            run = self.program
            start = time.perf_counter()
            token_seconds = evaluate_request(
                run, self.rows, frames, self.tokens, lambda buf: _pc.import_ct(run.sess, buf),
                lambda reg: export_frame(run.sess, run.ct(reg), bound=4.0), emit,
            )
            counters = run.sess.tfhe_stats() if run.tfhe_chunk else {}
            return {'token_seconds': token_seconds, 'evaluation_seconds': time.perf_counter() - start,
                    'generated_tokens': len(token_seconds), 'tfhe_calls': counters.get('calls', 0)}

    handler = Handler()
    try:
        options = {'stream': True} if args.stream else {}
        serve_one(args.addr, handler, str(args.work / 'server'), **options)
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
    log = (lambda message: print(message, file=sys.stderr)) if args.stream else print
    remote = Remote(args.addr, crypto, str(args.work / 'client'), log=log)
    generated, reply_received_seconds = [], []
    received_bytes = 0
    decoder = SimpleNamespace(ops=SimpleNamespace(decrypt_slots_complex=lambda buf: crypto.decrypt(buf)[0]), dims=dims)

    def receive_token(frame, arrival=None):
        nonlocal received_bytes
        if arrival is not None:
            reply_received_seconds.append(arrival - start)
        received_bytes += len(frame)
        vector = decode_z(decoder, [frame], vocab, dims.N)
        if not np.isfinite(vector).all():
            raise RuntimeError('The decrypted token payload contains non-finite values')
        generated.append(int(np.argmax(vector)))
        if args.stream:
            event = {'index': len(generated) - 1, 'token_id': generated[-1]}
            if tokenizer:
                event['continuation'] = tokenizer.decode(generated)
            print(json.dumps(event), flush=True)

    try:
        manifest = remote.handshake(contract_hash(cfg), prompt=len(ids), tokens=args.tokens,
                                    model=reference['packed_weights_sha256'])
        if args.stream and manifest.get('generation_stream') is not True:
            raise RuntimeError('The evaluator does not offer encrypted reply streaming')
        started = time.perf_counter()
        keys = remote.provide_keys(threads=2)
        if keys['ready']['has_secret'] or keys['ready']['model'] != reference['packed_weights_sha256']:
            raise RuntimeError('The evaluator reported an unexpected key or model state')
        setup_seconds = time.perf_counter() - started
        frames = [crypto.encrypt(pack_token_rows([row], dims.N, dims.hid, dims.dim),
                                 manifest['level'], seeded=True) for row in rows]
    except BaseException:
        with suppress(OSError):
            remote.close()
        raise
    start = time.perf_counter()
    if args.stream:
        stats, finished = receive_stream(remote, frames, args.tokens, receive_token)
    else:
        stats, outputs, finished = receive_batch(remote, frames, args.tokens)
        for frame in outputs:
            receive_token(frame)
    request_seconds = finished - start
    expected = next((case['greedy_ids'][:args.tokens] for case in reference['cases'].values()
                     if case['prompt_ids'] == ids and len(case['greedy_ids']) >= args.tokens), None)
    report = {
        'prompt': args.prompt, 'generated_ids': generated, 'expected_ids': expected,
        'exact_parity': None if expected is None else generated == expected,
        'continuation': tokenizer.decode(generated) if tokenizer else None, 'setup_seconds': setup_seconds,
        'evaluation_bundle_bytes': keys['info']['bytes'], 'evaluator_has_secret': keys['ready']['has_secret'],
        'request_seconds': request_seconds, 'request_frames': len(frames), 'response_frames': len(generated),
        'sent_ciphertext_bytes': sum(map(len, frames)), 'received_ciphertext_bytes': received_bytes,
        'server': stats,
    }
    if args.stream:
        report['reply_received_seconds'] = reply_received_seconds
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    if not args.stream:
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
    parser.add_argument('--stream', action='store_true',
                        help='Send encrypted replies as each token is selected')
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
