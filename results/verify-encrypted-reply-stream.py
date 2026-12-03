"""Verify streamed reply ordering with real CKKS frames and a synthetic evaluator."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import numpy as np

from perseus.client import Client, ClientSecret, Remote
from perseus.serve import ProtocolError, server

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'transformer'))
from serve_hybrid_generate import receive_batch, receive_stream


def check(mode, crypto, prompt, outputs, expected):
    seen, decoded = [], []
    first_decoded, evaluator_finished = Event(), Event()
    batch = mode.startswith('batch')
    expected_error = {'batch-local-error': ValueError, 'local-error': ValueError,
                      'batch-count-error': ProtocolError}.get(mode)
    accept = server.accept

    def observe(listener):
        conn = accept(listener)
        conn.sock.settimeout(8)
        original_recv, original_recv_file = conn.recv, conn.recv_file

        def recv(*args):
            message = original_recv(*args)
            seen.append(message[0])
            return message

        def recv_file(path, kind):
            header = original_recv_file(path, kind)
            seen.append(kind)
            return header

        conn.recv, conn.recv_file = recv, recv_file
        return conn

    class Evaluator:
        def manifest(self, hello):
            spec = {'contract': hello['contract'], 'params_hash': hello['params_hash']}
            return {'spec': json.dumps(spec), 'generation_stream': True}

        def load(self, path):
            assert Path(path).read_bytes() == b'synthetic bundle'
            return {'has_secret': False}

        def run(self, header, frames):
            assert batch and frames == [prompt]
            count = len(outputs) - 1 if mode == 'batch-count-error' else len(outputs)
            return {'generated_tokens': count}, outputs

        def run_stream(self, header, frames, emit):
            assert mode != 'batch' and frames == [prompt]
            for index, frame in enumerate(outputs):
                emit(frame)
                if mode == 'stream' and index == 0:
                    assert first_decoded.wait(4), 'First encrypted reply was buffered'
            evaluator_finished.set()
            return {'generated_tokens': len(outputs)}

    def consume(ciphertext, arrival=None):
        if batch:
            assert remote.conn.sock.fileno() == -1, 'Batch decryption started before the connection closed'
        if mode in ('local-error', 'batch-local-error'):
            raise ValueError('local consumer failed')
        vector = crypto.decrypt(ciphertext)[0]
        decoded.append(float(vector[0].real))
        if mode == 'stream' and len(decoded) == 1:
            assert not evaluator_finished.is_set(), 'Client decoded only after evaluation completed'
            first_decoded.set()

    with TemporaryDirectory() as work, patch.object(server, 'accept', observe), ThreadPoolExecutor(1) as pool:
        addr = str(Path(work) / 'generation.sock')
        evaluator = pool.submit(server.serve_one, addr, Evaluator(), str(Path(work) / 'server'),
                                lambda _: None, stream=True)
        remote = Remote(addr, crypto, str(Path(work) / 'client'), log=lambda _: None)
        remote.conn.sock.settimeout(8)
        try:
            assert remote.handshake('streaming-probe')['generation_stream'] is True
            remote.conn.send('bundle', (b'synthetic bundle',))
            assert remote.conn.recv('ready')[1]['has_secret'] is False
            try:
                if batch:
                    result, replies, _ = receive_batch(remote, [prompt], len(outputs))
                    for reply in replies:
                        consume(reply)
                else:
                    result, _ = receive_stream(remote, [prompt], len(outputs), consume)
            except (ValueError, ProtocolError) as exc:
                assert type(exc) is expected_error, exc
                assert not decoded
            else:
                assert expected_error is None, 'The expected error was lost'
                assert result['generated_tokens'] == len(expected)
                np.testing.assert_allclose(decoded, expected, rtol=0, atol=1e-4)
        finally:
            remote.conn.close()
        evaluator.result(timeout=8)
    assert seen == ['hello', 'bundle', 'run', 'bye'], seen
    print(json.dumps({'mode': mode, 'client_messages': seen, 'decoded': len(decoded),
                      'first_reply_before_evaluation_finished': first_decoded.is_set()}))


if __name__ == '__main__':
    crypto = Client(ClientSecret.generate(chain='n32'), chain='n32', complex=True)
    values = (0.25, 0.5)
    prompt = crypto.encrypt(np.array([0.75]), 2, seeded=True)
    responses = [crypto.encrypt(np.array([value]), 2) for value in values]
    for mode in ('batch', 'batch-local-error', 'batch-count-error', 'stream', 'local-error'):
        check(mode, crypto, prompt, responses, values)
