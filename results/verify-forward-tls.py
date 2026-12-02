"""Check mutual TLS, byte integrity and stream shutdown through the real forwarders."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import socket
import random
import ssl
import subprocess
from tempfile import TemporaryDirectory


def issue(root, name, server=False):
    cert = root / (name + '.crt')
    key = root / (name + '.key')
    usage = 'serverAuth' if server else 'clientAuth'
    command = ['openssl', 'req', '-new', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:prime256v1',
               '-noenc', '-days', '1', '-subj', f'/CN={name}', '-addext', 'basicConstraints=critical,CA:FALSE',
               '-addext', f'extendedKeyUsage=critical,{usage}', '-keyout', str(key), '-out', str(cert)]
    if server:
        command.extend(['-addext', f'subjectAltName=DNS:{name}'])
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return cert, key


def read_all(conn):
    digest = hashlib.sha256()
    count = 0
    while block := conn.recv(262144):
        digest.update(block)
        count += len(block)
    return count, digest.hexdigest()


def send_and_close(conn, payload):
    conn.sendall(payload)
    conn.shutdown(socket.SHUT_WR)


def read_exact(conn, size):
    received = bytearray()
    while len(received) < size:
        block = conn.recv(size - len(received))
        if not block:
            raise EOFError("connection closed before the whole test payload arrived")
        received.extend(block)
    return received


def reject(address, server, credentials=None, server_name='heat-evaluator.invalid', protocol='perseus-fhe/1'):
    context = ssl.create_default_context(cafile=str(server))
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.set_alpn_protocols([protocol])
    if credentials:
        context.load_cert_chain(*credentials)
    with socket.create_connection(address, timeout=5) as conn:
        try:
            with context.wrap_socket(conn, server_hostname=server_name) as wrapped:
                wrapped.sendall(b'reject this')
                if wrapped.recv(1) == b'':
                    return
        except (ssl.SSLError, ConnectionResetError, BrokenPipeError):
            return
    raise AssertionError('unauthorized TLS connection received data')


def launch(binary, name, path, address, identity, peer, connections):
    cert, key = identity
    command = [binary, '-role', name, '-socket', str(path), '-address', address, '-cert', cert, '-key', key,
               '-peer', peer]
    if connections != 1:
        command.extend(['-connections', str(connections)])
    return subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def stop(process):
    if process.poll() is None:
        process.terminate()
    process.communicate(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('--connections', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    with TemporaryDirectory(prefix='heat-tls-') as name, ExitStack() as stack:
        root = Path(name)
        evaluator = issue(root, 'heat-evaluator.invalid', server=True)
        client = issue(root, 'heat-client')
        stranger = issue(root, 'other-client')
        target = root / 'target.sock'
        listener = stack.enter_context(socket.socket(socket.AF_UNIX))
        listener.bind(str(target))
        listener.listen()
        evaluator_forwarder = launch(args.binary, 'evaluator', target, '127.0.0.1:0', evaluator, client[0], args.connections)
        stack.callback(stop, evaluator_forwarder)
        address = json.loads(evaluator_forwarder.stdout.readline())['listening']
        host, port = address.split(':')
        reject((host, int(port)), evaluator[0])
        reject((host, int(port)), evaluator[0], stranger)
        reject((host, int(port)), evaluator[0], client, server_name='wrong-evaluator.invalid')
        reject((host, int(port)), evaluator[0], client, protocol='wrong-alpn')
        listener.settimeout(0.25)
        try:
            listener.accept()[0].close()
        except TimeoutError:
            pass
        else:
            raise AssertionError('an unauthenticated peer reached the Unix socket')

        origin = root / 'origin.sock'
        client_forwarder = launch(args.binary, 'client', origin, address, client, evaluator[0], args.connections)
        stack.callback(stop, client_forwarder)
        assert json.loads(client_forwarder.stdout.readline())['listening'] == str(origin)
        listener.settimeout(5)
        rng = random.Random(226)
        large = rng.randbytes(1_311_052)
        reply = rng.randbytes(2_097_414)
        for index in range(args.connections):
            with socket.socket(socket.AF_UNIX) as local_client, ThreadPoolExecutor(max_workers=1) as threads:
                local_client.settimeout(5)
                local_client.connect(str(origin))
                local_evaluator, _ = listener.accept()
                with local_evaluator:
                    local_evaluator.settimeout(5)
                    if args.connections == 2 and index == 0:
                        request_sent = threads.submit(local_client.sendall, large)
                        assert read_exact(local_evaluator, len(large)) == large
                        request_sent.result()
                        reply_sent = threads.submit(local_evaluator.sendall, reply)
                        assert read_exact(local_client, len(reply)) == reply
                        reply_sent.result()
                        local_client.close()
                        assert local_evaluator.recv(1) == b''
                        continue
                    request_sent = threads.submit(send_and_close, local_client, large)
                    assert read_all(local_evaluator) == (len(large), hashlib.sha256(large).hexdigest())
                    request_sent.result()
                    reply_sent = threads.submit(send_and_close, local_evaluator, reply)
                    assert read_all(local_client) == (len(reply), hashlib.sha256(reply).hexdigest())
                    reply_sent.result()
        for process, sent, received in [(client_forwarder, len(large), len(reply)),
                                        (evaluator_forwarder, len(reply), len(large))]:
            out, errors = process.communicate(timeout=5)
            if process.returncode:
                raise RuntimeError(errors)
            assert [json.loads(line) for line in out.splitlines()] == [
                {'to_peer_bytes': sent, 'from_peer_bytes': received}] * args.connections
        print(json.dumps({'rejected_bad_handshakes': 4, 'request_bytes': len(large), 'reply_bytes': len(reply),
                          'authenticated_connections': args.connections,
                          'payloads_digest_matched': True, 'half_closed_cleanly': True}))


if __name__ == '__main__':
    main()
