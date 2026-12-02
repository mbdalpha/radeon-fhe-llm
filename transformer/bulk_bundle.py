"""Use Runpod's encrypted file transfer for the one evaluation-key bundle."""

import hashlib
import os
from pathlib import Path
import runpy
import secrets
import subprocess
import sys
import time

from perseus.serve import Conn


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def send_bundle(connection, kind, path, **meta):
    if kind != 'bundle' or meta:
        raise ValueError('expected one evaluation bundle')
    work = Path(os.environ['HEAT_BULK_WORK'])
    path = Path(path).resolve()
    size = path.stat().st_size
    check = digest(path)
    code = secrets.token_hex(24)
    with (work/'sender-private.log').open('w') as log:
        command = [os.environ['HEAT_RUNPODCTL'], 'send', '--code', code, path.name]
        with subprocess.Popen(command, cwd=path.parent, stdout=log, stderr=log) as sender:
            try:
                if sender.wait(timeout=4200) != 0:
                    raise RuntimeError('encrypted bundle file transfer failed')
            finally:
                if sender.poll() is None:
                    sender.terminate()
    connection.send('bundle', bulk_bytes=size, bulk_sha256=check)


def receive_bundle(connection, path, kind):
    _, header, blobs = connection.recv(kind)
    size, check = header.get('bulk_bytes'), header.get('bulk_sha256')
    if type(size) is not int or size <= 0 or size >= (1 << 34) or not isinstance(check, str) or blobs:
        raise ValueError('expected the size and digest of the transferred evaluation bundle')
    inbox = Path(os.environ['HEAT_BULK_WORK'])
    deadline = time.monotonic() + 180
    while not (inbox/'done').exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('missing bulk receiver completion record')
        time.sleep(0.25)
    uploaded = inbox/'keys.pckb'
    if uploaded.stat().st_size != size or digest(uploaded) != check:
        raise ValueError('uploaded bundle size or digest differs from the client receipt')
    os.replace(uploaded, path)
    print(f'[bulk] evaluation bundle verified {size} bytes', flush=True)
    return header


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("send", "receive"):
        raise SystemExit("usage: bulk_bundle.py {send,receive} PROGRAM [ARGUMENT ...]")
    role, script, *args = sys.argv[1:]
    if role == "send":
        Conn.send_file = send_bundle
    else:
        Conn.recv_file = receive_bundle
    sys.path.insert(0, str(Path(script).resolve().parent))
    sys.argv = [script, *args]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
