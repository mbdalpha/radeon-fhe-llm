"""Compare the two HEAT message sizes over the same authenticated stream."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import socket
import struct
import time

FULL = 7_603_282
COMPACT = 1_311_052
REPLY = 2_097_414


def consume(connection, size):
    digest = hashlib.sha256()
    while size:
        part = connection.recv(min(size, 256 << 10))
        if not part:
            raise EOFError('peer closed before the frame ended')
        digest.update(part)
        size -= len(part)
    return digest.digest()


def read_header(connection):
    header = connection.recv(4, socket.MSG_WAITALL)
    if len(header) != 4:
        raise EOFError('short header')
    return struct.unpack('<I', header)[0]


def serve(address):
    reply = random.Random(3492).randbytes(REPLY)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(address))
        listener.listen()
        connection, _ = listener.accept()
        with connection:
            requests = 0
            while length := read_header(connection):
                if length not in (FULL, COMPACT):
                    raise ValueError(f'wrong input size {length}')
                digest = consume(connection, length)
                connection.sendall(digest)
                connection.sendall(reply)
                requests += 1
            print(json.dumps({'completed_round_trips': requests}))


def client(address):
    rng = random.Random(1017)
    requests = {length: rng.randbytes(length) for length in (FULL, COMPACT)}
    hashes = {length: hashlib.sha256(data).digest() for length, data in requests.items()}
    reply = hashlib.sha256(random.Random(3492).randbytes(REPLY)).digest()
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(120)
        connection.connect(str(address))
        for pair in range(6):
            order = (FULL, COMPACT) if pair % 2 == 0 else (COMPACT, FULL)
            for size in order:
                before = time.monotonic()
                connection.sendall(struct.pack('<I', size))
                connection.sendall(requests[size])
                if connection.recv(32, socket.MSG_WAITALL) != hashes[size]:
                    raise ValueError('server received a different request')
                if consume(connection, REPLY) != reply:
                    raise ValueError('client received a different reply')
                print(json.dumps({'pair': pair, 'input_bytes': size, 'output_bytes': REPLY,
                                  'wall_s': time.monotonic() - before, 'warmup': pair == 0}), flush=True)
        connection.sendall(b'\x00' * 4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('client', 'evaluator'))
    parser.add_argument('socket', type=Path)
    args = parser.parse_args()
    (serve if args.role == 'evaluator' else client)(args.socket)
