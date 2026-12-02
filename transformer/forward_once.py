"""Copy one connection between a private Unix socket and loopback TCP."""

import argparse
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import suppress
import json
from pathlib import Path
import socket


def copy(source, destination):
    count = 0
    try:
        while data := source.recv(1 << 20):
            destination.sendall(data)
            count += len(data)
    finally:
        with suppress(OSError):
            destination.shutdown(socket.SHUT_WR)
    return count


def bridge(left, right):
    with ThreadPoolExecutor(max_workers=2) as pool:
        up = pool.submit(copy, left, right)
        down = pool.submit(copy, right, left)
        try:
            for result in wait((up, down), return_when=FIRST_EXCEPTION).done:
                result.result()
            return [up.result(), down.result()]
        except OSError:
            for endpoint in (left, right):
                with suppress(OSError):
                    endpoint.shutdown(socket.SHUT_RDWR)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=("unix-to-loopback", "loopback-to-unix"))
    parser.add_argument("socket", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    unix_source = args.direction == "unix-to-loopback"
    source_address = str(args.socket) if unix_source else ("127.0.0.1", args.port)
    destination_address = ("127.0.0.1", args.port) if unix_source else str(args.socket)
    with socket.socket(socket.AF_UNIX if unix_source else socket.AF_INET) as listener:
        if unix_source:
            assert not args.socket.exists()
        listener.bind(source_address)
        listener.listen(1)
        print(json.dumps({"listening": listener.getsockname()}), flush=True)
        try:
            left, _ = listener.accept()
            with left, socket.socket(socket.AF_INET if unix_source else socket.AF_UNIX) as right:
                right.connect(destination_address)
                received, sent = bridge(left, right)
            print(json.dumps({"received": received, "sent": sent}), flush=True)
        finally:
            if unix_source:
                args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
