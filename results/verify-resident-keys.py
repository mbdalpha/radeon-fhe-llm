"""Verify resident-key reconnects over real Unix sockets."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from perseus.serve import ProtocolError, connect
from resident_keys import KEY_PROTOCOL, serve_resident


class Fixture:
    def __init__(self):
        self.loads = 0
        self.resets = 0
        self.next = 0

    def manifest(self, hello):
        assert hello == {"tokens": 8, "contract": "fixture"}
        return {"spec": "fixture"}

    def load(self, path):
        assert Path(path).read_bytes() == b"evaluation bundle fixture"
        self.loads += 1
        return {"has_secret": False}

    def reset_request(self):
        self.resets += 1
        self.next = 0

    def run(self, header, frames):
        assert header == {"t": self.next} and len(frames) == 1
        self.next += 1
        return header, frames


def send_hello(conn, **options):
    hello = {"tokens": 8, "contract": "fixture", "key_protocol": KEY_PROTOCOL}
    conn.send("hello", **(hello | options))


def run_token(conn, pos):
    conn.send("run", t=pos, blobs=[b"input fixture"])
    assert conn.recv("result") == ("result", {"t": pos}, [b"input fixture"])


def register(client, upload):
    client.sock.settimeout(8)
    send_hello(client)
    assert client.recv("manifest")[1]["key_protocol"] == KEY_PROTOCOL
    client.send_file("bundle", str(upload))
    ready = client.recv("ready")[1]
    assert ready["has_secret"] is False and ready["reused_evaluation_keys"] is False
    return ready["resume_ticket"]


def main():
    with TemporaryDirectory(prefix="heat-resident-") as directory, ThreadPoolExecutor(max_workers=1) as pool:
        root = Path(directory)
        addr = str(root / "test.sock")
        upload = root / "upload.pckb"
        upload.write_bytes(b"evaluation bundle fixture")
        fixture = Fixture()
        serving = pool.submit(serve_resident, addr, fixture, root, 5, lambda message: None)
        with closing(connect(addr, timeout=5)) as client:
            ticket = register(client, upload)
            run_token(client, 0)
            run_token(client, 1)

        rejected = ({"resume_ticket": "0" * 64}, {"resume_ticket": ticket, "tokens": 9}, {})
        for options in rejected:
            with closing(connect(addr, timeout=5)) as client:
                client.sock.settimeout(8)
                send_hello(client, **options)
                try:
                    client.recv("manifest")
                except ProtocolError as error:
                    assert str(error) == "peer error: resident session does not match"
                else:
                    raise AssertionError("an invalid reconnect reached the resident session")

        for final in (False, True):
            with closing(connect(addr, timeout=5)) as client:
                client.sock.settimeout(8)
                send_hello(client, resume_ticket=ticket)
                assert client.recv("manifest")[1]["key_protocol"] == KEY_PROTOCOL
                ready = client.recv("ready")[1]
                assert ready["has_secret"] is False and ready["reused_evaluation_keys"] is True
                assert ready["resume_ticket"] == ticket
                run_token(client, 0)
                if final:
                    client.send("bye")
        stats = serving.result(timeout=8)
        assert stats["connections"] == 3 and stats["rejected"] == len(rejected)
        assert fixture.loads == 1 and fixture.resets == 2
        assert not (root / "keys.pckb").exists()
        another = str(root / "expires.sock")
        idle = pool.submit(serve_resident, another, Fixture(), root, 1, lambda message: None)
        with closing(connect(another, timeout=5)) as client:
            register(client, upload)
        assert idle.result(timeout=3)["connections"] == 1
        print(json.dumps({"accepted_connections": stats["connections"], "rejected_reconnects": stats["rejected"],
                          "uploaded_bundles": fixture.loads, "request_resets": fixture.resets,
                          "idle_session_closed": True}))


if __name__ == "__main__":
    main()
