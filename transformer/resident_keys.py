"""Keep a single prepared Perseus evaluation-key session across connections."""

import os
from pathlib import Path
import secrets
import socket
import time

from heat_enrollment import RECEIPT, Receipt, read_document


KEY_PROTOCOL = "resident-keys-v1"


def valid_ticket(ticket):
    return isinstance(ticket, str) and len(ticket) == 64 and all(c in "0123456789abcdef" for c in ticket)


def serve_requests(conn, handler):
    while True:
        # A disconnect between frames keeps the session available for its owner.
        try:
            if not conn.sock.recv(1, socket.MSG_PEEK):
                return False
        except ConnectionResetError:
            return False
        kind, header, blobs = conn.recv()
        if kind == "bye" and not header and not blobs:
            return True
        if kind != "run":
            raise ValueError(f"unexpected '{kind}' message")
        response, frames = handler.run(header, blobs)
        conn.send("result", blobs=frames, **response)


def read_hello(conn):
    _, hello, blobs = conn.recv("hello")
    if hello.pop("key_protocol", None) != KEY_PROTOCOL or blobs:
        raise ValueError("expected a resident evaluation-key session")
    ticket = hello.pop("resume_ticket", None)
    return hello, ticket


def serve_resident(addr, handler, work_dir, idle_seconds, log=print, *, enrollment=None):
    from perseus.serve import ProtocolError, accept, listen

    stats = {"sent": 0, "received": 0, "connections": 0, "rejected": 0}
    path = Path(work_dir) / "keys.pckb"
    ticket = secrets.token_hex(32)
    receipt = Receipt.parse(read_document(enrollment / RECEIPT)) if enrollment is not None else None
    with listen(addr) as listener:
        log(f"[serve] listening on {addr}")
        conn = accept(listener)
        try:
            options, peer_ticket = read_hello(conn)
            if peer_ticket is not None:
                raise ValueError("no resident session is available")
            enrolled_id = receipt.bundle_sha256 if receipt is not None else None
            if options.get("enrollment_id") != enrolled_id:
                raise ValueError("client does not match the installed key enrollment")
            manifest = handler.manifest(options)
            if receipt is not None:
                receipt.check_manifest(options, manifest)
            conn.send("manifest", **manifest, key_protocol=KEY_PROTOCOL)
            t0 = time.monotonic()
            if receipt is None:
                conn.recv_file(str(path), "bundle")
                bundle = path
            else:
                bundle = receipt.check_bundle(enrollment)
            received = time.monotonic()
            ready = handler.load(str(bundle))
            receive_seconds = round(received - t0, 2)
            load_seconds = round(time.monotonic() - received, 2)
            if receipt is None:
                os.remove(path)
                startup = {"bundle_recv_s": receive_seconds}
                log(f"[serve] evaluation keys received in {receive_seconds}s and loaded in {load_seconds}s")
            else:
                ready["loaded_enrollment"] = enrolled_id
                startup = {"bundle_check_s": receive_seconds}
                log(f"[serve] enrolled evaluation keys verified in {receive_seconds}s and loaded in {load_seconds}s")
            conn.send("ready", **ready, **startup, load_s=load_seconds,
                      reused_evaluation_keys=False, resume_ticket=ticket)
            done = serve_requests(conn, handler)
        except (OSError, ValueError, RuntimeError) as error:
            try:
                conn.send("error", message=str(error))
            except OSError:
                pass
            raise
        finally:
            stats["connections"] = 1
            stats["sent"], stats["received"] = conn.sent, conn.received
            conn.close()
        while not done:
            deadline = time.monotonic() + idle_seconds
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return stats
                listener.settimeout(remaining)
                try:
                    conn = accept(listener)
                except TimeoutError:
                    return stats
                try:
                    conn.sock.settimeout(min(5, remaining))
                    offered, peer_ticket = read_hello(conn)
                    if (not valid_ticket(peer_ticket) or not secrets.compare_digest(peer_ticket, ticket)
                            or offered != options):
                        raise ValueError("resident session does not match")
                except (OSError, ProtocolError, ValueError, TypeError, KeyError):
                    stats["rejected"] += 1
                    try:
                        conn.send("error", message="resident session does not match")
                    except OSError:
                        pass
                    conn.close()
                    continue
                break
            try:
                conn.sock.settimeout(None)
                handler.reset_request()
                conn.send("manifest", **manifest, key_protocol=KEY_PROTOCOL)
                conn.send("ready", **ready, reused_evaluation_keys=True, resume_ticket=ticket)
                done = serve_requests(conn, handler)
            finally:
                stats["connections"] += 1
                stats["sent"] += conn.sent
                stats["received"] += conn.received
                conn.close()
    return stats
