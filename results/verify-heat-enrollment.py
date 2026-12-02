"""Verify that installed evaluator keys outlive the serving process."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from perseus.serve import ProtocolError, connect
from heat_enrollment import BUNDLE, RECEIPT, Receipt, file_digest, load_profile, manifest_digest, write_document
from resident_keys import KEY_PROTOCOL, serve_resident


HELLO = {"tokens": 8, "readout": "hidden-v1"}
MANIFEST = {"spec": '{"contract":"fixture","params_hash":"fixture"}',
            "n_layers": 12, "input": {"level": 50, "deg": 1}, "readout": "hidden-v1"}


class Fixture:
    def __init__(self):
        self.loads = 0

    def manifest(self, hello):
        return MANIFEST

    def load(self, bundle):
        assert Path(bundle).read_bytes() == b"evaluation bundle fixture"
        self.loads += 1
        return {"has_secret": False}

    def run(self, header, frames):
        return header, frames


def verify_session(pool, root, evaluator, receipt, serial, *, bad_id=False, bad_scope=False, corrupt=False):
    addr = str(root / f"request-{serial}.sock")
    fixture = Fixture()
    serving = pool.submit(serve_resident, addr, fixture, root, 0, lambda msg: None, enrollment=evaluator)
    with closing(connect(addr, timeout=5)) as client:
        client.sock.settimeout(8)
        hello = {**HELLO, "tokens": 9} if bad_scope else HELLO
        client.send("hello", **hello, key_protocol=KEY_PROTOCOL,
                    enrollment_id="f" * 64 if bad_id else receipt.bundle_sha256)
        if not bad_id and not bad_scope:
            assert client.recv("manifest")[1] == {**MANIFEST, "key_protocol": KEY_PROTOCOL}
        if bad_id or bad_scope or corrupt:
            try:
                client.recv()
            except ProtocolError as error:
                assert "enrollment" in str(error)
            else:
                raise AssertionError("an invalid enrollment reached ready")
        else:
            assert client.recv("ready")[1]["loaded_enrollment"] == receipt.bundle_sha256
            client.send("run", t=0, blobs=[b"new request"])
            assert client.recv("result") == ("result", {"t": 0}, [b"new request"])
            client.send("bye")
    if bad_id or bad_scope or corrupt:
        try:
            serving.result(timeout=8)
        except ValueError:
            assert fixture.loads == 0
        else:
            raise AssertionError("the evaluator accepted invalid credentials")
    else:
        assert serving.result(timeout=8)["connections"] == 1
        assert fixture.loads == 1


def main():
    with TemporaryDirectory(prefix="heat-enrolled-") as directory, ThreadPoolExecutor(max_workers=1) as pool:
        root = Path(directory)
        evaluator = root / "evaluator"
        evaluator.mkdir(mode=0o700)
        bundle = evaluator / BUNDLE
        bundle.write_bytes(b"evaluation bundle fixture")
        receipt = Receipt(manifest_digest(HELLO, MANIFEST), file_digest(bundle), bundle.stat().st_size)
        write_document(evaluator / RECEIPT, receipt.document())
        profile = root / "client.json"
        write_document(profile, {**receipt.document(), "secret": "Y2xpZW50LW9ubHk="})
        assert load_profile(profile) == (receipt, b"client-only")

        profile.chmod(0o644)
        try:
            load_profile(profile)
        except ValueError:
            pass
        else:
            raise AssertionError("client accepted a publicly readable profile")
        assert not (evaluator / "client.json").exists()

        verify_session(pool, root, evaluator, receipt, 1)
        verify_session(pool, root, evaluator, receipt, 2)
        verify_session(pool, root, evaluator, receipt, 3, bad_id=True)
        verify_session(pool, root, evaluator, receipt, 4, bad_scope=True)
        bundle.write_bytes(b"corrupted" + bundle.read_bytes()[9:])
        verify_session(pool, root, evaluator, receipt, 5, corrupt=True)
        print(json.dumps({"independent_evaluators": 2, "wrong_id_rejected": True,
                          "wrong_scope_rejected": True, "corrupted_bundle_rejected": True,
                          "insecure_profile_rejected": True}))


if __name__ == "__main__":
    main()
