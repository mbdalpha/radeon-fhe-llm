"""Generate a client profile and a separately transferable HEAT key bundle."""

import argparse
import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory


PROFILE = "client.json"
BUNDLE = "keys.pckb"
RECEIPT = "enrollment.json"
FORMAT = "heat-key-enrollment-v1"
MAX_DOCUMENT = 1 << 20


def read_document(path, private=False):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{path} is not a regular file")
        if private and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError(f"{path} must be readable only by the client user")
        content = stream.read(MAX_DOCUMENT + 1)
    if len(content) > MAX_DOCUMENT:
        raise ValueError(f"{path} exceeds the enrollment document limit")
    document = json.loads(content)
    if not isinstance(document, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return document


def write_document(path, value):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def scope(hello):
    return {"tokens": hello["tokens"], "readout": hello.get("readout", "logits")}


def manifest_digest(hello, manifest):
    identity = {
        "scope": scope(hello),
        "spec": json.loads(manifest["spec"]),
        "blocks": manifest["n_layers"],
        "input": manifest["input"],
        "readout": manifest.get("readout", "logits"),
    }
    data = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class Receipt:
    manifest_sha256: str
    bundle_sha256: str
    bundle_bytes: int

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or raw.get("format") != FORMAT:
            raise ValueError("unrecognized key enrollment format")
        manifest, bundle, size = (raw[name] for name in ("manifest_sha256", "bundle_sha256", "bundle_bytes"))
        if not is_digest(manifest) or not is_digest(bundle) or type(size) is not int or size <= 0:
            raise ValueError("invalid key enrollment receipt")
        return cls(manifest, bundle, size)

    def document(self):
        return {"format": FORMAT, "manifest_sha256": self.manifest_sha256,
                "bundle_sha256": self.bundle_sha256, "bundle_bytes": self.bundle_bytes}

    def check_manifest(self, hello, manifest):
        if manifest_digest(hello, manifest) != self.manifest_sha256:
            raise ValueError("evaluator key manifest differs from the enrollment")

    def check_bundle(self, directory):
        bundle = directory / BUNDLE
        info = bundle.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != self.bundle_bytes:
            raise ValueError("evaluator key bundle has the wrong type or size")
        if file_digest(bundle) != self.bundle_sha256:
            raise ValueError("evaluator key bundle differs from the enrollment")
        return bundle


def load_profile(path):
    document = read_document(path, private=True)
    receipt = Receipt.parse(document)
    return receipt, base64.b64decode(document["secret"], validate=True)


def enroll(request_path, output, threads):
    from perseus.client import Client, ClientSecret

    request = read_document(request_path)
    if request.get("format") != FORMAT:
        raise ValueError("unrecognized key manifest export")
    hello, manifest = request["scope"], request["manifest"]
    expected = manifest_digest(hello, manifest)
    if output.exists():
        existing, _ = load_profile(output / PROFILE)
        existing.check_manifest(hello, manifest)
        if existing != Receipt.parse(read_document(output / "evaluator" / RECEIPT)):
            raise ValueError("existing client and evaluator receipts differ")
        existing.check_bundle(output / "evaluator")
        return existing

    spec = json.loads(manifest["spec"])
    secret = ClientSecret.generate(chain=spec["chain"])
    client = Client(secret, chain=spec["chain"], complex=True)
    if client.params_hash != spec["params_hash"]:
        raise ValueError("exported manifest uses a different parameter set")

    with TemporaryDirectory(prefix=".heat-enrollment-", dir=output.parent) as work:
        stage = Path(work) / "ready"
        evaluator = stage / "evaluator"
        stage.mkdir(mode=0o700)
        evaluator.mkdir(mode=0o700)
        bundle = evaluator / BUNDLE
        client.keygen(manifest["spec"], str(bundle), threads=threads)
        bundle.chmod(0o600)
        receipt = Receipt(expected, file_digest(bundle), bundle.stat().st_size)
        write_document(evaluator / RECEIPT, receipt.document())
        identity = {**receipt.document(), "secret": base64.b64encode(secret.to_bytes()).decode("ascii")}
        write_document(stage / PROFILE, identity)
        stage.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        print(json.dumps(enroll(args.manifest, args.out, args.threads).document()))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
