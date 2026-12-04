"""Verify autonomous Radeon generation in the isolated evaluator launcher."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy


RESULTS = Path(__file__).resolve().parent
ISOLATION = "Radeon evaluator isolation verified: pid user network environment mounts capabilities render-node"


def verify_boundary(log):
    lines = log.splitlines()
    worker = [i for i, line in enumerate(lines) if line.startswith("Radeon evaluator isolation verified:")]
    requests = [i for i, line in enumerate(lines) if line.startswith("Seeded request: ")]
    if len(worker) != 1 or lines[worker[0]] != ISOLATION or len(requests) != 1 or worker[0] >= requests[0]:
        raise ValueError("expected one verified evaluator namespace before encrypted enrollment")
    return {"isolated_before_encrypted_enrollment": True}


def verify(oracle, fits_sha256, log, replies):
    boundary = verify_boundary(log)
    renewal = runpy.run_path(str(RESULTS / "verify-radeon-autonomous-renewal.py"))["verify_run"]
    result = renewal(oracle, fits_sha256, log, replies, 2, False)
    return {**boundary, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "fits", "trace", "replies"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify(json.loads(args.oracle.read_text()), hashlib.sha256(args.fits.read_bytes()).hexdigest(),
                        args.trace.read_text(), args.replies.read_text())
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Isolated Radeon verification failed. {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
