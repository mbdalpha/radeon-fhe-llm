"""Screen compact reply ring sizes against the pinned sparse-secret table."""

import argparse
import json
import math
from pathlib import Path
import runpy


PARAMETER_CHECK = Path(__file__).with_name("check-ckks-security.py")
SECRET_WEIGHT = 192


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=Path, help="JSON from the evaluator's parameter report")
    parser.add_argument("upstream", type=Path, help="checkout of the pinned rlwe-params revision")
    args = parser.parse_args()
    checker = runpy.run_path(str(PARAMETER_CHECK))
    try:
        profiles = json.loads(args.parameters.read_bytes())
        residual, = (profile["residual"] for profile in profiles if profile["residual"]["log_n"] == 16)
        q0 = int(residual["q"][0])
        p0 = int(residual["p"][0])
        table = json.loads(checker["pinned_source"](args.upstream, "tables/128bits_security.json"))
        raw = json.loads(checker["pinned_source"](args.upstream, "tables/results.json"))
        if str(table["error"]["sigma"]) != str(residual["error_sigma"]):
            raise ValueError("the evaluator and table use different error standard deviations")
        target = table["target"]
        rows = []
        for log_n in (12, 13, 14):
            limit, = (row for row in table["cells"]
                      if row["log_n"] == log_n and row["secret"]["kind"] == "sparse_ternary"
                      and row["secret"]["h"] == SECRET_WEIGHT and row["status"] == "boundary")
            boundary = limit["max_log_q"]
            if raw["cells"][f"{log_n}:{SECRET_WEIGHT}:{target}"]["logq"] != boundary:
                raise ValueError("the published boundary disagrees with the estimator record")
            rows.append({
                "ring_degree": 1 << log_n,
                "published_limit_log_q": boundary,
                "ciphertext_q0_within_bound": q0 <= (1 << boundary),
                "switch_q0p0_within_bound": q0 * p0 <= (1 << boundary),
            })
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps({
        "scope": "An ordinary-RLWE modulus screen at the target reply ring degree. The larger-ring switching key and its joint exposure require separate analysis.",
        "published_revision": checker["SOURCE_REVISION"], "target_bits": target,
        "reply_secret_hamming_weight": SECRET_WEIGHT, "error_sigma": residual["error_sigma"],
        "ciphertext_q0": str(q0), "switch_p0": str(p0), "switch_log_q0p0": math.log2(q0 * p0),
        "candidates": rows,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
