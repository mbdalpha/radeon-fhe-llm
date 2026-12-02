"""Check a radeon-ckks parameter report against pinned sparse-secret estimates."""

import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path


SOURCE_REVISION = "2eb0e137e2874b03167956eeeb32d34632be41fe"
SOURCE_HASHES = {
    "tables/128bits_security.json": "a02a1797d0917957d78eddb20e5f0411305d1569860e3b340a7d655d9436224b",
    "tables/results.json": "a048283079f52b8bcfcd39bf45c4ecff58d9f285818505edb7e45094e6d69848",
}
EXPOSURES = ("residual", "bootstrap", "encapsulation")
BACKENDS = ("malb/lattice-estimator", "TabOg/mlwe-hybrids", "ludopulles/lattice-estimator")


def pinned_source(upstream, name):
    data = (upstream / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_HASHES[name]:
        raise ValueError(f"{name} differs from upstream revision {SOURCE_REVISION}")
    return data


def exposure_checks(parameters, upstream):
    table = json.loads(pinned_source(upstream, "tables/128bits_security.json"))
    source = json.loads(pinned_source(upstream, "tables/results.json"))
    limits = {
        (row["log_n"], row["secret"]["h"]): row
        for row in table["cells"]
        if row["secret"]["kind"] == "sparse_ternary" and row["status"] == "boundary"
    }
    sigma = str(table["error"]["sigma"])
    target = table["target"]
    checks = []
    for profile in parameters:
        residual, bootstrap, encapsulation = (profile[mode] for mode in EXPOSURES)
        if (len({row["log_n"] for row in (residual, bootstrap, encapsulation)}) != 1
                or residual["secret_hamming_weight"] != bootstrap["secret_hamming_weight"]
                or residual["q"] != bootstrap["q"][:len(residual["q"])]
                or encapsulation["q"] != bootstrap["q"][:1]
                or encapsulation["p"] != bootstrap["p"][:1]):
            raise ValueError(f"{profile['name']} does not describe the same-ring refresh key layout")
        for exposure in EXPOSURES:
            row = profile[exposure]
            log_n, weight = row["log_n"], row["secret_hamming_weight"]
            if Decimal(str(row["error_sigma"])) != Decimal(sigma):
                raise ValueError("error sigma differs from the published comparison")
            factors = [int(value) for value in row["q"] + row["p"]]
            if len(factors) < 2 or len(set(factors)) != len(factors) or min(factors) < 3:
                raise ValueError("invalid or repeated modulus factors")
            modulus = math.prod(factors)
            log_qp = math.log2(modulus)
            if not math.isclose(log_qp, row["log_qp"], rel_tol=0, abs_tol=1e-9):
                raise ValueError("reported log_qp differs from the modulus product")

            limit = limits[log_n, weight]
            record = source["cells"][f"{log_n}:{weight}:{target}"]
            costs = {name: Decimal(value) for name, value in record["costs"].items()}
            minimum = min(costs.values())
            limit_logq = limit["max_log_q"]
            if (not all(any(name.startswith(backend + " / ") for name in costs) for backend in BACKENDS)
                    or record["logq"] != limit_logq or record["binding"] != limit["binding_attack"]
                    or costs[record["binding"]] != minimum or minimum != Decimal(limit["security_bits"])
                    or minimum < target):
                raise ValueError("published limit differs from its estimator record")
            checks.append({
                "profile": profile["name"],
                "exposure": exposure,
                "log_n": log_n,
                "secret_hamming_weight": weight,
                "log_qp": log_qp,
                "published_limit_log_qp": limit_logq,
                "within_published_bound": modulus <= (1 << limit_logq),
                "binding_attack_at_limit": record["binding"],
                "estimated_bits_at_limit": str(minimum),
                "estimator_args": [
                    "--log-n", str(log_n), "--h", str(weight), "--q", str(modulus), "--sigma", sigma,
                    "--profile", table["profile"]["name"], "--jobs", "1", "--no-cache", "--json",
                ],
            })
    if not checks:
        raise ValueError("parameter report is empty")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=Path, help="JSON from radeon-ckks -parameters")
    parser.add_argument("upstream", type=Path, help="checkout of the pinned rlwe-params revision")
    args = parser.parse_args()
    try:
        checks = exposure_checks(json.loads(args.parameters.read_bytes()), args.upstream)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps({"published_revision": SOURCE_REVISION, "checks": checks}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
