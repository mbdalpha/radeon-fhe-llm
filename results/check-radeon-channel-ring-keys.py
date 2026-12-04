"""Calculate the key payload for the measured two-ring packed channel."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy


PARAMETER_CHECK = Path(__file__).with_name("check-ckks-security.py")
WIDTH = 1024
BABY_STEPS = 32


def evaluation_key_bytes(degree, q_count, p_count, seeded):
    digits = (q_count + p_count - 1) // p_count
    # The Q and P matrices each have a length field. Every limb is an
    # eight-byte length followed by degree uint64 coefficients.
    polynomial_bytes = 16 + (q_count + p_count) * (8 + 8 * degree)
    components = 1 if seeded else 2
    seed_bytes = 32 if seeded else 0
    # Gadget header and outer matrix length, then a row length and
    # component-vector length for each digit. This circuit uses base-two 0.
    return 16 + digits * (16 + components * polynomial_bytes) + seed_bytes


def channel_key_plan(residual, upstream):
    checker = runpy.run_path(str(PARAMETER_CHECK))
    table_bytes = checker["pinned_source"](upstream, "tables/128bits_security.json")
    table = json.loads(table_bytes)
    raw = json.loads(checker["pinned_source"](upstream, "tables/results.json"))
    log_n, weight = residual["log_n"], residual["secret_hamming_weight"]
    q, p = ([int(x) for x in residual[name]] for name in ("q", "p"))
    if log_n != 16 or len(q) != 14 or len(p) != 4:
        raise ValueError("the measured packed channel requires the degree-65,536 residual profile")
    if str(table["error"]["sigma"]) != str(residual["error_sigma"]):
        raise ValueError("error sigma differs from the published comparison")

    large, small = 1 << log_n, 1 << (log_n - 1)
    target = table["target"]
    limit, = (row["max_log_q"] for row in table["cells"]
              if row["log_n"] == log_n - 1 and row["secret"]["kind"] == "sparse_ternary"
              and row["secret"]["h"] == weight and row["status"] == "boundary")
    if raw["cells"][f"{log_n - 1}:{weight}:{target}"]["logq"] != limit:
        raise ValueError("the published boundary disagrees with the estimator record")

    def key_group(name, degree, level, count, galois=False):
        # A Galois key adds its element and NthRoot. Its map entry adds
        # the element again as the map key.
        map_entry_bytes = 24 if galois else 0
        return {
            "key": name,
            "key_degree": degree,
            "q_level": level,
            "count": count,
            "log_qp": math.log2(math.prod(q[:level + 1] + p)),
            "uncompressed_bytes_each": evaluation_key_bytes(degree, level + 1, len(p), False) + map_entry_bytes,
            "seeded_bytes_each": evaluation_key_bytes(degree, level + 1, len(p), True) + map_entry_bytes,
        }

    offsets = set(range(1, BABY_STEPS)) | set(range(BABY_STEPS, WIDTH, BABY_STEPS))
    groups = [
        key_group("large to small switch", large, 6, 1),
        key_group("small to large switch", large, 1, 1),
        key_group("small ring projection rotations", small, 6, len(offsets), galois=True),
        key_group("small ring tile-sum rotations", small, 1, 2, galois=True),
        key_group("small ring conjugation", small, 5, 1, galois=True),
        key_group("small ring relinearization", small, 5, 1),
    ]
    # Two presence flags and a uint32 Galois-key map length.
    key_set_overhead = 6
    native_modulus = math.prod(q[:7] + p)
    return {
        "scope": "Calculated additional Lattigo v6.2.0 key payload. Includes two switch keys and the smaller ring's complete evaluation-key set. Excludes session framing and existing keys.",
        "published_revision": checker["SOURCE_REVISION"],
        "table_sha256": sha256(table_bytes).hexdigest(),
        "key_groups": groups,
        "small_ring_key_set_overhead_bytes": key_set_overhead,
        "uncompressed_payload_bytes": key_set_overhead + sum(g["uncompressed_bytes_each"] * g["count"] for g in groups),
        "seeded_payload_bytes_if_all_keys_compressed": key_set_overhead + sum(g["seeded_bytes_each"] * g["count"] for g in groups),
        "ordinary_rlwe_screen": {
            "scope": "Independent smaller-ring rotation and relinearization keys only. Joint exposure of the two bridge keys and the application security model are outside this comparison.",
            "ring_degree": small,
            "secret_hamming_weight": weight,
            "error_sigma": residual["error_sigma"],
            "extended_modulus_bit_length": native_modulus.bit_length(),
            "log_qp": math.log2(native_modulus),
            "target_bits": target,
            "published_limit_log_qp": limit,
            "within_published_bound": native_modulus <= 1 << limit,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=Path, help="factored Radeon parameter report")
    parser.add_argument("upstream", type=Path, help="checkout of the pinned rlwe-params revision")
    args = parser.parse_args()
    try:
        profiles = json.loads(args.parameters.read_bytes())["parameters"]
        residual, = (row["residual"] for row in profiles if row["name"] == "factored_14_prime")
        report = channel_key_plan(residual, args.upstream)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
