"""Measure OpenFHE CKKS-to-FHEW-to-CKKS argmax on archived Radeon scores."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import struct
import time

import openfhe as fhe


def setup(slots, ring_degree, toy, half_range, bits):
    ckks_security = fhe.HEStd_NotSet if toy else fhe.HEStd_128_classic
    fhew_security = fhe.TOY if toy else fhe.STD128
    log_fhew_modulus = 20
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(13 + int(math.log2(slots)))
    params.SetFirstModSize(60)
    params.SetScalingModSize(50)
    params.SetScalingTechnique(fhe.FIXEDMANUAL)
    params.SetBatchSize(slots)
    params.SetSecurityLevel(ckks_security)
    if ring_degree:
        params.SetRingDim(ring_degree)

    context = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE, fhe.ADVANCEDSHE, fhe.SCHEMESWITCH):
        context.Enable(feature)
    keys = context.KeyGen()
    switch = fhe.SchSwchParams()
    switch.SetSecurityLevelCKKS(ckks_security)
    switch.SetSecurityLevelFHEW(fhew_security)
    switch.SetCtxtModSizeFHEWLargePrec(log_fhew_modulus)
    switch.SetNumSlotsCKKS(slots)
    switch.SetNumValues(slots)
    switch.SetComputeArgmin(True)
    lwe_secret = context.EvalSchemeSwitchingSetup(switch)
    lwe = context.GetBinCCForSchemeSwitch()
    context.EvalSchemeSwitchingKeyGen(keys, lwe_secret)
    context.EvalSumKeyGen(keys.secretKey)
    plaintext_modulus = 1 << bits
    natural_precision = (1 << log_fhew_modulus) // (2*lwe.GetBeta())
    if natural_precision < plaintext_modulus:
        raise ValueError(f"FHEW modulus provides {natural_precision} nominal steps, need {plaintext_modulus}")
    scale_sign = plaintext_modulus / (2 * half_range)
    context.EvalCompareSwitchPrecompute(plaintext_modulus, scale_sign)
    return context, keys, {
        "ckks_ring_degree": context.GetRingDimension(),
        "fhew_dimension": lwe.Getn(),
        "fhew_ciphertext_modulus_log2": log_fhew_modulus,
        "fhew_nominal_plaintext_modulus": natural_precision,
        "configured_comparison_plaintext_modulus": plaintext_modulus,
        "configured_comparison_gain": scale_sign,
        "toy_profile": toy,
    }


def select_trial(trial, slots):
    scores = trial["tail_scores"]
    ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if ranked[0] != trial["expected_slot"]:
        raise ValueError("fixture winner differs from the plaintext score row")
    # Keep the strongest competitors and the lowest scores in the tiny probe.
    positions = sorted(ranked[:slots//2] + ranked[-slots//2:])
    return [scores[pos] for pos in positions], [trial["token_by_slot"][pos] for pos in positions], positions.index(ranked[0])


def embedding_slice(head, tokens, channels):
    tag, width, vocabulary = struct.unpack("<4sII", head.read(12))
    if (tag, width, vocabulary) != (b"RCH1", 1024, 50277):
        raise ValueError("unexpected trained embedding format")
    rows = []
    for token in tokens:
        if not 0 <= token < vocabulary:
            raise ValueError("token outside the trained vocabulary")
        head.seek(12 + 4*width*(token+1))
        rows.append(struct.unpack(f"<{channels}f", head.read(4*channels)))
    return rows


def exercise(context, keys, values, expected, embedding_rows):
    slots = len(values)
    encrypted = context.Encrypt(keys.publicKey, context.MakeCKKSPackedPlaintext(values))
    started = time.monotonic()
    hidden, mask = context.EvalMaxSchemeSwitching(encrypted, keys.publicKey, slots, slots)
    duration = time.monotonic() - started
    observed_score = context.Decrypt(keys.secretKey, hidden).GetRealPackedValue()[0]
    decoded = context.Decrypt(keys.secretKey, mask)
    decoded.SetLength(slots)
    weights = decoded.GetRealPackedValue()
    winner = max(range(slots), key=weights.__getitem__)
    mask_error = sum(abs(weight - float(i == expected)) for i, weight in enumerate(weights))
    coefficients = [context.MakeCKKSPackedPlaintext(list(column)) for column in zip(*embedding_rows, strict=True)]
    started = time.monotonic()
    hidden_channels = [context.EvalInnerProduct(mask, coefficient, slots) for coefficient in coefficients]
    feedback_seconds = time.monotonic() - started
    feedback = [context.Decrypt(keys.secretKey, channel).GetRealPackedValue()[0] for channel in hidden_channels]
    return {
        "seconds": duration, "winner_matches": winner == expected,
        "embedding_slice_seconds": feedback_seconds,
        "embedding_slice_values_checked": len(feedback),
        "embedding_slice_max_error": max(abs(x-y) for x,y in zip(feedback, embedding_rows[expected], strict=True)),
        "score_error": abs(observed_score - values[expected]),
        "mask_l1_error": mask_error,
        "mask_max_absolute_error": max(abs(weight-float(i == expected)) for i, weight in enumerate(weights)),
        "winner_runner_up_gap": max(values) - sorted(values)[-2],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--slots", type=int, default=8, choices=(8, 256))
    parser.add_argument("--toy", action="store_true")
    parser.add_argument("--ring-degree", type=int, default=0)
    parser.add_argument("--cases", type=int, default=1)
    args = parser.parse_args()
    fixture_bytes = args.fixture.read_bytes()
    fixture = json.loads(fixture_bytes)
    trials = sorted(fixture["trials"], key=lambda t: max(t["tail_scores"]) - sorted(t["tail_scores"])[-2])
    if not 1 <= args.cases <= len(trials):
        parser.error("invalid number of cases")
    started = time.monotonic()
    context, keys, config = setup(args.slots, args.ring_degree, args.toy,
                                  fixture["signed_half_range"], fixture["signed_bits"])
    setup_seconds = time.monotonic() - started
    attempts = []
    for trial in trials[:args.cases]:
        values, tokens, expected = select_trial(trial, args.slots)
        with args.head.open("rb") as file:
            embedding = embedding_slice(file, tokens, 8)
        attempts.append({
            "split": trial["split"], "case_index": trial["row"], "input_error_shift": trial["adversarial_score_shift"],
            **exercise(context, keys, values, expected, embedding),
        })
    print(json.dumps({
        "scope": "OpenFHE CPU encrypted argmax beginning with fresh encryption of score data after an ideal CKKS prefix.",
        "openfhe_python_version": version("openfhe"),
        "fixture_sha256": sha256(fixture_bytes).hexdigest(),
        "source_sha256": fixture["source_sha256"],
        "slots": args.slots, "comparisons_per_case": args.slots-1,
        "config": config, "setup_seconds": setup_seconds, "cases": attempts,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
