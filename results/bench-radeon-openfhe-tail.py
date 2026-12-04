"""Measure OpenFHE CKKS-to-FHEW-to-CKKS argmax on archived Radeon scores."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import resource
import struct
import sys
import time

import openfhe as fhe


def baby_steps(slots):
    return 1 << (slots.bit_length() // 2)


def setup(slots, ring_degree, toy, half_range, bits, packed_embedding, polish, *,
          ckks_to_fhew_baby_steps=None, progress=None):
    ckks_security = fhe.HEStd_NotSet if toy else fhe.HEStd_128_classic
    fhew_security = fhe.TOY if toy else fhe.STD128
    log_fhew_modulus = 20
    params = fhe.CCParamsCKKSRNS()
    depth = 13 + int(math.log2(slots)) + int(packed_embedding) + 2 * int(polish)
    params.SetMultiplicativeDepth(depth)
    params.SetFirstModSize(60)
    params.SetScalingModSize(50)
    params.SetScalingTechnique(fhe.FIXEDMANUAL)
    params.SetBatchSize(slots)
    params.SetSecurityLevel(ckks_security)
    if ring_degree:
        params.SetRingDim(ring_degree)

    context = fhe.GenCryptoContext(params)
    if progress:
        progress("ckks_context", ring_degree=context.GetRingDimension(), levels=depth)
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
    if ckks_to_fhew_baby_steps is not None:
        switch.SetBStepLTrCKKStoFHEW(ckks_to_fhew_baby_steps)
    rotation_plan = {"ckks_to_fhew_baby_steps": ckks_to_fhew_baby_steps}
    lwe_secret = context.EvalSchemeSwitchingSetup(switch)
    lwe = context.GetBinCCForSchemeSwitch()
    if progress:
        progress("fhew_context", dimension=lwe.Getn(), **rotation_plan)
    context.EvalSchemeSwitchingKeyGen(keys, lwe_secret)
    if progress:
        progress("switching_keys")
    if packed_embedding:
        if context.GetRingDimension() < 2048:
            raise ValueError("the packed embedding requires 1024 CKKS slots")
        baby = baby_steps(slots)
        rotations = [*range(1, baby), *range(baby, slots, baby)]
        context.EvalRotateKeyGen(keys.secretKey, rotations)
    else:
        context.EvalSumKeyGen(keys.secretKey)
    plaintext_modulus = 1 << bits
    natural_precision = (1 << log_fhew_modulus) // (2*lwe.GetBeta())
    if natural_precision < plaintext_modulus:
        raise ValueError(f"FHEW modulus provides {natural_precision} nominal steps, need {plaintext_modulus}")
    scale_sign = plaintext_modulus / (2 * half_range)
    context.EvalCompareSwitchPrecompute(plaintext_modulus, scale_sign)
    if progress:
        progress("comparison_precomputed")
    return context, keys, {
        "ckks_ring_degree": context.GetRingDimension(),
        "fhew_dimension": lwe.Getn(),
        "fhew_ciphertext_modulus_log2": log_fhew_modulus,
        "fhew_nominal_plaintext_modulus": natural_precision,
        "configured_comparison_plaintext_modulus": plaintext_modulus,
        "configured_comparison_gain": scale_sign,
        "ckks_multiplicative_depth": depth,
        "toy_profile": toy,
        **rotation_plan,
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


def packed_feedback(context, mask, embedding_rows):
    """Map the periodic selection mask into one ciphertext of embedding values."""
    slots, width = len(embedding_rows), len(embedding_rows[0])
    if mask.GetSlots() != slots or width % slots:
        raise ValueError("the packed mask does not match the embedding layout")
    expanded = mask.Clone()
    expanded.SetSlots(width)
    baby = baby_steps(slots)
    level = expanded.GetLevel()
    started = time.monotonic()
    encoding_seconds = 0.0
    rotated = [expanded, *(context.EvalRotate(expanded, offset) for offset in range(1, baby))]
    result = None
    for giant in range(0, slots, baby):
        subtotal = None
        for offset, ciphertext in enumerate(rotated):
            encoding_started = time.monotonic()
            values = [embedding_rows[(j + offset) % slots][(j - giant) % width] for j in range(width)]
            diagonal = context.MakeCKKSPackedPlaintext(values, 1, level, None, width)
            encoding_seconds += time.monotonic() - encoding_started
            product = context.EvalMult(ciphertext, diagonal)
            del diagonal
            subtotal = product if subtotal is None else context.EvalAdd(subtotal, product)
        if giant:
            subtotal = context.EvalRotate(subtotal, giant)
        result = subtotal if result is None else context.EvalAdd(result, subtotal)
    result = context.ModReduce(result)
    if (result.GetSlots(), result.GetLevel(), result.GetNoiseScaleDeg()) != (width, level + 1, 1):
        raise ValueError("packed embedding did not preserve the expected layout and scale degree")
    return result, time.monotonic() - started - encoding_seconds, encoding_seconds


def polish_mask(context, mask):
    """Keep 0 and 1 fixed and suppress small deviations from those values."""
    level = mask.GetLevel()
    if mask.GetNoiseScaleDeg() != 1:
        raise ValueError("mask polishing requires a scale degree of one")
    factor = context.EvalAdd(context.EvalNegate(context.EvalAdd(mask, mask)), 3.0)
    square = context.EvalMult(mask, mask)
    product = context.EvalMult(square, factor)
    result = context.ModReduce(context.ModReduce(product))
    if (result.GetSlots(), result.GetLevel(), result.GetNoiseScaleDeg()) != (mask.GetSlots(), level + 2, 1):
        raise ValueError("mask polishing did not restore the expected scale at level +2")
    return result


def project_feedback(context, mask, embedding_rows, packed_embedding):
    slots = len(embedding_rows)
    if packed_embedding:
        result, feedback_seconds, encoding_seconds = packed_feedback(context, mask, embedding_rows)
        hidden_channels = [result]
        feedback_rotations = baby_steps(slots)-1 + slots//baby_steps(slots)-1
    else:
        encoding_started = time.monotonic()
        coefficients = [context.MakeCKKSPackedPlaintext(list(column)) for column in zip(*embedding_rows, strict=True)]
        encoding_seconds = time.monotonic() - encoding_started
        started = time.monotonic()
        hidden_channels = [context.EvalInnerProduct(mask, coefficient, slots) for coefficient in coefficients]
        feedback_seconds = time.monotonic() - started
        feedback_rotations = None
    return hidden_channels, {
        "embedding_slice_seconds": feedback_seconds,
        "embedding_encoding_seconds": encoding_seconds,
        "embedding_output_ciphertexts": len(hidden_channels),
        "packed_embedding_rotations": feedback_rotations,
        "embedding_output_level": hidden_channels[0].GetLevel(),
    }


def verify_feedback(context, keys, mask, expected, embedding_rows, hidden_channels, packed_embedding):
    decoded = context.Decrypt(keys.secretKey, mask)
    decoded.SetLength(len(embedding_rows))
    weights = decoded.GetRealPackedValue()
    winner = max(range(len(weights)), key=weights.__getitem__)
    mask_error = sum(abs(weight - float(i == expected)) for i, weight in enumerate(weights))
    if packed_embedding:
        plaintext = context.Decrypt(keys.secretKey, hidden_channels[0])
        plaintext.SetLength(len(embedding_rows[0]))
        feedback = plaintext.GetRealPackedValue()
    else:
        feedback = [context.Decrypt(keys.secretKey, channel).GetRealPackedValue()[0] for channel in hidden_channels]
    weighted_reference = [sum(w*x for w,x in zip(weights, column, strict=True))
                          for column in zip(*embedding_rows, strict=True)]
    return {
        "winner_matches": winner == expected,
        "embedding_slice_values_checked": len(feedback),
        "embedding_slice_max_error": max(abs(x-y) for x,y in zip(feedback, embedding_rows[expected], strict=True)),
        "embedding_vs_weighted_mask_max_error": max(abs(x-y) for x,y in zip(feedback, weighted_reference, strict=True)),
        "mask_l1_error": mask_error,
        "mask_max_absolute_error": max(abs(weight-float(i == expected)) for i, weight in enumerate(weights)),
    }


def exercise(context, keys, values, expected, embedding_rows, packed_embedding, polish, *, progress=None):
    slots = len(values)
    encrypted = context.Encrypt(keys.publicKey, context.MakeCKKSPackedPlaintext(values))
    if progress:
        progress("argmax_started")
    started = time.monotonic()
    hidden, mask = context.EvalMaxSchemeSwitching(encrypted, keys.publicKey, slots, slots)
    duration = time.monotonic() - started
    if progress:
        progress("argmax_finished")
    channels, projection = project_feedback(context, mask, embedding_rows, packed_embedding)
    if progress:
        progress("raw_feedback_finished")
    if polish:
        started = time.monotonic()
        polished = polish_mask(context, mask)
        seconds = time.monotonic() - started
        polished_channels, polished_projection = project_feedback(context, polished, embedding_rows, packed_embedding)
        if progress:
            progress("polished_feedback_finished")

    observed_score = context.Decrypt(keys.secretKey, hidden).GetRealPackedValue()[0]
    metrics = {
        "seconds": duration,
        "score_error": abs(observed_score - values[expected]),
        "winner_runner_up_gap": max(values) - sorted(values)[-2],
        **projection,
        **verify_feedback(context, keys, mask, expected, embedding_rows, channels, packed_embedding),
    }
    if polish:
        metrics["mask_polish"] = {
            "seconds": seconds,
            "levels_consumed": polished.GetLevel() - mask.GetLevel(),
            **polished_projection,
            **verify_feedback(context, keys, polished, expected, embedding_rows, polished_channels, packed_embedding),
        }
    return metrics


def report_progress(phase, **details):
    print(json.dumps({"phase": phase, "linux_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                      **details}), file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--slots", type=int, default=8, choices=(8, 256))
    parser.add_argument("--toy", action="store_true")
    parser.add_argument("--ring-degree", type=int, default=0)
    parser.add_argument("--cases", type=int, default=1)
    parser.add_argument("--packed-embedding", action="store_true")
    parser.add_argument("--polish-mask", action="store_true",
                        help="also measure x²(3−2x) on the same encrypted argmax mask")
    parser.add_argument("--phase-progress", action="store_true",
                        help="report reached phases and Linux peak RSS on standard error")
    parser.add_argument("--ckks-to-fhew-baby-steps", type=int,
                        help="baby steps for the CKKS-to-FHEW linear transform (default: OpenFHE chooses)")
    args = parser.parse_args()
    steps = args.ckks_to_fhew_baby_steps
    if steps is not None and (steps <= 0 or steps > args.slots or steps & (steps - 1)):
        parser.error("--ckks-to-fhew-baby-steps must be a power of two no larger than --slots")
    fixture_bytes = args.fixture.read_bytes()
    fixture = json.loads(fixture_bytes)
    trials = sorted(fixture["trials"], key=lambda t: max(t["tail_scores"]) - sorted(t["tail_scores"])[-2])
    if not 1 <= args.cases <= len(trials):
        parser.error("invalid number of cases")
    progress = report_progress if args.phase_progress else None
    if progress:
        progress("setup_started", slots=args.slots)
    started = time.monotonic()
    context, keys, config = setup(args.slots, args.ring_degree, args.toy,
                                  fixture["signed_half_range"], fixture["signed_bits"],
                                  args.packed_embedding, args.polish_mask,
                                  ckks_to_fhew_baby_steps=steps, progress=progress)
    setup_seconds = time.monotonic() - started
    attempts = []
    for trial in trials[:args.cases]:
        values, tokens, expected = select_trial(trial, args.slots)
        with args.head.open("rb") as file:
            embedding = embedding_slice(file, tokens, 1024 if args.packed_embedding else 8)
        attempts.append({
            "split": trial["split"], "case_index": trial["row"], "input_error_shift": trial["adversarial_score_shift"],
            **exercise(context, keys, values, expected, embedding, args.packed_embedding,
                       args.polish_mask, progress=progress),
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
