"""Compare packed embedding projections with the same encrypted masks."""

import argparse
import json
from pathlib import Path
import runpy

import openfhe as fhe


class CountedPlaintext:
    def __init__(self, value, owner):
        self.value = value
        self.owner = owner
        owner.active += 1
        owner.created += 1
        owner.peak = max(owner.peak, owner.active)

    def __del__(self):
        self.owner.active -= 1


class ProjectionContext:
    def __init__(self, context):
        self.context = context
        self.active = self.created = self.peak = 0

    def __getattr__(self, name):
        return getattr(self.context, name)

    def MakeCKKSPackedPlaintext(self, *args):
        return CountedPlaintext(self.context.MakeCKKSPackedPlaintext(*args), self)

    def EvalMult(self, ciphertext, plaintext):
        return self.context.EvalMult(ciphertext, plaintext.value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "fixture", "head"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    original = runpy.run_path(str(args.control))
    candidate = runpy.run_path(str(Path(__file__).parent / "bench-radeon-openfhe-tail.py"))
    fixture = json.loads(args.fixture.read_text())
    trial = min(fixture["trials"], key=lambda row: max(row["tail_scores"]) - sorted(row["tail_scores"])[-2])
    checks = []
    for slots in (8, 256):
        params = fhe.CCParamsCKKSRNS()
        params.SetSecurityLevel(fhe.HEStd_NotSet)
        params.SetRingDim(2048)
        params.SetBatchSize(slots)
        params.SetMultiplicativeDepth(2)
        params.SetFirstModSize(60)
        params.SetScalingModSize(50)
        params.SetScalingTechnique(fhe.FIXEDMANUAL)
        context = fhe.GenCryptoContext(params)
        for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
            context.Enable(feature)
        keys = context.KeyGen()
        baby = candidate["baby_steps"](slots)
        context.EvalRotateKeyGen(keys.secretKey, [*range(1, baby), *range(baby, slots, baby)])
        _, tokens, expected = candidate["select_trial"](trial, slots)
        with args.head.open("rb") as head:
            rows = candidate["embedding_slice"](head, tokens, 1024)
        weights = [0.0] * slots
        weights[expected], weights[(expected + 1) % slots] = 0.9997, 0.0003
        mask = context.Encrypt(keys.publicKey, context.MakeCKKSPackedPlaintext(weights))
        peaks, decoded, metadata, ciphertexts = [], [], [], []
        for module in (original, candidate):
            view = ProjectionContext(context)
            output, *times = module["packed_feedback"](view, mask, rows)
            assert view.active == 0 and view.created == slots and all(t >= 0 for t in times)
            peaks.append(view.peak)
            metadata.append([output.GetSlots(), output.GetLevel(), output.GetNoiseScaleDeg()])
            ciphertexts.append(fhe.Serialize(output, fhe.BINARY))
            plaintext = context.Decrypt(keys.secretKey, output)
            plaintext.SetLength(1024)
            decoded.append(plaintext.GetRealPackedValue())
        assert peaks == [slots, 1], peaks
        assert metadata[0] == metadata[1] == [1024, 1, 1], metadata
        values = list(zip(*decoded, strict=True))
        assert len(values) == 1024
        max_difference = max(abs(a - b) for a, b in values)
        reference = [sum(w*x for w,x in zip(weights, column, strict=True)) for column in zip(*rows, strict=True)]
        errors = [max(abs(x-y) for x, y in zip(row, reference, strict=True)) for row in decoded]
        assert ciphertexts[0] == ciphertexts[1], max_difference
        assert max(errors) <= 2e-8, errors
        checks.append({"slots": slots, "ckks_ring_degree": 2048, "embedding_values_checked": len(values),
                       "original_peak_plaintext_objects": peaks[0], "streamed_peak_plaintext_objects": peaks[1],
                       "serialized_ciphertexts_match": True, "maximum_decoded_difference": max_difference, "maximum_weighted_embedding_error": max(errors)})
    print(json.dumps(checks, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
