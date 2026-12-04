"""Prepare private trained activations at the encrypted selector tail boundary."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scores', type=Path)
    p.add_argument('--head', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    args = p.parse_args()
    model = runpy.run_path('results/screen-radeon-hierarchical-selector.py')
    replay = runpy.run_path('results/replay-radeon-packed-tail.py')
    tokens = np.arange(65536)
    rows = []
    with np.load(args.scores, allow_pickle=False) as archive:
        for name in ('calibration', 'heldout'):
            for i, original in enumerate(archive[name]):
                for stress in (0., 6e-6):
                    winner = int(original.argmax())
                    scores = original.astype(np.float64) + stress
                    scores[winner] -= 2 * stress
                    if scores.argmax() != winner:
                        raise ValueError('stress changed the reference winner')
                    prefix, _ = replay['prefix'](scores, model, 32)
                    partitions = np.pad(scores, (0, len(tokens) - len(scores)), constant_values=-np.inf).reshape(-1, 32)
                    chosen = (partitions.argmax(axis=0) * 32 + np.arange(32)).tolist()
                    if chosen[winner % 32] != winner or prefix.argmax() != winner % 32:
                        raise ValueError('prefix changed the reference winner')
                    gap = np.sort(prefix)[-1] - np.sort(prefix)[-2]
                    rows.append((float(gap), name, i, stress, prefix.tolist(), chosen, winner % 32))
    with args.head.open('rb') as head:
        if struct.unpack('<4sII', head.read(12)) != (b'RCH1', 1024, 50277):
            raise ValueError('unexpected head shape')
        samples = []
        for name in ('calibration', 'heldout'):
            for gap, split, row, stress, scores, chosen, winner in sorted(x for x in rows if x[1] == name)[:2]:
                weights = []
                for token in chosen:
                    head.seek(12 + (token + 1) * 1024 * 4)
                    weights.append(struct.unpack('<1024f', head.read(1024 * 4)))
                samples.append({'split': split, 'row': row, 'stress': stress, 'scores': scores,
                                'embeddings': weights, 'winner': winner, 'margin': gap})
    args.destination.write_text(json.dumps({'archive_sha256': sha256(args.scores.read_bytes()).hexdigest(),
                                            'cases': samples}, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
