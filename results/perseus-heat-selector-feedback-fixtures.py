"""Prepare public, independently computed greedy references and client embeddings."""

import hashlib
import json
from pathlib import Path

import numpy as np
from perseus.examples.gpt2.run_generate import greedy_reference
from perseus.examples.gpt2.weights import RawStore, WPE, WTE


PROMPTS = {
    'france': [464, 3139, 286, 4881, 318],
    'life': [464, 3280, 284, 1204, 318],
    'planet': [464, 4387, 5440, 318, 1444],
    'beginning': [818, 262, 3726, 1793, 2727],
    'cat': [464, 3797, 21256, 739, 262],
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    weights = Path('folded/weights.bin.zip')
    store = RawStore(str(weights))
    out = Path('trial-input')
    out.mkdir(mode=0o700, exist_ok=True)
    embeddings = out / 'embeddings.npz'
    np.savez(embeddings, wte=store.tensor(WTE), wpe=store.tensor(WPE))
    cases = {label: {'prompt_ids': ids, 'greedy_ids': greedy_reference(store, ids, 6)}
             for label, ids in PROMPTS.items()}
    if cases['france']['greedy_ids'][:4] != [262, 3139, 286, 262]:
        raise ValueError('The packed reference did not reproduce the known four-token France fixture')
    if len({c['greedy_ids'][0] for c in cases.values()}) < 3:
        raise ValueError('The public fixtures do not sufficiently distinguish request resets')
    doc = {'packed_weights_sha256': digest(weights), 'client_embeddings_sha256': digest(embeddings),
           'cases': cases}
    Path('selector-reference.json').write_text(json.dumps(doc, indent=2) + '\n')
    print(json.dumps(doc, indent=2), flush=True)


if __name__ == '__main__':
    main()
