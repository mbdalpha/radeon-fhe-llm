"""Check synchronized single and merged CUDA CKKS bootstraps on synthetic data."""

import json
from importlib.metadata import version
from time import perf_counter

import numpy as np
from desilofhe import Engine

engine = Engine(mode='gpu', bootstrap=True)
secret = engine.create_secret_key()
public = engine.create_public_key(secret)
evaluation = engine.create_evaluation_key(secret)
messages = (
    np.linspace(-0.3, 0.3, 1024),
    np.random.default_rng(42).uniform(-0.3, 0.3, 1024),
)
ciphertexts = tuple(engine.encrypt(message, public, level=0) for message in messages)
assert all(ciphertext.is_cuda for ciphertext in ciphertexts)
checks = {
    'single': lambda: (engine.bootstrap(ciphertexts[0], evaluation),),
    'merged': lambda: engine.merge_bootstrap(*ciphertexts, evaluation),
}
observations = {name: [] for name in checks}
for trial in range(6):
    for name in (checks if trial % 2 == 0 else reversed(checks)):
        engine.sync()
        start = perf_counter()
        refreshed = checks[name]()
        engine.sync()
        elapsed = perf_counter() - start
        assert all(ciphertext.is_cuda and ciphertext.level == 17 for ciphertext in refreshed)
        errors = []
        for ciphertext, expected in zip(refreshed, messages):
            actual = engine.decrypt(ciphertext, secret)[:len(expected)]
            error = float(np.max(np.abs(actual - expected)))
            assert np.isfinite(error) and error < 1e-3, error
            errors.append(error)
        observations[name].append({'seconds': elapsed, 'max_abs_error': errors})

print(json.dumps({
    'version': version('desilofhe-cu132'),
    'mode': 'gpu',
    'level_in': 0,
    'level_out': 17,
    'diagnostic_values_per_input': 1024,
    'full_first_call_included': False,
    'observations': {name: trials[1:] for name, trials in observations.items()},
}, allow_nan=False))
