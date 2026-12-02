"""Capture the hybrid selector as GPT-2 block 13, with its packed tail input."""

import sys

from perseus.examples.gpt2 import run_decode
from perseus.examples.gpt2.model import Gpt2Model
from perseus.examples.gpt2.tfhe_head import sampler_env
from perseus.impl import fakecap


sampler = sampler_env()
if sampler is None or sampler.mode != 'argmax':
    raise ValueError('GPT2_SAMPLER must name an argmax plan')

original_model = Gpt2Model.__init__
original_session = fakecap.make_session
selector_rotations = set(sampler.rotations())


def model_init(self, *args, **kwargs):
    original_model(self, *args, **kwargs)
    self.sampler = sampler


def capture_session(dims, steps, *args, **kwargs):
    return original_session(dims, set(steps) | selector_rotations, *args, **kwargs)


Gpt2Model.__init__ = model_init
fakecap.make_session = capture_session
sys.exit(run_decode.main())
