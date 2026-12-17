"""CPU checks of the engine's plumbing: with the plain PyTorch kernels and fp32 it must reproduce the model.

The Triton kernels need a GPU; `python -m solstice_flare.check` compares them with these reference ops on the card.
"""
import json
import os
from pathlib import Path

import pytest
import torch

from solstice_flare import Engine, eager_sample, load, unsupported
from solstice_flare.engine import CONFIGS, schedule
from solstice_flare.model import SolsticeGenerator


def random_model(seed=0, **override):
    kwargs = dict(json.loads((CONFIGS / "d62-1211.json").read_text())["constructor"], guidance=True)
    kwargs.update(override)
    torch.manual_seed(seed)
    model = SolsticeGenerator(**kwargs)
    with torch.no_grad():
        for p in model.parameters():        # training starts gates, modulations and the head at zero: fill them
            if not p.any():
                p.normal_(0, 0.05)
    return model.eval().requires_grad_(False), kwargs


def inputs(kwargs, batch, seed=1):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(batch, kwargs["text_tokens"], kwargs["text_dim"], generator=g)
    mask = torch.rand(batch, kwargs["text_tokens"], generator=g) > 0.4
    pool = torch.randn(batch, kwargs["pool_dim"], generator=g)
    return torch.randn(batch, 4, 32, 32, generator=g), tokens, mask, pool, torch.full((batch,), 4.0)


@pytest.fixture(scope="module")
def setup():
    model, kwargs = random_model()
    return model, kwargs, Engine(model, steps=3, dtype=torch.float32, autocast=False, kernels="torch")


@pytest.mark.parametrize("t", [1.0, 0.6, 0.02])
def test_step_is_the_model_forward(setup, t):
    model, kwargs, engine = setup
    x, tokens, mask, pool, w = inputs(kwargs, 3)
    want = model(x, torch.full((3,), t), pool, tokens, mask, w, sc=None)
    got = engine.call(x, t, (tokens, mask, pool), 4.0)
    assert want.abs().max() > 0.1
    assert torch.allclose(got, want, atol=2e-4, rtol=2e-4), float((got - want).abs().max())


def test_rows_do_not_mix(setup):
    """Modulations and cross-attention constants are packed per stage; each row must get its own."""
    model, kwargs, engine = setup
    x, tokens, mask, pool, w = inputs(kwargs, 3)
    full = engine.call(x, 0.5, (tokens, mask, pool), 4.0)
    one = engine.call(x[1:2], 0.5, (tokens[1:2], mask[1:2], pool[1:2]), 4.0)
    assert torch.allclose(full[1:2], one, atol=2e-4, rtol=2e-4)


def test_sample_is_the_eager_sampler(setup):
    model, kwargs, engine = setup
    x, tokens, mask, pool, w = inputs(kwargs, 2)
    want = eager_sample(model, x, pool, tokens, mask, w, schedule(3))
    got = engine.sample(x, tokens, mask, pool, 4.0)
    assert torch.allclose(got, want, atol=1e-3, rtol=1e-3), float((got - want).abs().max())
    part = engine.sample(x, tokens, mask, pool, 4.0, times=schedule(2, start=0.6))     # an image-to-image schedule
    assert torch.allclose(part, eager_sample(model, x, pool, tokens, mask, w, schedule(2, start=0.6)), atol=1e-3, rtol=1e-3)


def test_guidance_scale_reaches_the_model(setup):
    model, kwargs, engine = setup
    x, tokens, mask, pool, w = inputs(kwargs, 1)
    a, b = engine.call(x, 0.5, (tokens, mask, pool), 2.0), engine.call(x, 0.5, (tokens, mask, pool), 6.0)
    assert (a - b).abs().max() > 1e-4


def test_reference_picture_is_refused(setup):
    model, kwargs, engine = setup
    x, tokens, mask, pool, w = inputs(kwargs, 1)
    with pytest.raises(ValueError, match="self-conditioning"):
        engine.call(x, 0.5, (tokens, mask, pool), 4.0, sc=torch.zeros_like(x))


def test_unsupported_models_say_why():
    teacher = SolsticeGenerator(**dict(json.loads((CONFIGS / "d62-1211.json").read_text())["constructor"], guidance=False))
    assert "Regular" in unsupported(teacher)
    with pytest.raises(ValueError):
        Engine(teacher, kernels="torch")
    assert "CUDA" in unsupported(device="cpu")
    model, _ = random_model()
    assert unsupported(model) is None


@pytest.mark.skipif(not os.environ.get("SOLSTICE_CHECKPOINT"), reason="set SOLSTICE_CHECKPOINT to a d62-1211 Turbo file")
def test_release_file_loads():
    model, steps = load(Path(os.environ["SOLSTICE_CHECKPOINT"]), device="cpu")
    assert steps in (2, 5, 10, 20, 40) and unsupported(model) is None
