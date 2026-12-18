<img src="images/logo.png" alt="Flare logo: a gold sun with a lightning bolt" width="128" align="right">

# Solstice 62M Flare

A faster sampler for the [Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) beta (release d62-1211)
Turbo and Guidance models on NVIDIA Blackwell and newer cards. It loads the released Safetensors files as they are; there is nothing to
convert, export or build per card.

**Status: pre-release (0.1.0.dev0).** The engine and its checks run on two cards. `generate.py` and the ComfyUI node
pack do not use it yet.

## How fast

One sprite, sampler only (the text encoder is not included), RTX 5090, bf16, measured 2026-12-16 on an idle card with
the research version of this code:

| Model | `--cuda-graph` batch 1 | Flare batch 1 | `--cuda-graph` batch 64 | Flare batch 64 |
|---|---|---|---|---|
| Turbo 2-step | 16.6 ms | **4.1 ms** | 1.39 ms per sprite | **0.51 ms** |
| Turbo 5-step | 41.6 ms | **9.6 ms** | 3.49 ms | **1.27 ms** |
| Turbo 10-step | 82.9 ms | **18.8 ms** | 6.97 ms | **2.51 ms** |
| Turbo 20-step | 166.3 ms | **37.5 ms** | 13.97 ms | **5.02 ms** |
| Guidance 40-step | 332.4 ms | **75.2 ms** | 27.94 ms | **10.04 ms** |

`--cuda-graph` is the fastest path in the model repository's `generate.py`. This package has not been timed since it
was reorganised (each step now computes its own modulations, a few more small kernels); new timings will replace this
table before a release.

## What it does

A forward of these models at batch 1 is a few thousand small GPU kernels and under a millisecond of arithmetic. The
engine removes most of the kernels:

- Everything that depends only on the prompt and the guidance scale is computed once per sprite, not once per step:
  the text projections and every block's cross-attention keys and values.
- Six Triton kernels replace the chains of small operations between the matrix products: norm with modulation,
  residual with the next norm, self-attention with its QK norm and rotary embedding, cross-attention with its mask,
  the MLP gate, and GroupNorm with SiLU.
- The conv stem and head run in channels-last memory with weights cast once.
- The whole sampler is one CUDA graph replay.

## What you give up

The sprites are not bit-identical to eager PyTorch. The maths is the same; the rounding is not (the kernels round to
bf16 less often than the module chains do). Measured with `solstice_flare.check` on an RTX PRO 5000, 16 prompts:

| Model | Flare vs eager bf16: pixels over 8 levels apart | Eager bf16 vs eager fp32, for scale |
|---|---|---|
| Turbo 2-step | 0.61% | 1.28% |
| Turbo 5-step | 0.34% | 0.53% |
| Turbo 10-step | 0.17% | 0.76% |
| Turbo 20-step | 0.69% | 1.47% |
| Guidance 40-step | 0.10% | 0.90% |

That is less than the difference bf16 already makes against fp32. On contact sheets these are single-pixel
differences in the same sprite.

Not covered:

- The Regular model (classifier-free guidance pairs, self-conditioning, Heun steps). The engine refuses it.
- Reference pictures (the self-conditioning input is fixed at zeros).
- The alpha releases before the d62-1211 beta (s80-1201, r80-1202 and l62-1204).
- Cards older than Blackwell (compute capability below 10.0), Windows, CPUs. Use `--cuda-graph` there.
- Changing a LoRA's strength without rebuilding: merge LoRAs into the model first, then build the engine.

## Install

Linux, PyTorch 2.7 or newer with CUDA (Triton ships with it).

```sh
pip install git+https://github.com/thalismind/solstice-62m-flare
```

## Use

```python
import torch
from solstice_flare import Engine, seeded_noise

engine = Engine.from_checkpoint("pytorch/d62-1211/student-5-step.safetensors")

# tokens [B, 64, 2304], mask [B, 64], pool [B, 2304]: the text encoder's outputs, one row per sprite
x = engine.sample(seeded_noise(seed=0, batch=tokens.shape[0]), tokens, mask, pool, guidance=4.0)
rgba = ((x.clamp(-1, 1) + 1) * 127.5).round().byte()      # [B, 4, 32, 32]
```

The first call for a batch size compiles the kernels (cached on disk afterwards) and captures a graph.

For samplers that change the picture between steps (palette lock, image to image), `engine.call(x, t, (tokens, mask,
pool), guidance)` returns one step's velocity and has the signature of `generate.py`'s backends. `engine.sample(...,
times=[...])` takes any decreasing list of times that ends at 0.

## Check your card

```sh
python -m solstice_flare.check student-5-step.safetensors
```

compares every kernel with the same operation in plain PyTorch, a graph replay with the same engine run eagerly, and
finished sprites with eager bf16, and exits non-zero if anything is out of bound. Add `--conditions file.pt` (real
text-encoder outputs: `tokens`, `mask`, `pool`) for sprite numbers that mean something; without it the text inputs
are random.

### What the check prints

- **Kernels: error against fp32 maths.** Mean difference from the operation computed in fp32, as a share of the mean
  value. bf16 rounding alone gives 0.1% to 0.6%; the bound is 2%.
- **Kernels: elements unequal to the bf16 modules.** Reported, not bounded. Kernels that round less often than the
  module chain differ from it by one bf16 step in a fifth to a third of the elements.
- **CUDA graph against the eager engine.** Must be equal.
- **Engine against eager bf16.** Share of pixels with a channel more than 8 levels apart (bound 3%) and opaque/clear
  changes per sprite.

Cards checked so far: RTX 5090 (research version, timings above) and RTX PRO 5000 Blackwell (this version, all five
models within bounds, not timed).

## Tests

```sh
pip install pytest && python -m pytest -q
```

The tests run the engine on a CPU in fp32 with plain PyTorch kernels and require the model's own output. They cover the
engine's layout and bookkeeping, not the Triton kernels; those are covered by the check above.

## License

Apache-2.0. See NOTICE for what comes from the model repository.
