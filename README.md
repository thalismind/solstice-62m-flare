<img src="images/logo.png" alt="Flare logo: a gold sun with a lightning bolt" width="128" align="right">

# Solstice 62M Flare

A faster sampler for the [Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) beta (release d62-1211)
Turbo and Guidance models on NVIDIA Blackwell and newer cards. It loads the released Safetensors files as they are; there is nothing to
convert, export or build per card.

**Status: pre-release (0.1.0.dev0).** The engine and its checks pass on seven Blackwell cards (compute capability
10.0, 10.3 and 12.0). The Solstice 62M `generate.py` uses it with `--engine flare`; the ComfyUI node pack does not
use it yet.

## How fast

Sampler only (the text encoder is not included), bf16, measured 2026-12-18 on idle cards with
`python -m solstice_flare.bench`. `--cuda-graph` is the fastest path in the model repository's `generate.py` (the
model's forward in a CUDA graph per step).

One sprite (batch 1):

| Model | RTX PRO 4000 | RTX PRO 4500 | RTX PRO 5000 | RTX 5090 | RTX PRO 6000 | B200 | B300 | `--cuda-graph` on a 5090 |
|---|---|---|---|---|---|---|---|---|
| Turbo 2-step | 5.2 ms | 4.7 ms | 5.4 ms | 4.1 ms | 4.2 ms | 4.2 ms | 4.0 ms | 16.3 ms |
| Turbo 5-step | 12.7 ms | 11.4 ms | 13.0 ms | 9.8 ms | 9.6 ms | 10.1 ms | 9.7 ms | 40.9 ms |
| Turbo 20-step | 50.0 ms | 44.8 ms | 51.3 ms | 38.5 ms | 37.6 ms | 39.2 ms | 38.0 ms | 163.7 ms |
| Guidance 40-step | 99.5 ms | 89.3 ms | 102.5 ms | 76.8 ms | 74.8 ms | | 75.5 ms | 327.3 ms |

A batch of 64 sprites, whole batch (`--cuda-graph` on the same card in brackets):

| Model | RTX PRO 4000 | RTX PRO 4500 | RTX PRO 5000 | RTX 5090 | RTX PRO 6000 | B200 | B300 |
|---|---|---|---|---|---|---|---|
| Turbo 2-step | 85 ms (258) | 57 ms (175) | 40 ms (128) | 32 ms (86) | 25 ms (75) | 16 ms (66) | 15.5 ms (64) |
| Turbo 5-step | 207 ms (647) | 142 ms (445) | 100 ms (322) | 79 ms (217) | 62 ms (181) | 39 ms (164) | 37.5 ms (159) |
| Turbo 10-step | 412 ms (1,300) | 283 ms (897) | 201 ms (648) | 158 ms (437) | | | |
| Turbo 20-step | 820 ms (2,596) | 565 ms (1,795) | 401 ms (1,302) | 315 ms (874) | 245 ms (726) | 153 ms (655) | 148 ms (636) |
| Guidance 40-step | 1,638 ms (5,194) | 1,128 ms (3,589) | 804 ms (2,610) | 630 ms (1,748) | 490 ms (1,452) | | 295 ms (1,272) |

Most sprites per second (at the best batch size: 64 on the RTX cards, 4096 on the B200 and B300):

| Model | RTX PRO 4000 | RTX PRO 4500 | RTX PRO 5000 | RTX 5090 | RTX PRO 6000 | B200 | B300 | `--cuda-graph` on a 5090 |
|---|---|---|---|---|---|---|---|---|
| Turbo 2-step | 750 | 1,124 | 1,594 | 2,010 | 2,519 | 4,649 | 4,896 | 745 |
| Turbo 5-step | 309 | 450 | 638 | 808 | 1,032 | 1,918 | 2,021 | 295 |
| Turbo 20-step | 78 | 113 | 160 | 203 | 262 | 486 | 514 | 73 |

Flare is 2.7 to 4.1 times faster than `--cuda-graph` at every batch size on every card measured. One sprite takes
about the same time on any of these cards: at batch 1 the sampler waits on a chain of small kernels, not on the
card's size. The RTX cards are fastest per sprite around batch 64; the B200 and B300 keep gaining up to about 4096.
The first use of a batch size compiles the kernels (cached on disk afterwards) and captures a graph: well under a
second for small batches.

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

The engine takes the text encoder's outputs; the encoder itself comes from the model repository's `generate.py`
(clone [ThalisAI/solstice-62m-pixel-art](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) and run from its
folder, or put it on `sys.path`):

```python
import torch
from generate import TEXT_ENCODER, TextEncoder          # from the model repository
from solstice_flare import Engine, seeded_noise

encoder = TextEncoder(TEXT_ENCODER, torch.device("cuda"))
engine = Engine.from_checkpoint("pytorch/d62-1211/student-5-step.safetensors")

(tokens, mask, pool), _ = encoder.encode("red potion bottle")      # [1, 64, 2304], [1, 64], [1, 2304]
batch = 16                                                         # 16 sprites of one prompt, seeds 0..15
tokens, mask, pool = (t.expand(batch, *t.shape[1:]) for t in (tokens, mask, pool))
x = engine.sample(seeded_noise(seed=0, batch=batch), tokens, mask, pool, guidance=4.0)
rgba = ((x.clamp(-1, 1) + 1) * 127.5).round().byte()               # [B, 4, 32, 32]
```

Rows can hold different prompts: stack each prompt's `tokens`, `mask` and `pool` along the first dimension.

LoRAs are merged into the model before the engine is built (the engine casts and packs the weights once):

```python
from generate import merge_lora
from solstice_flare import Engine, load

model, steps = load("pytorch/d62-1211/student-5-step.safetensors")
merge_lora(model, "gold.safetensors", 0.7)
engine = Engine(model, steps=steps)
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

## Time your card

```sh
python -m solstice_flare.bench student-5-step.safetensors --conditions cond.pt --batches 1 64 256 1024 --json out.json
```

times the per-step CUDA graph (`--cuda-graph`), `Engine.call` and `Engine.sample` at each batch size, with the
first use and graph memory, and refuses to run while anything else is using the card. `scripts/pod_bench.sh` sets up
a fresh Linux GPU machine (uv, PyTorch, the models from Hugging Face), runs the check and the bench;
`scripts/compile_results.py` turns several cards' JSON into one table with sprites per dollar. `scripts/sheets.py`
and `scripts/parity.py` draw contact sheets and compare with the release `generate.py` sampler (text to image,
image to image, palettes).

### What the check prints

- **Kernels: error against fp32 maths.** Mean difference from the operation computed in fp32, as a share of the mean
  value. bf16 rounding alone gives 0.1% to 0.6%; the bound is 2%.
- **Kernels: elements unequal to the bf16 modules.** Reported, not bounded. Kernels that round less often than the
  module chain differ from it by one bf16 step in a fifth to a third of the elements.
- **CUDA graph against the eager engine.** Must be equal.
- **Engine against eager bf16.** Share of pixels with a channel more than 8 levels apart (bound 3%) and opaque/clear
  changes per sprite.

Cards checked so far, all within bounds: RTX PRO 4000, 4500, 5000 and 6000 Blackwell, RTX 5090, B200 and B300
(the 5-step model; all five models on the RTX PRO 5000).

## Tests

```sh
pip install pytest && python -m pytest -q
```

The tests run the engine on a CPU in fp32 with plain PyTorch kernels and require the model's own output. They cover the
engine's layout and bookkeeping, not the Triton kernels; those are covered by the check above.

## License

Apache-2.0. See NOTICE for what comes from the model repository.
