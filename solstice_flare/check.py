"""Check the engine on this card: every Triton kernel against plain PyTorch ops, then the sampler against eager bf16.

    python -m solstice_flare.check student-5-step.safetensors [--conditions cond.pt] [--batch 16]

Without --conditions the text inputs are random numbers, which is enough to compare arithmetic but says nothing about
sprites. A conditions file holds real text-encoder outputs: {"tokens" [P, T, D], "mask" [P, T], "pool" [P, D]}.
Exit code 0 when every line is within its bound.
"""
import argparse
import sys

import torch
import torch.nn.functional as F

from . import torch_kernels as R
from .engine import Engine, eager_sample, load, schedule, seeded_noise, unsupported

BF16 = torch.bfloat16
# Bounds. A wrong index or mask is off by far more; rounding alone stays well inside (README, "What the check prints").
KERNEL_ERR = 0.02       # a kernel's mean |difference| from the same maths in fp32, as a share of the mean |value|
GRAPH_ABS = 1e-5        # a CUDA graph replay against the same engine run eagerly
STEP_MEAN = 0.02        # one step's velocity against the model's, mean |difference| over mean |v|
PIXELS_OFF = 0.03       # finished sprites against eager bf16: share of pixels more than 8 levels apart


def compare(got, exact, chain):
    """-> (mean |got - exact| / mean |exact|, share of elements unequal to the bf16 module chain)."""
    err = float((got.float() - exact).abs().mean() / exact.abs().mean())
    return err, float((got.to(BF16) != chain.to(BF16)).float().mean())


@torch.no_grad()
def kernels(model, device):
    """Each kernel on random bf16 inputs against the same operation in PyTorch, twice: in fp32 (the exact maths,
    which carries the bound) and as the bf16 modules compute it under autocast (reported only: the kernels round
    less often than the module chains, so many elements differ by a bf16 step)."""
    from . import kernels as K
    torch.manual_seed(0)
    rows = []

    def f32(v):
        return v.float() if torch.is_tensor(v) and v.is_floating_point() else v

    def add(name, fn, *args, **kw):
        got = getattr(K, fn)(*args, **kw)
        exact = getattr(R, fn)(*[f32(v) for v in args], **{k: (torch.float32 if k == "out_dtype" else f32(v)) for k, v in kw.items()})
        with torch.autocast("cuda", BF16):
            chain = getattr(R, fn)(*args, **kw)
        for nm, g, e, c in zip(("x", "h"), *((got, exact, chain) if isinstance(got, tuple) else ((got,), (exact,), (chain,)))):
            rows.append((name + (f" {nm}" if isinstance(got, tuple) else ""), *compare(g, e, c)))
    stages = [("16x16", model.outer_encoder[1], model.rope_16, 256), ("8x8", model.bottleneck[0], model.rope_8, 64)]
    if len(model.pix_blocks):
        stages.append(("32x32", model.pix_blocks[0], model.rope_32, 1024))
    for label, blk, rope, n in stages:
        sa, ca = blk.self_attn, blk.cross_attn
        B, D, T = 3, sa.heads * sa.hd, 64
        x, y = torch.randn(B, n, D, device=device).to(BF16), torch.randn(B, n, D, device=device).to(BF16)
        a, b, g = (0.5 * torch.randn(B, 1, D, device=device).to(BF16) for _ in range(3))
        add(f"rms_affine {label}", "rms_affine", x, a, b)
        add(f"rms_affine {label} (weight)", "rms_affine", x, blk.cross_norm.weight)
        add(f"res_norm {label}", "res_norm", x, g, y, a, b, out_dtype=BF16)
        add(f"res_norm {label} (gate)", "res_norm", x, torch.full((1,), 0.3, device=device), y, blk.cross_norm.weight, None, out_dtype=BF16)
        add(f"self_attn {label}", "self_attn", F.linear(x, sa.qkv.weight.to(BF16)), sa, rope)
        k, v = (torch.randn(B, ca.heads, T, ca.hd, device=device).to(BF16) for _ in range(2))
        mask = torch.rand(B, T, device=device) > 0.5
        mask[:, 0] = True
        add(f"attn {label} (mask)", "attn", F.linear(x, ca.q.weight.to(BF16)), k, v, mask=mask.to(torch.uint8),
            q_weight=ca.q_norm.weight, eps=ca.q_norm.eps)
        add(f"swiglu {label}", "swiglu", F.linear(x, blk.mlp.w12.weight.to(BF16)))
    blk = model.stem_blocks[-1]
    C = blk.norm.num_channels
    xi = torch.randn(3, C, 32, 32, device=device).to(BF16).contiguous(memory_format=torch.channels_last)
    sc = (1 + 0.3 * torch.randn(3, C, 1, 1, device=device)).to(BF16)
    sh = (0.3 * torch.randn(3, C, 1, 1, device=device)).to(BF16)
    add("gn_silu (modulated)", "gn_silu", xi, blk.norm, sc, sh)
    add("gn_silu", "gn_silu", xi, model.out_norm)
    return rows


def levels(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round()


def sprite_diff(a, b):
    """-> (share of pixels with a channel more than 8 levels apart, opaque / clear changes per sprite)."""
    la, lb = levels(a), levels(b)
    off = ((la - lb).abs() > 8).any(1).float().mean()
    flips = ((la[:, 3] > 127.5) != (lb[:, 3] > 127.5)).float().sum((1, 2)).mean()
    return float(off), float(flips)


def conditions(path, model, batch, device):
    if path:
        d = torch.load(path, map_location="cpu")
        idx = torch.arange(batch) % d["tokens"].shape[0]
        return d["tokens"][idx].float().to(device), d["mask"][idx].to(device), d["pool"][idx].float().to(device)
    g = torch.Generator().manual_seed(0)
    T, D = model.text_tokens, model.text_proj_outer.in_features
    mask = torch.arange(T)[None, :] < torch.randint(4, T, (batch, 1), generator=g)
    return torch.randn(batch, T, D, generator=g).to(device), mask.to(device), torch.randn(batch, model.pool_dim, generator=g).to(device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--conditions")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    import triton
    cap = torch.cuda.get_device_capability(device)
    print(f"{torch.cuda.get_device_name(device)} (capability {cap[0]}.{cap[1]}), torch {torch.__version__}, triton {triton.__version__}")
    gate = unsupported(device=device)
    if gate:
        print("note:", gate, "- running the checks anyway")
    model, steps = load(a.checkpoint, device)
    bad = []

    def line(name, text, ok):
        print(f"  {name:34s} {text}   {'ok' if ok else 'OUT OF BOUND'}")
        if not ok:
            bad.append(name)
    print("kernels on random bf16 inputs: error against fp32 maths / elements unequal to the bf16 modules")
    for name, err, unequal in kernels(model, device):
        line(name, f"{err:8.4%} {unequal:9.4%}", err <= KERNEL_ERR)

    tokens, mask, pool = conditions(a.conditions, model, a.batch, device)
    w = torch.full((a.batch,), a.guidance, device=device)
    x = seeded_noise(0, a.batch, device)
    times = schedule(steps)
    fast, plain = Engine(model, steps=steps), Engine(model, steps=steps, graphs=False)
    ref = Engine(model, steps=steps, kernels="torch", graphs=False)
    print(f"sampler, {steps} steps, batch {a.batch}, {'real' if a.conditions else 'random'} text inputs")
    with torch.no_grad():
        tt = torch.full((a.batch,), 0.6, device=device)
        with torch.autocast("cuda", BF16):
            v_model = model(x, tt, pool, tokens, mask, w, sc=None).float()
        v_ref = ref.call(x, 0.6, (tokens, mask, pool), a.guidance)
        v_plain = plain.call(x, 0.6, (tokens, mask, pool), a.guidance)
        v_fast = fast.call(x, 0.6, (tokens, mask, pool), a.guidance)
        scale = float(v_model.abs().mean())
        for name, got, want in (("step: PyTorch-op engine vs model", v_ref, v_model), ("step: Triton engine vs model", v_plain, v_model)):
            d = (got - want).abs()
            line(name, f"mean |diff| {float(d.mean()) / scale:7.4%} of mean |v|, max {float(d.max()):.4f}", float(d.mean()) / scale <= STEP_MEAN)
        d = float((v_fast - v_plain).abs().max())
        line("step: CUDA graph vs eager engine", f"max |diff| {d:.2e}", d <= GRAPH_ABS)
        want = eager_sample(model, x, pool, tokens, mask, w, times)
        got = fast.sample(x, tokens, mask, pool, a.guidance)
        d = float((got - plain.sample(x, tokens, mask, pool, a.guidance)).abs().max())
        line("sample: CUDA graph vs eager engine", f"max |diff| {d:.2e}", d <= GRAPH_ABS)
        xs = x
        for t0, t1 in zip(times, times[1:]):
            xs = xs + (t1 - t0) * fast.call(xs, t0, (tokens, mask, pool), a.guidance)
        d = float((xs - got).abs().max())
        line("sample: step by step vs one graph", f"max |diff| {d:.2e}", d <= GRAPH_ABS)
        again = fast.sample(seeded_noise(100, a.batch, device), tokens.flip(0), mask.flip(0), pool.flip(0), a.guidance)
        d = float((again - plain.sample(seeded_noise(100, a.batch, device), tokens.flip(0), mask.flip(0), pool.flip(0), a.guidance)).abs().max())
        line("sample: graph replay, new inputs", f"max |diff| {d:.2e}", d <= GRAPH_ABS)
        off, flips = sprite_diff(got, want)
        line("sample: engine vs eager bf16", f"{off:.3%} of pixels over 8 levels apart, {flips:.2f} alpha changes per sprite", off <= PIXELS_OFF)
        off, flips = sprite_diff(want, eager_sample(model, x, pool, tokens, mask, w, times, autocast=False))
        print(f"  {'for scale: eager bf16 vs eager fp32':34s} {off:.3%} of pixels over 8 levels apart, {flips:.2f} alpha changes per sprite")
    print("all within bounds" if not bad else f"out of bound: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
