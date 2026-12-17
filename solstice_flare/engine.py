"""The fast sampler: a Solstice Turbo or Guidance model with its prompt work done once, its blocks run through the
fused kernels of kernels.py, and the result replayed from CUDA graphs.

A forward of the model is split in three:

    prompt(pool, tokens, mask, w)   once per prompt and guidance scale: text projections, every block's
                                    cross-attention keys and values, the pooled-text and guidance embeddings
    mods(p, t)                      once per step: every block's modulation, a handful of matrix products
    step(x, p, s)                   what is left: convolutions, attention, MLPs

The maths is the model's. The rounding is not: matrix products run on [rows, dim] instead of batched, sums inside
the kernels run in another order, and results differ from eager bf16 by a small share of pixels (see the README).

Covered: guidance-distilled models (one forward per step, a `w` input) with zeros on the self-conditioning input.
"""
import json
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import SolsticeGenerator, sinusoidal

MIN_CAPABILITY = (10, 0)        # Blackwell: 10.0 (data centre) and 12.0 (RTX 50, RTX PRO)
CONFIGS = Path(__file__).parent / "configs"


def unsupported(model=None, device=None):
    """-> why the engine cannot run this model on this device, or None if it can."""
    if device is not None:
        device = torch.device(device)
        if device.type != "cuda":
            return "the engine needs a CUDA device"
        cap = torch.cuda.get_device_capability(device)
        if cap < MIN_CAPABILITY:
            return (f"{torch.cuda.get_device_name(device)} has compute capability {cap[0]}.{cap[1]}; the kernels are "
                    f"written for {MIN_CAPABILITY[0]}.{MIN_CAPABILITY[1]} and up")
    if model is not None:
        if model.w_mlp is None:
            return "not a guidance-distilled model (Turbo or Guidance); the Regular model is not covered yet"
        if model.ada_rank or not model.pool_dim:
            return "this model layout (shared modulation or no pooled text) is not covered"
        if model.up_16.phase or model.up_32.phase:
            return "phase up-convolutions (older releases) are not covered"
    return None


def load(checkpoint, device="cuda"):
    """A release Safetensors file -> (model on the device, the file's own step count)."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(str(checkpoint), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if meta.get("guidance_distilled") != "true":
        raise ValueError(f"{checkpoint} is not a Turbo or Guidance model; the engine does not cover the Regular model yet")
    config = CONFIGS / Path(meta.get("config", "")).name
    if not config.is_file():
        raise ValueError(f"{checkpoint} names the config {meta.get('config')!r}; this package knows "
                         f"{sorted(p.name for p in CONFIGS.glob('*.json'))}")
    model = SolsticeGenerator(**dict(json.loads(config.read_text())["constructor"], guidance=True))
    model.load_state_dict(load_file(str(checkpoint)), strict=True)
    return model.to(device).eval().requires_grad_(False), int(meta.get("sampling_steps", 40))


def seeded_noise(seed, batch=1, device="cuda"):
    """Row i is the noise of seed + i, as generate.py draws it."""
    rows = []
    for i in range(batch):
        g = torch.Generator(device=device).manual_seed(seed + i)
        rows.append(torch.randn((1, 4, 32, 32), generator=g, device=device))
    return torch.cat(rows)


def schedule(steps, start=1.0):
    return torch.linspace(start, 0, steps + 1).tolist()


@torch.no_grad()
def eager_sample(model, x, pool, tokens, mask, w, times, autocast=True):
    """The release sampler's loop for a Turbo model, in eager PyTorch: the reference the engine is checked against."""
    on = autocast and x.is_cuda
    for t0, t1 in zip(times, times[1:]):
        tt = torch.full((x.shape[0],), t0, device=x.device)
        with torch.autocast("cuda", torch.bfloat16, enabled=on):
            v = model(x, tt, pool, tokens, mask, w, sc=None).float()
        x = x + (t1 - t0) * v
    return x


class Engine:
    """engine.sample(...) draws a batch in one CUDA graph replay; engine.call(...) is one step with the signature of
    generate.py's backends, for samplers that edit the picture between steps (palette hooks, image to image).

    model: a SolsticeGenerator on a CUDA device, LoRAs already merged (weights are cast and packed here, once).
    kernels: "triton", or "torch" for the plain reference ops (slow; also the only choice on a CPU).
    graphs=False runs eagerly (for checks). max_graphs bounds the captured graphs kept, each holds GPU memory.
    """

    def __init__(self, model, steps=None, dtype=torch.bfloat16, autocast=True, kernels="triton", graphs=True,
                 max_graphs=6):
        m = self.m = model
        self.device = next(model.parameters()).device
        reason = unsupported(model, self.device if kernels == "triton" else None)
        if reason:
            raise ValueError(reason)
        self.steps, self.dtype, self.autocast = steps, dtype, autocast
        if kernels == "triton":
            from . import kernels as K
        elif kernels == "torch":
            from . import torch_kernels as K
        else:
            raise ValueError("kernels: triton or torch")
        self.K = K
        self.use_graphs, self.max_graphs, self.graphs = graphs and self.device.type == "cuda", max_graphs, OrderedDict()
        self.groups = {"enc": m.outer_encoder, "core": m.bottleneck, "dec": m.outer_decoder, "pix": m.pix_blocks}
        self.groups = {k: v for k, v in self.groups.items() if len(v)}

        def cast(t):
            return t.detach().to(dtype)
        # Linear and conv weights in the compute dtype, once, instead of a cast by autocast at every call
        self.w = {}
        for blocks in self.groups.values():
            for blk in blocks:
                sa, ca = blk.self_attn, blk.cross_attn
                for layer in (sa.qkv, sa.proj, ca.q, ca.proj, blk.mlp.w12, blk.mlp.w3):
                    self.w[layer] = (cast(layer.weight), None if layer.bias is None else cast(layer.bias))
        for blk in [*m.stem_blocks, *m.out_blocks]:
            self.w[blk.ada] = (cast(blk.ada.weight), cast(blk.ada.bias))
        # one matrix product per stage for all its blocks' modulations, one for all their cross-attention k and v
        self.g_ada = {k: (cast(torch.cat([b.ada.weight for b in v])), cast(torch.cat([b.ada.bias for b in v])))
                      for k, v in self.groups.items()}
        self.g_kv = {k: (cast(torch.cat([torch.cat([b.cross_attn.k.weight, b.cross_attn.v.weight]) for b in v])),
                         torch.stack([b.cross_attn.k_norm.weight for b in v]).detach()[:, None, :])
                     for k, v in self.groups.items()}
        self.one6 = torch.tensor([0, 1, 0, 0, 1, 0], device=self.device, dtype=dtype)[:, None]   # the "1 +" of the scales
        self.cw = {}
        for layer in [m.stem_conv, m.down_32, m.down_16, m.up_16, m.fuse_16, m.up_32, m.fuse_32, m.out_conv,
                      *[b.conv for b in m.stem_blocks], *[b.conv for b in m.out_blocks]]:
            w = layer.weight.detach()
            if layer is m.stem_conv and m.self_cond:
                w = w[:, :w.shape[1] // 2]      # the self-conditioning half only ever multiplies zeros here
            self.cw[layer] = (w.to(dtype).contiguous(memory_format=torch.channels_last), cast(layer.bias))

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cuda", **kwargs):
        model, steps = load(checkpoint, device)
        return cls(model, steps=steps, **kwargs)

    def _ctx(self):
        return torch.autocast("cuda", self.dtype, enabled=self.autocast and self.device.type == "cuda")

    # --- once per prompt and guidance scale -------------------------------------------------------------
    def prompt(self, pool, tokens, mask, w):
        m, dt = self.m, self.dtype
        B, T = tokens.shape[:2]
        with self._ctx():
            mask = mask.clone()
            mask[:, 0] = True
            p = {"amask": mask.to(torch.uint8), "kv": {}}
            tok = m.text_norm(tokens)
            ctx = {"enc": m.text_proj_outer(tok), "core": m.text_proj_inner(tok)}
            ctx["dec"] = ctx["enc"]
            if "pix" in self.groups:
                ctx["pix"] = m.text_proj_pix(tok)
            for name, (W, nw) in self.g_kv.items():
                ca, n = self.groups[name][0].cross_attn, len(self.groups[name])
                o = F.linear(ctx[name].reshape(B * T, -1).to(dt), W).view(B, T, n, 2, ca.heads, ca.hd)
                kf = o[:, :, :, 0].float()
                kn = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + ca.k_norm.eps)).to(dt)     # RMSNorm.forward
                K = (kn * nw).to(dt).permute(2, 0, 3, 1, 4).contiguous()        # [block, B, H, T, hd]
                V = o[:, :, :, 1].permute(2, 0, 3, 1, 4).contiguous()
                p["kv"][name] = [(K[i], V[i]) for i in range(n)]
            p["w_c"] = m.w_mlp(sinusoidal(w).to(torch.float32))
            p["pool_c"] = m.pool_mlp(m.pool_norm(pool))
        return p

    # --- once per step: the modulations -----------------------------------------------------------------
    def mods(self, p, tt):
        """tt: the step's time, one element (the whole batch is at the same time)."""
        m = self.m
        with self._ctx():
            cond = (m.time_mlp(sinusoidal(tt).to(torch.float32)) + p["w_c"]) + p["pool_c"]      # [B, cond]
            B = cond.shape[0]

            def ada(name, cx):      # cx [..., B, cond] -> [..., block, 6, B, D], each [B, D] slice contiguous
                W, bias = self.g_ada[name]
                n, lead = len(self.groups[name]), cx.shape[:-2]
                o = F.linear(cx.reshape(-1, cx.shape[-1]).to(self.dtype), W, bias).view(*lead, B, n, 6, -1) + self.one6
                k = len(lead)
                return o.permute(*range(k), k + 1, k + 2, k, k + 3).contiguous()

            def six(t):
                return tuple(t[j].unsqueeze(1) for j in range(6))

            def looped(name, emb, n_loops):
                cx = cond[None].expand(n_loops, B, -1) if emb is None else cond[None] + emb.weight[:n_loops][:, None, :]
                o = ada(name, cx)
                return [[six(o[l, j]) for j in range(o.shape[1])] for l in range(n_loops)]

            def conv(blk):
                o = F.linear(cond.to(self.dtype), *self.w[blk.ada]).view(B, 2, -1)
                return (1 + o[:, 0])[:, :, None, None], o[:, 1].contiguous()[:, :, None, None]
            enc = ada("enc", cond)
            s = {"enc": [six(enc[j]) for j in range(enc.shape[0])],
                 "core": looped("core", m.loop_emb, m.core_loops), "dec": looped("dec", m.dec_loop_emb, m.dec_loops),
                 "pix": [], "stem": [conv(b) for b in m.stem_blocks], "out": [conv(b) for b in m.out_blocks],
                 # forward() divides by t.clamp(min=0.05) in the head's dtype
                 "div": tt.float().clamp(min=0.05).to(cond.dtype)[:, None, None, None]}
            if "pix" in self.groups:
                pix = ada("pix", cond)
                s["pix"] = [six(pix[j]) for j in range(pix.shape[0])]
        return s

    # --- once per step: the network ---------------------------------------------------------------------
    def _lin(self, layer, x):
        b, n, d = x.shape
        w, bias = self.w[layer]
        return F.linear(x.reshape(b * n, d), w, bias).view(b, n, -1)

    def _cv(self, layer, x):
        w, bias = self.cw[layer]
        return F.conv2d(x, w, bias, layer.stride, layer.padding)

    def _res(self, blk, x, mod):
        return x + self._cv(blk.conv, self.K.gn_silu(x, blk.norm, mod[0], mod[1]))

    def _stage(self, items, x, rope, amask):
        """items: [(block, modulation, cross-attention k / v)] run back to back on x [B, N, D]. Each block's last
        residual is folded into the next block's first norm."""
        K, lin, dt = self.K, self._lin, self.dtype
        x = x.contiguous()
        h = K.rms_affine(x, items[0][1][1], items[0][1][0], out_dtype=dt)
        for i, (blk, mod, kv) in enumerate(items):
            s1, c1, g1, s2, c2, g2 = mod
            sa, ca = blk.self_attn, blk.cross_attn
            x, h = K.res_norm(x, g1, lin(sa.proj, K.self_attn(lin(sa.qkv, h), sa, rope)), blk.cross_norm.weight, None, dt)
            a = K.attn(lin(ca.q, h), kv[0], kv[1], mask=amask, q_weight=ca.q_norm.weight, eps=ca.q_norm.eps)
            x, h = K.res_norm(x, blk.cross_gate, lin(ca.proj, a), c2, s2, dt)
            y = lin(blk.mlp.w3, K.swiglu(lin(blk.mlp.w12, h)))
            if i + 1 < len(items):
                x, h = K.res_norm(x, g2, y, items[i + 1][1][1], items[i + 1][1][0], dt)
            else:
                x = torch.addcmul(x, g2, y)
        return x

    def step(self, x, p, s):
        """The velocity at one time: x [B, 4, 32, 32] f32, p = prompt(...), s = mods(p, t)."""
        m, b, kv = self.m, x.shape[0], p["kv"]

        def tokens(h):          # channels-last image -> [B, HW, C]
            return h.permute(0, 2, 3, 1).reshape(b, -1, h.shape[1])

        def image(z, side):     # [B, HW, C] -> channels-last image
            return z.reshape(b, side, side, -1).permute(0, 3, 1, 2)

        def up(layer, h):
            return self._cv(layer, F.interpolate(h, scale_factor=2, mode="nearest"))
        with self._ctx():
            h = self._cv(m.stem_conv, x.to(self.dtype, memory_format=torch.channels_last))
            for blk, mod in zip(m.stem_blocks, s["stem"]):
                h = self._res(blk, h, mod)
            skip_32 = h
            z = self._stage(list(zip(m.outer_encoder, s["enc"], kv["enc"])), tokens(self._cv(m.down_32, h)), m.rope_16, p["amask"])
            skip_16 = image(z, 16)
            z = self._stage([it for loop in range(m.core_loops) for it in zip(m.bottleneck, s["core"][loop], kv["core"])],
                            tokens(self._cv(m.down_16, skip_16.to(self.dtype))), m.rope_8, p["amask"])
            z = tokens(self._cv(m.fuse_16, torch.cat([up(m.up_16, image(z, 8).to(self.dtype)), skip_16.to(self.dtype)], 1)))
            z = self._stage([it for loop in range(m.dec_loops) for it in zip(m.outer_decoder, s["dec"][loop], kv["dec"])],
                            z, m.rope_16, p["amask"])
            h = self._cv(m.fuse_32, torch.cat([up(m.up_32, image(z, 16).to(self.dtype)), skip_32], 1))
            if "pix" in self.groups:
                h = image(self._stage(list(zip(m.pix_blocks, s["pix"], kv["pix"])), tokens(h), m.rope_32, p["amask"]), 32)
                h = h.to(self.dtype)        # the token stream is f32 after its first cross-attention gate
            for blk, mod in zip(m.out_blocks, s["out"]):
                h = self._res(blk, h, mod)
            out = self._cv(m.out_conv, self.K.gn_silu(h, m.out_norm))
            if m.pred == "x0":
                out = (x - out) / s["div"]
        return out.float()

    def velocity(self, x, p, tt):
        return self.step(x, p, self.mods(p, tt))

    def _sample(self, x, pool, tokens, mask, w, times):
        p = self.prompt(pool, tokens, mask, w)
        for t0, t1 in zip(times, times[1:]):
            x = x + (t1 - t0) * self.velocity(x, p, torch.full((1,), t0, device=x.device))
        return x

    # --- CUDA graphs ------------------------------------------------------------------------------------
    @staticmethod
    def _capture(fn, example, before=None):
        static = [v.detach().clone().contiguous() for v in example]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):         # warm up off the default stream, as capture requires; the first
            for _ in range(3):                  # call also compiles the kernels
                fn(*static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn(*static)
        return graph, static, out

    def _cached(self, key, build):
        if key in self.graphs:
            self.graphs.move_to_end(key)
        else:
            self.graphs[key] = build()
            while len(self.graphs) > self.max_graphs:
                self.graphs.popitem(last=False)
        return self.graphs[key]

    def _w(self, guidance, batch):
        if torch.is_tensor(guidance):
            return guidance.to(self.device, torch.float32).expand(batch)
        return torch.full((batch,), float(guidance), device=self.device)

    @torch.no_grad()
    def sample(self, noise, tokens, mask, pool, guidance, steps=None, times=None):
        """Noise [B, 4, 32, 32] -> sprites in model space ([-1, 1], RGBA), Euler steps on `times` (default: the
        uniform grid from 1 to 0 with the checkpoint's step count). tokens / mask / pool: one row per sprite."""
        times = list(times) if times is not None else schedule(steps or self.steps)
        inputs = (noise, pool, tokens, mask, self._w(guidance, noise.shape[0]))
        if not self.use_graphs:
            return self._sample(*inputs, times)
        graph, static, out = self._cached(("sample", noise.shape[0], tuple(times), tokens.shape[1]),
                                          lambda: self._capture(lambda *a: self._sample(*a, times), inputs))
        for dst, src in zip(static, inputs):
            dst.copy_(src)
        graph.replay()
        return out.clone()

    @torch.no_grad()
    def call(self, x, t, condition, guidance, sc=None):
        """One evaluation, as generate.py's TorchBackend.call: condition = (tokens, mask, pool), -> velocity (f32).
        The prompt work is redone only when `condition` or `guidance` is not the object passed last time."""
        if sc is not None:
            raise ValueError("the engine feeds zeros to the self-conditioning input; reference pictures are not covered")
        tokens, mask, pool = condition
        B = x.shape[0]
        t = float(t)
        if not self.use_graphs:
            return self.velocity(x, self.prompt(pool, tokens, mask, self._w(guidance, B)), torch.full((1,), t, device=x.device))

        def build():
            inputs = (pool, tokens, mask, self._w(guidance, B))
            g_p, st_p, p = self._capture(self.prompt, inputs)
            g_p.replay()        # capture records without running: fill p before the step warms up on it
            g_s, st_s, v = self._capture(lambda xx, tt: self.velocity(xx, p, tt), (x, torch.full((1,), t, device=x.device)))
            return {"prompt": (g_p, st_p), "step": (g_s, st_s, v), "last": None}
        e = self._cached(("step", B, tokens.shape[1]), build)
        last = e["last"]
        same_w = last is not None and (last[3] is guidance if torch.is_tensor(guidance) else last[3] == guidance)
        if not same_w or last[0] is not tokens or last[1] is not mask or last[2] is not pool:
            g_p, st_p = e["prompt"]
            for dst, src in zip(st_p, (pool, tokens, mask, self._w(guidance, B))):
                dst.copy_(src)
            g_p.replay()
            e["last"] = (tokens, mask, pool, guidance)
        g_s, (sx, st), v = e["step"]
        sx.copy_(x)
        st.fill_(t)
        g_s.replay()
        return v.clone()
