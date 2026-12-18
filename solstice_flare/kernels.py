"""Triton kernels for the small-op chains of a Solstice DiT block and its conv stem (CUDA, bf16).

One eager step of the model is a few thousand tiny kernels, and only about an eighth of the GPU time is in the
matrix products. These kernels replace the chains in between:

    rms_affine   rmsnorm(x) * a (+ b)                     a block's first norm with its modulation
    res_norm     x + g * y, then rmsnorm(that) * a (+ b)  a gated residual and the next sublayer's norm
    self_attn    qkv Linear output -> attention output    QK norm, 2-D rotary embedding and attention
    attn         cross-attention, incl. the query norm and the padding mask
    swiglu       silu(h[:, :hid]) * h[:, hid:]
    gn_silu      silu(group_norm(x) [* scale + shift])    conv stem and head, channels-last

Each rounds to bf16 where the PyTorch modules do under autocast, so results match the modules to one bf16 step
(the sums run in a different order). `python -m solstice_flare.check` measures that on your card.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _rms_affine(x_ptr, a_ptr, b_ptr, y_ptr, rows_per_a, D, eps, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)      # int64: row * width passes 2**31 at large batches
    off = tl.arange(0, BLOCK)
    m = off < D
    dt = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + row * D + off, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = (x * r).to(dt).to(tl.float32)
    arow = row // rows_per_a
    y = (y * tl.load(a_ptr + arow * D + off, mask=m, other=0.0).to(tl.float32)).to(dt)
    if HAS_B:
        y = (y.to(tl.float32) + tl.load(b_ptr + arow * D + off, mask=m, other=0.0).to(tl.float32)).to(dt)
    tl.store(y_ptr + row * D + off, y.to(y_ptr.dtype.element_ty), mask=m)


def rms_affine(x, a, b=None, eps=1e-6, out_dtype=None):
    """x [B, N, D]; a, b [B, 1, D] (per sample), [1, 1, D] or [D] (shared). -> rmsnorm(x) * a (+ b)."""
    B, N, D = x.shape
    x = x.contiguous()
    a = a.reshape(-1, D).contiguous()
    rows_per_a = N if a.shape[0] == B and B > 1 else B * N
    if a.shape[0] not in (1, B):
        raise ValueError("a must be per sample or shared")
    y = torch.empty((B, N, D), device=x.device, dtype=out_dtype or x.dtype)
    bb = a if b is None else b.reshape(-1, D).expand(a.shape[0], D).contiguous()
    _rms_affine[(B * N,)](x, a, bb, y, rows_per_a, D, eps, HAS_B=b is not None, BLOCK=triton.next_power_of_2(D))
    return y

@triton.jit
def _swiglu(h_ptr, y_ptr, HID, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)      # int64: row * width passes 2**31 at large batches
    off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = off < HID
    dt = h_ptr.dtype.element_ty
    a = tl.load(h_ptr + row * 2 * HID + off, mask=m, other=0.0).to(tl.float32)
    b = tl.load(h_ptr + row * 2 * HID + HID + off, mask=m, other=0.0).to(tl.float32)
    s = (a * tl.sigmoid(a)).to(dt).to(tl.float32)
    tl.store(y_ptr + row * HID + off, (s * b).to(dt), mask=m)


def swiglu(h):
    """h [B, N, 2 * hid] -> silu(h[..., :hid]) * h[..., hid:]."""
    B, N, two = h.shape
    hid = two // 2
    y = torch.empty((B, N, hid), device=h.device, dtype=h.dtype)
    _swiglu[(B * N, triton.cdiv(hid, 512))](h.contiguous(), y, hid, BLOCK=512)
    return y

@triton.jit
def _attn(q_ptr, k_ptr, v_ptr, m_ptr, w_ptr, o_ptr, N, T, H, scale, eps, HAS_MASK: tl.constexpr, Q_RAW: tl.constexpr,
          BQ: tl.constexpr, BK: tl.constexpr, HD: tl.constexpr):
    """Scaled dot-product attention, one program per (sample x head, query block), keys in blocks with a running
    softmax. k, v: [B, H, T, HD]. q: [B, H, N, HD] ready to use, or with Q_RAW the query Linear's output [B, N, H * HD],
    RMS-normed and weighted here. Output in [B, N, H * HD], the layout the projection wants."""
    # one grid axis (the second is capped at 65535, below sprites x heads at large batches), query block fastest
    pid = tl.program_id(0).to(tl.int64)      # int64: offsets pass 2**31 at large batches
    nq = tl.cdiv(N, BQ)
    bh = pid // nq
    b = bh // H
    h = bh % H
    qi = ((pid % nq) * BQ).to(tl.int32) + tl.arange(0, BQ)   # int32 like the key offsets; b carries the int64
    qm = qi < N
    d = tl.arange(0, HD)
    dt = q_ptr.dtype.element_ty
    odt = o_ptr.dtype.element_ty
    orow = ((b * N + qi) * H + h) * HD
    if Q_RAW:
        q = tl.load(q_ptr + orow[:, None] + d[None, :], mask=qm[:, None], other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(q * q, axis=1) / HD + eps)
        q = ((q * r[:, None]).to(dt).to(tl.float32) * tl.load(w_ptr + d)[None, :]).to(odt).to(tl.float32)
    else:
        q = tl.load(q_ptr + ((bh * N + qi) * HD)[:, None] + d[None, :], mask=qm[:, None], other=0.0).to(tl.float32)
    m_i = tl.full([BQ], float("-inf"), tl.float32)
    l_i = tl.zeros([BQ], tl.float32)
    acc = tl.zeros([BQ, HD], tl.float32)
    for t0 in range(0, T, BK):
        ti = t0 + tl.arange(0, BK)
        tm = ti < T
        koff = ((bh * T + ti) * HD)[:, None] + d[None, :]
        k = tl.load(k_ptr + koff, mask=tm[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + koff, mask=tm[:, None], other=0.0).to(tl.float32)
        sc = tl.dot(q, tl.trans(k)) * scale
        if HAS_MASK:
            tm = tm & (tl.load(m_ptr + b * T + ti, mask=tm, other=0) != 0)
        sc = tl.where(tm[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_new
    tl.store(o_ptr + orow[:, None] + d[None, :], (acc / l_i[:, None]).to(odt), mask=qm[:, None])


def attn(q, k, v, mask=None, q_weight=None, eps=1e-6):
    """k, v [B, H, T, hd] contiguous. q [B, H, N, hd], or with q_weight the raw queries [B, N, H * hd].
    mask: uint8 [B, T], non-zero = attend (the first key block must hold an open key). -> [B, N, H * hd]."""
    B, H, T, hd = k.shape
    N = q.shape[2] if q_weight is None else q.shape[1]
    o = torch.empty((B, N, H * hd), device=k.device, dtype=k.dtype)
    _attn[(triton.cdiv(N, 64) * B * H,)](q, k, v, q if mask is None else mask, q if q_weight is None else q_weight, o, N, T, H,
                                       hd ** -0.5, eps, HAS_MASK=mask is not None, Q_RAW=q_weight is not None,
                                       BQ=64, BK=64, HD=hd)
    return o


@triton.jit
def _res_norm(x_ptr, g_ptr, y_ptr, a_ptr, b_ptr, xn_ptr, h_ptr, rows_per_g, rows_per_a, D, eps, G_SCALAR: tl.constexpr,
              HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    """xn = x + g * y (the gated residual), h = rmsnorm(xn) * a (+ b) (the next sublayer's input), in one pass."""
    row = tl.program_id(0).to(tl.int64)      # int64: row * width passes 2**31 at large batches
    off = tl.arange(0, BLOCK)
    m = off < D
    xdt = xn_ptr.dtype.element_ty
    x = tl.load(x_ptr + row * D + off, mask=m, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + row * D + off, mask=m, other=0.0).to(tl.float32)
    if G_SCALAR:
        g = tl.load(g_ptr).to(tl.float32)
    else:
        g = tl.load(g_ptr + (row // rows_per_g) * D + off, mask=m, other=0.0).to(tl.float32)
    xn = (x + g * y).to(xdt)
    tl.store(xn_ptr + row * D + off, xn, mask=m)
    xf = xn.to(tl.float32)
    r = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
    arow = row // rows_per_a
    hh = ((xf * r).to(xdt).to(tl.float32) * tl.load(a_ptr + arow * D + off, mask=m, other=0.0).to(tl.float32)).to(xdt)
    if HAS_B:
        hh = (hh.to(tl.float32) + tl.load(b_ptr + arow * D + off, mask=m, other=0.0).to(tl.float32)).to(xdt)
    tl.store(h_ptr + row * D + off, hh.to(h_ptr.dtype.element_ty), mask=m)


def res_norm(x, g, y, a, b, out_dtype, eps=1e-6):
    """x, y [B, N, D]; g [B, 1, D] or one element; a, b [B, 1, D] or [D]. -> x + g * y, rmsnorm(that) * a (+ b)."""
    B, N, D = x.shape
    scalar = g.numel() == 1
    g2 = g if scalar else g.reshape(-1, D)
    a2 = a.reshape(-1, D)
    x, y = x.contiguous(), y.contiguous()
    xn = torch.empty((B, N, D), device=x.device, dtype=torch.promote_types(x.dtype, g.dtype))
    h = torch.empty((B, N, D), device=x.device, dtype=out_dtype)
    _res_norm[(B * N,)](x, g2, y, a2, a2 if b is None else b.reshape(-1, D), xn, h,
                        N if g2.shape[0] == B and B > 1 else B * N, N if a2.shape[0] == B and B > 1 else B * N, D, eps,
                        G_SCALAR=scalar, HAS_B=b is not None, BLOCK=triton.next_power_of_2(D))
    return xn, h

@triton.jit
def _prep(x, xp, r, w, wp, cos, sin, sign, dt):
    """RMS norm (rounded to dt), weight, rotation with the pair partner xp: the q / k path of SelfAttention."""
    y = (x * r[:, None]).to(dt).to(tl.float32) * w[None, :]
    yp = (xp * r[:, None]).to(dt).to(tl.float32) * wp[None, :]
    return (y * cos + sign[None, :] * yp * sin).to(dt).to(tl.float32)


@triton.jit
def _self_attn(qkv_ptr, qw_ptr, kw_ptr, cr_ptr, sr_ptr, cc_ptr, sc_ptr, o_ptr, N, H, scale, eps,
               BQ: tl.constexpr, BK: tl.constexpr, HD: tl.constexpr, PAIR: tl.constexpr):
    """Self-attention from the qkv Linear's output [B, N, 3, H, HD] to [B, N, H * HD] in one kernel: QK norm,
    2-D rotary embedding and attention with a running softmax over key blocks. Each program prepares the keys it
    reads; that is a small share of the dot products it then does with them."""
    # one grid axis (the second is capped at 65535, below sprites x heads at large batches), query block fastest
    pid = tl.program_id(0).to(tl.int64)      # int64: offsets pass 2**31 at large batches
    nq = tl.cdiv(N, BQ)
    bh = pid // nq
    b = bh // H
    h = bh % H
    qi = ((pid % nq) * BQ).to(tl.int32) + tl.arange(0, BQ)   # int32 like the key offsets; b carries the int64
    qm = qi < N
    d = tl.arange(0, HD)
    dt = qkv_ptr.dtype.element_ty
    first = (d % (2 * PAIR)) < PAIR                 # the a half of a pair block; its partner is PAIR further on
    dp = tl.where(first, d + PAIR, d - PAIR)
    sign = tl.where(first, -1.0, 1.0)
    j = d % PAIR
    rows = d < 2 * PAIR                             # first half of the head: row angles, second half: column angles
    qw = tl.load(qw_ptr + d)
    qwp = tl.load(qw_ptr + dp)
    kw = tl.load(kw_ptr + d)
    kwp = tl.load(kw_ptr + dp)
    base = ((b * N + qi) * 3 * H + h) * HD
    x = tl.load(qkv_ptr + base[:, None] + d[None, :], mask=qm[:, None], other=0.0).to(tl.float32)
    xp = tl.load(qkv_ptr + base[:, None] + dp[None, :], mask=qm[:, None], other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / HD + eps)
    toff = (qi * PAIR)[:, None] + j[None, :]
    cos = tl.where(rows[None, :], tl.load(cr_ptr + toff, mask=qm[:, None], other=0.0), tl.load(cc_ptr + toff, mask=qm[:, None], other=0.0))
    sin = tl.where(rows[None, :], tl.load(sr_ptr + toff, mask=qm[:, None], other=0.0), tl.load(sc_ptr + toff, mask=qm[:, None], other=0.0))
    q = _prep(x, xp, r, qw, qwp, cos, sin, sign, dt)
    m_i = tl.full([BQ], float("-inf"), tl.float32)
    l_i = tl.zeros([BQ], tl.float32)
    acc = tl.zeros([BQ, HD], tl.float32)
    for t0 in range(0, N, BK):
        ti = t0 + tl.arange(0, BK)
        tm = ti < N
        kb = ((b * N + ti) * 3 * H + H + h) * HD
        x = tl.load(qkv_ptr + kb[:, None] + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        xp = tl.load(qkv_ptr + kb[:, None] + dp[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=1) / HD + eps)
        toff = (ti * PAIR)[:, None] + j[None, :]
        cos = tl.where(rows[None, :], tl.load(cr_ptr + toff, mask=tm[:, None], other=0.0), tl.load(cc_ptr + toff, mask=tm[:, None], other=0.0))
        sin = tl.where(rows[None, :], tl.load(sr_ptr + toff, mask=tm[:, None], other=0.0), tl.load(sc_ptr + toff, mask=tm[:, None], other=0.0))
        k = _prep(x, xp, r, kw, kwp, cos, sin, sign, dt)
        v = tl.load(qkv_ptr + (kb + H * HD)[:, None] + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        sc = tl.where(tm[None, :], tl.dot(q, tl.trans(k)) * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_new
    orow = ((b * N + qi) * H + h) * HD
    tl.store(o_ptr + orow[:, None] + d[None, :], (acc / l_i[:, None]).to(dt), mask=qm[:, None])


def self_attn(qkv, sa, rope):
    """qkv: self_attn.qkv's output [B, N, 3 * D] -> the attention output [B, N, D] (before self_attn.proj)."""
    B, N, _ = qkv.shape
    H, hd = sa.heads, sa.hd
    o = torch.empty((B, N, H * hd), device=qkv.device, dtype=qkv.dtype)
    _self_attn[(triton.cdiv(N, 64) * B * H,)](qkv, sa.q_norm.weight, sa.k_norm.weight, rope.cos_row, rope.sin_row, rope.cos_col,
                                            rope.sin_col, o, N, H, hd ** -0.5, sa.q_norm.eps, BQ=64, BK=64, HD=hd, PAIR=hd // 4,
                                            num_stages=1)      # 3 stages need 213 KB of shared memory; the limit is 101
    return o

@triton.jit
def _gn_silu(x_ptr, w_ptr, b_ptr, sc_ptr, sh_ptr, y_ptr, HW, C, eps, HAS_MOD: tl.constexpr, CG: tl.constexpr, PB: tl.constexpr):
    """silu(group_norm(x) [* sc + sh]) on channels-last x [B, HW, C]: one program per (sample, group), three passes
    over its HW x CG values (mean, variance, write). f32 maths, rounded once at the store, as the modules under autocast."""
    b = tl.program_id(0).to(tl.int64)        # int64: b * HW * C passes 2**31 at large batches
    c = tl.program_id(1) * CG + tl.arange(0, CG)
    dt = y_ptr.dtype.element_ty
    base = b * HW * C
    n = HW * CG
    acc = tl.zeros([CG], tl.float32)
    for p0 in range(0, HW, PB):
        px = p0 + tl.arange(0, PB)
        v = tl.load(x_ptr + base + px[:, None] * C + c[None, :], mask=(px < HW)[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(v, axis=0)
    mean = tl.sum(acc, axis=0) / n
    acc = tl.zeros([CG], tl.float32)
    for p0 in range(0, HW, PB):
        px = p0 + tl.arange(0, PB)
        v = tl.load(x_ptr + base + px[:, None] * C + c[None, :], mask=(px < HW)[:, None], other=0.0).to(tl.float32)
        dl = tl.where((px < HW)[:, None], v - mean, 0.0)
        acc += tl.sum(dl * dl, axis=0)
    ga = tl.load(w_ptr + c) * tl.rsqrt(tl.sum(acc, axis=0) / n + eps)
    be = tl.load(b_ptr + c)
    if HAS_MOD:
        sc = tl.load(sc_ptr + b * C + c).to(tl.float32)
        sh = tl.load(sh_ptr + b * C + c).to(tl.float32)
    for p0 in range(0, HW, PB):
        px = p0 + tl.arange(0, PB)
        v = tl.load(x_ptr + base + px[:, None] * C + c[None, :], mask=(px < HW)[:, None], other=0.0).to(tl.float32)
        y = (v - mean) * ga[None, :] + be[None, :]      # GroupNorm answers in f32 under autocast: no rounding until the conv
        if HAS_MOD:
            y = y * sc[None, :] + sh[None, :]
        tl.store(y_ptr + base + px[:, None] * C + c[None, :], (y * tl.sigmoid(y)).to(dt), mask=(px < HW)[:, None])


def gn_silu(x, norm, sc=None, sh=None):
    """x [B, C, H, W] in channels-last memory -> silu(norm(x) [* sc + sh]), same layout. sc, sh: [B, C, 1, 1]."""
    B, C, Hh, Ww = x.shape
    if not x.is_contiguous(memory_format=torch.channels_last):
        raise ValueError("gn_silu wants channels-last memory")
    y = torch.empty_like(x)
    mod = sc is not None
    _gn_silu[(B, norm.num_groups)](x, norm.weight, norm.bias, sc.reshape(B, C).contiguous() if mod else x,
                                   sh.reshape(B, C).contiguous() if mod else x, y, Hh * Ww, C, norm.eps, HAS_MOD=mod,
                                   CG=C // norm.num_groups, PB=64)
    return y
