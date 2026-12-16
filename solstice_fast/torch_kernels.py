"""The kernels of kernels.py written with plain PyTorch ops, same names and signatures.

They are what the Triton kernels are checked against (check.py), and they let the engine run on a CPU for tests.
They are not fast: use them only as a reference.
"""
import torch
import torch.nn.functional as F


def _rms(x, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def rms_affine(x, a, b=None, eps=1e-6, out_dtype=None):
    D = x.shape[-1]
    y = _rms(x, eps) * a.reshape(-1, 1, D)
    if b is not None:
        y = y + b.reshape(-1, 1, D)
    return y.to(out_dtype or x.dtype)


def res_norm(x, g, y, a, b, out_dtype, eps=1e-6):
    D = x.shape[-1]
    xn = x + (g.reshape(1) if g.numel() == 1 else g.reshape(-1, 1, D)) * y
    return xn, rms_affine(xn, a, b, eps, out_dtype)


def self_attn(qkv, sa, rope):
    B, N, _ = qkv.shape
    q, k, v = qkv.view(B, N, 3, sa.heads, sa.hd).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = rope(sa.q_norm(q), sa.k_norm(k))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, -1)


def attn(q, k, v, mask=None, q_weight=None, eps=1e-6):
    B, H, T, hd = k.shape
    if q_weight is not None:
        q = _rms(q.view(B, -1, H, hd).transpose(1, 2), eps) * q_weight
    am = None if mask is None else mask.bool()[:, None, None, :]
    a = F.scaled_dot_product_attention(q.to(k.dtype), k, v, attn_mask=am)
    return a.transpose(1, 2).reshape(B, -1, H * hd)


def swiglu(h):
    h1, h2 = h.chunk(2, -1)
    return F.silu(h1) * h2


def gn_silu(x, norm, sc=None, sh=None):
    y = norm(x)
    if sc is not None:
        y = y * sc + sh
    return F.silu(y).to(x.dtype)
