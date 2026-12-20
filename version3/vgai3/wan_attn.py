"""Memory-safe attention for Wan2.1 on small GPUs (free Colab T4, 15 GB).

Why: Wan's own `flash_attention` needs the `flash_attn` package (not installable on a T4 in Colab) and simply asserts without it.
The plain PyTorch fallback builds the full (heads x tokens x tokens) score matrix. For a 5 s 480p clip that is
~32 000 tokens -> 12 heads x 32 000 x 32 000 x 2 bytes = 25 GB, which is the out-of-memory error. This replacement computes the
same attention exactly, but a block of queries at a time, so peak memory is a fixed small budget (default ~0.6 GB).
Result is mathematically identical (softmax is per query row), only the order of computation differs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_STATE = {"budget": 600_000_000, "calls": 0}


def set_budget(nbytes: int):
    """Bytes of temporary score-matrix memory allowed per attention call (smaller = less memory, slightly slower)."""
    _STATE["budget"] = int(max(50_000_000, nbytes))


def get_budget() -> int:
    return _STATE["budget"]


def _compute_dtype(q, dtype):
    try:
        if torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype() if hasattr(torch, "get_autocast_gpu_dtype") else torch.get_autocast_dtype("cuda")
    except Exception:  # noqa: BLE001
        pass
    return q.dtype if q.dtype in (torch.float16, torch.bfloat16) else dtype


def chunked_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None, q_scale=None, causal=False,
                      window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16, version=None, fa_version=None):
    """Drop-in for wan.modules.attention.flash_attention. q [B,Lq,N,C], k/v [B,Lk,N,C] -> [B,Lq,N,C] in q's dtype."""
    if causal or tuple(window_size) != (-1, -1):
        raise NotImplementedError("causal / windowed attention is not used by Wan2.1 T2V/VACE")
    b, lq, n, _ = q.shape
    out_dtype = q.dtype
    cd = _compute_dtype(q, dtype)
    if q_scale is not None:
        q = q * q_scale
    out = q.new_zeros((b, lq, n, v.shape[-1]), dtype=cd)
    for i in range(b):
        lq_i = int(q_lens[i]) if q_lens is not None else lq
        lk_i = int(k_lens[i]) if k_lens is not None else k.shape[1]
        qi = q[i, :lq_i].transpose(0, 1).to(cd)          # N, Lq, C
        ki = k[i, :lk_i].transpose(0, 1).to(cd)
        vi = v[i, :lk_i].transpose(0, 1).to(cd)
        row_bytes = n * max(lk_i, 1) * 2 * 3             # scores + softmax + temp, 2 bytes each (conservative)
        step = max(64, min(lq_i, _STATE["budget"] // row_bytes))
        for s in range(0, lq_i, step):
            o = F.scaled_dot_product_attention(qi[:, s:s + step], ki, vi, dropout_p=dropout_p if dropout_p else 0.0, scale=softmax_scale)
            out[i, s:s + step] = o.transpose(0, 1)
    _STATE["calls"] += 1
    return out.to(out_dtype)


def install(wan_modules_attention=None):
    """Replace Wan's attention functions everywhere they were imported. Call after `import wan`."""
    import sys
    import wan.modules.attention as A
    import wan.modules.model as M
    A.flash_attention = chunked_attention
    A.attention = chunked_attention
    M.flash_attention = chunked_attention
    sys.modules["wan.modules"].flash_attention = chunked_attention
    for name in ("wan.modules.clip", "wan.modules.vace_model"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "flash_attention"):
            mod.flash_attention = chunked_attention
    return chunked_attention
