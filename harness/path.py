"""S021 PaTH attention (experiments/S021_path_attn/notes.txt; arXiv 2505.16381; the authors' released layer,
fla/layers/path_attn.py, read for the REGISTERED CHECKS on 2026-10-19). Built only when config path_attn is on.

  PaTH       per attention module: w_t = L2Norm_h(SiLU(DWConv3(U_w D_w a_t))) (D_w d -> 32, U_w 32 -> kv width, a
             depthwise causal conv of kernel 3 whose taps read zero across a document start, no bias), beta_t =
             2 sigmoid(v . a_t + b) per KV head, both fp32; H_t = I - beta_t w_t w_t^T per KV head. Parameters are bare
             tensors (never nn.Linear), drawn by PlanckLM.reset_parameters after every other draw.
  logits     logit(i, j) = q_i^T H_i H_(i-1) ... H_(j+1) k_j for j <= i (the empty product at j = i), fp32. Three forms
             of the same function, tested against each other:
               naive      the explicit product per (i, j) (tests only)
               recurrent  one token at a time, every cached key updated in place by the new token's H, then the
                          new key cached untransformed (the released decoding step; recurrent_step is KVDecoder's)
               chunked    training: per chunk of C positions the compact form H_b ... H_a = I - W^T T W with
                          T = (I + strictLower(D W W^T))^-1 D; within a chunk the masked form of it; across chunks
                          queries moved to their chunk's start, keys to their chunk's end, and a right-to-left scan
                          moving every query block across one whole key chunk per step (vectorised over chunks).
                          2026-11-29 (SCREENS2 BATCH 2 KIT FIXES, E; the same arithmetic, bitwise equal to the 11-21
                          form on the CPU, test_screen2_path_speed.py; on CUDA that test is the 5070 kit's step C,
                          not yet run there): each step's blocks are one block diagonal, assembled once
                          by Diagonals (no advanced-index write and none of its whole-tensor clones in backward); the
                          scan carries only the query blocks still moving (no cat); 1/sqrt(head_dim) is applied to q
                          when it is a power of two (exact: 8 at head_dim 64), not to the T x T logits.
             Documents are contiguous in a row, so a same-document product never crosses another document; the
             caller's mask removes cross-document logits.
  attend     the chunked logits scaled by 1/sqrt(head_dim), masked, softmax in fp32 (probs), values at their dtype;
             GQA by repeat; all of it under torch.utils.checkpoint while grad is on (recomputed in backward; RECOMPUTE
             False only in tests).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

RANK, KERNEL, CHUNK = 32, 3, 64
RECOMPUTE = True     # attend under activation checkpointing (tests compare it off, bitwise)


class PaTH(nn.Module):
    def __init__(self, d: int, n_kv: int, hd: int):
        super().__init__()
        self.n_kv, self.hd = n_kv, hd
        self.path_wd = nn.Parameter(torch.empty(RANK, d))            # D_w (out, in), as nn.Linear's weight
        self.path_wu = nn.Parameter(torch.empty(n_kv * hd, RANK))    # U_w
        self.path_conv = nn.Parameter(torch.empty(n_kv * hd, KERNEL))  # depthwise taps; [:, j] reads t - j
        self.path_bv = nn.Parameter(torch.empty(n_kv, d))             # v
        self.path_bb = nn.Parameter(torch.zeros(n_kv))                # b

    @torch.no_grad()
    def draw(self, std: float) -> None:
        """The released model's _init_weights: every weight normal(0, std), the bias zero (called last)."""
        for p in (self.path_wd, self.path_wu, self.path_conv, self.path_bv):
            nn.init.normal_(p, mean=0.0, std=std)
        self.path_bb.zero_()

    def w_beta(self, a: torch.Tensor, starts: torch.Tensor | None = None):
        """a (B, T, d) -> w (B, T, Hkv, hd) fp32 unit rows, beta (B, T, Hkv) fp32 in (0, 2). starts (B, T) bool: a
        document starts there (the conv's taps read zero across it); None: the row is one document."""
        with torch.autocast(a.device.type, enabled=False):
            return self.finish(conv_doc(self.proj(a), self.path_conv.float(), starts), a)

    def proj(self, a: torch.Tensor) -> torch.Tensor:
        """The conv's input U_w D_w a, fp32 (B, T, kv) (KVDecoder keeps its last KERNEL - 1 rows)."""
        with torch.autocast(a.device.type, enabled=False):
            return F.linear(F.linear(a.float(), self.path_wd.float()), self.path_wu.float())

    def finish(self, c: torch.Tensor, a: torch.Tensor):
        """c the conv's output (B, T, kv) -> w = L2Norm_h(SiLU(c)); beta from a. fp32."""
        with torch.autocast(a.device.type, enabled=False):
            B, T, _ = c.shape
            w = F.normalize(F.silu(c).view(B, T, self.n_kv, self.hd), dim=-1)
            beta = 2.0 * torch.sigmoid(F.linear(a.float(), self.path_bv.float(), self.path_bb.float()))
        return w, beta


def conv_doc(u: torch.Tensor, taps: torch.Tensor, starts: torch.Tensor | None) -> torch.Tensor:
    """Depthwise causal conv: out[t] = sum_j taps[:, j] u[t - j], a tap reading zero before t's document start."""
    K, T = taps.size(1), u.size(1)
    pos = None
    if starts is not None:
        ar = torch.arange(T, device=u.device).expand_as(starts)
        first = torch.where(starts, ar, torch.zeros_like(ar)).cummax(dim=1).values
        pos = ar - first                                                               # in-document position
    up = F.pad(u, (0, 0, K - 1, 0))
    out = u * taps[:, 0]
    for j in range(1, K):
        s = up[:, K - 1 - j:K - 1 - j + T]
        if pos is not None:
            s = s.masked_fill((pos < j)[..., None], 0.0)
        out = out + s * taps[:, j]
    return out


def householder(x: torch.Tensor, w: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """H x = x - beta (w . x) w over the last axis."""
    return x - beta[..., None] * (w * x).sum(-1, keepdim=True) * w


def logits_naive(q, k, w, beta):
    """Tests: q, k, w (B, H, T, d), beta (B, H, T); the explicit product per (i, j); -inf above the diagonal."""
    B, H, T, _ = q.shape
    out = torch.full((B, H, T, T), float("-inf"), dtype=q.dtype, device=q.device)
    for j in range(T):
        x = k[:, :, j]
        for i in range(j, T):
            if i > j:
                x = householder(x, w[:, :, i], beta[:, :, i])                       # H_i ... H_(j+1) k_j
            out[:, :, i, j] = (q[:, :, i] * x).sum(-1)
    return out


def logits_recurrent(q, k, w, beta):
    """Tests: the decoding order over a whole sequence from an empty cache; -inf above the diagonal."""
    return recurrent_step(q, k, w, beta, None)[0]


def recurrent_step(q, k, w, beta, cache):
    """KV decoding. q (B, Hq, T, d) with Hq a multiple of H; k, w (B, H, T, d), beta (B, H, T); cache (B, H, n, d):
    the n earlier keys, each already moved by every H up to the token before q's first (None: empty). For each new
    token t in order: every cached key is updated by H_t, then k_t joins the cache untransformed, and q_t reads all
    n + t + 1 keys (query head h reads KV head h // (Hq / H), as repeat_kv). -> (logits (B, Hq, T, n + T), -inf after
    each query's own key; the cache after the last new token)."""
    B, Hq, T, d = q.shape
    H = k.size(1)
    n = 0 if cache is None else cache.size(2)
    out = torch.full((B, Hq, T, n + T), float("-inf"), dtype=q.dtype, device=q.device)
    cache = k[:, :, :0] if cache is None else cache
    qg = q.view(B, H, Hq // H, T, d)
    for t in range(T):
        cache = householder(cache, w[:, :, t:t + 1], beta[:, :, t:t + 1])
        cache = torch.cat([cache, k[:, :, t:t + 1]], dim=2)
        out[:, :, t, :n + t + 1] = (qg[:, :, :, t] @ cache.transpose(-1, -2)).reshape(B, Hq, n + t + 1)
    return out, cache


def logits_chunked(q, k, w, beta, chunk: int = CHUNK):
    """q, k, w (B, H, T, d) fp32, beta (B, H, T) fp32 -> fp32 logits (B, H, T, T), -inf above the diagonal."""
    B, H, T, d = q.shape
    C = chunk
    n = (T + C - 1) // C
    pad = n * C - T
    if pad:     # padded positions: w 0 and beta 0 (H = I), queries and keys 0; cut off at the end
        q, k, w = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, w))
        beta = F.pad(beta, (0, pad))
    Q, K, W = (x.view(B, H, n, C, d) for x in (q, k, w))
    bt = beta.view(B, H, n, C)
    eye = torch.eye(C, dtype=q.dtype, device=q.device)
    low = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    slow = low.tril(-1)
    L = (bt[..., :, None] * (W @ W.transpose(-1, -2))).masked_fill(~slow, 0.0)
    Tm = torch.linalg.solve_triangular(eye + L, torch.diag_embed(bt), upper=False)      # (B, H, n, C, C)
    QW = (Q @ W.transpose(-1, -2)).masked_fill(~low, 0.0)                               # s <= i
    WK = (W @ K.transpose(-1, -2)).masked_fill(~slow, 0.0)                              # s' > j
    local = (Q @ K.transpose(-1, -2)) - QW @ Tm @ WK                                    # (B, H, n, C, C)
    Qs = Q - QW @ Tm @ W                                                                # queries at chunk start
    Ke = K - (Tm @ WK).transpose(-1, -2) @ W                                            # keys at chunk end
    TW = Tm @ W
    diags = [local.masked_fill(~low, float("-inf"))]                # diagonal 0: block (a, a) for every chunk a
    cur = Qs[:, :, 1:]       # query blocks a >= off, already moved across key chunks a - 1 ... a - off + 1
    for off in range(1, n):                                        # key chunk ci - off for every query chunk ci >= off
        diags.append(cur @ Ke[:, :, :n - off].transpose(-1, -2))                        # (B, H, n - off, C, C)
        if off < n - 1:      # across the whole key chunk ci - off; block a = off has its last key chunk now
            cur = (cur - (cur @ W[:, :, :n - off].transpose(-1, -2)) @ TW[:, :, :n - off])[:, :, 1:]
    return Diagonals.apply(*diags).view(B, H, n * C, n * C)[:, :, :T, :T]


class Diagonals(torch.autograd.Function):
    """diags[o] (B, H, n - o, C, C), block (a, a - o) for a = o ... n - 1 -> (B, H, n, C, n, C) with -inf above the
    block diagonal. Each diagonal is written through a strided view; backward hands each diagonal its own view of the
    gradient, with none of the whole-tensor clones autograd's in-place writes cost (32 of them per call at T 2048)."""

    @staticmethod
    def forward(ctx, *diags):
        B, H, n, C, _ = diags[0].shape
        ctx.n = n
        out = torch.full((B, H, n, C, n, C), float("-inf"), dtype=diags[0].dtype, device=diags[0].device)
        for o, dg in enumerate(diags):
            torch.diagonal(out, -o, 2, 4).copy_(dg.permute(0, 1, 3, 4, 2))
        return out

    @staticmethod
    def backward(ctx, g):
        return tuple(torch.diagonal(g, -o, 2, 4).permute(0, 1, 4, 2, 3) for o in range(ctx.n))


def attend(q, k, v, w, beta, allowed, n_rep: int, chunk: int | None = None):
    """q (B, Hq, T, d), k, v (B, Hkv, T, d), w (B, T, Hkv, d), beta (B, T, Hkv); allowed bool (B|1, 1, T, T) or None
    (plain causal). PaTH replaces RoPE: q and k come in after QK-norm, unrotated. -> (B, Hq, T, d) at v's dtype. While
    grad is on, the whole attention (logits, softmax, values) runs under activation checkpointing, so only one layer's
    T x T tensors are live at a time (S021's ENGINE); the recompute gives bitwise equal gradients (a test)."""
    C = chunk or CHUNK                     # read at call time (tests set CHUNK small to cross chunks in a model)

    def fn(q, k, v, w, beta, allowed):
        p = probs(q, k, w, beta, allowed, n_rep, C)
        return torch.matmul(p.to(v.dtype), v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v)

    if torch.is_grad_enabled() and RECOMPUTE:
        return checkpoint(fn, q, k, v, w, beta, allowed, use_reentrant=False)
    return fn(q, k, v, w, beta, allowed)


def probs(q, k, w, beta, allowed, n_rep: int, chunk: int | None = None):
    """attend's attention probabilities, fp32 (B, Hq, T, T): every product, the scale, the mask and the softmax with
    autocast off."""
    hd = q.size(-1)
    wt, bt = w.transpose(1, 2), beta.transpose(1, 2)                                   # (B, Hkv, T, d), (B, Hkv, T)
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=1)
        wt, bt = wt.repeat_interleave(n_rep, dim=1), bt.repeat_interleave(n_rep, dim=1)
    with torch.autocast(q.device.type, enabled=False):
        r = math.sqrt(hd)
        if r == 2.0 ** round(math.log2(r)):   # a power of two (head_dim 64: 8): the scale moves onto q, exactly
            s = logits_chunked(q.float() / r, k.float(), wt, bt, chunk or CHUNK)
        else:
            s = logits_chunked(q.float(), k.float(), wt, bt, chunk or CHUNK) / r
        if allowed is not None:
            s = s.masked_fill(~allowed, float("-inf"))
        return torch.softmax(s, dim=-1)
