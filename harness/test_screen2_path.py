"""SCREENS batch 2, S021 PaTH attention (model.path_attn; harness/path.py; experiments/S021_path_attn/notes.txt), the
function itself. CPU, fp64 where forms are compared. Model level (init, budget, optimizer, refusals, RoPE, decode across
chunks) is test_screen2_path_model.py; run level is test_screen2_path_run.py; the generic arm tests (leak, docattn,
mask, decode, attn_diag) cover the arm through testutil.ARMS["path_attn"].
  forms      NAIVE == RECURRENT == CHUNKED in fp64, values and gradients, chunk sizes 1, 3, 5 and 64, lengths that are
             not a multiple of the chunk, beta near 0, near 1 and near 2, and GQA in the decoding step.
  order      a hand-built 3-token case with explicit 2 x 2 matrices: logit(2, 0) = q_2^T H_2 H_1 k_0, never H_1 H_2 or a
             product that includes H_0; the diagonal is q_i . k_i.
  module     Attention.forward on a PaTH arm against a plain reference built from explicit hd x hd matrices (the conv
             by loops, SiLU, the L2 norm per KV head, beta = 2 sigmoid, the scale 1/sqrt(hd)), doc=None and packed.
  conv       conv_doc against plain loops: causal (tap j reads t - j), zero across a document start.
  precision  under bf16 autocast w, beta and the logits stay fp32 and the output is within fp32 rounding of fp64.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import docattn
import path as P
from model import build_model, document_causal_mask
from test_s3_docattn import ROWS
from test_s3_leak import T
from testutil import scramble, tiny

D64 = torch.float64


def inputs(B=2, H=2, T=13, d=8, beta_mid=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, k = (torch.randn(B, H, T, d, generator=g, dtype=D64) for _ in range(2))
    w = F.normalize(torch.randn(B, H, T, d, generator=g, dtype=D64), dim=-1)
    if beta_mid is None:
        beta = 2 * torch.rand(B, H, T, generator=g, dtype=D64)
    else:
        beta = (beta_mid + 0.02 * (torch.rand(B, H, T, generator=g, dtype=D64) - 0.5)).clamp(1e-6, 2 - 1e-6)
    return q, k, w, beta


CASES = [(13, 1), (13, 3), (13, 5), (12, 3), (13, 64), (70, 64), (1, 3)]


@pytest.mark.parametrize("beta_mid", [None, 1e-3, 1.0, 2 - 1e-3], ids=["beta_any", "beta_0", "beta_1", "beta_2"])
@pytest.mark.parametrize("T_,C", CASES, ids=[f"T{t}_C{c}" for t, c in CASES])
def test_three_forms_agree_values(T_, C, beta_mid):
    q, k, w, beta = inputs(T=T_, beta_mid=beta_mid, seed=T_ + C)
    a = P.logits_naive(q, k, w, beta)
    b = P.logits_recurrent(q, k, w, beta)
    c = P.logits_chunked(q, k, w, beta, C)
    fin = torch.isfinite(a)
    assert torch.equal(fin, torch.ones(T_, T_, dtype=torch.bool).tril().expand_as(a))
    assert torch.equal(fin, torch.isfinite(b)) and torch.equal(fin, torch.isfinite(c))
    assert torch.allclose(a[fin], b[fin], atol=1e-12, rtol=1e-10)
    assert torch.allclose(a[fin], c[fin], atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("T_,C", [(13, 3), (9, 4), (8, 64)])
def test_three_forms_agree_gradients(T_, C):
    base = inputs(T=T_, seed=7)
    gw = torch.randn(2, 2, T_, T_, dtype=D64, generator=torch.Generator().manual_seed(8))
    grads = []
    for f in (P.logits_naive, P.logits_recurrent, lambda *x: P.logits_chunked(*x, C)):
        xs = [x.clone().requires_grad_(True) for x in base]
        out = f(*xs)
        (out.masked_fill(~torch.isfinite(out), 0) * gw).sum().backward()
        grads.append([x.grad for x in xs])
    for g in grads[1:]:
        for ga, gb in zip(grads[0], g):
            assert torch.allclose(ga, gb, atol=1e-11, rtol=1e-9)


def test_decoding_step_gqa_and_continuation():
    q, k, w, beta = inputs(B=1, H=2, T=11, seed=3)
    qh = torch.randn(1, 4, 11, 8, dtype=D64, generator=torch.Generator().manual_seed(4))   # 2 query heads per KV head
    want = P.logits_naive(qh, k.repeat_interleave(2, 1), w.repeat_interleave(2, 1), beta.repeat_interleave(2, 1))
    s1, cache = P.recurrent_step(qh[:, :, :4], k[:, :, :4], w[:, :, :4], beta[:, :, :4], None)
    s2, cache = P.recurrent_step(qh[:, :, 4:], k[:, :, 4:], w[:, :, 4:], beta[:, :, 4:], cache)
    assert cache.shape == (1, 2, 11, 8)
    got = torch.cat([F.pad(s1, (0, 7), value=float("-inf")), s2], dim=2)
    fin = torch.isfinite(want)
    assert torch.equal(fin, torch.isfinite(got)) and torch.allclose(got[fin], want[fin], atol=1e-12)


def test_hand_built_three_tokens_fix_the_order():
    def Hm(w, b):
        w = torch.tensor(w, dtype=D64) / math.hypot(*w)
        return torch.eye(2, dtype=D64) - b * torch.outer(w, w), w
    (H0, w0), (H1, w1), (H2, w2) = Hm([1.0, 0.0], 0.7), Hm([1.0, 1.0], 1.5), Hm([0.0, 1.0], 0.4)
    q = torch.tensor([[0.3, -1.2], [1.1, 0.4], [0.5, 2.0]], dtype=D64)
    k = torch.tensor([[1.0, 0.5], [-0.7, 0.9], [0.2, -0.3]], dtype=D64)
    W = torch.stack([w0, w1, w2])
    beta = torch.tensor([0.7, 1.5, 0.4], dtype=D64)
    want = {(0, 0): q[0] @ k[0], (1, 0): q[1] @ H1 @ k[0], (1, 1): q[1] @ k[1],
            (2, 0): q[2] @ H2 @ H1 @ k[0], (2, 1): q[2] @ H2 @ k[1], (2, 2): q[2] @ k[2]}
    assert abs(float(q[2] @ H1 @ H2 @ k[0] - want[(2, 0)])) > 0.1        # the case tells the two orders apart
    assert abs(float(q[2] @ H2 @ H1 @ H0 @ k[0] - want[(2, 0)])) > 0.1   # and a product that includes H_0
    for f in (P.logits_naive, P.logits_recurrent, lambda *x: P.logits_chunked(*x, 2)):
        s = f(q[None, None], k[None, None], W[None, None], beta[None, None])[0, 0]
        for (i, j), v in want.items():
            assert abs(float(s[i, j]) - float(v)) < 1e-12, (i, j)
        assert torch.isinf(s[0, 1]) and torch.isinf(s[0, 2]) and torch.isinf(s[1, 2])


def ref_conv(u, taps, start):
    """Plain loops: out[b, t] = sum_j taps[:, j] u[b, t - j] over taps that stay inside t's document."""
    out = torch.zeros_like(u)
    for b in range(u.size(0)):
        first = 0
        for t in range(u.size(1)):
            first = t if start is not None and bool(start[b, t]) else first
            for j in range(taps.size(1)):
                if t - j >= first:
                    out[b, t] += taps[:, j] * u[b, t - j]
    return out


@pytest.mark.parametrize("packed", [False, True], ids=["doc_none", "packed"])
def test_conv_causal_and_stopped_at_document_starts(packed):
    g = torch.Generator().manual_seed(2)
    u, taps = torch.randn(len(ROWS), T, 6, generator=g, dtype=D64), torch.randn(6, 3, generator=g, dtype=D64)
    start = docattn.doc_starts(torch.tensor(ROWS)) if packed else None
    assert torch.allclose(P.conv_doc(u, taps, start), ref_conv(u, taps, start), atol=1e-12)


def ref_module(att, x, start, allowed):
    """The registered clause with explicit hd x hd matrices in fp64 on the module's fp32 q, k, v (layer 0: no value
    residual); the gate and o_proj back in fp32."""
    B, Tn, _ = x.shape
    Hk, hd, r = att.n_kv_heads, att.head_dim, att.n_rep
    p, xd = att.path, x.double()
    u = xd @ p.path_wd.double().T @ p.path_wu.double().T
    c = ref_conv(u, p.path_conv.double(), start if start is not None else torch.zeros(B, Tn, dtype=torch.bool))
    w = F.silu(c).view(B, Tn, Hk, hd)
    w = w / w.norm(dim=-1, keepdim=True)
    beta = 2 * torch.sigmoid(xd @ p.path_bv.double().T + p.path_bb.double())
    q = att.q_norm(att.q_proj(x).view(B, Tn, att.n_heads, hd)).double()
    k = att.k_norm(att.k_proj(x).view(B, Tn, Hk, hd)).double()
    v = att.v_proj(x).view(B, Tn, Hk, hd).double()
    s = torch.full((B, att.n_heads, Tn, Tn), float("-inf"), dtype=D64)
    eye = torch.eye(hd, dtype=D64)
    for b in range(B):
        for h in range(att.n_heads):
            g = h // r
            for i in range(Tn):
                M = eye.clone()                       # H_i ... H_(j+1), built from the left as j falls
                for j in range(i, -1, -1):
                    if bool(allowed[b if allowed.size(0) > 1 else 0, 0, i, j]):
                        s[b, h, i, j] = q[b, i, h] @ M @ k[b, j, g] / math.sqrt(hd)
                    M = M @ (eye - beta[b, j, g] * torch.outer(w[b, j, g], w[b, j, g]))
    o = (torch.softmax(s, -1) @ v.transpose(1, 2).repeat_interleave(r, 1)).float()
    o = o * (2 * torch.sigmoid(att.attn_gate_proj(x))).transpose(1, 2).unsqueeze(-1)
    return att.o_proj(o.transpose(1, 2).reshape(B, Tn, att.n_heads * hd))


@pytest.mark.parametrize("packed", [False, True], ids=["doc_none", "packed"])
def test_module_against_explicit_matrices(packed):
    torch.manual_seed(0)
    m = scramble(build_model(tiny(path_attn=True, n_heads=4, n_kv_heads=2, head_dim=8)), 3)
    att = m.blocks[0].attn
    Tn = 20
    doc = torch.tensor(ROWS)[:, :Tn] if packed else None
    x = torch.randn(len(ROWS), Tn, 32, generator=torch.Generator().manual_seed(5))
    allowed = document_causal_mask(doc) if packed else torch.ones(Tn, Tn, dtype=torch.bool).tril()[None, None]
    start = docattn.doc_starts(doc) if packed else None
    with torch.no_grad():
        got, _ = att(x, m.rope_cos[:Tn][None, None], m.rope_sin[:Tn][None, None], None,
                     document_causal_mask(doc) if packed else None, None, start)
        want = ref_module(att, x, start, allowed)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-4)


def test_fp32_under_bf16_autocast():
    torch.manual_seed(1)
    m = scramble(build_model(tiny(path_attn=True)), 4)
    att = m.blocks[0].attn
    x = torch.randn(2, 40, 32, generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        q = att.q_norm(att.q_proj(x).view(2, 40, 2, 16)).transpose(1, 2)
        k = att.k_norm(att.k_proj(x).view(2, 40, 1, 16)).transpose(1, 2)
        v = att.v_proj(x).view(2, 40, 1, 16).transpose(1, 2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            w, beta = att.path.w_beta(x)
            p = P.probs(q, k, w, beta, None, 2)
            o = P.attend(q, k, v, w, beta, None, 2)
        rep = lambda t: t.double().repeat_interleave(2, 1)  # noqa: E731
        s = P.logits_naive(q.double(), rep(k), rep(w.transpose(1, 2)), rep(beta.transpose(1, 2))) / 4.0
        ref = torch.softmax(s, -1)
    assert w.dtype == beta.dtype == p.dtype == torch.float32 and o.dtype == torch.bfloat16   # values at autocast's
    assert torch.allclose(p.double(), ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(o.double(), ref @ rep(v), atol=3e-2, rtol=3e-2)
