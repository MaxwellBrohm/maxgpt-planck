"""S021 PaTH, the 2026-11-29 speed-up (SCREENS2.txt BATCH 2 KIT FIXES, E): path.py's chunked logits, probabilities,
attention and every input gradient are BITWISE equal to the 11-21 implementation, kept here verbatim as the reference
(V1). Its two costs the profile found are gone: the advanced-index write of each block diagonal (whose backward cloned
the whole T x T gradient once per diagonal, 32 times at T 2048) and the scan's cat.
  logits    V1 == now, fp32 and fp64, T below, at and past a chunk, padded, many chunks
  attend    output and the gradients of q, k, v, w, beta equal, recompute on and off, GQA, a head_dim whose sqrt is a
            power of two (the scale moved onto q, exactly) and one whose sqrt is not (the scale on the logits, as V1)
  model     a PaTH model's loss and every parameter gradient equal with path.probs swapped for V1's
  graph     the logits' autograd graph has no CopySlices, IndexPut or Cat node
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import path as P
from model import build_model
from test_s3_docattn import ROWS, make_batches
from testutil import scramble, tiny


def logits_v1(q, k, w, beta, chunk: int = 64):
    """path.logits_chunked as committed on 2026-11-21 (268a5ba), verbatim."""
    B, H, T, d = q.shape
    C = chunk
    n = (T + C - 1) // C
    pad = n * C - T
    if pad:
        q, k, w = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, w))
        beta = F.pad(beta, (0, pad))
    Q, K, W = (x.view(B, H, n, C, d) for x in (q, k, w))
    bt = beta.view(B, H, n, C)
    eye = torch.eye(C, dtype=q.dtype, device=q.device)
    low = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    slow = low.tril(-1)
    L = (bt[..., :, None] * (W @ W.transpose(-1, -2))).masked_fill(~slow, 0.0)
    Tm = torch.linalg.solve_triangular(eye + L, torch.diag_embed(bt), upper=False)
    QW = (Q @ W.transpose(-1, -2)).masked_fill(~low, 0.0)
    WK = (W @ K.transpose(-1, -2)).masked_fill(~slow, 0.0)
    local = (Q @ K.transpose(-1, -2)) - QW @ Tm @ WK
    Qs = Q - QW @ Tm @ W
    Ke = K - (Tm @ WK).transpose(-1, -2) @ W
    TW = Tm @ W
    out = torch.full((B, H, n, C, n, C), float("-inf"), dtype=q.dtype, device=q.device)
    idx = torch.arange(n, device=q.device)
    out[:, :, idx, :, idx, :] = local.masked_fill(~low, float("-inf")).permute(2, 0, 1, 3, 4)
    cur = Qs
    for off in range(1, n):
        qi, kj = idx[off:], idx[:n - off]
        blk = cur[:, :, off:] @ Ke[:, :, :n - off].transpose(-1, -2)
        out[:, :, qi, :, kj, :] = blk.permute(2, 0, 1, 3, 4)
        cur = torch.cat([cur[:, :, :off], cur[:, :, off:] - (cur[:, :, off:] @ W[:, :, :n - off].transpose(-1, -2))
                         @ TW[:, :, :n - off]], dim=2)
    return out.view(B, H, n * C, n * C)[:, :, :T, :T]


def probs_v1(q, k, w, beta, allowed, n_rep: int, chunk: int | None = None):
    """path.probs as committed on 2026-11-21, verbatim but for logits_v1."""
    hd = q.size(-1)
    wt, bt = w.transpose(1, 2), beta.transpose(1, 2)
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=1)
        wt, bt = wt.repeat_interleave(n_rep, dim=1), bt.repeat_interleave(n_rep, dim=1)
    with torch.autocast(q.device.type, enabled=False):
        args = (q.float(), k.float(), wt, bt)
        s = logits_v1(*args, chunk or P.CHUNK)
        s = s / math.sqrt(hd)
        if allowed is not None:
            s = s.masked_fill(~allowed, float("-inf"))
        return torch.softmax(s, dim=-1)


def draw(B, H, rep, T, d, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H * rep, T, d, generator=g, dtype=dtype)
    k, v = (torch.randn(B, H, T, d, generator=g, dtype=dtype) for _ in range(2))
    w = F.normalize(torch.randn(B, T, H, d, generator=g, dtype=dtype), dim=-1)
    beta = 2 * torch.rand(B, T, H, generator=g, dtype=dtype)
    doc = torch.cumsum((torch.rand(B, T, generator=g) < 4 / T).long(), 1)
    allowed = ((doc[:, :, None] == doc[:, None, :]) & torch.ones(T, T, dtype=torch.bool).tril())[:, None]
    return q, k, v, w, beta, allowed


def same(a, b):     # bitwise, -inf included (torch.equal treats equal infinities as equal)
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


@pytest.mark.parametrize("T,C", [(5, 64), (64, 64), (130, 64), (300, 64), (40, 7), (2048, 64)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_logits_bitwise_v1(T, C, dtype):
    if T == 2048 and dtype == torch.float64:
        pytest.skip("one 5M-length case is enough")
    q, k, _, w, beta, _ = draw(1 if T == 2048 else 2, 3, 1, T, 16, T + C, dtype)
    wt, bt = w.transpose(1, 2), beta.transpose(1, 2)
    assert same(P.logits_chunked(q, k, wt, bt, C), logits_v1(q, k, wt, bt, C))


ATTEND = [(2, 3, 1, 300, 64, 64), (1, 2, 2, 257, 16, 64), (2, 1, 1, 40, 8, 7), (1, 3, 1, 128, 64, 64), (1, 1, 1, 5, 4, 64)]


@pytest.mark.parametrize("B,H,rep,T,d,C", ATTEND)
@pytest.mark.parametrize("recompute", [True, False])
def test_attend_and_gradients_bitwise_v1(B, H, rep, T, d, C, recompute, monkeypatch):
    q, k, v, w, beta, allowed = draw(B, H, rep, T, d, 10 * T + d)
    monkeypatch.setattr(P, "RECOMPUTE", recompute)
    got = []
    for fn in (P.probs, probs_v1):
        monkeypatch.setattr(P, "probs", fn)
        ins = [x.clone().requires_grad_() for x in (q, k, v, w, beta)]
        o = P.attend(*ins, allowed, rep, C)
        (o * torch.linspace(-1, 1, o.numel()).view_as(o)).sum().backward()
        got.append([o.detach()] + [x.grad for x in ins])
    assert all(same(a, b) for a, b in zip(*got))
    assert (math.sqrt(d) == 2 ** round(math.log2(math.sqrt(d)))) == (d in (4, 16, 64))   # both scale branches run


def test_model_loss_and_gradients_bitwise_v1(monkeypatch):
    got = []
    for fn in (P.probs, probs_v1):
        monkeypatch.setattr(P, "probs", fn)
        torch.manual_seed(0)
        m = scramble(build_model(tiny(path_attn=True, head_dim=64, n_heads=2, n_kv_heads=1)), 0)
        m.doc_attn = "mask"
        idx, tgt, doc = make_batches(ROWS, m.cfg.vocab_size, "cpu")[0]
        _, loss = m(idx, tgt, doc)
        loss.backward()
        got.append([loss.detach()] + [p.grad for p in m.parameters()])
    assert all(same(a, b) for a, b in zip(*got)) and len(got[0]) > 10


def test_logits_graph_has_no_whole_tensor_writes():
    q, k, _, w, beta, _ = draw(1, 2, 1, 300, 16, 3)
    ins = [x.requires_grad_() for x in (q, k, w.transpose(1, 2), beta.transpose(1, 2))]
    out = P.logits_chunked(*ins, 64)
    seen, todo = set(), [out.grad_fn]
    while todo:
        f = todo.pop()
        if f is None or f in seen:
            continue
        seen.add(f)
        todo += [g for g, _ in f.next_functions]
    names = {type(f).__name__ for f in seen}
    assert "DiagonalsBackward" in names
    assert not names & {"CopySlices", "IndexPutBackward0", "CatBackward0"}, names
