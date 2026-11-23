"""S015 meta tokens in attn_diag.py: SINK and META (SCREENS2 B6). CPU, tiny, scrambled weights.

Added 2026-10-12 for the batch 2 verify step's finding D1: the two readings had no test, and three mutants
(mutants_batch2.py group b2_diag: SINK read on meta key 0, META over every real query, META not carried across
batches) survived the batch 2 test files.

Reference, independent of the meta code in attn_diag: the literal form (as test_screen2_semantics2.meta_reference).
A BASE-shape model with the arm's weights runs [M meta embeddings, the document] as one plain causal sequence, so
at query M + t its probabilities on keys 0..M-1 are the meta keys and key M is the document's first token. Those are
read with attn_diag.rebuild on the plain model (the path whose output check every testutil arm passes in
test_attn_diag.py), and the rebuilt output is checked against the module's own output here as well. Rows are longer
than SINK_FROM (64), so queries before it exist and must be left out; one row is shorter than SINK_FROM and must add
no query.
"""
from __future__ import annotations

import pytest
import torch

import attn_diag as D
from blocks import Attention
from model import build_model
from test_screen2_semantics import G, arm
from testutil import tiny

M, SEQ = 5, 128
LENS = (128, 90, 40, 65)


def rows() -> list[list[int]]:
    return [torch.randint(8, 97, (n,), generator=G(n)).tolist() for n in LENS]


@torch.no_grad()
def literal_probs(m, ids: list[int]) -> list[torch.Tensor]:
    """Per layer, (H, M + L, M + L) attention probabilities of the literal [meta, document] sequence."""
    ref = build_model(tiny(seq_len=m.cfg.seq_len + M))
    ref.load_state_dict({k: v for k, v in m.state_dict().items() if k != "meta_tok"})
    probs, hold, hs = [], {}, []
    hs.append(ref.tok_emb.register_forward_hook(lambda mod, i, o: torch.cat([m.meta_tok[None], o[:, M:]], dim=1)))

    def pre(mod, a, kw):
        hold.clear()
        hold.update({**dict(zip(D.ARGS, a)), **kw})

    def post(mod, a, kw, out):
        y, p, _ = D.rebuild(mod, dict(hold))
        assert float((y - out[0]).abs().max()) <= 1e-5 * max(1.0, float(out[0].abs().max()))
        probs.append(p[0])

    for mod in ref.modules():
        if isinstance(mod, Attention):
            hs.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
            hs.append(mod.register_forward_hook(post, with_kwargs=True))
    try:
        ref(torch.tensor([[0] * M + ids]))
    finally:
        for h in hs:
            h.remove()
    return probs


def literal_reading(m, rs: list[list[int]], q_from: int = D.SINK_FROM) -> dict:
    """Means over every document query t >= q_from: SINK (key M), META (keys 0..M-1), and key 0 (a meta key)."""
    L = m.cfg.depth
    acc = {k: [torch.zeros(m.cfg.n_heads, dtype=torch.float64) for _ in range(L)] for k in ("sink", "meta", "key0")}
    n = 0
    for ids in rs:
        if len(ids) <= q_from:
            continue
        ps = literal_probs(m, ids)
        assert len(ps) == L
        for l, p in enumerate(ps):
            q = p[:, M + q_from:M + len(ids)].double()
            acc["sink"][l] += q[..., M].sum(-1)
            acc["meta"][l] += q[..., :M].sum(-1).sum(-1)
            acc["key0"][l] += q[..., 0].sum(-1)
        n += len(ids) - q_from
    return {**{k: [(x / n).tolist() for x in v] for k, v in acc.items()}, "n": n}


def close(a, b, tol=1e-5) -> bool:
    return all(abs(x - y) <= tol for la, lb in zip(a, b) for x, y in zip(la, lb)) and len(a) == len(b)


def gap(a, b) -> float:
    return max(abs(x - y) for la, lb in zip(a, b) for x, y in zip(la, lb))


@pytest.mark.parametrize("batch_tokens", [64, 4096])    # one row per forward; every row in one padded batch
def test_meta_sink_and_meta_mass_equal_the_literal_reading(batch_tokens):
    m = arm(seed=11, meta_tokens=M, seq_len=SEQ)
    rs = rows()
    want = literal_reading(m, rs)
    assert want["n"] == sum(max(0, n - D.SINK_FROM) for n in LENS) == 91
    r = D.read(m, rs, "cpu", pad_id=0, batch_tokens=batch_tokens)
    assert r["check_ok"] and r["layers"] == m.cfg.depth
    assert r["sink_queries"] == [want["n"]] * m.cfg.depth
    assert close(r["sink"], want["sink"]), (r["sink"], want["sink"])
    assert close(r["meta_mass"], want["meta"]), (r["meta_mass"], want["meta"])
    assert all(0.0 < s + mm <= 1.0 + 1e-6 for ls, lm in zip(r["sink"], r["meta_mass"]) for s, mm in zip(ls, lm))


def test_the_fixture_tells_the_wrong_readings_apart():
    """Non-vacuity: each mutant's reading differs from the right one by far more than the tolerance."""
    m = arm(seed=11, meta_tokens=M, seq_len=SEQ)
    rs = rows()
    want, every_query = literal_reading(m, rs), literal_reading(m, rs, q_from=0)
    assert gap(want["sink"], want["key0"]) > 1e-3                 # SINK read on meta key 0
    meta_all = [[x * every_query["n"] / want["n"] for x in layer] for layer in every_query["meta"]]
    assert gap(want["meta"], meta_all) > 1e-3                      # META summed over every query
    # META from the last forward only: read() runs the rows longest first, so with one row per forward the last
    # is the 40-token row, which has no query at or past SINK_FROM: that reading is 0 everywhere
    assert sorted(LENS)[0] <= D.SINK_FROM and min(x for layer in want["meta"] for x in layer) > 1e-3


def test_no_meta_mass_without_meta_tokens():
    m = arm(seed=11, seq_len=SEQ)
    r = D.read(m, rows(), "cpu", pad_id=0)
    assert r["check_ok"] and "meta_mass" not in r and r["sink_queries"] == [91] * m.cfg.depth
