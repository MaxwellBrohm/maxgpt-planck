"""SCREENS batch 2 model flags against plain references written from each notes.txt and paper (CPU, tiny, scrambled
weights so no flag sits at an identity init). arch2.py's code is never the reference for itself.
  S010 relu2      the MLP is down(relu(up x)^2) (relu, then square)
  S011 multipliers  every block matrix acts as W_bar = r[:, None] * W * c[None, :]: the arm equals a BASE-shape
                  model whose weights are the merged W_bar
  S013 dwa        DenseFormer: X_0 the embedding, X_(i+1) = block_i(Y_i), Y_(i+1) = sum_j alpha_ij X_j, norm(Y_L)
       hc4        DHC equations with plain loops over streams, per position; output norm(mean of the rows)
  S014 role       segment ids against a plain loop; the model equals BASE with S[seg] added to the embedding
  S015, S016      test_screen2_semantics2.py (split for the file size), with S014's decoder and bpb.py's path
"""
from __future__ import annotations


import pytest
import torch

import arch2
from blocks import norm_scale_for
from model import build_model
from testutil import scramble, tiny

G = lambda s: torch.Generator().manual_seed(s)  # noqa: E731


def arm(seed=0, **kw):
    return scramble(build_model(tiny(**kw)), seed)


def test_relu2_mlp_reference():
    m = arm(mlp_act="relu2", mlp_hidden=96)
    x = torch.randn(2, 9, 32, generator=G(1))
    mlp = m.blocks[0].mlp
    h = x @ mlp.up_proj.weight.T
    ref = torch.where(h > 0, h, torch.zeros_like(h)) ** 2 @ mlp.down_proj.weight.T
    torch.testing.assert_close(mlp(x), ref, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(mlp(x), (h ** 2) @ mlp.down_proj.weight.T)        # the relu matters on this input


@pytest.mark.parametrize("extra", [{}, {"qk_share": 2}, {"kv_tie": True}])
def test_multipliers_equal_merged_weights(extra):
    m = arm(multipliers=True, **extra)
    merged = build_model(tiny(**extra))
    sd = {}
    for n, p in m.state_dict().items():
        if ".mult_" in n:
            continue
        stem = n[:-len(".weight")] if n.endswith(".weight") else None
        r, c = m.state_dict().get(f"{stem}.mult_r"), m.state_dict().get(f"{stem}.mult_c")
        sd[n] = p if r is None else r[:, None] * p * c[None, :]
    merged.load_state_dict(sd)
    idx = torch.randint(0, 97, (2, 20), generator=G(2))
    doc = torch.tensor([[0] * 7 + [1] * 13, [5] * 20])
    with torch.no_grad():
        for d in (None, doc):
            torch.testing.assert_close(m(idx, doc=d)[0], merged(idx, doc=d)[0], atol=2e-5, rtol=1e-4)


def plain_block(blk, x, cos, sin, v1, s):
    a, v_loc = blk.attn(blk.attn_norm(x) * s, cos, sin, v1)
    x = x + a
    return x + blk.mlp(blk.mlp_norm(x) * s), v_loc


def test_dwa_reference():
    m = arm(dwa=True)
    idx = torch.randint(0, 97, (2, 16), generator=G(3))
    cos, sin = m.rope_cos[:16][None, None], m.rope_sin[:16][None, None]
    X = [m.tok_emb(idx)]
    y = X[0]
    v1 = None
    with torch.no_grad():
        for i, u in enumerate(m.sched):
            xo, v_loc = plain_block(m.blocks[u], y, cos, sin, v1, norm_scale_for(m.cfg, i))
            X.append(xo)
            a = m.dwa_alpha[i]
            assert a.numel() == i + 2
            y = sum(a[j] * X[j] for j in range(i + 2))
            if i == 0:
                v1 = v_loc
        ref = m.lm_head(m.norm(y))
        torch.testing.assert_close(m(idx)[0], ref, atol=2e-5, rtol=1e-4)


def hc_ref(hc, H, sub):
    """One DHC with plain loops over streams j, i (Zhu et al. eqs; rms is parameter-free)."""
    n = H.size(-2)
    Hn = H / torch.sqrt(H.pow(2).mean(-1, keepdim=True) + 1e-5)
    am = [hc.hc_sa * torch.tanh(Hn[..., j, :] @ hc.hc_wm) + hc.hc_am[j] for j in range(n)]
    h_in = sum(am[j][..., None] * H[..., j, :] for j in range(n))
    out = sub(h_in)
    rows = []
    for i in range(n):
        b = hc.hc_sb * torch.tanh(Hn[..., i, :] @ hc.hc_wb) + hc.hc_b[i]
        r = b[..., None] * out
        for j in range(n):
            ar = hc.hc_sa * torch.tanh(Hn[..., j, :] @ hc.hc_wr[:, i]) + hc.hc_ar[j, i]
            r = r + ar[..., None] * H[..., j, :]
        rows.append(r)
    return torch.stack(rows, dim=-2)


def test_hc_reference():
    m = arm(hyper_connections=4)
    idx = torch.randint(0, 97, (2, 16), generator=G(4))
    cos, sin = m.rope_cos[:16][None, None], m.rope_sin[:16][None, None]
    with torch.no_grad():
        x = m.tok_emb(idx)
        H = torch.stack([x] * 4, dim=-2)
        v1, keep = None, {}
        for i, u in enumerate(m.sched):
            blk, s = m.blocks[u], norm_scale_for(m.cfg, i)

            def att(h, blk=blk, s=s, v1=v1):
                a, keep["v"] = blk.attn(blk.attn_norm(h) * s, cos, sin, v1)
                return a
            H = hc_ref(blk.hc_attn, H, att)
            H = hc_ref(blk.hc_mlp, H, lambda h, blk=blk, s=s: blk.mlp(blk.mlp_norm(h) * s))
            if i == 0:
                v1 = keep["v"]
        ref = m.lm_head(m.norm(H.mean(-2)))
        torch.testing.assert_close(m(idx)[0], ref, atol=2e-5, rtol=1e-4)


def seg_loop(ids, doc, roles):
    out, cur = [], 0
    for t in range(len(ids)):
        if t == 0 or (doc is not None and doc[t] != doc[t - 1]):
            cur = 0
        if ids[t] in roles:
            cur = roles.index(ids[t]) + 1
        out.append(cur)
    return out


ROLES = [2, 3, 4, 6]
CASES = [([1, 3, 9, 9, 5, 4, 8, 8, 5, 3, 7], None),                          # a rendered chat (5 = <|end|>)
         ([9, 9, 5, 4, 8, 5, 3, 7, 7, 9, 9], None),                          # opens mid-turn: "none" until a role
         ([3, 9, 5, 4, 8, 8, 9, 9, 2, 7, 6, 8], [0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2]),   # packed: resets at starts
         ([9, 8, 7, 9, 8, 7, 9, 8], [0, 0, 0, 0, 1, 1, 1, 1]),                # prose documents
         ([4, 8, 8, 8, 9], [3, 3, 7, 3, 3])]                                  # id 3 reused: a new document


@pytest.mark.parametrize("ids,doc", CASES)
def test_role_segment_ids_loop_reference(ids, doc):
    got = arch2.role_segment_ids(torch.tensor([ids]), None if doc is None else torch.tensor([doc]), ROLES)
    if doc is not None:     # runs of equal ids, not id equality (the mask's rule)
        runs = [0]
        for t in range(1, len(doc)):
            runs.append(runs[-1] + (doc[t] != doc[t - 1]))
        doc = runs
    assert got[0].tolist() == seg_loop(ids, doc, ROLES)


def test_role_model_adds_segment_rows():
    m = arm(role_segments=ROLES)
    base = build_model(tiny())
    base.load_state_dict({k: v for k, v in m.state_dict().items() if k != "role_seg"})
    ids = [1, 3, 9, 9, 5, 4, 8, 8, 5, 3, 7, 9]
    doc = torch.tensor([[0] * 5 + [1] * 7])
    seg = torch.tensor([seg_loop(ids, [0] * 5 + [1] * 7, ROLES)])
    h = base.tok_emb.register_forward_hook(lambda mod, i, o: o + m.role_table()[seg])
    try:
        with torch.no_grad():
            torch.testing.assert_close(m(torch.tensor([ids]), doc=doc)[0], base(torch.tensor([ids]), doc=doc)[0])
    finally:
        h.remove()
    assert m.role_table()[0].abs().sum() == 0 and m.role_table()[1:].abs().sum() > 0
