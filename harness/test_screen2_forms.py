"""SCREENS batch 2: S019 Canon site D (model.canon "ACD") and S020's smear forms (model.smear_site "post_norm",
model.smear_value), model level. CPU, tiny models. Run level (off == absent and == the pre-flag commit, resume) is
test_screen2_forms_run.py; the generic arm tests (leak, docattn, mask, decode, attn_diag) cover the three arms
through testutil.ARMS (canon_acd, smear_post, smear_kv).
  config     values refused; to_dict drops each new field at its default; one batch 2 flag per arm.
  reference  site D against a plain-loop conv on cat(gate, up) before the activation (doc=None and packed rows);
             the post-norm and value smears against a plain-loop attention (keys smeared after QK-norm and before
             RoPE; values before the value residual mix, so v_local is the smeared value), doc=None and packed.
  isolation  every BASE parameter bitwise, the torch RNG untouched, the new parameters zero, step-0 logits equal
             to BASE's (and ACD's to AC's, the KV form's to S007's) on the doc=None, mask and varlen paths.
  budget     count_analytic == the built module on tiny arms; the registered 5M totals (notes THE ARMS).
  optimizer  site D's kernel and beta in 'scalar'; every D tap and beta get a gradient; a step draws nothing.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import docattn
from budget import count_analytic
from config import PlanckConfig
from count_params import build_and_count
from model import build_model, canon_skip_masks, document_causal_mask, positions_from_doc
from optim import make_optimizer
from test_s3_docattn import ROWS, ref_varlen
from test_s3_leak import T
from testutil import ARMS, scramble, tiny

FORMS = {k: ARMS[k] for k in ("canon_acd", "smear_post", "smear_kv")}
REF = {"canon_acd": {"canon": "AC"}, "smear_post": {"smear_key": True}, "smear_kv": {"smear_key": True}}
NEW = {"canon_acd": ".canon_d.", "smear_post": None, "smear_kv": ".smear_beta"}
B5 = dict(vocab_size=8192, d_model=192, n_layers=8, n_heads=3, n_kv_heads=3, head_dim=64, mlp_hidden=488, seq_len=2048)


def test_config_refusals_and_dict():
    for kw in ({"canon": "D"}, {"canon": "AD"}, {"canon": "ACD", "mlp_hidden": 0}, {"canon": "ACD", "mlp_act": "relu2"},
               {"canon": "ACD", "multipliers": True}, {"smear_site": "post"}, {"smear_site": "post_norm"},
               {"smear_site": "post_norm", "smear_key": True, "qk_norm": False}, {"smear_value": True},
               {"smear_value": 1, "smear_key": True}, {"smear_value": True, "smear_key": True, "kv_tie": True},
               {"smear_key": True, "smear_site": "post_norm", "smear_value": True},
               {"smear_key": True, "smear_value": True, "canon": "ACD"}, {"smear_key": True, "smear_value": True, "dwa": True}):
        with pytest.raises(AssertionError):
            tiny(**kw)
    off = tiny()
    assert tiny(smear_site="raw", smear_value=False).to_dict() == off.to_dict()
    assert "smear_site" not in tiny(smear_key=True).to_dict() and "smear_value" not in tiny(smear_key=True).to_dict()
    for arm, kw in FORMS.items():
        on = tiny(**kw)
        assert PlanckConfig.from_dict(on.to_dict()) == on
        assert all(on.to_dict()[k] == v for k, v in kw.items())
    assert set(tiny(**FORMS["smear_post"]).to_dict()) - set(tiny(smear_key=True).to_dict()) == {"smear_site"}
    assert set(tiny(**FORMS["smear_kv"]).to_dict()) - set(tiny(smear_key=True).to_dict()) == {"smear_value"}
    assert tiny(canon="ACD").canon_sites() == "AC" and tiny(canon="ACD").canon_d() and not tiny(canon="AC").canon_d()


def ref_conv(c: torch.Tensor, w: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Plain loops: y[b, t] = c[b, t] + sum_j w[:, j] c[b, t - j] over taps with in-document position >= j."""
    out = c.clone()
    for b in range(c.size(0)):
        for t in range(c.size(1)):
            for j in range(w.size(1)):
                if int(pos[b, t]) >= j:
                    out[b, t] = out[b, t] + w[:, j] * c[b, t - j]
    return out


@pytest.mark.parametrize("packed", [False, True], ids=["doc_none", "packed"])
def test_site_d_against_plain_loops(packed):
    torch.manual_seed(0)
    m = scramble(build_model(tiny(canon="ACD")), 1)
    blk = m.blocks[1]
    doc = torch.tensor(ROWS) if packed else None
    h = torch.randn(len(ROWS), T, 32)
    pos = positions_from_doc(doc) if packed else torch.arange(T).expand(len(ROWS), T)
    skip = canon_skip_masks(doc, 4) if packed else None
    with torch.no_grad():
        got = blk.mlp_out(h, skip)
        g, u = blk.mlp.gate_proj(h), blk.mlp.up_proj(h)
        w = blk.canon_d.weight
        assert w.shape == (2 * 64, 4)
        g2, u2 = ref_conv(g, w[:64], pos), ref_conv(u, w[64:], pos)    # gate first, then up (the release's cat)
        want = blk.mlp.down_proj(F.silu(g2) * u2)
        plain = blk.mlp(h)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(got, plain, atol=1e-3)                    # site D does act on this path


def ref_shift(x: torch.Tensor, coef: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """Plain loops: x_t + coef_h x_(t-1) unless t starts a document. x (B, T, Hkv, hd)."""
    out = x.clone()
    for b in range(x.size(0)):
        for t in range(1, x.size(1)):
            if not bool(start[b, t]):
                out[b, t] = out[b, t] + coef[:, None] * x[b, t - 1]
    return out


def ref_attention(att, x, cos, sin, start, allowed):
    """Plain attention for one module (no value residual: layer 0): S020's smears by ref_shift."""
    B, H, Hk, hd = x.size(0), att.n_heads, att.n_kv_heads, att.head_dim
    q = att.q_proj(x).view(B, T, H, hd)
    k = att.k_proj(x).view(B, T, Hk, hd)
    v = att.v_proj(x).view(B, T, Hk, hd)
    if att.smear_value:
        v = ref_shift(v, att.smear_beta, start)
    if att.smear_key:                                                   # S007's raw-site key smear (smear_kv)
        k = ref_shift(k, att.smear_alpha, start)
    q, k = att.q_norm(q), att.k_norm(k)
    if att.smear_post:
        k = ref_shift(k, att.smear_alpha, start)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    rot = lambda z: z * cos + torch.cat((-z[..., hd // 2:], z[..., :hd // 2]), -1) * sin   # noqa: E731
    q, k = rot(q), rot(k)
    rep = H // Hk
    k_, v_ = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    s = (q @ k_.transpose(-1, -2)) / math.sqrt(hd)
    out = torch.softmax(s.masked_fill(~allowed, float("-inf")), -1) @ v_
    out = out * (2 * torch.sigmoid(att.attn_gate_proj(x))).transpose(1, 2).unsqueeze(-1)
    return att.o_proj(out.transpose(1, 2).reshape(B, T, H * hd)), v


@pytest.mark.parametrize("packed", [False, True], ids=["doc_none", "packed"])
@pytest.mark.parametrize("arm", ["smear_post", "smear_kv"])
def test_smear_forms_against_plain_loops(arm, packed):
    torch.manual_seed(0)
    m = scramble(build_model(tiny(**FORMS[arm])), 2)
    att = m.blocks[0].attn
    x = torch.randn(len(ROWS), T, 32)
    doc = torch.tensor(ROWS) if packed else None
    if packed:
        pos = positions_from_doc(doc)
        cos, sin = m.rope_cos[pos][:, None], m.rope_sin[pos][:, None]
        start, mask = docattn.doc_starts(doc), document_causal_mask(doc)
        allowed = mask
    else:
        cos, sin = m.rope_cos[:T][None, None], m.rope_sin[:T][None, None]
        start, mask = torch.zeros(len(ROWS), T, dtype=torch.bool), None
        start[:, 0] = True
        allowed = torch.ones(T, T, dtype=torch.bool).tril()[None, None]
    with torch.no_grad():
        got, v_loc = att(x, cos, sin, None, mask, None, docattn.doc_starts(doc) if packed else None)
        want, v_ref = ref_attention(att, x, cos, sin, start, allowed)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-4)
    assert torch.allclose(v_loc, v_ref, atol=1e-6)                      # v_local is the smeared value
    assert att.smear_key is False if arm == "smear_post" else att.smear_key is True


@pytest.mark.parametrize("seed", [0, 5])
@pytest.mark.parametrize("arm", list(FORMS))
def test_init_isolation(arm, seed, monkeypatch):
    monkeypatch.setattr(docattn, "_flash_varlen", ref_varlen)
    models = {}
    for name, kw in (("base", {}), ("ref", REF[arm]), ("arm", FORMS[arm])):
        torch.manual_seed(seed)
        models[name] = build_model(tiny(**kw))
        models[name + "_rng"] = torch.rand(8)
    assert torch.equal(models["base_rng"], models["arm_rng"])         # the flag drew nothing from the RNG
    pa = dict(models["arm"].named_parameters())
    for other in ("base", "ref"):
        po = dict(models[other].named_parameters())
        assert set(po) <= set(pa) and all(torch.equal(p, pa[n]) for n, p in po.items()), other
    new = set(pa) - set(dict(models["ref"].named_parameters()))
    assert (new == set()) if NEW[arm] is None else (new and all(NEW[arm] in n for n in new))
    assert all(not pa[n].any() for n in new | {n for n in pa if ".smear_" in n or ".canon_" in n})
    idx = torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        for impl, doc in (("mask", None), ("mask", torch.tensor(ROWS)), ("varlen", torch.tensor(ROWS))):
            outs = []
            for name in ("base", "ref", "arm"):
                models[name].doc_attn = impl
                outs.append(models[name](idx, doc=doc)[0])
            assert torch.equal(outs[0], outs[2]) and torch.equal(outs[1], outs[2]), impl


@pytest.mark.parametrize("arm", list(FORMS))
def test_budget_counts(arm):
    for extra in ({}, {"qk_share": 2}, {"n_prelude": 1, "n_coda": 1}, {"n_loops": 2}, {"n_kv_heads": 2}):
        c = tiny(**{**FORMS[arm], **extra})
        assert count_analytic(c) == build_and_count(c, "cpu") == build_and_count(c, "meta"), extra
    assert count_analytic(tiny(**FORMS["canon_acd"]))["total"] - count_analytic(tiny(canon="AC"))["total"] == 2 * 64 * 4 * 2
    assert count_analytic(tiny(**FORMS["smear_kv"]))["total"] - count_analytic(tiny(smear_key=True))["total"] == 2


@pytest.mark.parametrize("kw,want", [({"canon": "AC"}, 5_022_421), ({"canon": "ACD"}, 5_053_653),
                                     ({"smear_key": True}, 5_010_157),
                                     ({"smear_key": True, "smear_site": "post_norm"}, 5_010_157),
                                     ({"smear_key": True, "smear_value": True}, 5_010_181)])
def test_budget_5m_registered_totals(kw, want):
    cfg = PlanckConfig(**{**B5, **kw})
    assert count_analytic(cfg)["total"] == build_and_count(cfg, "meta")["total"] == want


@pytest.mark.parametrize("arm", list(FORMS))
def test_optimizer_groups_gradients_and_rng(arm):
    m = scramble(build_model(tiny(**FORMS[arm])), 0).train()
    idx, tgt = (torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(s)) for s in (3, 4))
    state = torch.get_rng_state()
    m(idx, tgt, torch.tensor(ROWS))[1].backward()
    opt = make_optimizer(m, {"lr": 1e-2, "scalar_lr": 2e-3})
    opt.step()
    assert torch.equal(torch.get_rng_state(), state)
    where = {id(p): g["name"] for g in opt.param_groups for p in g["params"]}
    for n, p in m.named_parameters():
        if ".canon_d." in n or ".smear_beta" in n or ".smear_alpha" in n:
            assert where[id(p)] == "scalar", n
            assert p.grad is not None and bool((p.grad != 0).all()), n   # every tap and every head moves
