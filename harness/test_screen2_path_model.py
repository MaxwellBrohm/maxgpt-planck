"""SCREENS batch 2, S021 PaTH (model.path_attn), model level. CPU, tiny models (test_screen2_path.py: the function).
  config     refusals (varlen, batch 1's attention-side flags, every batch 2 flag); to_dict drops path_attn when false.
  init       drawn last (critique round 4 of 2026-10-19, P1: tested at BASE's own MLP width): every BASE parameter
             bitwise and the PaTH tensors equal to fresh draws taken in the registered order after BASE's (normal(0,
             init_std) for D_w, U_w, the conv taps and v per block, b zero); the loop draws nothing.
  position   RoPE is not applied (changing its tables changes nothing, doc=None and packed); with every beta 0 the arm
             is BASE's attention with no position encoding on the same weights.
  chunks     with CHUNK small (rows cross chunk boundaries) packed rows equal each document alone and KV decoding
             equals the full forward; activation recompute gives bitwise equal gradients, and with it on the forward
             keeps no T x T tensor for backward (2026-11-22).
  budget     count_analytic == the built module on tiny arms; the registered 5M totals (notes PARAMETERS).
  optimizer  D_w, U_w, v in 'matrix'; b and the conv taps in 'scalar'; every PaTH tensor gets a gradient.
"""
from __future__ import annotations

import pytest
import torch

import docattn
import path as P
from budget import count_analytic
from config import PlanckConfig
from count_params import build_and_count
from decode import KVDecoder
from model import build_model
from optim import make_optimizer, split_params
from test_s3_docattn import ROWS
from test_s3_leak import T
from testutil import scramble, tiny

PATH = {"path_attn": True}
B5 = dict(vocab_size=8192, d_model=192, n_layers=8, n_heads=3, n_kv_heads=3, head_dim=64, mlp_hidden=488, seq_len=2048)
NAMES = ("path_wd", "path_wu", "path_conv", "path_bv", "path_bb")


def test_config_refusals_and_dict():
    for kw in ({"path_attn": 1}, {"path_attn": True, "forget_gate": True}, {"path_attn": True, "smear_key": True},
               {"path_attn": True, "canon": "AC"}, {"path_attn": True, "canon": "A"}, {"path_attn": True, "qk_share": 2},
               {"path_attn": True, "kv_tie": True}, {"path_attn": True, "mlp_act": "relu2"},
               {"path_attn": True, "meta_tokens": 4}, {"path_attn": True, "dwa": True}, {"path_attn": True, "mos": 2},
               {"path_attn": True, "multipliers": True}, {"path_attn": True, "hyper_connections": 2},
               {"path_attn": True, "role_segments": [2, 3, 4, 6]}, {"path_attn": True, "canon": "ACD"}):
        with pytest.raises(AssertionError):
            tiny(**kw)
    assert tiny(path_attn=False).to_dict() == tiny().to_dict() and "path_attn" not in tiny().to_dict()
    on = tiny(**PATH)
    assert on.to_dict()["path_attn"] is True and PlanckConfig.from_dict(on.to_dict()) == on


def test_varlen_refused_at_startup_and_in_forward():
    m = build_model(tiny(**PATH))
    with pytest.raises(ValueError, match="path_attn"):
        docattn.set_doc_attn(m, "varlen", "cuda")
    m.doc_attn = "varlen"
    with pytest.raises(RuntimeError, match="path_attn"):
        m(torch.zeros(1, 8, dtype=torch.long), doc=torch.zeros(1, 8, dtype=torch.long))
    docattn.set_doc_attn(build_model(tiny()), "varlen", "cuda")             # BASE still may


@pytest.mark.parametrize("seed", [0, 7])
def test_init_drawn_last_in_the_registered_order(seed):
    torch.manual_seed(seed)
    base = build_model(tiny())
    std = base.cfg.init_std
    want = []
    for _ in base.blocks:                       # what the registered draws give after every BASE draw
        wd, wu, conv, bv = (torch.empty(*s).normal_(0.0, std) for s in ((32, 32), (16, 32), (16, 3), (1, 32)))
        want.append((wd, wu, conv, bv, torch.zeros(1)))
    after = torch.rand(4)
    torch.manual_seed(seed)
    arm = build_model(tiny(**PATH))
    assert torch.equal(torch.rand(4), after)    # the arm's build consumed exactly those draws
    pa = dict(arm.named_parameters())
    for n, p in base.named_parameters():
        assert torch.equal(p, pa[n]), n
    for u, b in enumerate(arm.blocks):
        for name, x in zip(NAMES, want[u]):
            assert torch.equal(getattr(b.attn.path, name), x), (u, name)
    assert set(pa) - set(dict(base.named_parameters())) == {f"blocks.{u}.attn.path.{n}" for u in range(2) for n in NAMES}


def test_the_loop_draws_nothing():
    m = scramble(build_model(tiny(**PATH)), 0).train()
    idx, tgt = (torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(s)) for s in (3, 4))
    state = torch.get_rng_state()
    m(idx, tgt, torch.tensor(ROWS))[1].backward()
    m(idx[:, :20], tgt[:, :20])[1].backward()
    make_optimizer(m, {"lr": 1e-2, "scalar_lr": 2e-3}).step()
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("packed", [False, True], ids=["doc_none", "packed"])
def test_rope_not_applied(packed):
    m = scramble(build_model(tiny(**PATH)), 1)
    idx = torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(2))
    doc = torch.tensor(ROWS) if packed else None
    with torch.no_grad():
        a = m(idx, doc=doc)[0]
        m.rope_cos.uniform_(-1, 1)
        m.rope_sin.uniform_(-1, 1)
        b = m(idx, doc=doc)[0]
    assert torch.equal(a, b)


def test_beta_zero_is_base_without_position():
    arm = scramble(build_model(tiny(**PATH)), 5)
    with torch.no_grad():
        for b in arm.blocks:
            b.attn.path.path_bv.zero_()
            b.attn.path.path_bb.fill_(-1e4)       # beta = 2 sigmoid(-1e4) = 0: every H = I
    base = build_model(tiny())
    base.load_state_dict({k: v for k, v in arm.state_dict().items() if ".path." not in k})
    with torch.no_grad():
        base.rope_cos.fill_(1.0)
        base.rope_sin.zero_()                     # RoPE as the identity: no position encoding
    idx = torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        for doc in (None, torch.tensor(ROWS)):
            a, b = arm(idx, doc=doc)[0], base(idx, doc=doc)[0]
            assert torch.allclose(a, b, atol=2e-5, rtol=1e-4)
        arm.blocks[0].attn.path.path_bb.fill_(0.0)
        assert not torch.allclose(arm(idx)[0], base(idx)[0], atol=1e-2)   # beta 1 in layer 0 does move it


@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(P, "CHUNK", 8)


def test_packed_equals_alone_across_chunks(small_chunks):
    m = scramble(build_model(tiny(**PATH)), 7)
    doc = torch.tensor(ROWS)
    idx = torch.randint(0, 97, doc.shape, generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        full = m(idx, doc=doc)[0]
        for r in range(doc.size(0)):
            start = docattn.doc_starts(doc[r:r + 1])[0].nonzero().flatten().tolist() + [doc.size(1)]
            for a, b in zip(start[:-1], start[1:]):
                alone = m(idx[r:r + 1, a:b])[0]
                assert torch.allclose(full[r, a:b], alone[0], atol=2e-5, rtol=1e-4), (r, a, b)


@pytest.mark.parametrize("prefill", [1, 11])
def test_decode_equals_forward_across_chunks(small_chunks, prefill):
    m = scramble(build_model(tiny(**PATH, n_heads=4, n_kv_heads=2, head_dim=8)), 9)
    ids = torch.randint(0, 97, (40,), generator=torch.Generator().manual_seed(10)).tolist()
    with torch.no_grad():
        full = m(torch.tensor([ids]))[0][0]
    dec = KVDecoder(m)
    got = [dec.forward(ids[:prefill], "cpu")] + [dec.forward([t], "cpu") for t in ids[prefill:]]
    torch.testing.assert_close(torch.cat(got), full, atol=2e-5, rtol=1e-4)


def test_recompute_gives_bitwise_equal_gradients(small_chunks, monkeypatch):
    grads = []
    for on in (True, False):
        monkeypatch.setattr(P, "RECOMPUTE", on)
        m = scramble(build_model(tiny(**PATH)), 11).train()
        idx, tgt = (torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(s)) for s in (1, 2))
        m(idx, tgt, torch.tensor(ROWS))[1].backward()
        grads.append({n: p.grad.clone() for n, p in m.named_parameters()})
    assert grads[0].keys() == grads[1].keys()
    assert all(torch.equal(grads[0][n], grads[1][n]) for n in grads[0])


def test_recompute_keeps_no_t_by_t_tensor_for_backward(small_chunks, monkeypatch):
    """S021's ENGINE assumes one layer's T x T tensors are live at a time (2026-11-22, the port's verify: no test held
    attend to its checkpoint, so recompute could be switched off with every test green). With grad on, the model's
    forward saves no float tensor ending in (T, T) for backward; with RECOMPUTE off it saves some in every layer."""
    idx, tgt = (torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(s)) for s in (3, 4))
    found = {}
    for on in (True, False):
        monkeypatch.setattr(P, "RECOMPUTE", on)
        m = scramble(build_model(tiny(**PATH)), 13).train()
        shapes = []

        def pack(t):
            shapes.append((tuple(t.shape), t.dtype))
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss = m(idx, tgt, torch.tensor(ROWS))[1]
        loss.backward()
        found[on] = sum(1 for s, dt in shapes if dt.is_floating_point and s[-2:] == (T, T))
    assert found[True] == 0
    assert found[False] >= m.cfg.depth


@pytest.mark.parametrize("extra", [{}, {"n_loops": 2}, {"n_prelude": 1, "n_coda": 1}, {"n_kv_heads": 2},
                                   {"n_heads": 4, "n_kv_heads": 2, "head_dim": 8}])
def test_budget_counts(extra):
    c = tiny(**PATH, **extra)
    assert count_analytic(c) == build_and_count(c, "cpu") == build_and_count(c, "meta")
    d, hkv, nkv = c.d_model, c.n_kv_heads * c.head_dim, c.n_kv_heads
    per = 32 * d + hkv * 32 + hkv * 3 + nkv * (d + 1)
    assert count_analytic(c)["total"] - count_analytic(tiny(**extra))["total"] == c.n_unique * per


@pytest.mark.parametrize("kw,want", [({"path_attn": True}, 5_117_677), ({"path_attn": True, "mlp_hidden": 465}, 5_011_693),
                                     ({}, 5_010_133)])
def test_budget_5m_registered_totals(kw, want):
    cfg = PlanckConfig(**{**B5, **kw})
    assert count_analytic(cfg)["total"] == build_and_count(cfg, "meta")["total"] == want


def test_optimizer_groups_and_gradients():
    m = scramble(build_model(tiny(**PATH)), 12).train()
    groups = {n: g for g, lst in split_params(m).items() for n, _ in lst}
    idx, tgt = (torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(s)) for s in (5, 6))
    m(idx, tgt, torch.tensor(ROWS))[1].backward()
    seen = 0
    for n, p in m.named_parameters():
        if ".path." in n:
            seen += 1
            want = "scalar" if n.endswith(("path_bb", "path_conv")) else "matrix"
            assert groups[n] == want, n
            assert p.grad is not None and bool(p.grad.abs().sum() > 0), n
    assert seen == 2 * len(NAMES)
