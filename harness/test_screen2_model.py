"""SCREENS batch 2 model flags, shared properties (experiments/SCREENS2.txt; S010 mlp_act, S011 multipliers, S013 dwa
and hyper_connections, S014 role_segments, S015 meta_tokens, S016 mos). CPU, tiny models. Semantics against plain
references are in test_screen2_semantics.py; run-level tests (off == absent, resume) in test_screen2_run.py. The
generic arm tests (test_s3_leak, test_s3_docattn, test_model_mask, test_decode, test_attn_diag) cover every flag
through testutil.ARMS.
  config     values refused; to_dict drops each flag when off (an off run's model_cfg is the pre-flag dict); one
             batch 2 flag per arm.
  isolation  SIA flags (multipliers, dwa, hc4, role_segments): every BASE parameter bitwise equal at a seed, the
             torch RNG untouched, the new parameters at their registered constants, step-0 logits equal to BASE's
             (doc=None, mask, varlen CPU stand-in). S015, S016 (NEW INIT, BASE draws kept): every BASE parameter
             bitwise, the new draws after them. Every flag: a training step draws nothing from the torch RNG.
  budget     count_analytic == the built module (cpu and meta) on tiny arms; the registered 5M totals.
  optimizer  each new parameter in its registered group; every one gets a gradient.
"""
from __future__ import annotations

import pytest
import torch

import docattn
import selftest
from budget import count_analytic, count_top
from config import PlanckConfig
from count_params import build_and_count
from model import build_model
from optim import make_optimizer, split_params
from test_s3_docattn import ROWS, ref_varlen
from test_s3_leak import T
from testutil import ARMS, scramble, tiny

B2 = {"relu2": ARMS["relu2"], "multipliers": ARMS["multipliers"], "dwa": ARMS["dwa"], "hc4": ARMS["hc4"],
      "role_segments": ARMS["role_segments"], "meta_tokens": ARMS["meta_tokens"], "mos2": ARMS["mos2"]}
SIA = ["multipliers", "dwa", "hc4", "role_segments"]
B5 = dict(vocab_size=8192, d_model=192, n_layers=8, n_heads=3, n_kv_heads=3, head_dim=64, mlp_hidden=488, seq_len=2048)
# SCREENS2 notes, count_analytic 2026-10-11 (S009 and S018 use existing keys)
TOTALS = {"S009": ({"qk_share": 2, "mlp_hidden": 552}, 5_010_133), "S010": ({"mlp_act": "relu2", "mlp_hidden": 732},
          5_010_133), "S011": ({"multipliers": True}, 5_038_741), "S013 dwa": ({"dwa": True}, 5_010_177),
          "S013 hc4": ({"hyper_connections": 4}, 5_028_981), "S014": ({"role_segments": [2, 3, 4, 6]}, 5_010_901),
          "S015": ({"meta_tokens": 128}, 5_034_709), "S016": ({"mos": 2}, 5_084_245),
          "S018 base7": ({"n_layers": 7}, 4_580_498), "S018 smear7": ({"n_layers": 7, "smear_key": True}, 4_580_519)}
GROUP = {".mult_": "mult", "dwa_alpha.": "scalar", ".hc_": "scalar", "role_seg": "embed", "meta_tok": "embed",
         "mos_prior": "scalar", "mos_w.": "matrix"}


def new_params(m) -> dict:
    return {n: p for n, p in m.named_parameters() if any(k in n for k in GROUP)}


def test_config_refusals():
    for kw in ({"mlp_act": "relu"}, {"mlp_act": ""}, {"multipliers": 1}, {"dwa": "true"}, {"hyper_connections": 1},
               {"hyper_connections": -2}, {"hyper_connections": True}, {"mos": 1}, {"mos": 2.0}, {"meta_tokens": -1},
               {"role_segments": [2, 3, 4]}, {"role_segments": [2, 3, 4, 4]}, {"role_segments": [2, 3, 4, 97]},
               {"role_segments": (2, 3, 4, 6)}, {"role_segments": [2, 3, 4, True]},
               {"dwa": True, "hyper_connections": 2}, {"dwa": True, "n_loops": 2},
               {"hyper_connections": 2, "n_loops": 2}, {"meta_tokens": 4, "smear_key": True},
               {"meta_tokens": 4, "forget_gate": True}, {"mos": 2, "multipliers": True},
               {"mlp_act": "relu2", "role_segments": [2, 3, 4, 6]}):
        with pytest.raises(AssertionError):
            tiny(**kw)


@pytest.mark.parametrize("arm", list(B2))
def test_to_dict_drops_off_flags(arm):
    off, on = tiny(), tiny(**B2[arm])
    keys = {k for k in B2[arm] if k != "mlp_hidden"}
    assert set(on.to_dict()) - set(off.to_dict()) == keys and set(off.to_dict()) <= set(on.to_dict())
    assert PlanckConfig.from_dict(on.to_dict()) == on and PlanckConfig.from_dict(off.to_dict()) == off
    explicit_off = {"mlp_act": "swiglu", "multipliers": False, "dwa": False, "hyper_connections": 0,
                    "role_segments": [], "meta_tokens": 0, "mos": 0}
    assert tiny(**explicit_off).to_dict() == off.to_dict()


@pytest.mark.parametrize("seed", [0, 7])
@pytest.mark.parametrize("arm", SIA)
def test_init_isolation_sia(arm, seed, monkeypatch):
    monkeypatch.setattr(docattn, "_flash_varlen", ref_varlen)
    torch.manual_seed(seed)
    base = build_model(tiny())
    after_base = torch.rand(8)
    torch.manual_seed(seed)
    m = build_model(tiny(**B2[arm]))
    assert torch.equal(torch.rand(8), after_base)                      # the flag drew nothing from the RNG
    pb, pm = dict(base.named_parameters()), dict(m.named_parameters())
    assert set(pb) <= set(pm) and all(torch.equal(p, pm[n]) for n, p in pb.items())
    assert set(pm) - set(pb) == set(new_params(m)) and new_params(m)
    for n, p in new_params(m).items():                                  # the registered constants
        if ".mult_" in n:
            assert torch.equal(p, torch.ones_like(p)), n
        elif n.startswith("dwa_alpha."):
            assert torch.equal(p, torch.nn.functional.one_hot(torch.tensor(p.numel() - 1), p.numel()).float())
        elif n.endswith(("hc_wb", "hc_wm", "hc_wr")) or n == "role_seg":
            assert not p.any(), n
        elif n.endswith(("hc_sa", "hc_sb")):
            assert torch.equal(p, torch.tensor(0.01))
        elif n.endswith("hc_b"):
            assert torch.equal(p, torch.ones(4))
        elif n.endswith("hc_ar"):
            assert torch.equal(p, torch.eye(4))
        elif n.endswith("hc_am"):
            k = 2 * int(n.split(".")[1]) + (1 if "hc_mlp" in n else 0)
            assert torch.equal(p, torch.eye(4)[k % 4]), n
    idx = torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(1))
    idx[:, 3], idx[:, 9] = 3, 4                                         # role tokens inside the rows
    with torch.no_grad():
        for impl, doc in (("mask", None), ("mask", torch.tensor(ROWS)), ("varlen", torch.tensor(ROWS))):
            base.doc_attn = m.doc_attn = impl
            assert torch.equal(base(idx, doc=doc)[0], m(idx, doc=doc)[0]), impl


@pytest.mark.parametrize("arm", ["meta_tokens", "mos2"])
def test_new_init_keeps_base_draws(arm):
    torch.manual_seed(3)
    base = build_model(tiny())
    after_base = torch.rand(8)
    torch.manual_seed(3)
    m = build_model(tiny(**B2[arm]))
    assert not torch.equal(torch.rand(8), after_base)                  # drawn, after every BASE draw
    pb, pm = dict(base.named_parameters()), dict(m.named_parameters())
    assert all(torch.equal(p, pm[n]) for n, p in pb.items())
    if arm == "meta_tokens":
        t = m.meta_tok
        assert t.shape == (5, 32) and 0.01 < float(t.std()) < 0.03 and abs(float(t.mean())) < 0.01
    else:
        assert not m.mos_prior.any() and len(m.mos_w) == 2
        d = [w - torch.eye(32) for w in m.mos_w]
        assert all(0.01 < float(x.std()) < 0.03 for x in d) and not torch.equal(d[0], d[1])


@pytest.mark.parametrize("arm", list(B2))
def test_training_step_draws_nothing_from_rng(arm):
    torch.manual_seed(0)
    m = build_model(tiny(**B2[arm])).train()
    opt = make_optimizer(m, {"lr": 1e-2})
    idx, tgt = (torch.randint(0, 97, (2, T), generator=torch.Generator().manual_seed(s)) for s in (1, 2))
    state = torch.get_rng_state()
    m(idx, tgt, torch.tensor(ROWS[:2]))[1].backward()
    opt.step()
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("arm", list(B2))
def test_budget_counts(arm):
    cfg = tiny(**B2[arm])
    got = count_analytic(cfg)
    assert got == build_and_count(cfg, "cpu") == build_and_count(cfg, "meta")
    for extra in ({"qk_share": 2}, {"kv_tie": True}, {"mlp_hidden": 0}, {"n_prelude": 1, "n_coda": 1}):
        if "mlp_hidden" in extra and arm == "relu2":
            continue
        c = tiny(**{**B2[arm], **extra})
        assert count_analytic(c) == build_and_count(c, "meta"), extra


@pytest.mark.parametrize("name", list(TOTALS))
def test_budget_5m_registered_totals(name):
    kw, want = TOTALS[name]
    cfg = PlanckConfig(**{**B5, **kw})
    assert count_analytic(cfg)["total"] == build_and_count(cfg, "meta")["total"] == want
    assert abs(want / 5_010_133 - 1) < 0.02 or name.startswith("S018")
    assert count_top(PlanckConfig(**B5)) == 1_572_864                 # S012's training-only head (8,192 x 192)


@pytest.mark.parametrize("arm", list(B2))
def test_optimizer_groups_and_gradients(arm):
    m = scramble(build_model(tiny(**B2[arm])), 0).train()      # scrambled: no new parameter sits at a zero-grad init
    idx, tgt = (torch.randint(0, 97, (len(ROWS), T), generator=torch.Generator().manual_seed(s)) for s in (3, 4))
    idx[:, 2], idx[:, 8] = 3, 4
    m(idx, tgt, torch.tensor(ROWS))[1].backward()
    opt = make_optimizer(m, {"lr": 1e-2, "embed_lr": 5e-3, "scalar_lr": 2e-3, "weight_decay": 0.1})
    groups = {g["name"]: g for g in opt.param_groups}
    where = {id(p): name for name, g in groups.items() for p in g["params"]}
    for n, p in new_params(m).items():
        want = next(g for k, g in GROUP.items() if k in n)
        assert where[id(p)] == want, (n, where[id(p)])
        assert p.grad is not None and p.grad.abs().sum() > 0, n
    if arm == "multipliers":
        g = groups["mult"]
        assert g["weight_decay"] == 2e-3 and g["cautious"] is False and g["base_lr"] == 2e-3 and not g["use_muon"]
        assert groups["scalar"]["weight_decay"] == 0.0 and groups["matrix"]["weight_decay"] == 0.1
        assert not any(".mult_" in n for n, _ in split_params(m)["matrix"])
    else:
        assert "mult" not in groups
    if arm == "relu2":
        mats = {n for n, _ in split_params(m)["matrix"]}
        assert {"blocks.0.mlp.up_proj.weight", "blocks.0.mlp.down_proj.weight"} <= mats
        assert not any(".mlp.gate_proj" in n for n, _ in m.named_parameters())


def test_role_none_row_is_a_buffer():
    m = build_model(tiny(role_segments=[2, 3, 4, 6]))
    assert "role_none" not in dict(m.named_parameters()) and "role_none" not in m.state_dict()
    assert m.role_table().shape == (5, 32) and not m.role_table()[0].any()


@pytest.mark.parametrize("arm", list(B2))
def test_startup_selftest_passes(arm):
    torch.manual_seed(0)
    out = selftest.run_selftests(build_model(tiny(**B2[arm])), "cpu")
    assert len(out) == 12 and all(v < 1e-3 for v in out.values()), out


def test_relu2_init_stds():
    """S010: up_proj at init_std, down_proj at init_std / sqrt(2 x depth), as BASE's down_proj (notes)."""
    torch.manual_seed(0)
    m = build_model(PlanckConfig(**{**B5, "mlp_act": "relu2", "mlp_hidden": 732}))
    for blk in m.blocks:
        up, down = blk.mlp.up_proj.weight, blk.mlp.down_proj.weight
        assert up.shape == (732, 192) and down.shape == (192, 732)
        assert abs(float(up.std()) / 0.02 - 1) < 0.02 and abs(float(down.std()) / (0.02 / 4) - 1) < 0.02
