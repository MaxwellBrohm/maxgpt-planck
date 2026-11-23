"""Batch 2's C6 runner (diag_runner2.py) and its per-module readings (diag2_lib.py). CPU, tiny models, no eval set.
  flag check  a checkpoint passes only with its committed config's model block, step 7,630 and d_model 192: a flag
              flipped (S019's site D dropped, S020's value smear off, S017's arm carrying a model flag) is refused
  jobs        every run gets modules2, ind, hd and attn; dyn2 for relu2, hc4 and mos arms
  modules2    Canon per site with D split into Dg and Du; alpha and beta per layer with NEAR ITS INIT and far heads;
              S011's r, c and W_bar norms; S013's DWA and HC statics; S014's rows
  dyn2        dead relu2 units, the MoS prior's entropy, HC's dynamic terms, on real tokens only
"""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import diag_runner as DR  # noqa: E402
import diag_runner2 as R2  # noqa: E402
import diag2_lib as D2  # noqa: E402
from model import build_model  # noqa: E402
from testutil import ARMS, scramble, tiny  # noqa: E402


def ck_for(run, **change):
    mc = {**R2.wanted_cfg(run), **change}
    return {"step": 7630, "model_cfg": mc}


@pytest.mark.parametrize("run,flip", [("s019_acd_g1_s1", {"canon": "AC"}), ("s020_kv_g1_s1", {"smear_value": False}),
                                      ("s017_span_g1_s1", {"smear_key": True}), ("base2_s101", {"mlp_hidden": 487})])
def test_flag_check(run, flip):
    R2.check_ck(ck_for(run), run)
    with pytest.raises(DR.Refused):
        R2.check_ck(ck_for(run, **flip), run)
    with pytest.raises(DR.Refused):
        R2.check_ck({**ck_for(run), "step": 7629}, run)
    assert R2.wanted_cfg("s019_acd_g1_s1")["canon"] == "ACD" and "smear_value" not in R2.wanted_cfg("base2_s101")


def test_jobs():
    assert R2.jobs_of("s011_mult_g1_s1") == ["modules2", "ind", "hd", "attn"]
    for r in ("s010_relu2_g1_s1", "s013_hc4_g1_s1", "s016_mos_g1_s1"):
        assert R2.jobs_of(r)[-1] == "dyn2"
    assert R2.plan_runs(["screens2_select"])[0] == "s009_qkshare_g0.5_s1"


def test_modules2_readings():
    torch.manual_seed(0)
    sd = build_model(tiny(canon="ACD")).state_dict()
    c = D2.modules2(sd)["canon"]
    assert [(r["layer"], r["site"]) for r in c] == [(0, "A"), (0, "C"), (0, "Dg"), (0, "Du"),
                                                   (1, "A"), (1, "C"), (1, "Dg"), (1, "Du")]
    assert all(r["near_its_init"] and len(r["mean_abs_by_tap"]) == 4 for r in c)
    m = build_model(tiny(smear_key=True, smear_value=True))
    with torch.no_grad():
        m.blocks[1].attn.smear_alpha.fill_(0.3)
        m.blocks[0].attn.smear_alpha[0] = 0.01
        m.blocks[1].attn.smear_beta.fill_(5.0)
        m.blocks[0].attn.smear_beta.fill_(0.5)
    s = D2.modules2(m.state_dict())["smear"]
    assert s["alpha"][0]["near_its_init"] and not s["alpha"][1]["near_its_init"] and s["beta"][1]["far_heads"] == [0]
    assert s["alpha"][1]["far_heads"] == [0] and s["beta"][0]["far_heads"] == []   # 0.3 > 4 x 0.01; 5.0 > 4 x 0.5
    assert s["beta"][0]["value"] == [0.5] and set(s) == {"alpha", "beta"}
    mu = D2.modules2(scramble(build_model(tiny(multipliers=True)), 0).state_dict())["multipliers"]
    assert {r["matrix"] for r in mu} >= {"q_proj", "down_proj"} and all("w_bar_norm" in r for r in mu if r["vector"] == "r")
    assert len(D2.modules2(build_model(tiny(dwa=True)).state_dict())["dwa_alpha"]) == 2
    assert "hc_static" in D2.modules2(build_model(tiny(hyper_connections=4)).state_dict())
    rr = D2.modules2(scramble(build_model(tiny(role_segments=[2, 3, 4, 6])), 0).state_dict())["role_rows"]
    assert len(rr["norms"]) == 4 and -1 <= rr["cos_user_assistant"] <= 1
    assert D2.modules2(build_model(tiny()).state_dict()) == {}


@pytest.mark.parametrize("arm,key", [("relu2", "dead_units_share"), ("mos2", "mos_prior"), ("hc4", "hc_dynamic")])
def test_dyn2(arm, key):
    torch.manual_seed(0)
    m = scramble(build_model(tiny(**ARMS[arm])), 1)
    rows = [list(range(5, 45)), list(range(10, 30))]
    out = D2.dyn2(m, rows, "cpu")
    assert set(out) == {key}
    if arm == "relu2":
        assert len(out[key]) == 2 and all(0 <= x <= 1 for x in out[key])
    if arm == "hc4":
        assert len(out[key]) == 4 and all(v["mean_abs_dyn_am"] > 0 and v["stream_norm_spread"] >= 0 for v in out[key])
    assert D2.dyn2(scramble(build_model(tiny()), 1), rows, "cpu") == {}
