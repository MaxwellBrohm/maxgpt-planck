"""SCREENS2 POOLED SIA CHECK ACROSS LOOKS (analyze2_pool.py; round 3, N1). numpy, no model.
  registered  the 12-contrast pool at the registered settings. Since S019 moved to v8 (2026-11-29, SCREENS2 BATCH 2
              KIT FIXES D): base2 the reference of 6 contrasts, base2v8 of 3 (S012, S013 hc4, S019 E2), s019_acd and
              s020_kv the arm of two each: naive df 48, df_eff 288/11 = 26.18, Monte Carlo bound 1.2266; without
              S017 (11): 968/37 = 26.16 and 1.2259 (the 2026-10-12 EXPECTED NUMBERS, at S019 on base2, were 24.00
              and 1.2372, 24.20 and 1.2355); C4's chi-square bound (1.165) would be smaller, so the check uses the
              Monte Carlo bound
  pool        only seeds 101-105 enter; a contrast whose arm diverged adds no residuals and must be left out of the
              structure (the check refuses a pool it was not computed for)
  check       pooled SD over the class reference against bound x u x SD_d, per metric; the bound's own null
              false-failure rate is 0.05 (a smaller Monte Carlo replays it)
"""
import json
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze2_lib as A2  # noqa: E402
import analyze2_pool as P  # noqa: E402
import analyze_lib as A  # noqa: E402
import screens2_lib as L2  # noqa: E402
import screens2_reg as R  # noqa: E402
import screens_lib as L  # noqa: E402

E3 = json.load(open(os.path.join(L.E3D, "results.json")))
NOISE, U = E3["noise_5M_250M"], E3["quantiles"]["ub80_df7"]
PICKS = {f"{s}.{a}": 1.0 for s in L2.SCREENS2 for a in L2.SCREENS2[s]["arms"]}


def pool(names=R.SIA_POOL, seeds=(101, 102, 103, 104, 105)):
    out = {}
    for n in names:
        out[n] = {"seeds": list(seeds), "arm_runs": {}, "ref_runs": {}}
        for s in seeds:
            out[n]["arm_runs"][s], out[n]["ref_runs"][s] = R.runs_of(n, PICKS, L2.ENGINE2, s)
    return out


@pytest.fixture(scope="module")
def registered():
    st = P.structure(pool())
    return st, P.mc_bound(st)


def test_registered_pool_numbers(registered):
    st, b = registered
    assert b["df"] == 48 and abs(b["df_eff"] - 288 / 11) < 1e-9 and b["df_eff_int"] == 26
    assert abs(b["bound"] - 1.2266) < 0.001 and b["contrasts"] == sorted(R.SIA_POOL)
    assert A.sd_bound(48) < 1.17 < b["bound"]                         # C4's chi-square bound is not this one
    st11 = P.structure(pool([n for n in R.SIA_POOL if n != "S017"]))
    assert abs(P.df_eff(st11)[1] - 968 / 37) < 1e-9 and abs(P.mc_bound(st11, reps=400_000)["bound"] - 1.2259) < 0.002


def test_sharing_matters():
    """Two contrasts sharing every reference run give df_eff below the naive df; independent ones do not."""
    sh = [{"name": "a", "pairs": [("x1", "b1"), ("x2", "b2"), ("x3", "b3")]},
          {"name": "b", "pairs": [("y1", "b1"), ("y2", "b2"), ("y3", "b3")]}]
    ind = [{"name": "a", "pairs": [("x1", "b1"), ("x2", "b2"), ("x3", "b3")]},
           {"name": "b", "pairs": [("y1", "c1"), ("y2", "c2"), ("y3", "c3")]}]
    assert P.df_eff(ind) == (4, pytest.approx(4.0)) and P.df_eff(sh)[1] < 4.0


def test_only_look1_seeds_enter(registered):
    st, _ = registered
    assert P.structure(pool(seeds=(101, 102, 103, 104, 105, 106, 107))) == st


def read_pool(scale: float, names=R.SIA_POOL, rng=None):
    """Look-1 contrast reads with d_s residual SD = scale x u x SD_d on CHAT and PROSE (shared-run-free draws)."""
    rng = rng or np.random.default_rng(0)
    out = {}
    for n in names:
        arm = {s: {} for s in A2.LOOK_SEEDS[1]}
        ref = {s: {k: 1.0 for k in A.METRICS} for s in A2.LOOK_SEEDS[1]}
        for k in A.METRICS:
            sd = scale * U * NOISE[A.METRICS[k]]["SD_d_rel"]
            for s, x in zip(A2.LOOK_SEEDS[1], rng.standard_normal(5)):
                arm[s][k] = 1.0 + sd * x
        out[n] = A2.contrast2(arm, ref, "SIA", NOISE, {}, U)
    return out


def test_check_fails_loud_pool_and_passes_quiet(registered):
    st, b = registered
    quiet, loud = read_pool(0.6), read_pool(2.0)
    q, lo = P.check(quiet, st, NOISE, U, b), P.check(loud, st, NOISE, U, b)
    assert q["CHAT"]["ok"] and q["PROSE"]["ok"] and not lo["CHAT"]["ok"] and not lo["PROSE"]["ok"]
    assert lo["CHAT"]["limit_rel"] == pytest.approx(b["bound"] * U * NOISE["F(CHAT)"]["SD_d_rel"])
    assert lo["CHAT"]["df_eff"] == 26 and lo["CHAT"]["df"] == 48


def test_check_refuses_a_pool_it_was_not_computed_for(registered):
    st, b = registered
    rd = read_pool(1.0)
    with pytest.raises(ValueError, match="another pool"):
        P.check(rd, st[:-1], NOISE, U, b)
    arm = {s: {k: 1.0 for k in A.METRICS} for s in A2.LOOK_SEEDS[1]}
    arm[103] = {"diverged": True}
    rd["S011"] = A2.contrast2(arm, {s: {k: 1.0 for k in A.METRICS} for s in A2.LOOK_SEEDS[1]}, "SIA", NOISE, {}, U)
    with pytest.raises(ValueError, match="adds no residuals"):
        P.check(rd, st, NOISE, U, b)


def test_null_false_failure_rate_is_five_percent():
    """Under the registered null (equal run noise at the class reference) one check fails about 5% of batches."""
    st = P.structure(pool())
    b = P.mc_bound(st, reps=200_000, seed=7)
    D, C = P.design(st)
    e = np.random.default_rng(11).standard_normal((40_000, D.shape[1])) * math.sqrt(0.5)
    r = e @ (C @ D).T
    rate = float((np.sqrt((r * r).sum(axis=1) / 48) > b["bound"]).mean())
    assert abs(rate - 0.05) < 0.006
