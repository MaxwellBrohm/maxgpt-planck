"""SCREENS2 decision rules (analyze2_lib.py) on synthetic fixtures with E3's committed noise numbers. No model.
  sds        look 1 at c1 (CHAT % of BASE: SIA 0.394, new init 0.418), look 2 at c2 (0.279, 0.289); the PROSE guard
             at C7's t(0.975, df) at each look (round 2, M2), never at c1 or c2
  looks      look 1 every d_s on one side, look 2 nine of ten; a look-1 INCONCLUSIVE extends, every other look-1
             verdict is final; a look-2 INCONCLUSIVE is final ("not resolved at 5M, k 10"); fewer than 2 seeds at
             look 1 is a FLAG, not an extension
  checks     B4 (3) per-arm check afresh at each look (N3); the re-read under the FLOOR (N1): the largest of the
             class SD, the new-init SD, the failed pool's SD (at df_eff) and the failed own SD; a non-failed CHAT on a
             SIA contrast stays at u x SD_d; a re-read threshold never below the class reference's
  family     Holm over the 19 names (and their Tier 0 tests), a look-2 note; Tier 0 once on seeds 101-105, combined
             with the FINAL verdict only; OWN-SIZE rows; S018's depth reading; B1's REPLAY GATE
"""
import json
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze2_lib as A2  # noqa: E402
import screens2_seq as Q  # noqa: E402
import screens_lib as L  # noqa: E402

E3 = json.load(open(os.path.join(L.E3D, "results.json")))
P3 = json.load(open(os.path.join(L.E3D, "results_part3.json")))
NOISE, U = E3["noise_5M_250M"], E3["quantiles"]["ub80_df7"]
BASE = {"CHAT": 1.15, "PROSE": 1.38, "cccc": 1.2, "gutenberg": 1.5, "wikimedia": 1.4}
S5, S10 = list(Q.SEEDS1), list(Q.SEEDS1 + Q.SEEDS2)


def runs(shift: dict, noise=None, seeds=S5, per_key=None) -> tuple[dict, dict]:
    """arm = BASE x (1 + shift[key] + noise[i] (+ per_key[key][i])) per seed i; ref = BASE at every seed."""
    ref = {s: dict(BASE) for s in seeds}
    arm = {s: {k: v * (1 + shift.get(k, 0.0) + (noise[i] if noise else 0.0) + ((per_key or {}).get(k) or
                                                                                  [0.0] * len(seeds))[i])
               for k, v in BASE.items()} for i, s in enumerate(seeds)}
    return arm, ref


def rd(shift, cls="new init", look=1, noise=None, seeds=None, pooled=None, per_key=None):
    seeds = seeds or (S5 if look == 1 else S10)
    arm, ref = runs(shift, noise, seeds, per_key)
    return A2.read(arm, ref, cls, NOISE, P3, U, look, pooled, 5 if look == 2 else None)


@pytest.mark.parametrize("cls,look,want", [("SIA", 1, 0.394), ("new init", 1, 0.418), ("SIA", 2, 0.279),
                                           ("new init", 2, 0.289)])
def test_chat_thresholds_by_look(cls, look, want):
    r = rd({}, cls, look)["readings"]["CHAT"]
    assert abs(r["thr"] / BASE["CHAT"] * 100 - want) < 0.0005, r["thr"]
    p = rd({}, cls, look)["readings"]["PROSE"]
    rel, df = A2.ref_sd(cls, "PROSE", NOISE, P3, U)
    assert abs(p["thr"] - A2.t_ppf(0.975, df) * rel * BASE["PROSE"] / math.sqrt(p["k"])) < 1e-12   # C7's t, never c


def test_prose_guard_is_c7s_test_at_look_1():
    """A prose cost between C7's threshold and c1's (SIA, df 7: 0.347% .. 0.394% of BASE's PROSE scaled) is caught."""
    rel = A2.ref_sd("SIA", "PROSE", NOISE, P3, U)[0]
    cost = rel * (A2.t_ppf(0.975, 7) + Q.bounds(7, 5, 10)["c1"]) / 2 / math.sqrt(5)
    r = rd({"CHAT": -0.008, "PROSE": cost, "gutenberg": cost, "wikimedia": cost}, "SIA")
    assert r["readings"]["PROSE"]["label"] == "WORSE" and r["verdict"] == "GUARD-FAIL"


SPLIT5 = {"CHAT": [-0.01, -0.01, -0.01, -0.01, 0.005]}               # dbar -0.7%, one seed on the other side
SPLIT10 = {"CHAT": [-0.01] * 8 + [0.0025, 0.0025]}                   # dbar -0.75%, 8 of 10 negative


def test_look1_final_and_extension():
    assert rd({"CHAT": 0.006})["verdict"] == "REJECT" and rd({"CHAT": 0.006})["final"] is True
    r = rd({}, per_key=SPLIT5)                       # beyond c1 but not every seed: INCONCLUSIVE at look 1
    assert r["verdict"] == "INCONCLUSIVE" and r["extends"] is True and r["final"] is False
    assert rd({"CHAT": -0.0001})["verdict"] == "TIE" and not rd({"CHAT": -0.0001})["extends"]


def test_look2_sign_clause_and_final():
    big = [0.0] * 10
    eight = [-0.004] * 8 + [0.0005, 0.0005]           # 8 of 10 negative: not BETTER
    nine = [-0.004] * 9 + [0.0005]
    r8 = rd({}, "SIA", 2, big, per_key={"CHAT": eight})
    r9 = rd({}, "SIA", 2, big, per_key={"CHAT": nine})
    assert r8["readings"]["CHAT"]["label"] != "BETTER" and r9["readings"]["CHAT"]["label"] == "BETTER"
    assert r9["readings"]["CHAT"]["need"] == 9 and r9["final"] is True and r9["extends"] is False
    mid = rd({}, "new init", 2, per_key=SPLIT10)
    assert mid["verdict"] == "INCONCLUSIVE" and mid["final"] and "not resolved at 5M, k 10" in mid["labels"]
    p = mid["readings"]["CHAT"]["p_two_sided"]
    assert p >= 2 * Q.bounds(4, 5, 10)["a1"] - 1e-12                   # a look-2 p is never below 2 x a1


def test_look2_guard_needs_nine():
    cost = [0.006] * 8 + [-0.0001, -0.0001]
    r = rd({"CHAT": -0.01}, "SIA", 2, per_key={"PROSE": cost, "gutenberg": cost, "wikimedia": cost})
    assert r["readings"]["PROSE"]["label"] != "WORSE" and r["readings"]["PROSE"]["need"] == 9
    nine = [0.006] * 9 + [-0.0001]
    r9 = rd({"CHAT": -0.01}, "SIA", 2, per_key={"PROSE": nine, "gutenberg": nine, "wikimedia": nine})
    assert r9["readings"]["PROSE"]["label"] == "WORSE" and r9["verdict"] == "GUARD-FAIL"


def test_noisy_new_init_rereads_at_observed_sd_and_extends():
    noise = [0.012, -0.010, 0.015, -0.012, 0.011]
    r = rd({"CHAT": 0.006}, noise=noise)
    assert r["noise_check"]["CHAT"]["ok"] is False and A2.OWN in r["labels"] and "underpowered" in r["labels"]
    assert r["readings"]["CHAT"]["sd_rel"] > 0.01 and r["readings"]["CHAT"]["df"] == 4
    assert r["verdict"] == "INCONCLUSIVE" and r["extends"]


def test_per_arm_check_afresh_at_look_2():
    loud = [0.005, -0.005, 0.005, -0.005, 0.0] + [0.0] * 5  # fails at df 4 on seeds 101-105, passes at df 9 on ten
    r1 = rd({"CHAT": -0.008}, "new init", 1, per_key={"CHAT": loud[:5]})
    r2 = rd({"CHAT": -0.008}, "new init", 2, per_key={"CHAT": loud})
    assert r1["noise_check"]["CHAT"]["ok"] is False and r2["noise_check"]["CHAT"]["ok"] is True
    assert A2.OWN not in r2["labels"] and r2["readings"]["CHAT"]["df"] == 4


def test_pooled_failure_floor_and_df_eff():
    pooled = {"CHAT": {"ok": False, "sd_rel": 0.004, "df_eff": 24}, "PROSE": {"ok": True, "sd_rel": 0.001, "df_eff": 24}}
    r = rd({"CHAT": -0.006}, "SIA", pooled=pooled)
    assert A2.POOLED in r["labels"] and r["readings"]["CHAT"]["sd_rel"] == 0.004 and r["readings"]["CHAT"]["df"] == 24
    assert r["readings"]["PROSE"]["sd_rel"] == A2.ref_sd("new init", "PROSE", NOISE, P3, U)[0]   # larger than SIA's
    p2 = {"CHAT": {"ok": True, "sd_rel": 0.001, "df_eff": 24}, "PROSE": {"ok": False, "sd_rel": 0.003, "df_eff": 24}}
    r2 = rd({"CHAT": -0.006}, "SIA", pooled=p2)
    assert r2["readings"]["CHAT"]["sd_rel"] == A2.ref_sd("SIA", "CHAT", NOISE, P3, U)[0]      # never the new-init SD
    near = {"CHAT": {"ok": False, "sd_rel": A2.ref_sd("SIA", "CHAT", NOISE, P3, U)[0] * 1.01, "df_eff": 24},
            "PROSE": {"ok": True, "sd_rel": 0.001, "df_eff": 24}}
    r3 = rd({"CHAT": -0.006}, "SIA", pooled=near)
    cls_thr = Q.bounds(7, 5, 10)["c1"] * A2.ref_sd("SIA", "CHAT", NOISE, P3, U)[0] * BASE["CHAT"] / math.sqrt(5)
    assert r3["readings"]["CHAT"]["thr"] >= cls_thr - 1e-12            # the threshold floor binds at df 24
    clean = rd({"CHAT": -0.006}, "SIA", pooled={"CHAT": {"ok": True, "sd_rel": 0.0, "df_eff": 24}})
    assert clean["verdict"] == "NOMINATE" and "underpowered" not in clean["labels"]
    newinit = rd({"CHAT": -0.006}, "new init", pooled=pooled)
    assert A2.POOLED not in newinit["labels"]                           # the pool is SIA's alone


def test_divergence_and_dropped_reference():
    arm, ref = runs({"CHAT": 0.006})
    arm[103] = {"diverged": True}
    r = A2.read(arm, ref, "new init", NOISE, P3, U)
    assert "UNSTABLE" in r["labels"] and r["verdict"] == "REJECT"
    arm, ref = runs({"CHAT": 0.006})
    for s in (101, 102, 103, 104):
        ref[s] = {"diverged": True}
    r = A2.read(arm, ref, "new init", NOISE, P3, U)
    assert r["verdict"] == "INCONCLUSIVE" and not r["extends"] and A2.FLAG_K1 in r["labels"]


def test_holm19_and_tier0():
    assert len(A2.CONTRASTS) == 19
    h = A2.holm19({"S009": 0.001, "S019 E1": 0.04, "S009 Tier 0": 0.2}, {"S019 E1": 2})
    assert h["S009"]["holds"] and not h["S019 E1"]["holds"] and h["S019 E1"]["note"] == A2.HOLM_LOOK2
    with pytest.raises(ValueError):
        A2.holm19({"S019 replication": 0.01})
    arm = {s: 0.5 + (0.1 if s <= 105 else -9.0) for s in S10}
    ref = {s: 0.4 for s in S10}
    t = A2.tier0(arm, ref, 0.05, 7)
    assert t["seeds"] == S5 and t["label"] == "BETTER"                   # 106-110 never read by the rule
    ext = rd({}, per_key=SPLIT5)
    with pytest.raises(ValueError):
        A2.combined(ext, "BETTER")
    fin = rd({}, "new init", 2, per_key=SPLIT10)
    assert A2.combined(fin, "BETTER") == "NOMINATE-MARGIN" and A2.combined(rd({"CHAT": -0.01}), "WORSE") == "CONFLICT"


@pytest.mark.parametrize("df", [4, 7])
def test_tier0_is_c7s_single_look(df):
    """TIER 0 UNDER TWO LOOKS (round 3, N2): C7's single-look t(0.975, df), never c1, with C7's every-seed clause."""
    sd, se = 0.05, 0.05 / math.sqrt(5)
    t975, c1 = A2.t_ppf(0.975, df), Q.bounds(df, 5, 10)["c1"]
    assert c1 > t975
    ref = {s: 0.4 for s in S5}
    mid = {s: 0.4 + (t975 + c1) / 2 * se for s in S5}               # beyond C7's threshold, short of c1's
    t = A2.tier0(mid, ref, sd, df)
    assert t["label"] == "BETTER" and abs(t["thr"] - t975 * se) < 1e-15
    low = {s: 0.4 - (t975 + c1) / 2 * se for s in S5}
    assert A2.tier0(low, ref, sd, df)["label"] == "WORSE"
    one = {s: 0.4 + (5 * se if s != 105 else -0.001) for s in S5}    # dbar beyond any threshold, one seed across
    assert A2.tier0(one, ref, sd, df)["dbar"] > c1 * se and A2.tier0(one, ref, sd, df)["label"] == "UNRESOLVED"
    one_w = {s: 0.4 - (5 * se if s != 105 else -0.001) for s in S5}
    assert A2.tier0(one_w, ref, sd, df)["label"] == "UNRESOLVED"


def test_per_arm_check_at_look_2_uses_df_9():
    """N3: look 2 checks its ten d_s at df 9 (bound 1.371), not at look 1's df 4 (1.540)."""
    ref = A2.ref_sd("new init", "CHAT", NOISE, P3, U)[0]
    a = 1.45 * ref / math.sqrt(10 / 9)                                # SD 1.45 x the reference, between the bounds
    r = rd({"CHAT": -0.008}, "new init", 2, per_key={"CHAT": [a, -a] * 5})
    chk = r["noise_check"]["CHAT"]
    assert chk["df"] == 9 and abs(chk["sd_rel"] / ref - 1.45) < 1e-9 and chk["ok"] is False
    assert abs(chk["limit_rel"] - ref * A2.A.sd_bound(9)) < 1e-15 and A2.OWN in r["labels"]


def test_holm19_look2_note_only_when_it_does_not_hold():
    h = A2.holm19({"S009": 0.0001, "S010": 0.2}, {"S009": 2, "S010": 2})
    assert h["S009"]["holds"] and "note" not in h["S009"]
    assert not h["S010"]["holds"] and h["S010"]["note"] == A2.HOLM_LOOK2


def test_own_size_rows():
    assert A2.own_size("S014", "REJECT") == A2.RUNS and A2.own_size("S011", "REJECT") == A2.NOTRUN
    assert A2.own_size("S012", "TIE") == A2.TIER0 and A2.own_size("S016", "TIE") == A2.NOTRUN
    assert A2.own_size("S018", "HOLDS") == A2.RUNS and A2.own_size("S018", "LAYER FREE") == A2.NOTRUN
    assert A2.own_size("S019 E1", "REJECT") == A2.PROPOSES and A2.own_size("S020 V3", "TIE") == A2.S020_TIE
    assert A2.own_size("S020 V1", "TIE") == A2.S020_TIE and A2.own_size("S020 V1", "NOMINATE") == A2.RUNS
    assert A2.own_size("S020 V1", "REJECT") == A2.NOTRUN and A2.own_size("S021 H1", "NOMINATE") == A2.NOTRUN
    assert set(A2.OWN_SIZE) == {c if c.split()[0] in ("S013", "S019", "S020", "S021") else c.split()[0]
                                for c in A2.CONTRASTS}


@pytest.mark.parametrize("args,want", [
    (("REJECT", "NOMINATE", "TIE", "UNRESOLVED", "EQUAL"), "HOLDS"),
    (("REJECT", "NOMINATE", "TIE", "LATER", "EQUAL"), "NOT RESOLVED"),
    (("REJECT", "TIE", "TIE", "EARLIER", "HIGHER"), "COST SMALL (NOT RESOLVED)"),
    (("TIE", "TIE", "TIE", "UNRESOLVED", "EQUAL"), "LAYER FREE"),
    (("TIE", "TIE", "NOMINATE", "EARLIER", "LOWER"), "NOT RESOLVED"),
    (("NOMINATE", "REJECT", "NOMINATE", "EARLIER", "HIGHER"), "LAYER FREE"),
    (("TIE", "TIE", "REJECT", "EARLIER", "HIGHER"), "FAILS AT 5M"),
    (("INCONCLUSIVE", "NOMINATE", "TIE", "UNRESOLVED", "EQUAL"), "NOT RESOLVED")])
def test_depth_outcomes(args, want):
    assert A2.depth(*args) == want


def test_replay_gate():
    rep = E3["replay"]
    sd = rep["F(CHAT)"]["sigma_rep_rel"]
    base1 = {s: dict(BASE) for s in S5}
    quiet = {s: {k: v * (1 + (0.5 * sd if i % 2 else -0.5 * sd)) for k, v in BASE.items()} for i, s in enumerate(S5)}
    shifted = {s: {k: v * (1 + 3 * sd) for k, v in BASE.items()} for s in S5}
    assert A2.replay_gate(quiet, base1, rep)["flag"] is False
    g = A2.replay_gate(shifted, base1, rep)
    assert g["flag"] is True and g["CHAT"]["beyond"] and len(g["CHAT"]["seed_t"]) == 5
    one = A2.replay_gate({101: {k: v * (1 + 6 * sd) for k, v in BASE.items()}}, {101: dict(BASE)}, rep)
    assert one["flag"] is True and one["seeds"] == [101]                 # LOOK-2 ENVIRONMENT's k 1 replay
    assert A2.replay_gate({}, base1, rep)["flag"] is True


def test_look2_reread_reads_at_c2_at_the_df_in_use():
    """A look-2 re-read reads at look 2's c2 at the df in use, never at look 1's boundary (STILL OWED's mutant "a
    look-2 re-read at c1"; SCREENS2.txt THE RULE'S MONTE CARLO): here the failed pool's SD at df_eff 26."""
    pooled = {"CHAT": {"ok": False, "sd_rel": 0.004, "df_eff": 26}, "PROSE": {"ok": True, "sd_rel": 0.0, "df_eff": 26}}
    arm, ref = runs({"CHAT": -0.006}, seeds=S10)
    r = A2.read(arm, ref, "SIA", NOISE, P3, U, 2, pooled, 5)
    c = r["readings"]["CHAT"]
    assert A2.POOLED in r["labels"] and c["look"] == 2 and c["df"] == 26 and c["sd_rel"] == 0.004
    assert c["c"] == Q.bounds(26, 5, 10)["c2"] != Q.bounds(26, 5, 10)["c1"]
