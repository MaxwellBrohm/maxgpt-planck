"""K1 build WP7: k1read.py k1's decisions on hand numbers per arm and seed (no rows): the E19 (b) table cell by cell,
NOT-LOADED's and the F0 floor's precedence, CE-DISAGREE, thr at df 4, the K1-X boundary, diverged seeds (E12), both
Holm readings, and the Physics wording rule. The full-size reading is test_k1reading.py's."""
import math
import statistics as st

import pytest

import k1read as R

SEEDS = (201, 202, 203)
F0_SID = (0.80, 0.81, 0.79)
D = {"LOWER": (-0.06, -0.05, -0.04), "HIGHER": (0.06, 0.05, 0.04), "EQUAL": (0.001, -0.001, 0.0005),
     "UNRESOLVED": (0.02, -0.03, 0.01)}
FL_D = (-0.02, -0.01, -0.02)
K0_PARTIAL = {"R_cap": 0.60, "label": "PARTIAL"}
P = {"FH": 4_000_000, "FL": 4_000_000}
EXPECT = {("LOWER", "LOWER"): "CROWD-OUT", ("LOWER", "EQUAL"): "NAME-TRANSFER", ("LOWER", "HIGHER"): "INCONCLUSIVE",
          ("LOWER", "UNRESOLVED"): "NAME-TRANSFER", ("EQUAL", "LOWER"): "CROWD-OUT (TRAINED NAMES)",
          ("EQUAL", "EQUAL"): "NO-CROWD-OUT", ("EQUAL", "HIGHER"): "INCONCLUSIVE",
          ("EQUAL", "UNRESOLVED"): "INCONCLUSIVE", ("HIGHER", "LOWER"): "INCONCLUSIVE",
          ("HIGHER", "EQUAL"): "INCONCLUSIVE", ("HIGHER", "HIGHER"): "FACTS-HELP",
          ("HIGHER", "UNRESOLVED"): "INCONCLUSIVE", ("UNRESOLVED", "LOWER"): "CROWD-OUT (TRAINED NAMES)",
          ("UNRESOLVED", "EQUAL"): "INCONCLUSIVE", ("UNRESOLVED", "HIGHER"): "INCONCLUSIVE",
          ("UNRESOLVED", "UNRESOLVED"): "INCONCLUSIVE"}


def nums(sid, sids, s_low, s_mid, bio=0.0, ce_with=False, ce_s_with=False, base=None):
    """One run's numbers; CE_C = 2 - 1.9 x LIK moves against LIK (agreeing), unless *_with: then CE_C sits under the
    F0 run's at seed base by 0.5 x the LIK gap (CE moves with LIK: CE-DISAGREE)."""
    ce = lambda x, w: 2.0 - 1.9 * base - 0.5 * (base - x) if w else 2.0 - 1.9 * x           # noqa: E731
    d = {"S_ID": sid, "CE_ID": ce(sid, ce_with), "S_ID_S": sids, "CE_S": ce(sids, ce_s_with), "S_low": s_low,
         "S_mid": s_mid, "bio_acc": bio}
    for f in R.FAMS:
        d.update({f"LIK_{f}": sid, f"CE_{f}": ce(sid, ce_with), f"LIK_S_{f}": sids, f"CE_S_{f}": ce(sids, ce_s_with)})
    return d


def vals(v="LOWER", vs="LOWER", fh_bits=(1_000_000, 1_000_000), f0_bits=(100_000, 100_000), fl_bits=(600_000, 0),
         f0_bio=(0.0, 0.0, 0.0), **kw):
    """F0 at F0_SID; FH at F0_SID + D[v] on S_ID and + D[vs] on S_ID-S; FL at FL_D on both."""
    out = {"F0": {}, "FL": {}, "FH": {}}
    for i, s in enumerate(SEEDS):
        b = F0_SID[i]
        out["F0"][s] = nums(b, b, *f0_bits, bio=f0_bio[i])
        out["FL"][s] = nums(b + FL_D[i], b + FL_D[i], *fl_bits)
        out["FH"][s] = nums(b + D[v][i], b + D[vs][i], *fh_bits, base=b, **kw)
    return out


@pytest.mark.parametrize("cell", sorted(EXPECT))
def test_every_cell_of_the_table(cell):
    """E19 (b): each (S_ID, S_ID-S) pair of FH - F0 verdicts reads its cell; FH LOADED, F0 at the floor."""
    r = R.decide(vals(*cell), K0_PARTIAL, P)
    assert (r["verdict_raw"]["S_ID"], r["verdict_raw"]["S_ID_S"]) == cell
    assert r["verdict"] == EXPECT[cell] and r["manip"]["LOADED_FH"] and r["manip"]["floor_failed"] == []
    assert r["labels"][:2] == ["K0-cap PARTIAL", "LOADED(FH) term: relative 0.6 x R_cap"]
    assert (r["monotone"] is None) == (EXPECT[cell] != "CROWD-OUT")


def test_not_loaded_overrides_a_lower():
    """FH 200,000 bits over F0's 200,000: x = 0 < 0.36. A LOWER/LOWER reads NOT-LOADED, never CROWD-OUT."""
    r = R.decide(vals("LOWER", "LOWER", fh_bits=(100_000, 100_000)), K0_PARTIAL, P)
    assert r["verdict_raw"] == {"S_ID": "LOWER", "S_ID_S": "LOWER"}
    assert r["verdict"] == "NOT-LOADED" and not r["manip"]["LOADED_FH"]
    assert "NOT-LOADED: the S_ID contrasts are reported at the load reached" in r["labels"]
    assert r["k1x_trigger"] is False


def test_floor_failed_reads_inconclusive_first():
    """F0 BIO_acc 0.02 at seed 202 (0.0099 elsewhere): INCONCLUSIVE labelled F0-NOT-AT-FLOOR, ahead of NOT-LOADED
    and of the table's CROWD-OUT."""
    r = R.decide(vals("LOWER", "LOWER", f0_bio=(0.0099, 0.02, 0.0)), K0_PARTIAL, P)
    assert r["manip"]["floor_failed"] == [202] and r["manip"]["seeds"]["201"]["floor_pass"] is True
    assert r["verdict"] == "INCONCLUSIVE" and "F0-NOT-AT-FLOOR" in r["labels"]
    r = R.decide(vals("LOWER", "LOWER", fh_bits=(0, 0), f0_bio=(0.0, 0.02, 0.0)), K0_PARTIAL, P)
    assert r["verdict"] == "INCONCLUSIVE" and "F0-NOT-AT-FLOOR" in r["labels"] and not r["manip"]["LOADED_FH"]


def test_ce_disagree_turns_a_lower_into_unresolved():
    """S_ID LOWER whose CE_C falls too reads UNRESOLVED labelled CE-DISAGREE (raw LOWER kept). On S_ID-S alone,
    LOWER/LOWER then reads NAME-TRANSFER, only through the UNRESOLVED column."""
    r = R.decide(vals("LOWER", "LOWER", ce_with=True), K0_PARTIAL, P)
    k = r["kr"]["S_ID"]["FH-F0"]
    assert (k["verdict"], k.get("raw_verdict"), k["labels"]) == ("UNRESOLVED", "LOWER", ["CE-DISAGREE"])
    assert k["ce_c"]["dbar"] < 0 and r["verdict"] == "CROWD-OUT (TRAINED NAMES)"
    r = R.decide(vals("LOWER", "LOWER", ce_s_with=True), K0_PARTIAL, P)
    assert r["verdict_raw"] == {"S_ID": "LOWER", "S_ID_S": "UNRESOLVED"}
    assert "CE-DISAGREE" in r["kr"]["S_ID_S"]["FH-F0"]["labels"] and r["verdict"] == "NAME-TRANSFER"


def test_thr_at_df4_by_hand():
    """SD_ref pooled over FH - F0 and FL - F0 on S_ID (df 2 + 2), thr = 2.776 x SD_ref / sqrt 3; delta 3 points:
    FL's dbar -0.0167 beats thr but not delta, and |dbar| + thr = 0.0298 < 0.03 reads EQUAL."""
    r = R.decide(vals("LOWER", "LOWER"), K0_PARTIAL, P)
    a, b = D["LOWER"], FL_D
    ss = sum((x - st.mean(a)) ** 2 for x in a) + sum((x - st.mean(b)) ** 2 for x in b)
    sd = math.sqrt(ss / 4)
    k, kl = r["kr"]["S_ID"]["FH-F0"], r["kr"]["S_ID"]["FL-F0"]
    assert (k["df"], k["sd_ref"]) == (4, pytest.approx(sd))
    assert k["thr"] == pytest.approx(2.776445 * sd / math.sqrt(3), rel=1e-6) and kl["thr"] == k["thr"]
    assert k["dbar"] == pytest.approx(-0.05) and k["verdict"] == "LOWER"
    assert kl["dbar"] == pytest.approx(-0.05 / 3) and -kl["dbar"] > kl["thr"] and kl["verdict"] == "EQUAL"
    assert abs(kl["dbar"]) + kl["thr"] == pytest.approx(0.02976, abs=1e-5)
    assert (k["delta"], r["kr"]["S_ID_S"]["FH-F0"]["df"]) == (0.03, 4)


def test_k1x_boundary():
    """E21: -0.015 inclusive on an INCONCLUSIVE; both CROWD-OUT words trigger; NAME-TRANSFER and NOT-LOADED never."""
    assert R.k1x("INCONCLUSIVE", -0.015) and not R.k1x("INCONCLUSIVE", -0.0149) and not R.k1x("INCONCLUSIVE", None)
    assert R.k1x("CROWD-OUT", 0.5) and R.k1x("CROWD-OUT (TRAINED NAMES)", 0.5)
    assert not R.k1x("NAME-TRANSFER", -0.5) and not R.k1x("NOT-LOADED", -0.5) and not R.k1x("NO-CROWD-OUT", -0.5)
    r = R.decide(vals("LOWER", "HIGHER"), K0_PARTIAL, P)
    assert r["verdict"] == "INCONCLUSIVE" and r["k1x_trigger"] is True
    assert r["gap_B"] == pytest.approx(0.06)


def test_manipulation_by_hand():
    """x_FH = (S_FH - S_F0) / P_FH on {low, mid}; x_FL = (S_FL - S_F0 on low) / P_FL; shares of nominal both ways."""
    r = R.decide(vals("LOWER", "LOWER", fh_bits=(900_000, 1_600_000), f0_bits=(150_000, 250_000),
                      fl_bits=(700_000, 90_000)), K0_PARTIAL, {"FH": 5_000_000, "FL": 4_000_000})
    s = r["manip"]["seeds"]["202"]
    assert s["x_FH"] == pytest.approx((2_500_000 - 400_000) / 5_000_000)
    assert s["x_FL"] == pytest.approx((700_000 - 150_000) / 4_000_000)
    assert (s["floor_FH"], s["floor_FL"]) == (400_000, 150_000)
    assert s["share_FH"] == pytest.approx(2_500_000 / 4_092_000)
    assert s["share_net_FH"] == pytest.approx(2_100_000 / 4_092_000)
    assert s["share_FL"] == pytest.approx(700_000 / 1_023_000)
    assert s["share_net_FL"] == pytest.approx(550_000 / 1_023_000)
    m = r["manip"]
    assert (m["thr"], m["term"], m["thr_min_formula"], m["thr_FL"]) == (pytest.approx(0.36), "relative 0.6 x R_cap",
                                                                         pytest.approx(0.36), 0.10)
    assert m["LOADED_FH"] and m["LOADED_FL"]


def test_loaded_needs_every_seed():
    """FH loaded at 201 and 202 only (seed 203's FH bits equal F0's): LOADED(FH) false, NOT-LOADED."""
    v = vals("LOWER", "LOWER")
    v["FH"][203]["S_low"], v["FH"][203]["S_mid"] = 100_000, 100_000
    r = R.decide(v, K0_PARTIAL, P)
    assert [r["manip"]["seeds"][str(s)]["loaded_FH"] for s in SEEDS] == [True, True, False]
    assert r["verdict"] == "NOT-LOADED"
    v = vals("LOWER", "LOWER")
    v["FL"][202]["S_low"] = 100_000
    r = R.decide(v, K0_PARTIAL, P)
    assert [r["manip"]["seeds"][str(s)]["loaded_FL"] for s in SEEDS] == [True, False, True]
    assert not r["manip"]["LOADED_FL"] and r["verdict"] == "CROWD-OUT" and r["monotone"]["FL_loaded"] is False


def test_calibrated_takes_the_absolute_term():
    """A CALIBRATED K0-cap at 0.80: thr 0.50 (E9 (a)). FH at 0.49 bits/param passes the formula's min(0.50, 0.48)
    and fails E9's 0.50: NOT-LOADED."""
    v = vals("LOWER", "LOWER", fh_bits=(1_000_000, 1_160_000))
    r = R.decide(v, {"R_cap": 0.80, "label": "CALIBRATED"}, P)
    assert r["manip"]["seeds"]["201"]["x_FH"] == pytest.approx(0.49)
    assert (r["manip"]["thr"], r["manip"]["term"], r["verdict"]) == (0.50, "absolute 0.50", "NOT-LOADED")
    assert r["labels"][:2] == ["K0-cap CALIBRATED", "LOADED(FH) term: absolute 0.50"]


def test_a_diverged_fh_seed():
    """FH seed 202 diverged: not loaded there (NOT-LOADED), its contrast UNSTABLE with -inf at 202, and the pool
    holds FL - F0 alone: df 2 printed (E12 (c1))."""
    v = vals("LOWER", "LOWER")
    v["FH"][202] = None
    r = R.decide(v, K0_PARTIAL, P)
    k = r["kr"]["S_ID"]["FH-F0"]
    assert r["verdict"] == "NOT-LOADED" and r["manip"]["seeds"]["202"]["x_FH"] is None
    assert "UNSTABLE" in k["labels"] and k["d"][202] == -math.inf
    assert (k["df"], r["kr"]["S_ID"]["FL-F0"]["df"]) == (2, 2)
    assert "FH seed 202 DIVERGED: not loaded (SPEC 10's worst value)" in r["labels"]
    assert r["gap_B"] == pytest.approx(0.06)


def test_a_diverged_f0_seed():
    """F0 seed 203 diverged (E12 (b3)): both arms read not loaded at 203, so NOT-LOADED; its floor is not read
    (no fail); the seed drops from both contrasts (k 2 each, df 2)."""
    v = vals("LOWER", "LOWER")
    v["F0"][203] = None
    r = R.decide(v, K0_PARTIAL, P)
    s = r["manip"]["seeds"]["203"]
    assert (s["loaded_FH"], s["loaded_FL"], s["floor_pass"], s["x_FH"]) == (False, False, None, None)
    assert r["manip"]["floor_failed"] == [] and r["verdict"] == "NOT-LOADED"
    assert "F0 seed 203 DIVERGED: FH and FL read not loaded at this seed (E12 (b3))" in r["labels"]
    k = r["kr"]["S_ID"]["FH-F0"]
    assert (k["k"], k["df"], k["seeds"]) == (2, 2, [201, 202])


def test_both_holm_readings():
    """K1 notes' Holm over the 12 K-EVAL-ID family contrasts and SPEC 10's over every contrast that ran (4 primary,
    12 + 12 family), each with its source; CE_C never enters."""
    r = R.decide(vals("LOWER", "LOWER"), K0_PARTIAL, P)
    assert set(r["holm"]) == {"k1n_126_family", "spec_479_all"}
    h1, h2 = r["holm"]["k1n_126_family"], r["holm"]["spec_479_all"]
    assert h1["source"].startswith("K1 notes") and h2["source"].startswith("SPEC 10")
    assert sorted(h1["p"]) == sorted(f"K-EVAL-ID {f} {c}" for f in "RUBFAP" for c in ("FH-F0", "FL-F0"))
    assert len(h2["p"]) == 28 and {"S_ID FH-F0", "S_ID_S FL-F0", "K-EVAL-S P FL-F0"} <= set(h2["p"])
    assert not [k for k in h2["p"] if "CE" in k] and set(h1["holds"]) == set(h1["p"])
    assert h1["p"]["K-EVAL-ID R FH-F0"] == r["kr"]["family"]["R"]["FH-F0"]["p"] is not None
    assert h2["holds"]["S_ID FH-F0"] is True


def test_crowd_out_monotone_and_fl_status():
    r = R.decide(vals("LOWER", "LOWER"), K0_PARTIAL, P)
    mo = r["monotone"]
    assert r["verdict"] == "CROWD-OUT" and mo["monotone"] is True and mo["FL_loaded"] is True
    assert (mo["dbar_FH"], mo["dbar_FL"]) == (pytest.approx(-0.05), pytest.approx(-0.05 / 3))
    v = vals("LOWER", "LOWER")
    for i, s in enumerate(SEEDS):
        v["FL"][s]["S_ID"] = F0_SID[i] + (-0.08, -0.07, -0.06)[i]
    assert R.decide(v, K0_PARTIAL, P)["monotone"]["monotone"] is False


def test_physics_wording_only_under_the_absolute_term():
    m = R.decide(vals("LOWER", "LOWER"), K0_PARTIAL, P)["manip"]
    rel = "\n".join(R.load_lines(m))
    assert "bits/param" in rel and "of R_cap" in rel and "1 bit/param" not in rel
    m = R.decide(vals("LOWER", "LOWER"), {"R_cap": 0.80, "label": "CALIBRATED"}, P)["manip"]
    assert "against Physics' 1 bit/param" in "\n".join(R.load_lines(m))


def test_k1_loaded_at_equality():
    """K1 notes' ">=" on both arms, K1's own per-seed reading: FH at exactly 0.50 under the absolute term ((2,100,000 -
    100,000) / 4,000,000), FL at exactly 0.10 ((450,000 - 50,000) / 4,000,000); and FH at exactly 0.6 x R_cap under
    the relative term (S = thr x 2^22 over P = 2^22, floor 0): LOADED on every seed."""
    v = vals("LOWER", "LOWER", fh_bits=(1_000_000, 1_100_000), f0_bits=(50_000, 50_000), fl_bits=(450_000, 0))
    m = R.decide(v, {"R_cap": 0.80, "label": "CALIBRATED"}, P)["manip"]
    for s in ("201", "202", "203"):
        x = m["seeds"][s]
        assert (x["x_FH"], x["x_FL"]) == (0.50, R.FL_THR) and x["loaded_FH"] and x["loaded_FL"]
    assert m["LOADED_FH"] and m["LOADED_FL"]
    thr = R.REL * 0.5
    v = vals("LOWER", "LOWER", fh_bits=(thr * 2 ** 22, 0.0), f0_bits=(0.0, 0.0))
    m = R.decide(v, {"R_cap": 0.5, "label": "PARTIAL"}, {"FH": 2 ** 22, "FL": 4_000_000})["manip"]
    assert m["thr"] == thr and m["seeds"]["202"]["x_FH"] == thr and m["LOADED_FH"]


def test_lang_cost_reads_a_diverged_fh_seed_as_worst():
    """E22 with FH seed 202 diverged: its bpb difference reads +inf (the worst), so with FH 0.001 over F0 at 201 and
    203 the cost reads worse on both classes."""
    v = vals("LOWER", "LOWER")
    for i, s in enumerate(SEEDS):
        v["F0"][s]["bpb"] = {"CHAT": 1.15 + i / 100, "PROSE": 1.38}
        v["FH"][s]["bpb"] = {"CHAT": 1.151 + i / 100, "PROSE": 1.381}
    v["FH"][202] = None
    e3 = {n: {"df": 7, "SD_d_rel": 0.0024} for n in ("F(CHAT)", "F(PROSE)")}
    c = R.lang_cost(v, e3)
    for n in ("F(CHAT)", "F(PROSE)"):
        assert c[n]["d"][202] == math.inf and c[n]["d"][201] == pytest.approx(0.001)
        assert c[n]["worse"] is True and c[n]["labels"] == ["GENERAL-LANGUAGE COST"]


def test_monotone_at_equal_dbars():
    """E20 (a)'s "<=" at both ends: FL's S_ID equal to FH's (dbar(FH - F0) == dbar(FL - F0) < 0) reads monotone, and
    so does FL's S_ID equal to F0's (dbar(FL - F0) == 0)."""
    for to in ("FH", "F0"):
        v = vals("LOWER", "LOWER")
        for s in SEEDS:
            v["FL"][s]["S_ID"] = v[to][s]["S_ID"]
        r = R.decide(v, K0_PARTIAL, P)
        mo = r["monotone"]
        assert r["verdict"] == "CROWD-OUT" and mo["dbar_FL"] == (mo["dbar_FH"] if to == "FH" else 0.0)
        assert mo["monotone"] is True, to


LATE = {"F0": ((7344, 100_000, 100_000), (7497, 150_000, 150_000)),
        "FH": ((7344, 1_200_000, 1_000_000), (7497, 200_000, 200_000)),
        "FL": ((7344, 600_000, 0), (7550, 160_000, 0))}
P_LATE = {"FH": 5_000_000, "FL": 4_000_000}


def with_late(v, late=LATE):
    """LATE on every run; F0 seed 201's S_low 50,000 higher at both positions (each seed reads its own F0)."""
    for a, pair in late.items():
        for s in SEEDS:
            if v[a][s] is not None:
                up = 50_000 if (a, s) == ("F0", 201) else 0
                v[a][s]["late"] = {str(st): {"S_low": lo + up, "S_mid": mi} for st, lo, mi in pair}
    return v


def test_late_manipulation_by_hand():
    """R12: at each late position F0's floor of the same seed at the same position (earlier with earlier), the final's
    P_used and thresholds: FH earlier (2,200,000 - 200,000) / 5,000,000 = 0.40 >= 0.36, later (400,000 - 300,000) /
    5,000,000 = 0.02; FL earlier (600,000 - 100,000) / 4,000,000 = 0.125 >= 0.10 (under FH's 0.36), later
    (160,000 - 150,000) / 4,000,000. FL's later step 7550 is not F0's 7497: labelled, on the line and in its labels.
    Last block: both arms at every seed and both positions, exactly at, 0.01 under, 0.01 over and 0.30 over the
    final's threshold (PARTIAL 0.36, CALIBRATED 0.50, UNDER-LOADS 0.24) and FL_THR: the threshold, its >= and P_used.
    Then one count (1 / P_used) under and at or just over each threshold, also at R_cap 0.637 (threshold 0.3822, off
    the 0.01 grid) and UNDER-LOADS R_cap 0.15 (0.09, under FL_THR): no rounding, tolerance or cap in the late reading.
    Last: both arms far under F0's floor read a negative x, not loaded."""
    r = R.decide(with_late(vals("LOWER", "LOWER")), K0_PARTIAL, P_LATE)
    e, la = r["manip"]["seeds"]["202"]["late"]["earlier"], r["manip"]["seeds"]["202"]["late"]["later"]
    assert e["steps"] == {"F0": 7344, "FH": 7344, "FL": 7344} and la["steps"] == {"F0": 7497, "FH": 7497, "FL": 7550}
    assert (e["x_FH"], e["x_FL"], la["x_FH"], la["x_FL"]) == (
        pytest.approx(0.40), pytest.approx(0.125), pytest.approx(0.02), pytest.approx(10_000 / 4_000_000))
    assert (e["floor_FH"], e["floor_FL"], la["floor_FH"], la["floor_FL"]) == (200_000, 100_000, 300_000, 150_000)
    assert e["loaded_if_read_here"] == {"FH": True, "FL": True} and la["loaded_if_read_here"] == {"FH": False,
                                                                                                  "FL": False}
    assert (e["labels"], e["reason"], la["reason"]) == ([], {}, {})
    assert la["labels"] == [f"{R.LATE_DIFFER} (arm FL 7550, F0 7497)"]
    assert [x for x in r["labels"] if R.LATE_DIFFER in x] == [
        f"seed {s} later late step: {R.LATE_DIFFER} (arm FL 7550, F0 7497)" for s in SEEDS]
    e1 = r["manip"]["seeds"]["201"]["late"]["earlier"]
    assert (e1["floor_FH"], e1["floor_FL"], e1["x_FH"]) == (250_000, 150_000, pytest.approx(1_950_000 / 5_000_000))
    at = R.decide(with_late(vals("LOWER", "LOWER"), {**LATE, "FL": ((7344, 500_000, 0), (7550, 160_000, 0))}),
                  K0_PARTIAL, P_LATE)["manip"]["seeds"]["202"]["late"]["earlier"]
    assert at["x_FL"] == R.FL_THR and at["loaded_if_read_here"]["FL"] is True
    mid = R.decide(with_late(vals("LOWER", "LOWER"), {**LATE, "FH": (LATE["FH"][0], (7497, 700_000, 600_000))}),
                   K0_PARTIAL, P_LATE)["manip"]
    ml = mid["seeds"]["202"]["late"]["later"]     # FH between FL's 0.10 and its own threshold: the final's, not FL's
    assert ml["x_FH"] == pytest.approx(0.20) and R.FL_THR < 0.20 < mid["thr"]
    assert ml["loaded_if_read_here"]["FH"] is False
    cal = {"R_cap": 0.60, "label": "CALIBRATED"}      # seed 202 at 0.20, 0.40 and 0.50 under both labels
    for k0, thr, want in ((K0_PARTIAL, 0.36, (False, True, True)), (cal, 0.50, (False, False, True))):
        for d, w in zip((1_000_000, 2_000_000, 2_500_000), want):     # x_FH 0.20, 0.40, 0.50 on seed 202
            lt = {**LATE, "FH": ((7344, 200_000 + d, 0), (7497, 300_000 + d, 0))}
            mm = R.decide(with_late(vals("LOWER", "LOWER"), lt), k0, P_LATE)["manip"]
            assert mm["thr"] == pytest.approx(thr)
            for pos in R.LATE_POS:
                q = mm["seeds"]["202"]["late"][pos]
                assert (q["x_FH"], q["loaded_if_read_here"]["FH"]) == (pytest.approx(d / 5_000_000), w), (thr, d, pos)
    und = {"R_cap": 0.40, "label": "UNDER-LOADS"}
    for k0 in (K0_PARTIAL, cal, und):     # at, 0.01 under, 0.01 over and 0.30 over each threshold: every seed, position
        thr = R.thr_of(k0["R_cap"], k0["label"])["thr"]
        for dx in (0.0, -0.01, 0.01, 0.30):
            g, f = round((thr + dx) * 5_000_000), round((R.FL_THR + dx) * 4_000_000)
            v = with_late(vals("LOWER", "LOWER"), {
                "F0": LATE["F0"], "FH": ((7344, 200_000 + g, 0), (7497, 300_000 + g, 0)),
                "FL": ((7344, 100_000 + f, 0), (7497, 150_000 + f, 0))})
            for a in ("FH", "FL"):
                for x in v[a][201]["late"].values():
                    x["S_low"] += 50_000      # F0 201's floor is 50,000 higher: the same x at every seed
            mm = R.decide(v, k0, P_LATE)["manip"]
            assert mm["thr"] == thr
            for sd in SEEDS:
                for pos in R.LATE_POS:
                    q = mm["seeds"][str(sd)]["late"][pos]
                    assert (q["x_FH"], q["x_FL"], q["loaded_if_read_here"]) == (
                        g / 5_000_000, f / 4_000_000, {"FH": dx >= 0, "FL": dx >= 0}), (k0["label"], dx, sd, pos)
    off, low = {"R_cap": 0.637, "label": "PARTIAL"}, {"R_cap": 0.15, "label": "UNDER-LOADS"}
    for k0 in (K0_PARTIAL, cal, und, off, low):
        thr = R.thr_of(k0["R_cap"], k0["label"])["thr"]
        for c in (0, -1):        # the count at or just over, then one count under, each threshold
            g, f = round(thr * 5_000_000) + c, round(R.FL_THR * 4_000_000) + c
            g += (g / 5_000_000 < thr) if c == 0 else 0
            v = with_late(vals("LOWER", "LOWER"), {
                "F0": LATE["F0"], "FH": ((7344, 200_000 + g, 0), (7497, 300_000 + g, 0)),
                "FL": ((7344, 100_000 + f, 0), (7497, 150_000 + f, 0))})
            for a in ("FH", "FL"):
                for x in v[a][201]["late"].values():
                    x["S_low"] += 50_000
            mm = R.decide(v, k0, P_LATE)["manip"]
            for sd in SEEDS:
                for pos in R.LATE_POS:
                    q = mm["seeds"][str(sd)]["late"][pos]
                    assert (q["x_FH"], q["x_FL"], q["loaded_if_read_here"]) == (
                        g / 5_000_000, f / 4_000_000, {"FH": c == 0, "FL": c == 0}), (k0["R_cap"], c, sd, pos)
    under = {**LATE, "F0": ((7344, 2_100_000, 100_000), (7497, 2_150_000, 150_000))}     # arms far under F0's floor
    neg = R.decide(with_late(vals("LOWER", "LOWER"), under), K0_PARTIAL, P_LATE)["manip"]["seeds"]["202"]["late"]
    neg = neg["later"]
    assert (neg["x_FH"], neg["x_FL"], neg["loaded_if_read_here"]) == (
        -1_900_000 / 5_000_000, -1_990_000 / 4_000_000, {"FH": False, "FL": False})


def strip_late(r):
    for x in r["manip"]["seeds"].values():
        x.pop("late")
    return r


def test_late_loaded_decides_nothing():
    """E11: FH's later checkpoint reads not loaded (0.02) while the final is LOADED; with it at 0.40 instead nothing
    but the late block differs: no label, verdict, LOADED, K1-X flag or monotone statement moves."""
    lo = R.decide(with_late(vals("LOWER", "LOWER")), K0_PARTIAL, P_LATE)
    hi = R.decide(with_late(vals("LOWER", "LOWER"), {**LATE, "FH": (LATE["FH"][0], (7497, 1_300_000, 1_000_000))}),
                  K0_PARTIAL, P_LATE)
    assert [lo["manip"]["seeds"][str(s)]["late"]["later"]["loaded_if_read_here"]["FH"] for s in SEEDS] == [False] * 3
    assert [hi["manip"]["seeds"][str(s)]["late"]["later"]["loaded_if_read_here"]["FH"] for s in SEEDS] == [True] * 3
    assert lo["manip"]["LOADED_FH"] and lo["verdict"] == "CROWD-OUT" and lo["k1x_trigger"] is True
    assert strip_late(lo) == strip_late(hi)


def test_late_manipulation_none_with_the_reason():
    """F0 seed 203 diverged: both arms' late x None there, the reason named; FH seed 202 without a late pair and FL
    seed 201 diverged: that arm alone; F0 seed 202 without a late pair: both arms at 202."""
    v = with_late(vals("LOWER", "LOWER"))
    v["F0"][203], v["FL"][201] = None, None
    del v["FH"][202]["late"]
    m = R.decide(v, K0_PARTIAL, P_LATE)["manip"]["seeds"]
    for pos in R.LATE_POS:
        x = m["203"]["late"][pos]
        assert (x["x_FH"], x["x_FL"], x["loaded_if_read_here"], x["floor_FH"]) == (None, None, {"FH": None, "FL": None},
                                                                                  None)
        assert x["reason"] == {"FH": "F0 seed 203 DIVERGED", "FL": "F0 seed 203 DIVERGED"}
        y = m["202"]["late"][pos]
        assert y["reason"] == {"FH": "FH seed 202 has no late pair"} and y["x_FH"] is None and y["x_FL"] is not None
        assert y["steps"]["FH"] is None and y["loaded_if_read_here"]["FH"] is None
        z = m["201"]["late"][pos]
        assert z["reason"] == {"FL": "FL seed 201 DIVERGED"} and z["x_FL"] is None and z["x_FH"] is not None
        f202, f201 = {"earlier": (200_000, 150_000), "later": (300_000, 200_000)}[pos]
        assert (y["floor_FH"], z["floor_FL"]) == (f202, f201)     # F0's floor stays beside a None arm
    v = with_late(vals("LOWER", "LOWER"))
    del v["F0"][202]["late"]
    x = R.decide(v, K0_PARTIAL, P_LATE)["manip"]["seeds"]["202"]["late"]["earlier"]
    assert x["reason"] == {"FH": "F0 seed 202 has no late pair", "FL": "F0 seed 202 has no late pair"}
    assert (x["x_FH"], x["x_FL"], x["steps"]) == (None, None, {"F0": None, "FH": 7344, "FL": 7344})


def test_late_reason_names_f0_before_the_arm():
    """R12: when F0's seed and the arm's seed are both diverged, or both lack a late pair, the reason named is F0's
    (the F0 seed alone leaves the position unreadable for both arms)."""
    v = with_late(vals("LOWER", "LOWER"))
    v["F0"][203], v["FH"][203] = None, None
    del v["F0"][202]["late"], v["FL"][202]["late"]
    m = R.decide(v, K0_PARTIAL, P_LATE)["manip"]["seeds"]
    for pos in R.LATE_POS:
        assert m["203"]["late"][pos]["reason"] == {"FH": "F0 seed 203 DIVERGED", "FL": "F0 seed 203 DIVERGED"}
        assert m["202"]["late"][pos]["reason"] == {"FH": "F0 seed 202 has no late pair",
                                                   "FL": "F0 seed 202 has no late pair"}


def test_k1x_under_a_failed_floor_carries_the_sentence():
    """R13: INCONCLUSIVE F0-NOT-AT-FLOOR with the trigger true (dbar -0.05) carries the sentence and FH's per-seed
    LOADED; the trigger itself is E21's. No sentence on an INCONCLUSIVE of the table, nor under a failed floor whose
    trigger is false."""
    r = R.decide(vals("LOWER", "LOWER", f0_bio=(0.0, 0.02, 0.0)), K0_PARTIAL, P)
    assert r["verdict"] == "INCONCLUSIVE" and r["k1x_trigger"] is True
    assert r["k1x_floor_note"] == {"sentence": "K1-X trigger read under F0-NOT-AT-FLOOR: FH's LOADED status rests on "
                                               "a failed floor; a person decides",
                                   "FH_loaded": {"201": True, "202": True, "203": True}}
    v = vals("LOWER", "LOWER", f0_bio=(0.0, 0.02, 0.0))
    v["FH"][203]["S_low"], v["FH"][203]["S_mid"] = 100_000, 100_000
    assert R.decide(v, K0_PARTIAL, P)["k1x_floor_note"]["FH_loaded"] == {"201": True, "202": True, "203": False}
    r = R.decide(vals("LOWER", "HIGHER"), K0_PARTIAL, P)
    assert (r["verdict"], r["k1x_trigger"], r["k1x_floor_note"]) == ("INCONCLUSIVE", True, None)
    r = R.decide(vals("EQUAL", "EQUAL", f0_bio=(0.0, 0.02, 0.0)), K0_PARTIAL, P)
    assert (r["verdict"], r["k1x_trigger"], r["k1x_floor_note"]) == ("INCONCLUSIVE", False, None)
