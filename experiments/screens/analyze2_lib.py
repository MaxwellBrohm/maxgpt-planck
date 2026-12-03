"""SCREENS2 decision rules as pure functions (experiments/SCREENS2.txt B1, B4 (1)-(5), B6, B7 with its SEQUENTIAL RULE;
S018's depth reading; each S0xx/notes.txt OWN-SIZE line). No file is read here (analyze2.py does the I/O); the pooled
SIA check is analyze2_pool.py. Batch 1's pieces are reused unchanged from analyze_lib (arm_verdict, sd_bound, residuals,
holm, the onset functions). Rewritten 2026-10-19 for the SEQUENTIAL RULE and round 2's and round 3's fixes:
  ref_sd       NEW INIT sqrt(2) x sigma_init (E3 results_part3.json, df 4); SIA u x SD_d and same init SD_d (df 7)
  contrast2    one look: F(CHAT) by screens2_seq.reading (c1 at look 1 with every d_s on one side, c2 at look 2 with
               sign_min(k)), F(PROSE) and its sources by screens2_seq.guard (C7's t(0.975, df) at each look)
  own_check    B4 (3) per-arm check on that look's d_s, afresh at each look (round 3, N3): own SD against the class
               reference x sqrt(chi2(0.95, k - 1) / (k - 1))
  read         look 1 or 2 of one contrast: read, own check, the pooled SIA outcome (decided once, held at both looks),
               and on a failure the re-read under B4 (3)'s FLOOR (round 3, N1): every metric at the largest of the class
               reference, the new-init SD, the pooled SD where that metric's pool failed and its own observed SD where
               its own check failed, at that SD's df, and never at a threshold below the class reference's at that
               look; labelled with why and "underpowered". extends: a look-1 INCONCLUSIVE (look 2 is final).
  holm19       B7: Holm over batch 2's 19 contrasts (and their Tier 0 tests after the lock), a look-2 contrast's p its
               stagewise p, with the structural note of round 3, N4
  tier0        TIER 0 UNDER TWO LOOKS (N2): read once on seeds 101-105 at C7's single look; combined (C8) with the
               FINAL bpb verdict only, never with a look-1 INCONCLUSIVE that extends
  depth, replay_gate, own_size   S018's reading, B1's REPLAY GATE (also each LOOK-2 replay), B7's OWN-SIZE rows
Run values: {seed: {"CHAT": F, "PROSE": F, "cccc": F, "gutenberg": F, "wikimedia": F}} or {seed: {"diverged": True}}.
"""
from __future__ import annotations

import math
import statistics as st

import analyze_lib as A
import screens2_reg as R
import screens2_seq as Q
from analyze_lib import t_ppf

CONTRASTS = list(R.CONTRASTS)                                      # B7: 19
LOOK_SEEDS = {1: Q.SEEDS1, 2: Q.SEEDS1 + Q.SEEDS2}
OWN, POOLED = "own noise check failed", "noise check failed (pooled SIA)"
HOLM_LOOK2 = "does not hold under Holm (structural: a look-2 p is at least 0.031)"
FLAG_K1 = "FLAG: fewer than 2 seeds at look 1; the SEQUENTIAL RULE's boundaries need k1 >= 2 (for Max)"


def ref_sd(cls: str, key: str, noise: dict, part3: dict, u: float) -> tuple[float, int]:
    """(SD_ref as a fraction of the reference's mean, df) for one metric key (B4 (2), C4)."""
    m = A.METRICS[key]
    if cls == "new init":
        f = part3["families"][m]["INIT"]
        return math.sqrt(2) * f["rel"], int(f["df"])
    return {"same init": 1.0, "SIA": u}[cls] * noise[m]["SD_d_rel"], int(noise[m]["df"])


def crit(key: str, look: int, df: int, k1: int, k2: int) -> float:
    """The look's critical value in t units: F(CHAT) c1 / c2 (screens2_seq.bounds(df, k1, k2): k1 the seeds read at
    look 1, k2 at look 2, 10 as planned while look 1 is read), every guard metric t(0.975, df)."""
    if key != "CHAT":
        return t_ppf(0.975, df)
    b = Q.bounds(df, k1, k2)
    return b["c1"] if look == 1 else b["c2"]


def contrast2(arm: dict, ref: dict, cls: str, noise: dict, part3: dict, u: float, look: int = 1,
              sd_rel: dict | None = None, k1: int | None = None) -> dict:
    """One look of one contrast at its class SDs; sd_rel {key: (rel, df)} overrides a metric's SD. Seeds: the look's
    (101-105, or 101-110), each with both runs present; a diverged reference seed is dropped (C9)."""
    seeds = sorted(s for s in arm if s in ref and s in LOOK_SEEDS[look])
    used = [s for s in seeds if not ref[s].get("diverged")]
    out = {"class": cls, "look": look, "seeds": used, "dropped_ref_diverged": [s for s in seeds if s not in used],
           "labels": []}
    if len(used) < 2 or (look == 2 and not (k1 and 2 <= k1 < len(used))):
        return {**out, "verdict": "INCONCLUSIVE", "labels": ["fewer than 2 seeds" if len(used) < 2 else
                                                            "look 2 needs more seeds than look 1 read"], "readings": {}}
    rd = {}
    for key in A.METRICS:
        bm = st.fmean(ref[s][key] for s in used)
        d = [A.INF if arm[s].get("diverged") else arm[s][key] - ref[s][key] for s in used]
        rel, df = (sd_rel or {}).get(key) or ref_sd(cls, key, noise, part3, u)
        r = Q.reading(d, rel * bm, df, bm, look, k1) if key == "CHAT" else Q.guard(d, rel * bm, df, bm, look)
        rd[key] = {**r, "base_mean": bm, "sd_rel": rel}
    verdict, labels = A.arm_verdict(rd)
    unstable = any(arm[s].get("diverged") for s in used)
    return {**out, "verdict": verdict, "labels": (["UNSTABLE"] if unstable else []) + labels, "readings": rd}


def own_check(c: dict, noise: dict, part3: dict, u: float) -> dict:
    """B4 (3): the contrast's own SD of d_s (relative) against its class reference, per decided metric, this look."""
    out = {}
    for key in ("CHAT", "PROSE"):
        r = A.residuals(c, key)
        if len(r) < 2:
            continue
        df = len(r) - 1
        sd = math.sqrt(sum(x * x for x in r) / df)
        lim = ref_sd(c["class"], key, noise, part3, u)[0] * A.sd_bound(df)
        out[key] = {"sd_rel": sd, "limit_rel": lim, "df": df, "ok": sd <= lim}
    return out


def floor_sd(key: str, cands: list[tuple[float, int]], cls_sd: tuple[float, int], look: int, k1: int, k2: int):
    """B4 (3)'s FLOOR: the largest SD among cands (the class reference always among them), at its df; if its
    threshold (the look's c at that df x SD) is below the class reference's, the SD is raised to meet it."""
    rel, df = max(cands, key=lambda x: x[0])
    floor = crit(key, look, cls_sd[1], k1, k2) * cls_sd[0]
    c = crit(key, look, df, k1, k2)
    return (max(rel, floor / c), df)


def read(arm: dict, ref: dict, cls: str, noise: dict, part3: dict, u: float, look: int = 1, pooled: dict | None = None,
         k1: int | None = None) -> dict:
    """One look of one contrast with B4 (3). pooled: analyze2_pool.check's outcome {key: {ok, sd_rel, df_eff}} for a
    SIA family contrast (decided once on look-1 residuals; the same outcome at both looks), else None."""
    c = contrast2(arm, ref, cls, noise, part3, u, look, None, k1)
    if not c["readings"]:
        if look == 1:   # the boundaries need k1 >= 2: no registered reading extends it (a FLAG, never a guess)
            return {**c, "extends": False, "final": False, "labels": c["labels"] + [FLAG_K1]}
        return {**c, "extends": False, "final": True}
    chk = own_check(c, noise, part3, u)
    own_failed = {k: v for k, v in chk.items() if not v["ok"]}
    pool_failed = {k: v for k, v in (pooled or {}).items() if cls == "SIA" and not v["ok"]}
    why = ([OWN] if own_failed else []) + ([POOLED] if pool_failed else [])
    k = len(c["seeds"])
    k1_, k2_ = (k1, k) if look == 2 else (k, Q.K2)
    if why:
        sd = {}
        for key in A.METRICS:
            cls_sd = ref_sd(cls, key, noise, part3, u)
            cands = [cls_sd, ref_sd("new init", key, noise, part3, u)]
            if key in pool_failed:
                cands.append((pool_failed[key]["sd_rel"], int(pool_failed[key]["df_eff"])))
            if key in own_failed:
                cands.append((own_failed[key]["sd_rel"], own_failed[key]["df"]))
            sd[key] = floor_sd(key, cands, cls_sd, look, k1_, k2_)
        r = contrast2(arm, ref, cls, noise, part3, u, look, sd, k1)
        c = {**r, "labels": r["labels"] + why + ["underpowered"], "reread_from": c["verdict"]}
    c["noise_check"] = chk
    c["extends"] = look == 1 and Q.extends(c["verdict"])
    c["final"] = not c["extends"]
    if look == 2 and c["verdict"] == "INCONCLUSIVE":
        c["labels"] = c["labels"] + ["not resolved at 5M, k 10"]
    return c


def holm19(ps: dict, looks: dict | None = None) -> dict:
    """B7: Holm over the 19 contrasts ("<name>" bpb, "<name> Tier 0" after the lock); -> {name: holds or not}.
    looks {name: 2} marks a look-2 contrast (its p is the stagewise p, never below 2 x a1)."""
    allowed = set(CONTRASTS) | {f"{c} Tier 0" for c in CONTRASTS}
    bad = set(ps) - allowed
    if bad:
        raise ValueError(f"not in batch 2's Holm family: {sorted(bad)}")
    hm = A.holm(ps)
    out = {}
    for n, ok in hm.items():
        out[n] = {"holds": ok, "p": ps[n]}
        if (looks or {}).get(n) == 2:
            if not ok:     # the ledger label of a look-2 contrast that does not hold (critique round 5, finding 3)
                out[n]["note"] = HOLM_LOOK2
    return out


def tier0(arm: dict, ref: dict, sd: float, df: int) -> dict:
    """A contrast's Tier 0 margin test (after the lock, C8 with E3 Part 4a's SD in absolute units): once, on seeds
    101-105 only, C7's single look (t(0.975, df), every d_s on one side; margin higher = BETTER); C7's p for Holm."""
    seeds = [s for s in Q.SEEDS1 if s in arm and s in ref and arm[s] is not None and ref[s] is not None]
    d = [arm[s] - ref[s] for s in seeds]
    k = len(d)
    if k < 2:
        return {"label": "UNRESOLVED", "seeds": seeds, "why": "fewer than 2 seeds"}
    dbar, se = sum(d) / k, sd / math.sqrt(k)
    thr = t_ppf(0.975, df) * se
    lab = ("BETTER" if dbar > thr and all(x > 0 for x in d) else "WORSE" if -dbar > thr and all(x < 0 for x in d)
           else "UNRESOLVED")
    return {"label": lab, "seeds": seeds, "d": d, "dbar": dbar, "thr": thr,
            "p_two_sided": 2 * (1 - A.t_cdf(abs(dbar) / se, df))}


def combined(bpb: dict, tier0_label: str) -> str | None:
    """C8 on the FINAL bpb reading only: NOMINATE with Tier 0 WORSE is CONFLICT; TIE, INCONCLUSIVE or REJECT with Tier 0
    BETTER is NOMINATE-MARGIN. A look-1 INCONCLUSIVE that extends is never combined (refused)."""
    if not bpb.get("final"):
        raise ValueError("Tier 0 pairs with the contrast's FINAL bpb verdict only (TIER 0 UNDER TWO LOOKS)")
    v = bpb["verdict"]
    if v == "NOMINATE" and tier0_label == "WORSE":
        return "CONFLICT"
    if v in ("TIE", "INCONCLUSIVE", "REJECT") and tier0_label == "BETTER":
        return "NOMINATE-MARGIN"
    return None


def depth(d1: str, d2: str, d3: str, d3_onset: str, d3_ind: str) -> str:
    """S018 notes, fixed before any value (critique R1 added D2 to HOLDS). Each argument is a FINAL verdict (round 3,
    N7 (b)); onset EARLIER/LATER/UNRESOLVED; final IND HIGHER/LOWER/EQUAL/UNRESOLVED (C6-DIAG's reading rule)."""
    ok3 = d3 in ("TIE", "NOMINATE")
    if d3 == "REJECT":
        return "FAILS AT 5M"
    if ok3 and d3_onset != "LATER" and d3_ind != "LOWER" and d1 == "REJECT" and d2 == "NOMINATE":
        return "HOLDS"
    if ok3 and d1 == "REJECT" and d2 != "NOMINATE":
        return "COST SMALL (NOT RESOLVED)"
    if ok3 and d1 in ("TIE", "NOMINATE") and d3_onset != "LATER" and d3_ind != "LOWER":
        return "LAYER FREE"
    return "NOT RESOLVED"


def replay_gate(base2: dict, base1: dict, replay: dict) -> dict:
    """B1 REPLAY GATE (and LOOK-2 ENVIRONMENT's replays at k 1). Per reading (CHAT, PROSE): D_s = new_s - old_s; SD_rep =
    E3's replay SD (sigma_rep_rel, df 2) x the old runs' mean; t = mean(D) / (sqrt(2) SD_rep / sqrt(k)); FLAG when
    |t| > t(0.975, 2) for either reading. Each seed's t is reported (no rule). No usable seed is a FLAG."""
    seeds = sorted(s for s in base2 if s in base1 and not base2[s].get("diverged") and not base1[s].get("diverged"))
    out, flag = {"seeds": seeds}, False
    lim = t_ppf(0.975, 2)
    for key in ("CHAT", "PROSE"):
        if not seeds:
            continue
        m = st.fmean(base1[s][key] for s in seeds)
        sd = replay[A.METRICS[key]]["sigma_rep_rel"] * m
        d = [base2[s][key] - base1[s][key] for s in seeds]
        t = st.fmean(d) / (math.sqrt(2) * sd / math.sqrt(len(d)))
        out[key] = {"d": d, "dbar": st.fmean(d), "t": t, "limit": lim, "seed_t": [x / (math.sqrt(2) * sd) for x in d],
                    "beyond": abs(t) > lim}
        flag = flag or abs(t) > lim
    out["flag"] = flag or not seeds
    return out


RUNS, TIER0, NOTRUN = "runs", "Tier 0 decides; if not run, listed to Max", "not run: listed to Max"
S020_TIE = "Q2 EARLIER or Tier 0 BETTER runs it; else listed to Max"
PROPOSES = "PLAN 3d's must-run rule decides; this screen only proposes the form (AC or ACD)"
OWN_SIZE = {   # each notes.txt's OWN-SIZE line (B7): verdict -> what happens to the bet's own-size test
    "S009": {"test": "20M confirmation (this screen is P-110's 5M proxy)", "NOMINATE": RUNS, "TIE": TIER0},
    "S010": {"test": "30M half of the 5M/30M A/B", "NOMINATE": RUNS, "TIE": RUNS},
    "S011": {"test": "30M A/B", "NOMINATE": RUNS, "TIE": RUNS},
    "S012": {"test": "30M A/B", "NOMINATE": RUNS, "TIE": TIER0},
    "S013 dwa": {"test": "10-20M test of dense DWA", "NOMINATE": RUNS, "TIE": TIER0},
    "S013 hc4": {"test": "10-20M test of DHC n 4", "NOMINATE": RUNS, "TIE": TIER0},
    "S014": {"test": "PLAN 3d 30M A/B (behavioural; gates nothing)", "*": RUNS},
    "S015": {"test": "30M recall A/B (behavioural; gates nothing)", "*": RUNS},
    "S016": {"test": "10M half of the 5-10M proxy", "NOMINATE": RUNS},
    "S017": {"test": "this screen (two 5M arms)", "*": "this screen is the test"},
    "S018": {"test": "20M check (8 vs 7 layers)", "HOLDS": RUNS},
    "S019 E1": {"test": "P-148's 30M binding test (PLAN 3d)", "*": PROPOSES},
    "S019 E2": {"test": "P-148's 30M binding test (PLAN 3d)", "*": PROPOSES},
    "S020 V1": {"test": "20M confirmation (this screen is P-024's 5M test of the post-norm form)", "NOMINATE": RUNS,
                "TIE": S020_TIE},
    "S020 V2": {"test": "none of its own (the value half's reading; V3 carries the KV form)", "*": "V3 decides"},
    "S020 V3": {"test": "20M confirmation (this screen is P-024's 5M test of the KV form)", "NOMINATE": RUNS,
                "TIE": S020_TIE},
    "S021 H1": {"test": "P-020's toy reading for PaTH (T001's toy)", "*": NOTRUN},
}


def own_size(name: str, verdict: str) -> str:
    """B7 OWN-SIZE: S018 takes its depth reading; every verdict a notes.txt does not send on goes to Max's list."""
    row = OWN_SIZE[name]
    return row.get("*") or row.get(verdict, NOTRUN)
