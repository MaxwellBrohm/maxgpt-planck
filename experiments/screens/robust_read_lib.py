"""SCREENS.txt AMENDMENT SEEDS-103-105, THE ROBUSTNESS READING, with AMENDMENT NEW-INIT-SD ANSWER, as pure functions
(robust_read.py does the I/O). Written 2026-11-29, before any robustness value was read or copied to this machine.

  C7 at k = 5 (seeds 101 to 105) and at k = 3 (seeds 103 to 105, no Holm), each arm against its BASE at those seeds,
  through analyze_lib's contrast (C7's labels, the arm verdicts, DIVERGENCE, CCCC-ONLY) with the SD by C4 class:
    same init  SD_d (E3 Part 1, df 7)            SIA  u x SD_d (u = 1.3533, df 7)
    new init   sqrt(2) x sigma_init (E3 Part 3 results_part3.json rule1 "same stream, new init", df 4) carries the
               labels (Max's answer); sqrt(2) x sigma_seed (Part 1, df 7) is reported beside it, no rule.
  C4's checks at the reading's seeds: same init per arm (df k - 1), pooled SIA over every SIA arm (df sum of k - 1). A
  failed check re-reads at the new-init SD (sigma_init), labelled "noise check failed" or "noise check failed (pooled
  SIA)", plus "underpowered" only when that SD is larger than the one the arm was read at, on F(CHAT) or F(PROSE)
  (AUDIT CORRECTIONS (1)); beside each re-read, reported with no rule: the reading at sqrt(2) x sigma_seed and the
  reading at the SD it replaced.
  Holm over the contrasts read at k = 5 (two-sided p of F(CHAT) on the t of the SD that labels it). The AGREE /
  DISAGREE wording of DISAGREEMENT, REPORTED PLAINLY IN BOTH DIRECTIONS. Stdlib only.
"""
from __future__ import annotations

import math

import analyze_lib as AL

SEEDS5, SEEDS3 = (101, 102, 103, 104, 105), (103, 104, 105)
NEW_SEEDS = SEEDS3
NI = "same stream, new init"                      # E3 Part 3 rule1's class for an init bet
FAILED_SAME, FAILED_POOLED = "noise check failed", "noise check failed (pooled SIA)"
DECIDED = ("CHAT", "PROSE")
# key: (C4 class, arm run, BASE run) at the recorded picks (STAGE 1 VERDICTS, STAGE 2 VERDICTS; AMENDMENT SEEDS-103-105)
CONTRASTS = {
    "S001.nogate": ("new init", "s001_nogate_g1_s{}", "base_s{}"),
    "S002.novres": ("SIA", "s002_novres_g1_s{}", "base_s{}"),
    "S002.noqknorm": ("SIA", "s002_noqknorm_g1_s{}", "base_s{}"),
    "S002.nonormscale": ("SIA", "s002_nonormscale_g1_s{}", "base_s{}"),
    "S003.adamw": ("same init", "s003_adamw_e3_r2_s{}", "base_s{}"),
    "S004.canonac": ("SIA", "s004_canonac_g1_s{}", "base_s{}"),
    "S005.forget": ("SIA", "s005_forget_g1_s{}", "s005_base_s{}"),
    "S006.mtp": ("SIA", "s006_mtp_g2_s{}", "base_s{}"),
    "S007.smear": ("SIA", "s007_smear_g1_s{}", "base_s{}"),
}
SHARED = tuple(k for k, v in CONTRASTS.items() if v[2] == "base_s{}")   # every arm but S005 (BASE REPLAY at k = 5)
ONSET_KEYS = ("S004.canonac", "S006.mtp", "S007.smear")


def init_noise(rule1: dict, part1: dict) -> dict:
    """E3 Part 3's new-init reference in analyze_lib's noise shape: its "new init" SD is sqrt(2) x sigma_seed_rel, so
    sigma_seed_rel here is ref_rel / sqrt(2), i.e. sigma_init; df is Part 3's (4). SD_d_rel is Part 1's (never used
    for a new-init SD; analyze_lib.sd_ref reads it while building its table)."""
    return {m: {"sigma_seed_rel": rule1[m][NI]["ref_rel"] / math.sqrt(2), "df": int(rule1[m][NI]["df"]),
                "SD_d_rel": part1[m]["SD_d_rel"]} for m in AL.METRICS.values()}


def summary(c: dict) -> dict:
    """A contrast's verdict, labels and per-metric numbers (for the readings reported beside, no rule)."""
    keep = ("label", "d", "dbar", "thr", "delta", "sd_ref", "df", "p_two_sided")
    return {"verdict": c["verdict"], "labels": c["labels"],
            "readings": {k: {f: r[f] for f in keep} for k, r in c["readings"].items()}}


def read_one(arm: dict, base: dict, cls: str, p1: dict, p3n: dict, u: float) -> dict:
    """C7 for one arm at the SD that labels it; a new-init arm also at sqrt(2) x sigma_seed beside it."""
    c = AL.contrast(arm, base, cls, p3n if cls == "new init" else p1, u)
    c["sd_source"] = "sqrt(2) x sigma_init (E3 Part 3, df 4)" if cls == "new init" else f"{cls} (E3 Part 1, df 7)"
    if cls == "new init" and c["readings"]:
        c["beside_sigma_seed"] = summary(AL.contrast(arm, base, cls, p1, u))
    return c


def reread(c: dict, arm: dict, base: dict, p1: dict, p3n: dict, u: float, why: str) -> dict:
    """C4's re-read at the new-init SD (sigma_init); "underpowered" only if it is the larger on CHAT or PROSE."""
    r = AL.contrast(arm, base, "new init", p3n, u)
    larger = {k: r["readings"][k]["sd_ref"] > c["readings"][k]["sd_ref"] for k in DECIDED}
    r.update(class_registered=c["class"], sd_source="sqrt(2) x sigma_init (E3 Part 3, df 4)",
             sd_ref_registered={k: x["sd_ref"] for k, x in c["readings"].items()}, reread_sd_larger=larger,
             beside_sigma_seed=summary(AL.contrast(arm, base, "new init", p1, u)), at_registered_sd=summary(c))
    r["labels"] = r["labels"] + [why] + (["underpowered"] if any(larger.values()) else []) + \
        [x for x in c["labels"] if x.startswith("seeds missing")]
    r["seeds_missing"] = c.get("seeds_missing", [])
    return r


def read_set(vals: dict, seeds: tuple, p1: dict, p3n: dict, u: float, holm: bool) -> dict:
    """vals {key: (class, arm {seed: v or None}, BASE {seed: v or None})} -> the robustness reading at these seeds:
    C7 per arm, C4's checks and re-reads, and (holm True) Holm over every contrast read."""
    res, kept = {}, {}
    for key, (cls, arm, base) in vals.items():
        a = {s: arm[s] for s in seeds if arm.get(s) is not None}
        b = {s: base[s] for s in seeds if base.get(s) is not None}
        miss = [s for s in seeds if arm.get(s) is None or base.get(s) is None]
        c = read_one(a, b, cls, p1, p3n, u)
        c["seeds_missing"] = miss
        if miss:
            c["labels"] = c["labels"] + [f"seeds missing {miss}"]
        res[key], kept[key] = c, (a, b)
    checks: dict = {}
    for key, c in list(res.items()):
        if c["class"] == "same init" and c["readings"]:
            chk = checks[key] = AL.same_init_check(c, p1)
            if not all(x["ok"] for x in chk.values()):
                res[key] = reread(c, *kept[key], p1, p3n, u, FAILED_SAME)
            res[key]["noise_check"] = chk
    sia = [k for k, c in res.items() if c["class"] == "SIA" and c["readings"]]
    pooled = AL.pooled_sia_check([res[k] for k in sia], p1, u)
    if not all(x["ok"] for x in pooled.values()):
        for k in sia:
            res[k] = reread(res[k], *kept[k], p1, p3n, u, FAILED_POOLED)
    ps = {k: c["readings"]["CHAT"]["p_two_sided"] for k, c in res.items() if c["readings"]} if holm else {}
    hm = AL.holm(ps)
    for k, c in res.items():
        c["holm"] = None if k not in hm else ("holds" if hm[k] else "does not hold")
    return {"seeds": list(seeds), "k": len(seeds), "contrasts": res, "same_init_checks": checks,
            "pooled_sia_check": pooled, "holm_family": sorted(ps)}


def verdict_agree(k2: str, kx: str, at: str) -> dict:
    """DISAGREEMENT, REPORTED PLAINLY IN BOTH DIRECTIONS, for one arm's verdict read again at k = 5 or k = 3."""
    if kx == k2:
        return {"agree": "AGREE", "says": f"{k2} at k = 2 and at {at}", "would_change": None}
    if k2 == "NOMINATE":
        return {"agree": "DISAGREE", "says": f"k = 2 NOMINATE not confirmed at {at} (reads {kx})",
                "would_change": "the 20 to 30M confirmation its k = 2 NOMINATE leads to would not be supported by "
                                "this reading; Max decides whether it is still queued"}
    if kx == "NOMINATE":
        return {"agree": "DISAGREE", "says": f"nominated only at {at} (k = 2 {k2})",
                "would_change": "a 20 to 30M confirmation would be queued on this reading; none is queued unless "
                                "Max decides"}
    return {"agree": "DISAGREE", "says": f"k = 2 {k2} not confirmed at {at} (reads {kx})",
            "would_change": "no 20 to 30M confirmation is queued at either reading; the wording of the verdict, if "
                            "Max decides"}


def label_agree(k2, k5, what: str) -> dict:
    """The same for an onset or C6 label (or the S005 FLAG): AGREE when equal, else DISAGREE with both said."""
    if k2 == k5:
        return {"agree": "AGREE", "says": f"{what}: {k2} at k = 2 and at k = 5"}
    return {"agree": "DISAGREE", "says": f"{what}: {k2} at k = 2, {k5} at k = 5"}
