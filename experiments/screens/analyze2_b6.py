"""SCREENS2 B6 readings (experiments/SCREENS2.txt B6, as SCREENS C6 with AMENDMENT C6-DIAG's READING RULE and AMENDMENT
BASE-DIAG's ONSET RULE): onsets at matched LR with batch 2's own BASE sigma, and final IND, HD_asst, HD_user with
B4 (3)'s checks. Reads run directories only (diag.jsonl, bpb.jsonl, c6/*.json from diag_runner2.py); runs nothing.
Every B6 reading uses seeds 101-105 only (look-2 seeds are reported, never read by a rule).

  python analyze2_b6.py --runs DIR --picks FILE --part4d FILE [--look1 FILE] [--look2 FILE] [--out FILE]
  onsets   onset_half (C6) of each contrast's arm at g 1 (its pick, or its IND-only g 1 run) against its reference at
           g 1 (BASE: base2<setting>; base7, s019_ac, s020_raw at their g 1 runs); sigma_seed from base2_s101..105
           (df 4) for a BASE reference, the reference's own five onset_half SD for D2, E1 and V2 (their notes);
           thr = t(0.975, 4) x sqrt(2) sigma / sqrt(5): EARLIER / LATER / UNRESOLVED; Holm over the contrasts read
  c6       C6-DIAG's READING RULE per metric at the class SD from E3 PART 4d (new init sqrt(2) x sigma_seed) with
           B4 (3): each contrast's own check, the SIA family's pooled check ONCE on its residuals at a Monte Carlo
           bound (analyze2_pool), and a failure re-read at the largest of the class, new-init, pooled and own SDs,
           never at a threshold below the class reference's; HIGHER / LOWER / UNRESOLVED; Holm per metric
  depth    S018's reading from its three FINAL verdicts (--look1 and --look2), D3's onset and D3's final IND
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import analyze as AN
import analyze2_lib as A2
import analyze2_pool as PL
import analyze_lib as AL
import c6read as CR
import c6read_lib as C
import screens2_reg as R
import screens2_lib as L2
from analyze_lib import t_ppf

SEEDS = (101, 102, 103, 104, 105)
METRICS = ("IND", "HD_asst", "HD_user")


def g1(key: str, seed: int) -> str:
    return R.run_name(key, {key: 1.0}, seed)


def runs_g1(contrast: str, seed: int) -> tuple[str, str]:
    arm, ref, _ = {**R.CONTRASTS, **R.REPORTED}[contrast]
    return g1(arm, seed), (R.base_run(arm, L2.ENGINE2, seed) if ref == "BASE" else g1(ref, seed))


def onsets(runs: str, picks: dict) -> dict:
    base = {s: AN.onset_half(runs, f"base2_s{s}") for s in SEEDS}
    sig_b = AL.onset_sigma({s: h for s, (st, h) in base.items() if st == "ok"})
    out, ps = {}, {}
    for c, (arm, ref, _) in {**R.CONTRASTS, **R.REPORTED}.items():
        if arm not in picks or (ref != "BASE" and ref not in picks):
            continue
        a = {s: AN.onset_half(runs, runs_g1(c, s)[0]) for s in SEEDS}
        r = {s: AN.onset_half(runs, runs_g1(c, s)[1]) for s in SEEDS}
        sig = sig_b if ref == "BASE" else AL.onset_sigma({s: h for s, (st, h) in r.items() if st == "ok"})
        d = [a[s][1] - r[s][1] for s in SEEDS if a[s][1] is not None and r[s][1] is not None]
        why = [f"{runs_g1(c, s)[0]} {a[s][0]}" for s in SEEDS if a[s][1] is None]
        why += [f"{runs_g1(c, s)[1]} {r[s][0]}" for s in SEEDS if r[s][1] is None]
        why += [] if sig["sigma_seed"] is not None else [sig["why"]]
        rec = {"runs": [runs_g1(c, s) for s in SEEDS], "sigma_from": "base2" if ref == "BASE" else ref,
               "family": c in R.CONTRASTS}
        if why:
            out[c] = {**rec, "reading": "descriptive", "why": why, **AL.onset_descriptive(d)}
            continue
        out[c] = {**rec, "reading": "rule", **AL.onset_reading(d, sig["sigma_seed"], sig["df"])}
        ps[c] = out[c]["p_two_sided"]
    hm = AL.holm(ps)
    for c, x in out.items():
        x["holm"] = None if c not in hm else ("holds" if hm[c] else "does not hold")
    return {"rule": "SCREENS2 B6 ONSET (BASE-DIAG's rule, batch 2's own BASE sigma)", "base2_sigma": sig_b,
            "contrasts": out, "holm_family": sorted(ps)}


def c6_values(runs: str, picks: dict, metric: str) -> dict:
    """{contrast: (arm {seed: v}, ref {seed: v}, arm runs, ref runs)} at the arms' picks (C6 reads the screen runs)."""
    job = CR.P4.METRICS[metric][0]
    out = {}
    for c in {**R.CONTRASTS, **R.REPORTED}:
        arm, ref, _ = {**R.CONTRASTS, **R.REPORTED}[c]
        if arm not in picks or (ref != "BASE" and ref not in picks):
            continue
        rn = {s: R.runs_of(c, picks, L2.ENGINE2, s) for s in SEEDS}
        out[c] = ({s: CR.value(CR.load(runs, rn[s][0], job), metric) for s in SEEDS},
                  {s: CR.value(CR.load(runs, rn[s][1], job), metric) for s in SEEDS},
                  {s: rn[s][0] for s in SEEDS}, {s: rn[s][1] for s in SEEDS})
    return out


def c6_metric(vals: dict, noise: dict | None) -> dict:
    """One metric over every contrast: class reading, B4 (3)'s checks once, re-reads under the FLOOR, Holm."""
    allc = {**R.CONTRASTS, **R.REPORTED}
    res = {c: C.contrast(v[0], v[1], allc[c][2], noise) for c, v in vals.items()}
    if noise is None:
        return {"contrasts": res, "holm": {}}
    new_sd = C.sd_ref("new init", noise)
    fam = [c for c in R.SIA_POOL if c in res and res[c]["reading"] == "rule"]
    pooled = None
    if fam:
        st = PL.structure({c: {"seeds": res[c]["seeds"], "arm_runs": vals[c][2], "ref_runs": vals[c][3]} for c in fam})
        b = PL.mc_bound(st)
        rs = [C.residuals(res[c]) for c in fam]
        sd = math.sqrt(sum(x * x for r in rs for x in r) / b["df"])
        lim = b["bound"] * C.sd_ref("SIA", noise)
        pooled = {"sd": sd, "limit": lim, "bound": b["bound"], "df": b["df"], "df_eff": b["df_eff_int"], "ok": sd <= lim}
    for c, r in list(res.items()):
        if r["reading"] != "rule":
            continue
        cls, k = r["class"], len(r["d"])
        own = math.sqrt(sum(x * x for x in C.residuals(r)) / (k - 1))
        cls_sd, df_cls = C.sd_ref(cls, noise), noise["df"]
        chk = {"sd": own, "limit": cls_sd * AL.sd_bound(k - 1), "df": k - 1}
        chk["ok"] = own <= chk["limit"]
        why = ([A2.OWN] if not chk["ok"] else []) + ([A2.POOLED] if cls == "SIA" and c in fam and not pooled["ok"]
                                                     else [])
        r["noise_check"] = chk
        if not why:
            continue
        cands = [(cls_sd, df_cls), (new_sd, noise["df"])]
        if A2.POOLED in why:
            cands.append((pooled["sd"], pooled["df_eff"]))
        if A2.OWN in why:
            cands.append((own, k - 1))
        sd, df = max(cands, key=lambda x: x[0])
        sd = max(sd, t_ppf(0.975, df_cls) * cls_sd / t_ppf(0.975, df))        # the threshold floor
        res[c] = {**r, **C.reading(r["d"], sd, df), "labels": r["labels"] + why + ["underpowered"],
                  "sd_ref_registered": cls_sd}
    fam_ps = {c: r["p_two_sided"] for c, r in res.items() if c in R.CONTRASTS and r["reading"] == "rule"}
    return {"contrasts": res, "pooled_sia_check": pooled, "holm": C.holm(fam_ps)}


def depth_reading(look: dict, ons: dict, ind: dict) -> dict:
    """S018 from its three FINAL verdicts (look 1's final ones, else look 2's), D3's onset and final IND labels."""
    v = {}
    for i in (1, 2, 3):
        n = f"S018 D{i}"
        r = (look.get("look2", {}).get("contrasts", {}).get(n) or look.get("look1", {}).get("contrasts", {}).get(n))
        if not r or not r.get("final"):
            return {"reading": None, "why": f"{n} has no final verdict yet"}
        v[n] = r["verdict"]
    o = ons["contrasts"].get("S018 D3", {}).get("label", "UNRESOLVED")
    i3 = ind["contrasts"].get("S018 D3", {}).get("label", "UNRESOLVED")
    dep = A2.depth(v["S018 D1"], v["S018 D2"], v["S018 D3"], o, i3)
    return {"reading": dep, "verdicts": v, "d3_onset": o, "d3_ind": i3, "own_size": A2.own_size("S018", dep)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for k in ("--runs", "--picks", "--part4d", "--look1", "--look2", "--out"):
        ap.add_argument(k, default=None)
    a = ap.parse_args(argv)
    try:
        AN.rc12_guard(a.runs)
        picks = {k: v["pick"] for k, v in json.load(open(a.picks)).items() if v.get("decided")}
        p4 = json.load(open(a.part4d))["metrics"]
        out = {"onsets": onsets(a.runs, picks), "c6": {}}
        for m in METRICS:
            noise = (p4.get(m) or {}).get("part1_5M", {}).get("noise")
            out["c6"][m] = c6_metric(c6_values(a.runs, picks, m), noise)
        looks = {k: json.load(open(p)) for k, p in (("look1", a.look1), ("look2", a.look2)) if p}
        out["S018_depth"] = depth_reading(looks, out["onsets"], out["c6"]["IND"]) if looks else None
    except AN.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    txt = json.dumps(out, indent=1, sort_keys=True, default=str)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
