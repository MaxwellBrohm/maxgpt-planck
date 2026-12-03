"""The owed Monte Carlo of SCREENS2's SEQUENTIAL RULE as coded today (experiments/SCREENS2.txt, SEQUENTIAL RULE: READING,
PROSE GUARD, POOLED SIA CHECK ACROSS LOOKS, WHY THE ERROR CONTROL STILL HOLDS; STILL OWED). Mac CPU, numpy, no model,
no batch 2 value (none exists). Writes screens2_rulesim.json beside screens2_seqsim.json.

  python experiments/screens/screens2_rulesim.py [--reps N] [--seed S] [--workers W] [--out PATH] [--crosscheck N]

Model (units: fractions of BASE's mean; delta 1%):
  runs   every run of a block at seeds 101-110 carries independent normal noise on F(CHAT) and F(PROSE) (correlation
         rho between the two), one variance per metric, so each d_s has the scenario's true SD and two contrasts that
         share a run at a seed correlate 1/2 (the pooled check's own null; POOLROWS vary the reference runs' share p);
         arm runs move by mu on F(CHAT) and by a PROSE cost given in true SDs of d (a run is shifted only if it is an
         arm and no contrast of the block uses it as a reference)
  refs   the committed reference SDs are draws at their registered df, one per batch, shared by every contrast and
         both looks: E3's SD_d of F(CHAT) and F(PROSE) at df 7, E3 PART 3's sigma_init of each at df 4 (each pair
         correlated as the runs are)
  truth  "SIA": true SD of d = SD_d (C4's premise), "SIA at u" = u x SD_d (the class reference), "SIA x1.5" = 1.5 u SD_d;
         "new init" = sqrt(2) sigma_init (the class reference), "new init x1.5"; per metric
  blocks SIA: the 12 SIA family contrasts with their run sharing and the pooled check; NI: the 7 new-init contrasts
         (base2 shared by five). A block is a batch; the 19-contrast family figure is the two blocks' union bound.
Each batch is read as analyze2.look1 and look2 read it: analyze2_lib.contrast2 (CHAT by screens2_seq.reading at c1, then
c2 with sign_min(10); PROSE and its sources by screens2_seq.guard at t(0.975, df)), own_check at each look (df 4, df 9),
analyze2_pool's ONE pooled check per metric on the complete pool of look-1 residuals at its Monte Carlo bound
(analyze2_pool.mc_bound of the actual pairing, df_eff), held at both looks, the FLOOR re-read (analyze2_lib.floor_sd)
and C7's verdict (analyze_lib.arm_verdict, CCCC-ONLY included: the three PROSE sources carry PROSE's own values here).
"no pool" reads the same batches with the pooled outcome ok (the rule without the pooled check). "A" and "B" read
PROSE at one fixed SD at every look: A the class reference, B the re-read after a failure of another check (the
largest of the class reference and the new-init SD, FLOOR applied): decision 5's two thresholds.
crosscheck(n): n batches of each kind in CROSS read by analyze2.look1 and analyze2.look2 themselves (run values held
in memory; replays, fingerprints and the RC-12 guard given clean answers) must give this file's labels, contrast by
contrast, at both looks, with the pool and without it.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import analyze_lib as A  # noqa: E402
import analyze2_lib as A2  # noqa: E402
import analyze2_pool as PL  # noqa: E402
import screens2_lib as L2  # noqa: E402
import screens2_reg as R  # noqa: E402
import screens2_seq as Q  # noqa: E402

SEED, REPS, CHUNK = 20261203, 1_000_000, 25_000
E3 = json.load(open(os.path.join(A.E3D, "results.json")))
P3 = json.load(open(os.path.join(A.E3D, "results_part3.json")))
U = E3["quantiles"]["ub80_df7"]
KEYS = ("CHAT", "PROSE")
SDD = {k: E3["noise_5M_250M"][A.METRICS[k]]["SD_d_rel"] for k in KEYS}
DF_D = {k: int(E3["noise_5M_250M"][A.METRICS[k]]["df"]) for k in KEYS}
INIT = {k: math.sqrt(2) * P3["families"][A.METRICS[k]]["INIT"]["rel"] for k in KEYS}
DF_I = {k: int(P3["families"][A.METRICS[k]]["INIT"]["df"]) for k in KEYS}
LEVEL = {"CHAT": 1.15, "PROSE": 1.38}
G = {f"{s}.{a}": 1.0 for s in L2.ORDER2 for a in L2.SCREENS2[s]["arms"]}
SIA = [c for c, v in R.CONTRASTS.items() if v[2] == "SIA"]
NI = [c for c, v in R.CONTRASTS.items() if v[2] == "new init"]
UNSTABLE = ("S011", 103)                       # decision 6's case: S011's arm diverged at seed 103
NOM, GF, REJ, TIE, INC = range(5)
VERDICTS = ("NOMINATE", "GUARD-FAIL", "REJECT", "TIE", "INCONCLUSIVE")
BETTER, WORSE, EQUAL, UNRES = range(4)
TRUTH = {"SIA": ("SIA", 1 / U), "SIA at u": ("SIA", 1.0), "SIA x1.5": ("SIA", 1.5),
         "new init": ("NI", 1.0), "new init x1.5": ("NI", 1.5)}
MUS = (0.0, -0.0025, -0.005, -0.0075, -0.01)
COSTS = ((0.0, 1.0), (0.0, 1.5), (0.0, 2.0), (-0.005, 1.0), (-0.005, 1.5), (-0.005, 2.0))
RHOS = (0.0, 0.8)
ROWS = ([{"truth": t, "rho": r, "mu": m, "cost": 0.0, "unstable": False} for t in TRUTH for r in RHOS for m in MUS] +
        [{"truth": t, "rho": r, "mu": m, "cost": c, "unstable": False} for t in TRUTH for r in RHOS for m, c in COSTS] +
        [{"truth": t, "rho": 0.0, "mu": m, "cost": 0.0, "unstable": True}
         for t, m in (("SIA at u", 0.0), ("SIA at u", -0.005), ("SIA x1.5", 0.0))])
POOLROWS = ([{"ref": "known", "ratio": x, "share": 0.5} for x in (1.0, 1.25, 1.5)] +
            [{"ref": "known", "ratio": 1.0, "share": p} for p in (0.0, 0.25, 0.75, 1.0)] +
            [{"ref": "drawn", "ratio": x, "share": 0.5} for x in (1 / U, 1.0, 1.25, 1.5)])
CROSS = [{"truth": "SIA x1.5", "rho": 0.8, "mu": -0.004, "cost": 1.0, "unstable": False},
         {"truth": "SIA at u", "rho": 0.0, "mu": -0.0025, "cost": 0.5, "unstable": False},
         {"truth": "SIA", "rho": 0.8, "mu": 0.0, "cost": 0.0, "unstable": False},
         {"truth": "SIA at u", "rho": 0.5, "mu": -0.003, "cost": 0.0, "unstable": True},
         {"truth": "SIA x1.5", "rho": 0.9, "mu": -0.008, "cost": 2.0, "unstable": False}]


def stem(run: str) -> str:
    return run.rsplit("_s", 1)[0]


def block(contrasts: list, pool: list) -> dict:
    """Stems (runs without their seed), each contrast's (arm, reference) stem index, the pool's members and bound."""
    pairs = {c: tuple(stem(x) for x in R.runs_of(c, G, L2.ENGINE2, 101)) for c in contrasts}
    stems = sorted({x for p in pairs.values() for x in p})
    refs = {p[1] for p in pairs.values()}
    return {"contrasts": list(contrasts), "pool": list(pool), "stems": stems,
            "idx": {c: (stems.index(a), stems.index(r)) for c, (a, r) in pairs.items()},
            "arms": [i for i, s in enumerate(stems) if s not in refs], "cls": {c: R.CONTRASTS[c][2] for c in contrasts}}


def pool_struct(pool: list) -> list:
    contrib = {c: {"seeds": list(Q.SEEDS1), "arm_runs": {s: R.runs_of(c, G, L2.ENGINE2, s)[0] for s in Q.SEEDS1},
                   "ref_runs": {s: R.runs_of(c, G, L2.ENGINE2, s)[1] for s in Q.SEEDS1}} for c in pool}
    return PL.structure(contrib)


@lru_cache(maxsize=None)
def bound(pool: tuple) -> dict:
    """analyze2_pool.mc_bound of the pool's actual pairing (its registered seed and replicates)."""
    return PL.mc_bound(pool_struct(list(pool)))


def blocks(unstable: bool = False) -> dict:
    pool = [c for c in SIA if not (unstable and c == UNSTABLE[0])]
    return {"SIA": block(SIA, pool), "NI": block(NI, []), "ALL": block(list(R.CONTRASTS), pool)}


@lru_cache(maxsize=None)
def crit(key: str, look: int, df: int) -> float:
    return A2.crit(key, look, df, Q.K1, Q.K2)


@lru_cache(maxsize=None)
def sdb(df: int) -> float:
    return A.sd_bound(df)


def cvec(key: str, look: int, df: np.ndarray) -> np.ndarray:
    out = np.empty(df.shape)
    for v in np.unique(df):
        out[df == v] = crit(key, look, int(v))
    return out


def corr_normals(rng, shape: tuple, rho: float) -> tuple:
    z = rng.standard_normal(shape + (2,))
    return z[..., 0], rho * z[..., 0] + math.sqrt(1 - rho * rho) * z[..., 1]


def draw(rng, blk: dict, row: dict, n: int, share: float = 0.5) -> dict:
    """One chunk of batches: run values (n, 10, stems) per metric and the batch's drawn reference SDs."""
    kind, mult = TRUTH[row["truth"]]
    pop = {k: (U * SDD[k] if kind == "SIA" else INIT[k]) for k in KEYS}
    s = {k: mult * pop[k] for k in KEYS}
    ns = len(blk["stems"])
    isref = np.array([i not in blk["arms"] for i in range(ns)])
    w = np.where(isref, math.sqrt(share), math.sqrt(1 - share))
    eC, eP = corr_normals(rng, (n, 10, ns), row["rho"])
    arm = np.zeros(ns)
    arm[blk["arms"]] = 1.0
    V = {"CHAT": LEVEL["CHAT"] * (1 + s["CHAT"] * w * eC + row["mu"] * arm),
         "PROSE": LEVEL["PROSE"] * (1 + s["PROSE"] * w * eP + row["cost"] * s["PROSE"] * arm)}
    if row.get("unstable"):
        a = blk["idx"][UNSTABLE[0]][0]
        for k in KEYS:
            V[k][:, UNSTABLE[1] - 101, a] = A.INF
    r7 = corr_normals(rng, (n, DF_D["CHAT"]), row["rho"])
    r4 = corr_normals(rng, (n, DF_I["CHAT"]), row["rho"])
    sdd = {k: SDD[k] * np.sqrt((z * z).sum(1) / DF_D[k]) for k, z in zip(KEYS, r7)}
    ini = {k: INIT[k] * np.sqrt((z * z).sum(1) / DF_I[k]) for k, z in zip(KEYS, r4)}
    return {"V": V, "sdd": sdd, "init": ini, "n": n}


def residual_sd(d: np.ndarray, bm: np.ndarray) -> tuple:
    """(sum of squared relative residuals, finite) per batch, as analyze_lib.residuals; a diverged seed gives none."""
    fin = np.isfinite(d).all(1)
    dd = np.where(fin[:, None], d, 0.0)
    r = (dd - dd.mean(1, keepdims=True)) / bm[:, None]
    return (r * r).sum(1), fin


def ref_of(cls: str, key: str, x: dict) -> tuple:
    """analyze2_lib.ref_sd on the drawn values: (rel array, df)."""
    if cls == "new init":
        return x["init"][key], DF_I[key]
    return U * x["sdd"][key], DF_D[key]


def pool_check(blk: dict, x: dict) -> dict | None:
    """analyze2_pool.check on the look-1 residuals of the pool's contrasts: {key: (fail, sd_rel, df_eff_int)}."""
    if not blk["pool"]:
        return None
    b = bound(tuple(blk["pool"]))
    out = {}
    for key in KEYS:
        V, ss, df = x["V"][key], 0.0, 0
        for c in blk["pool"]:
            a, r = blk["idx"][c]
            s2, _ = residual_sd(V[:, :5, a] - V[:, :5, r], V[:, :5, r].mean(1))
            ss, df = ss + s2, df + 4
        sd = np.sqrt(ss / df)
        out[key] = (sd > b["bound"] * U * x["sdd"][key], sd, b["df_eff_int"])
    return out


def sd_in_use(metric: str, cls_rel, cls_df: int, cands: list, why: np.ndarray, look: int) -> tuple:
    """analyze2_lib.floor_sd where a check failed (why): the largest SD among the class reference and cands (each
    (rel, df, used)), the first on a tie, at its df, raised to the class reference's threshold; else the class's."""
    n = why.shape[0]
    rel, df = np.broadcast_to(cls_rel, (n,)).astype(float), np.full(n, cls_df)
    for crel, cdf, use in cands:
        take = why & use & (crel > rel)
        rel, df = np.where(take, crel, rel), np.where(take, cdf, df)
    floor = crit(metric, look, cls_df) * np.broadcast_to(cls_rel, (n,))
    return np.where(why, np.maximum(rel, floor / cvec(metric, look, df)), rel), df


def labels(d: np.ndarray, thr: np.ndarray, bm: np.ndarray, need: int) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        dbar = d.mean(1)
    better = (-dbar > thr) & ((d < 0).sum(1) >= need)
    worse = (dbar > thr) & ((d > 0).sum(1) >= need)
    equal = np.abs(dbar) + thr < A.DELTA * bm
    return np.where(better, BETTER, np.where(worse, WORSE, np.where(equal, EQUAL, UNRES)))


def verdict(chat: np.ndarray, pw: np.ndarray, cccc_only: np.ndarray) -> np.ndarray:
    """analyze_lib.arm_verdict: CCCC-ONLY keeps a NOMINATE; a TIE keeps the plain guard."""
    return np.select([chat == BETTER, chat == WORSE, chat == EQUAL],
                     [np.where(pw & ~cccc_only, GF, NOM), REJ, np.where(pw, GF, TIE)], INC)


def read_look(dC, dP, bmC, bmP, cls: str, x: dict, pool: dict | None, look: int) -> dict:
    """analyze2_lib.read at one look for one contrast over a chunk of batches."""
    k = dC.shape[1]
    need = k if look == 1 else Q.sign_min(k)
    d, bm = {"CHAT": dC, "PROSE": dP}, {"CHAT": bmC, "PROSE": bmP}
    ref = {key: ref_of(cls, key, x) for key in KEYS}
    own = {}
    for key in KEYS:
        s2, fin = residual_sd(d[key], bm[key])
        sd = np.sqrt(s2 / (k - 1))
        own[key] = (fin & (sd > ref[key][0] * sdb(k - 1)), sd)
    no = np.zeros(dC.shape[0], bool)
    pf = {key: (pool[key][0] if pool and cls == "SIA" else no) for key in KEYS}
    why = own["CHAT"][0] | own["PROSE"][0] | pf["CHAT"] | pf["PROSE"]
    out = {"why": why}
    for key, src in (("CHAT", "CHAT"), ("PROSE", "PROSE"), ("SRC", "PROSE")):
        cands = [(x["init"][src], DF_I[src], np.ones_like(why))]
        if key != "SRC":
            if pool and cls == "SIA":
                cands.append((pool[src][1], pool[src][2], pf[src]))
            cands.append((own[src][1], k - 1, own[src][0]))
        rel, df = sd_in_use(src, ref[src][0], ref[src][1], cands, why, look)
        c = cvec(src, look, df)
        thr = c * (rel * bm[src]) / math.sqrt(k)
        out[key] = labels(d[src], thr, bm[src], need)
        if key == "PROSE":
            out["prose_sd"] = (rel, df)
    for tag, use in (("A", np.zeros_like(why)), ("B", np.ones_like(why))):
        rel, df = sd_in_use("PROSE", ref["PROSE"][0], ref["PROSE"][1], [(x["init"]["PROSE"], DF_I["PROSE"], use)],
                            use, look)
        out["P" + tag] = labels(dP, cvec("PROSE", look, df) * (rel * bmP) / math.sqrt(k), bmP, need) == WORSE
    pw = out["PROSE"] == WORSE
    out["cccc_only"] = pw & (out["SRC"] != WORSE)
    out["v"] = verdict(out["CHAT"], pw, out["cccc_only"])
    for tag in ("A", "B"):
        out["v" + tag] = verdict(out["CHAT"], out["P" + tag], np.zeros_like(pw))
    return out


def read_contrast(blk: dict, c: str, x: dict, pool: dict | None) -> dict:
    """Look 1, the extension, look 2: final labels per batch."""
    a, r = blk["idx"][c]
    VC, VP = x["V"]["CHAT"], x["V"]["PROSE"]
    looks = {}
    for look, k in ((1, 5), (2, 10)):
        looks[look] = read_look(VC[:, :k, a] - VC[:, :k, r], VP[:, :k, a] - VP[:, :k, r], VC[:, :k, r].mean(1),
                                VP[:, :k, r].mean(1), blk["cls"][c], x, pool, look)
    l1, l2 = looks[1], looks[2]
    ext = l1["v"] == INC
    pick = (lambda key: np.where(ext, l2[key], l1[key]))
    return {"l1": l1, "l2": l2, "ext": ext, **{f: pick(f) for f in ("v", "vA", "vB", "CHAT", "PROSE", "why",
                                                                      "cccc_only")}}


def read_block(blk: dict, x: dict) -> dict:
    pool = pool_check(blk, x)
    return {"pool": pool, "with": {c: read_contrast(blk, c, x, pool) for c in blk["contrasts"]},
            "without": {c: read_contrast(blk, c, x, None) for c in blk["contrasts"]}}


TALLY = ("v", "chat", "ext", "why", "pw", "cccc", "vA", "vB", "why_pw", "v1", "v2ext")


def tally_contrast(t: dict, r: dict) -> None:
    for i in range(5):
        t["v"][i] += int((r["v"] == i).sum())
        t["vA"][i] += int((r["vA"] == i).sum())
        t["vB"][i] += int((r["vB"] == i).sum())
        t["v1"][i] += int((r["l1"]["v"] == i).sum())
        t["v2ext"][i] += int(((r["l2"]["v"] == i) & r["ext"]).sum())
    for i in range(4):
        t["chat"][i] += int((r["CHAT"] == i).sum())
    pw = r["PROSE"] == WORSE
    t["ext"] += int(r["ext"].sum())
    t["why"] += int(r["why"].sum())
    t["pw"] += int(pw.sum())
    t["cccc"] += int(r["cccc_only"].sum())
    t["why_pw"] += int((r["why"] & pw).sum())


def new_tally() -> dict:
    return {"v": [0] * 5, "vA": [0] * 5, "vB": [0] * 5, "v1": [0] * 5, "v2ext": [0] * 5, "chat": [0] * 4, "ext": 0,
            "why": 0, "pw": 0, "cccc": 0, "why_pw": 0}


def run_row(args: tuple) -> dict:
    """One scenario row: reps batches in chunks; rng seeded by (seed, row index), so a row's numbers never depend on
    the worker count or on the other rows."""
    i, row, reps, seed = args
    rng = np.random.default_rng([seed, i])
    blk = blocks(row["unstable"])[TRUTH[row["truth"]][0]]
    out = {"row": row, "reps": reps, "block": TRUTH[row["truth"]][0], "pool_fail": {k: 0 for k in KEYS},
           "pool_fail_either": 0, "contrasts": {}, "family": {}, "paired_B": {}}
    for side in ("with", "without"):
        out["contrasts"][side] = {c: new_tally() for c in blk["contrasts"]}
        out["family"][side] = {"any_B": 0, "any_W": 0, "any_E": 0, "any_GF": 0, "any_NOM": 0}
    out["paired_B"] = {c: [0, 0] for c in blk["contrasts"]}
    for start in range(0, reps, CHUNK):
        x = draw(rng, blk, row, min(CHUNK, reps - start))
        res = read_block(blk, x)
        if res["pool"]:
            for k in KEYS:
                out["pool_fail"][k] += int(res["pool"][k][0].sum())
            out["pool_fail_either"] += int((res["pool"]["CHAT"][0] | res["pool"]["PROSE"][0]).sum())
        for side in ("with", "without"):
            anyb = anyw = anye = anyg = anyn = 0
            for c in blk["contrasts"]:
                r = res[side][c]
                tally_contrast(out["contrasts"][side][c], r)
                anyb, anyw, anye = anyb | (r["CHAT"] == BETTER), anyw | (r["CHAT"] == WORSE), anye | (r["CHAT"] == EQUAL)
                anyg, anyn = anyg | (r["v"] == GF), anyn | (r["v"] == NOM)
            f = out["family"][side]
            for key, v in (("any_B", anyb), ("any_W", anyw), ("any_E", anye), ("any_GF", anyg), ("any_NOM", anyn)):
                f[key] += int(np.sum(v))
        for c in blk["contrasts"]:
            bw, bo = res["with"][c]["CHAT"] == BETTER, res["without"][c]["CHAT"] == BETTER
            out["paired_B"][c][0] += int((bw & ~bo).sum())
            out["paired_B"][c][1] += int((~bw & bo).sum())
    return out


def run_poolrow(args: tuple) -> dict:
    """The pooled check alone (F(CHAT)): known or drawn reference, the reference runs' share p of d's variance."""
    i, row, reps, seed = args
    rng = np.random.default_rng([seed, 1000 + i])
    blk = blocks()["SIA"]
    fails = 0
    for start in range(0, reps, CHUNK):
        n = min(CHUNK, reps - start)
        x = draw(rng, blk, {"truth": "SIA at u", "rho": 0.0, "mu": 0.0, "cost": 0.0}, n, row["share"])
        x["V"] = {k: LEVEL[k] + (v - LEVEL[k]) * row["ratio"] for k, v in x["V"].items()}
        if row["ref"] == "known":
            x["sdd"] = {k: np.full(n, SDD[k]) for k in KEYS}
        fails += int(pool_check(blk, x)["CHAT"][0].sum())
    return {"row": row, "reps": reps, "fail": fails}


# ---------------------------------------------------------------- the figures SCREENS2.txt prints, from the JSON
def find(js: dict, truth: str, rho: float = 0.0, mu: float = 0.0, cost: float = 0.0, unstable: bool = False) -> dict:
    hit = [r for r in js["rows"] if r["row"] == {"truth": truth, "rho": rho, "mu": mu, "cost": cost,
                                                  "unstable": unstable}]
    assert len(hit) == 1, (truth, rho, mu, cost, unstable)
    return hit[0]


def rate(k: int, n: int) -> str:
    return f"{k / n:.4f}"


def se(p: float, n: int) -> float:
    return math.sqrt(max(p * (1 - p), 0.0) / n)


def figures(js: dict) -> dict:
    """Every figure SCREENS2.txt's Monte Carlo entry prints, by name, formatted as printed: rates to 4 places, Monte
    Carlo SEs to 5. Per-contrast figures are the mean over the block's contrasts and their largest; the SE printed
    beside a mean is the largest per-contrast SE (a mean's SE is at most that)."""
    n, f = js["reps"], {}
    for r in js["rows"]:
        w = r["row"]
        tag = f"{w['truth']}|{w['rho']}|{w['mu']}|{w['cost']}|{'U' if w['unstable'] else ''}"
        cs = list(r["contrasts"]["with"])
        for side in ("with", "without"):
            T = r["contrasts"][side]
            for name, get in (("B", lambda t: t["chat"][BETTER]), ("W", lambda t: t["chat"][WORSE]),
                              ("E", lambda t: t["chat"][EQUAL]), ("I", lambda t: t["chat"][UNRES]),
                              ("ext", lambda t: t["ext"]), ("GF", lambda t: t["v"][GF]),
                              ("NT", lambda t: t["v"][NOM] + t["v"][TIE]), ("GFA", lambda t: t["vA"][GF]),
                              ("GFB", lambda t: t["vB"][GF]), ("NTA", lambda t: t["vA"][NOM] + t["vA"][TIE]),
                              ("NTB", lambda t: t["vB"][NOM] + t["vB"][TIE]), ("why", lambda t: t["why"]),
                              ("cccc", lambda t: t["cccc"]), ("pw", lambda t: t["pw"])):
                ps = [get(T[c]) / n for c in cs]
                f[f"{tag}|{side}|{name}|mean"] = f"{sum(ps) / len(ps):.4f}"
                f[f"{tag}|{side}|{name}|max"] = f"{max(ps):.4f}"
                f[f"{tag}|{side}|{name}|se"] = f"{max(se(p, n) for p in ps):.5f}"
            for k, v in r["family"][side].items():
                f[f"{tag}|{side}|fam_{k}"] = rate(v, n)
                f[f"{tag}|{side}|fam_{k}|se"] = f"{se(v / n, n):.5f}"
        diffs = [(a - b) / n for a, b in r["paired_B"].values()]
        f[f"{tag}|dB|mean"] = f"{sum(diffs) / len(diffs):.4f}"
        dse = [math.sqrt(max((a + b) / n - ((a - b) / n) ** 2, 0) / n) for a, b in r["paired_B"].values()]
        f[f"{tag}|dB|se"] = f"{max(dse):.5f}"
        f[f"{tag}|only_with"] = f"{sum(a for a, _ in r['paired_B'].values()):,}"
        f[f"{tag}|only_without"] = f"{sum(b for _, b in r['paired_B'].values()):,}"
        f[f"{tag}|readings"] = f"{n * len(cs):,}"
        if r["block"] == "SIA":
            for k in KEYS:
                f[f"{tag}|pool_{k}"] = rate(r["pool_fail"][k], n)
            f[f"{tag}|pool_either"] = rate(r["pool_fail_either"], n)
            f[f"{tag}|pool|se"] = f"{max(se(v / n, n) for v in [*r['pool_fail'].values(), r['pool_fail_either']]):.5f}"
        if w["unstable"]:
            t = r["contrasts"]["with"][UNSTABLE[0]]
            for name, k in (("l1_REJ", t["v1"][REJ]), ("ext", t["ext"]), ("l2_REJ", t["v2ext"][REJ]),
                            ("fin_INC", t["v"][INC]), ("fin_B", t["chat"][BETTER]), ("fin_E", t["chat"][EQUAL])):
                f[f"{tag}|S011|{name}"] = rate(k, n)
            others = [r["contrasts"]["with"][c]["chat"][BETTER] / n for c in cs if c != UNSTABLE[0]]
            f[f"{tag}|others_B|mean"] = f"{sum(others) / len(others):.4f}"
    for i, p in enumerate(js["poolrows"]):
        f[f"pool{i}"] = rate(p["fail"], p["reps"])
        f[f"pool{i}|se"] = f"{se(p['fail'] / p['reps'], p['reps']):.5f}"
    b, b11 = js["bound"], js["bound_unstable"]
    f.update({"bound": f"{b['bound']:.4f}", "df_eff": f"{b['df_eff']:.2f}", "bound11": f"{b11['bound']:.4f}",
              "df_eff11": f"{b11['df_eff']:.2f}", "thrA": f"{js['thresholds_pct']['PROSE class']:.4f}",
              "thrB": f"{js['thresholds_pct']['PROSE re-read']:.4f}",
              "thrPool": f"{100 * A.t_ppf(0.975, b['df_eff_int']) * b['bound'] * js['u'] * js['sd_d']['PROSE']:.4f}"})
    fam = (lambda t: float(f[f"{t}|0.0|0.0|0.0||with|fam_any_B"]))
    f["union"] = f"{fam('SIA at u') + fam('new init'):.4f}"            # the 19's union bound of the two blocks
    f["unionx"] = f"{fam('SIA x1.5') + fam('new init x1.5'):.4f}"
    cc = js["crosscheck"]
    f.update({f"cc_{k}": f"{v:,}" for k, v in {**cc["paths"], "batches": cc["batches"], "compared": cc["compared"],
                                                "disagree": len(cc["disagree"])}.items()})
    return f


# ---------------------------------------------------------------- crosscheck against analyze2.look1 / look2 themselves
def _table(blk: dict, x: dict, j: int) -> dict:
    """Run values of batch j by run name (and batch 1's base_s and s005_base_s twins, so B1's gates read t = 0)."""
    t = {}
    for si, st in enumerate(blk["stems"]):
        for s in range(10):
            vc, vp = float(x["V"]["CHAT"][j, s, si]), float(x["V"]["PROSE"][j, s, si])
            t[f"{st}_s{101 + s}"] = ({"diverged": True} if not math.isfinite(vc) else
                                     {"CHAT": vc, "PROSE": vp, "cccc": vp, "gutenberg": vp, "wikimedia": vp})
    for s in Q.SEEDS1:
        t[f"base_s{s}"], t[f"s005_base_s{s}"] = t[f"base2_s{s}"], t[f"base2m8_s{s}"]
    return t


def _e3(x: dict, j: int) -> tuple:
    e3, p3 = copy.deepcopy(E3), copy.deepcopy(P3)
    for key, m in A.METRICS.items():
        src = "CHAT" if key == "CHAT" else "PROSE"
        e3["noise_5M_250M"][m]["SD_d_rel"] = float(x["sdd"][src][j])
        p3["families"][m]["INIT"]["rel"] = float(x["init"][src][j]) / math.sqrt(2)
    return e3, p3


def crosscheck(n: int, seed: int = SEED, kinds: list | None = None) -> dict:
    """n batches of each CROSS kind: analyze2.look1 (with its pooled check, and with an ok pool record) and look2 against
    this file's reading. Returns counts of batches, contrasts compared, disagreements and the paths exercised."""
    import analyze2 as Z
    saved = (Z.values, Z.gap, Z.replays_ok, Z.FP.load, Z.PL.mc_bound)
    quant = [(mod, name, getattr(mod, name)) for mod in (A, A2, Q) for name in ("t_ppf", "chi2_ppf")
             if hasattr(mod, name)]
    for mod, name, f in quant:       # the same pure quantile functions, remembered (speed only)
        setattr(mod, name, lru_cache(maxsize=None)(f))
    memo = {}

    def mc(struct, *a, **k):
        key = tuple((c["name"], tuple(c["pairs"])) for c in struct)
        if key not in memo:
            memo[key] = saved[4](struct, *a, **k)
        return memo[key]
    table: dict = {}
    Z.values = lambda runs, name: table.get(name)
    Z.gap = lambda runs, name: False
    Z.replays_ok = lambda *a, **k: (True, [])
    Z.FP.load = lambda d: {"commit": "x"}
    Z.PL.mc_bound = mc
    ok_pool = {"outcome": {k: {"ok": True, "sd_rel": 0.0, "df_eff": 26} for k in KEYS}}
    out = {"batches": 0, "compared": 0, "disagree": [], "paths": {p: 0 for p in (
        "pool_fail_CHAT", "pool_fail_PROSE", "own_fail", "extends", "look2_read", "cccc_only", "unstable")}}
    rng = np.random.default_rng([seed, 99])
    runs = tempfile.mkdtemp(prefix="rulesim_")
    try:
        for kind in kinds or CROSS:
            blk = blocks(kind["unstable"])["ALL"]
            x = draw(rng, blk, kind, n)
            mine = read_block(blk, x)
            for j in range(n):
                out["batches"] += 1
                table.clear()
                table.update(_table(blk, x, j))
                e3, p3 = _e3(x, j)
                for side, rec in (("with", None), ("without", ok_pool)):
                    l1 = Z.look1(runs, runs, G, e3, p3, rec)
                    l2 = Z.look2(runs, l1, e3, p3)
                    for c in blk["contrasts"]:
                        m = mine[side][c]
                        got1 = l1["contrasts"][c]
                        want = (VERDICTS[int(m["l1"]["v"][j])], int(m["l1"]["CHAT"][j]), bool(m["ext"][j]))
                        have = (got1["verdict"], ("BETTER", "WORSE", "EQUAL", "UNRESOLVED").index(
                            got1["readings"]["CHAT"]["label"]), bool(got1["extends"]))
                        out["compared"] += 1
                        if want != have:
                            out["disagree"].append([kind["truth"], j, side, c, 1, want, have])
                        if m["ext"][j]:
                            g2 = l2["contrasts"][c]
                            w2 = (VERDICTS[int(m["l2"]["v"][j])], int(m["l2"]["CHAT"][j]))
                            h2 = (g2["verdict"], ("BETTER", "WORSE", "EQUAL", "UNRESOLVED").index(
                                g2["readings"]["CHAT"]["label"]))
                            out["paths"]["look2_read"] += side == "with"
                            if w2 != h2:
                                out["disagree"].append([kind["truth"], j, side, c, 2, w2, h2])
                        if side == "with":
                            out["paths"]["own_fail"] += int(A2.OWN in got1["labels"])
                            out["paths"]["extends"] += int(bool(got1["extends"]))
                            out["paths"]["cccc_only"] += int("CCCC-ONLY" in got1["labels"])
                            out["paths"]["unstable"] += int("UNSTABLE" in got1["labels"])
                    if side == "with":
                        pc = l1["pooled_sia_check"]["outcome"]
                        for k in KEYS:
                            out["paths"][f"pool_fail_{k}"] += int(not pc[k]["ok"])
                            if bool(mine["pool"][k][0][j]) != (not pc[k]["ok"]):
                                out["disagree"].append([kind["truth"], j, "pool", k])
    finally:
        Z.values, Z.gap, Z.replays_ok, Z.FP.load, Z.PL.mc_bound = saved
        for mod, name, f in quant:
            setattr(mod, name, f)
        os.rmdir(runs)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--crosscheck", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(HERE, "screens2_rulesim.json"))
    a = ap.parse_args(argv)
    b12, b11 = bound(tuple(blocks()["SIA"]["pool"])), bound(tuple(blocks(True)["SIA"]["pool"]))
    out = {"seed": a.seed, "reps": a.reps, "chunk": CHUNK, "u": U, "sd_d": SDD, "init": INIT, "df_d": DF_D,
           "df_init": DF_I, "rows_def": ROWS, "poolrows_def": POOLROWS,
           "bound": {k: b12[k] for k in ("bound", "df", "df_eff", "df_eff_int", "reps", "numpy_seed", "contrasts")},
           "bound_unstable": {k: b11[k] for k in ("bound", "df", "df_eff", "df_eff_int", "contrasts")},
           "thresholds_pct": {"PROSE class": 100 * A.t_ppf(0.975, DF_D["PROSE"]) * U * SDD["PROSE"],
                              "PROSE re-read": 100 * A.t_ppf(0.975, DF_I["PROSE"]) * INIT["PROSE"]},
           "repro": run_row((0, ROWS[0], 2 * CHUNK, a.seed))}
    print(f"bound {b12['bound']:.4f} df_eff {b12['df_eff']:.2f}; unstable pool {b11['bound']:.4f} {b11['df_eff']:.2f}",
          flush=True)
    out["crosscheck"] = crosscheck(a.crosscheck, a.seed)
    cc = out["crosscheck"]
    print(f"crosscheck {cc['batches']} batches, {cc['compared']} readings, {len(cc['disagree'])} disagree; "
          f"paths {cc['paths']}", flush=True)
    jobs = [(i, r, a.reps, a.seed) for i, r in enumerate(ROWS)]
    pjobs = [(i, r, a.reps, a.seed) for i, r in enumerate(POOLROWS)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        out["poolrows"] = list(ex.map(run_poolrow, pjobs))
        for p in out["poolrows"]:
            print(f"pool {p['row']} fail {p['fail'] / p['reps']:.4f}", flush=True)
        out["rows"] = []
        for res in ex.map(run_row, jobs):
            out["rows"].append(res)
            w, o = res["contrasts"]["with"], res["contrasts"]["without"]
            fb = [w[c]["chat"][BETTER] / a.reps for c in w]
            fo = [o[c]["chat"][BETTER] / a.reps for c in o]
            print(f"{res['row']} pool {res['pool_fail']} B with {np.mean(fb):.5f} without {np.mean(fo):.5f}", flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, sort_keys=True)
        f.write("\n")
    print("DONE", a.out, flush=True)
    return 0 if not cc["disagree"] else 1


if __name__ == "__main__":
    sys.exit(main())
