"""SCREENS2 POOLED SIA CHECK ACROSS LOOKS (experiments/SCREENS2.txt, SEQUENTIAL RULE, rewritten in round 3, N1): ONE check
per metric (CHAT, PROSE) on the complete pool of LOOK-1 residuals of the SIA family contrasts (screens2_reg.SIA_POOL),
decided once and held at both looks. Pure functions; numpy for the Monte Carlo (Planck's venv has it, not scipy).

  structure(contrasts)   the pool's pairing from the contrasts actually read: per contrast, its seeds and the run name of
                         its arm and its reference at each seed (two contrasts that share a run at a seed correlate 1/2)
  mc_bound(struct)       the 95th percentile, under the null, of the pooled SD over the class reference for that exact
                         pairing: every run's noise independent normal with one variance (so each d_s has the reference
                         SD), numpy seed 20261012, 1,000,000 replicates; also df (the naive sum of k - 1) and df_eff,
                         Satterthwaite's df^2 / tr((A Sigma)^2) for the residual quadratic form A, floored to an integer
  check(read, struct)    pooled SD (residuals d_s - dbar over the reference's mean) against bound x u x SD_d; a contrast
                         whose arm diverged at a seed adds no residuals (analyze_lib.residuals); seeds 106-110 never enter
Registered expectation (EXPECTED NUMBERS, 2026-10-12): the 12-contrast pool at the registered settings gives a bound of
1.2372 and df_eff 24.00 (with S019 at v8, 2026-11-29: 1.2266 and 26.18, the code computing them from the actual
pool); a failure re-reads by analyze2_lib.read under B4 (3)'s FLOOR.
"""
from __future__ import annotations

import math

import numpy as np

import analyze_lib as A

SEED, REPS = 20261012, 1_000_000


def structure(contrasts: dict) -> list[dict]:
    """contrasts {name: {"seeds": [...], "arm_runs": {seed: run}, "ref_runs": {seed: run}}} of the SIA family read at
    look 1 (only seeds 101-105 are kept) -> [{"name", "pairs": [(arm run, ref run), ...]}] in name order."""
    out = []
    for name in sorted(contrasts):
        c = contrasts[name]
        seeds = [s for s in c["seeds"] if 101 <= s <= 105]
        if len(seeds) >= 2:
            out.append({"name": name, "pairs": [(c["arm_runs"][s], c["ref_runs"][s]) for s in seeds]})
    return out


def design(struct: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(D, C): d = D e for run noise e; C centres the d_s within each contrast (block diagonal)."""
    runs = sorted({r for c in struct for p in c["pairs"] for r in p})
    col = {r: i for i, r in enumerate(runs)}
    n = sum(len(c["pairs"]) for c in struct)
    D, C, i = np.zeros((n, len(runs))), np.zeros((n, n)), 0
    for c in struct:
        k = len(c["pairs"])
        for j, (a, b) in enumerate(c["pairs"]):
            D[i + j, col[a]] += 1.0
            D[i + j, col[b]] -= 1.0
        C[i:i + k, i:i + k] = np.eye(k) - 1.0 / k
        i += k
    return D, C


def df_eff(struct: list[dict]) -> tuple[int, float]:
    """(naive df, Satterthwaite df_eff) of the pooled variance: A = D^T C D, run covariance I / 2 (each d_s variance 1),
    df_eff = tr(A Sigma)^2 / tr((A Sigma)^2) (exact for the quadratic form's first two moments)."""
    D, C = design(struct)
    a = D.T @ C @ D / 2.0
    return sum(len(c["pairs"]) - 1 for c in struct), float(np.trace(a) ** 2 / np.trace(a @ a))


def mc_bound(struct: list[dict], reps: int = REPS, seed: int = SEED, chunk: int = 50_000) -> dict:
    """The null 95th percentile of sqrt(sum r^2 / df) for unit-SD d_s with the pool's run sharing."""
    D, C = design(struct)
    df, dfe = df_eff(struct)
    M = C @ D                                                         # residuals r = C D e
    rng = np.random.default_rng(seed)
    vals = []
    for start in range(0, reps, chunk):
        e = rng.standard_normal((min(chunk, reps - start), D.shape[1])) * math.sqrt(0.5)
        r = e @ M.T
        vals.append(np.sqrt((r * r).sum(axis=1) / df))
    v = np.concatenate(vals)
    dfi = int(math.floor(dfe + 1e-9))       # the registered pool's 24.00 computes as 23.99999999999999
    return {"bound": float(np.quantile(v, 0.95)), "df": df, "df_eff": dfe, "df_eff_int": dfi, "reps": reps,
            "numpy_seed": seed, "contrasts": [c["name"] for c in struct]}


def check(read: dict, struct: list[dict], noise: dict, u: float, bound: dict | None = None) -> dict:
    """read {name: analyze2_lib.contrast2 look-1 result}; -> {key: {sd_rel, limit_rel, bound, df, df_eff, ok}}."""
    names = {c["name"] for c in struct}
    if any(len(A.residuals(read[n], "CHAT")) < 2 for n in names):
        raise ValueError("the pool's structure holds a contrast that adds no residuals (a diverged arm seed): rebuild")
    bound = bound or mc_bound(struct)
    if set(bound["contrasts"]) != names:
        raise ValueError("the Monte Carlo bound was computed for another pool")
    out = {}
    for key in ("CHAT", "PROSE"):
        rs = [A.residuals(read[n], key) for n in sorted(names)]
        rs = [r for r in rs if len(r) >= 2]
        df = sum(len(r) - 1 for r in rs)
        if not df:
            continue
        sd = math.sqrt(sum(x * x for r in rs for x in r) / df)
        lim = bound["bound"] * u * noise[A.METRICS[key]]["SD_d_rel"]
        out[key] = {"sd_rel": sd, "limit_rel": lim, "bound": bound["bound"], "df": df, "df_eff": bound["df_eff_int"],
                    "contrasts": len(rs), "ok": sd <= lim}
    return out
