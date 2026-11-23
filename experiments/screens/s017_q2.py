"""S017's Q2 reading (experiments/S017_seqlen_curr/notes.txt QUESTIONS Q2, fixed after critique R12; reported as a
magnitude, no rule). Reads run directories only (log.jsonl, gpu_others.jsonl, status.jsonl's times are not used).

  python s017_q2.py --runs DIR --pick G [--out FILE]
Per seed 101-105 (Q2 reads look-1 seeds only; 106-110 are reported), for the arm s017_span_g<G>_s<seed> and its BASE
base2_s<seed>: the median tok_per_s of each stage from log.jsonl (records with step <= 3,814, and >= 3,815; a resumed
run's repeated steps keep their last record), the stage tokens from the cumulative "tokens" field, and the training
hours T = stage-1 tokens / median_1 + stage-2 tokens / median_2. The saving is T_BASE - T_arm in hours and in % of T_BASE
per seed, their mean and the seeds per sign. A seed where either run's gpu_others.jsonl lists any non-lock GPU process
is marked, and the summary is given with and without those seeds (the notes' TIE line).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

UNTIL = 3815            # SCREENS2 SPAN until_step: the short span covers steps 0..3,814
SEEDS = (101, 102, 103, 104, 105)


def stages(run_dir: str) -> dict | None:
    p = os.path.join(run_dir, "log.jsonl")
    if not os.path.isfile(p):
        return None
    by = {}
    for ln in open(p, encoding="utf-8", errors="replace"):
        ln = ln.replace("\0", "").strip()
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict) and "tok_per_s" in r and "step" in r:
            by[int(r["step"])] = r
    s1 = [r for s, r in sorted(by.items()) if s < UNTIL]
    s2 = [r for s, r in sorted(by.items()) if s >= UNTIL]
    if not s1 or not s2:
        return None
    t1, t2 = s1[-1]["tokens"], s2[-1]["tokens"] - s1[-1]["tokens"]
    m1, m2 = st.median(r["tok_per_s"] for r in s1), st.median(r["tok_per_s"] for r in s2)
    return {"median_1": m1, "median_2": m2, "tokens_1": t1, "tokens_2": t2, "hours": (t1 / m1 + t2 / m2) / 3600}


def others(run_dir: str) -> list:
    p = os.path.join(run_dir, "gpu_others.jsonl")
    if not os.path.isfile(p):
        return ["no gpu_others.jsonl"]
    seen = []
    for ln in open(p, encoding="utf-8", errors="replace"):
        try:
            seen += [o["cmd"] for o in json.loads(ln).get("others", [])]
        except ValueError:
            continue
    return sorted(set(seen))


def summary(rows: dict) -> dict:
    d = [r["saving_h"] for r in rows.values()]
    pc = [r["saving_pct"] for r in rows.values()]
    return {"seeds": sorted(rows), "mean_saving_h": st.fmean(d) if d else None, "mean_saving_pct": st.fmean(pc) if pc
            else None, "faster": sum(x > 0 for x in d), "slower": sum(x < 0 for x in d)}


def q2(runs: str, pick: float) -> dict:
    g = str(int(pick)) if float(pick).is_integer() else str(pick)
    rows, missing = {}, []
    for s in SEEDS:
        a, b = os.path.join(runs, f"s017_span_g{g}_s{s}"), os.path.join(runs, f"base2_s{s}")
        sa, sb = stages(a), stages(b)
        if sa is None or sb is None:
            missing.append(s)
            continue
        oth = {"arm": others(a), "base": others(b)}
        rows[s] = {"arm": sa, "base": sb, "saving_h": sb["hours"] - sa["hours"],
                   "saving_pct": 100 * (sb["hours"] - sa["hours"]) / sb["hours"], "non_lock_gpu": oth,
                   "marked": bool(oth["arm"] or oth["base"])}
    clean = {s: r for s, r in rows.items() if not r["marked"]}
    return {"rule": "S017 Q2 (reported, no rule)", "pick": pick, "per_seed": rows, "missing": missing,
            "all_seeds": summary(rows), "without_marked_seeds": summary(clean),
            "saving_every_seed": bool(rows) and not missing and all(r["saving_h"] > 0 for r in rows.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pick", type=float, required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    txt = json.dumps(q2(a.runs, a.pick), indent=1, sort_keys=True)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
