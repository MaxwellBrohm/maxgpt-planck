"""Mutation check of test_numbers14.py (rc12/notes.txt STEP 14N): each mutant breaks one recorded number, one
text fragment or one rule of rederive14.py in a scratch copy, and test_numbers14.py must fail on it; the unmutated copy
must pass. Mutants that need the raw copies run only when --raw, --panel and --lik are given (else "not run").
Since 2026-11-19 (rc12/notes.txt STEP 16) the logs are the 2026-11-19 recording (tables14.FILES) and every run passes
--allow-not-regraded, so the checks are tested whatever rows still wait for a regrade; the "gate:" mutants run without
it on a copy whose not_regraded marks are removed: that copy must pass, and with one row marked it must fail.
  python3 -B mutation_numbers14.py [--raw R --panel P --lik L]   (exit 1: a mutant survived or the baseline failed)"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
COPY = ["test_numbers14.py", "rederive14.py", "tables14.py", "notes.txt", "pins.json"]
LOGS = ["extras14_20261119.jsonl", "panel_20261119.jsonl", "lik_rows_20261011.jsonl", "lik_tokcheck_pc.json"]


def jl(name, pred, fn):
    """edit the first JSONL row of logs/<name> that pred accepts (fn returns the new row, or None to drop it)."""
    def go(d):
        p = os.path.join(d, "logs", name)
        rows, done = [json.loads(x) for x in open(p)], False
        out = []
        for r in rows:
            if not done and pred(r):
                done, r = True, fn(r)
            if r is not None:
                out.append(r)
        assert done, name
        open(p, "w").writelines(json.dumps(r, sort_keys=True) + "\n" for r in out)
    return go


def tx(path, old, new):
    def go(d):
        p = os.path.join(d, path)
        s = open(p).read()
        assert old in s, (path, old)
        open(p, "w").write(s.replace(old, new, 1))
    return go


def setk(r, path, v):
    x = r
    for k in path[:-1]:
        x = x[k]
    x[path[-1]] = v
    return r


def is_(kind, model, render=None):
    return lambda r: r["kind"] == kind and r["model"] == model and (render is None or r["render"] == render)


def lik_is(model, render):
    return lambda r: r["model"] == model and r["render"] == render


P12 = "prereg/RC-12.draft.txt"
MUTANTS = [
    ("R off its families", jl("extras14_20261119.jsonl", is_("mean3", "minimind-3", "template"),
                               lambda r: setk(r, ["R"], r["R"] + 0.01)), False),
    ("CI bound moved", jl("extras14_20261119.jsonl", is_("ci", "cRia-LM-75M-Instruct"),
                          lambda r: setk(r, ["ci", "lo"], r["ci"]["lo"] + 0.01)), False),
    ("CI part flag flipped", jl("extras14_20261119.jsonl", is_("ci", "Swen-28M"),
                                lambda r: setk(r, ["ci_part_met"], False)), False),
    ("Base plain row dropped", jl("extras14_20261119.jsonl", is_("mean3", "Falcon-H1-Tiny-90M-Base", "plain"),
                                  lambda r: None), False),
    ("new extra regrades differently", jl("extras14_20261119.jsonl", is_("mean3", "minimind-3", "plain"),
                                          lambda r: setk(r, ["regraded_rows_differing"], 3)), False),
    ("panel comparator R", jl("panel_20261119.jsonl", is_("mean3", "Qwen2.5-0.5B-Instruct", "template"),
                              lambda r: setk(r, ["R"], r["R"] + 1e-6)), False),
    ("lik matched count", jl("lik_rows_20261011.jsonl", lik_is("Qwen/Qwen3-0.6B", "plain"),
                             lambda r: setk(r, ["families", "ROLE", "n_matched"], 34)), False),
    ("lik self-check failed", jl("lik_rows_20261011.jsonl", lik_is("unsloth/gemma-3-270m-it", "template"),
                                 lambda r: setk(r, ["selfcheck", "ok"], False)), False),
    ("lik model dropped", jl("lik_rows_20261011.jsonl", lik_is("LiquidAI/LFM2-700M", "plain"), lambda r: None), False),
    ("lik common foils", jl("lik_rows_20261011.jsonl", lik_is("SmallDoge/Doge-160M-Instruct", "template"),
                            lambda r: setk(r, ["vs_qwen", "TOPIC", "n_common"], 23)), False),
    ("prereg s12 new extra R", tx("prereg/RC-12.draft.txt", "Curriculum R 13.09 (+4.45", "Curriculum R 13.10 (+4.45"),
     False),
    ("prereg s12 old extra CI", tx("prereg/RC-12.draft.txt", "1.24 (-7.19 to -4.31)", "1.24 (-7.20 to -4.31)"), False),
    ("prereg s10b P bound", tx("prereg/RC-12.draft.txt", "P at most 0.083", "P at most 0.082"), False),
    ("prereg s4 LOOKUP row", tx("prereg/RC-12.draft.txt", "Qwen3-0.6B 0.74 against 0.22",
                                "Qwen3-0.6B 0.73 against 0.22"), False),
    ("prereg s12 clause max S7", tx("prereg/RC-12.draft.txt", "added before the lock outside tier 1 at most 2.48",
                                    "added before the lock outside tier 1 at most 2.47"), False),
    ("notes table cell", tx("rc12/notes.txt", "cRia-75M              3.44  0.75", "cRia-75M              3.44  0.76"),
     False),
    # STEP 16T (2026-11-30): the five tier-1 rows
    ("tier-1 row regrades differently", jl("extras14_20261119.jsonl", is_("mean3", "Qwen3.5-2B", "template"),
                                           lambda r: setk(r, ["regraded_rows_differing"], 2)), False),
    ("tier-1 plain row dropped", jl("extras14_20261119.jsonl", is_("mean3", "LFM2-2.6B-Exp", "plain"),
                                    lambda r: None), False),
    ("prereg s12 tier-1 row", tx("prereg/RC-12.draft.txt", "Qwen3.5-2B R 36.36 (+26.00", "Qwen3.5-2B R 36.37 (+26.00"),
     False),
    ("prereg s12 tier-1 plain R", tx("prereg/RC-12.draft.txt", "R 0.59, 9.36, 24.18", "R 0.59, 9.37, 24.18"), False),
    ("prereg s12 tier-1 max S7", tx("prereg/RC-12.draft.txt", "most 28.97 (at or below", "most 28.96 (at or below"),
     False),
    ("prereg s12 tier-1 S7 upper bound", tx("prereg/RC-12.draft.txt", "its CI's upper bound 33.33",
                                            "its CI's upper bound 33.34"), False),
    ("prereg s12 tier-1 Level A key", tx("prereg/RC-12.draft.txt", "C_noupd at most 0.458", "C_noupd at most 0.459"),
     False),
    ("prereg s12 tier-1 LOOKUP", tx("prereg/RC-12.draft.txt", "LOOKUP bar (at most 0.007)",
                                    "LOOKUP bar (at most 0.000)"), False),
    ("prereg s12 tier-1 at or below 0.6B", tx("prereg/RC-12.draft.txt", "are at 0.062 or less", "are at 0.061 or less"),
     False),
    ("prereg s10b tier-1 P bound", tx("prereg/RC-12.draft.txt", "P at most 0.750", "P at most 0.749"), False),
    ("notes tier-1 table cell", tx("rc12/notes.txt", "LFM2-2.6B-Exp        42.96 28.97",
                                   "LFM2-2.6B-Exp        42.96 28.98"), False),
    # the review of STEP 16T (2026-11-30): the numbers it found unpinned, s10's re-anchor sentences, s12's pins pointer
    ("prereg s12 Qwen3.5-2B plain empty share", tx(P12, "(0.155 of Qwen3.5-2B's plain", "(0.154 of Qwen3.5-2B's plain"),
     False),
    ("prereg s12 at or below 0.6B single seeds", tx(P12, "(single seeds at most 0.125)", "(single seeds at most 0.124)"),
     False),
    ("prereg s12 nearest pooled value", tx(P12, "0.521 pooled over seeds 1-3", "0.520 pooled over seeds 1-3"), False),
    ("prereg s12 single seeds at that key", tx(P12, "on that key in three places", "on that key in two places"), False),
    ("prereg s12 best S7 at or below 0.6B", tx(P12, "(at or below 0.6B at most 4.53, MNN",
                                               "(at or below 0.6B at most 4.52, MNN"), False),
    ("prereg s12 the nonzero extra LOOKUP", tx(P12, "except Qwen3.5-2B's 0.007", "except Qwen3.5-2B's 0.008"), False),
    ("prereg s10b tier-1 LOOKUP CI", tx(P12, "(CI 0.000 to 0.042)", "(CI 0.000 to 0.041)"), False),
    ("prereg s10b tier-1 P list", tx(P12, "(Qwen3.5-2B 0.750, LFM2-2.6B-Exp 0.660",
                                     "(Qwen3.5-2B 0.750, LFM2-2.6B-Exp 0.661"), False),
    ("prereg s10b tier-1 highest X", tx(P12, "Loom-Weave-4's 0.035", "Loom-Weave-4's 0.034"), False),
    ("prereg s10b tier-1 highest X's P", tx(P12, "is the highest, with P 0.007", "is the highest, with P 0.006"), False),
    ("prereg s10b tier-1 best seed", tx(P12, "is 0.021 (Qwen3.5-2B template seed 1)",
                                        "is 0.021 (Qwen3.5-2B template seed 2)"), False),
    ("prereg s10 best rate unscoped", tx(P12, "the best dev rate of any model scored before\n    the tier-1 rows, render "
                                              "or seed is 0.312", "the best dev rate of any model, render or\n    seed "
                                              "is 0.312"), False),
    ("prereg s10 best rate below a recorded one", tx(P12, "render or seed is 0.312 (CORR:U), 0.500 (C_noupd), 0.438",
                                                     "render or seed is 0.291 (CORR:U), 0.500 (C_noupd), 0.438"), False),
    ("prereg s10 not said pooled", tx(P12, "no tested model reached it pooled over its sampling seeds, as the bars read:",
                                      "no tested model reached it:"), False),
    ("prereg s10 tier-1 pooled best", tx(P12, "0.278 (BIND, Qwen3.5-2B template)", "0.277 (BIND, Qwen3.5-2B template)"),
     False),
    ("prereg s10 tier-1 single best", tx(P12, "0.469 (CORR:U,", "0.468 (CORR:U,"), False),
    ("prereg s12 pins.json tier1 pointer", tx(P12, "pinned in rc12/pins.json, in its",
                                              'pinned in rc12/pins.json "tier1", in its'), False),
    ("tier-1 row's pooled LOOKUP above its seeds", jl("extras14_20261119.jsonl", is_("mean3", "Qwen3.5-2B", "plain"),
                                                      lambda r: setk(r, ["F_LOOKUP"], 0.5)), False),
    ("tier-1 row pooled at the Level A bar", jl("extras14_20261119.jsonl", is_("mean3", "LFM2-2.6B-Exp", "plain"),
                                                lambda r: setk(r, ["CORR:C_noupd"], 0.6)), False),
    ("tier-1 seed loop rate off its raw run", jl("extras14_20261119.jsonl",
                                                lambda r: is_("per_seed", "Qwen3.5-2B", "template")(r) and r["seed"] == "2",
                                                lambda r: setk(r, ["loop"], r["loop"] + 0.01)), True),
    ("rederive: OWN ungated", tx("rc12/rederive14.py", 'and t["unit"] == 1.0 and r["unit"] == 1.0',
                                 'and r["unit"] == 1.0'), True),
    ("rederive: COMPOSE in TWOHOP", tx("rc12/rederive14.py", 'r["cell"] == "COMPOSE"', 'r["cell"] == "none"'), True),
    ("rederive: BIND as the mean", tx("rc12/rederive14.py", '1.0 if us[0] == 1.0 and us[1] == 1.0 else 0.0',
                                      '(us[0] + us[1]) / 2'), True),
    ("rederive: greedy in the mean", tx("rc12/rederive14.py", 'for s in ("1", "2", "3")) for k in NINE',
                                        'for s in ("greedy", "2", "3")) for k in NINE'), True),
    ("rederive: foils by any count", tx("rc12/rederive14.py", 'and n[c] == n[r["gold"]]]', ']'), True),
    ("rederive: chance 1 / foils", tx("rc12/rederive14.py", "avg(1 / (1 + len(x[\"foils\"]))",
                                      "avg(1 / len(x[\"foils\"])"), True),
    ("prereg s12 role-cut share", tx("prereg/RC-12.draft.txt", "0.593 of all", "0.594 of all"), True),
    ("rederive: p10 rank", tx("rc12/rederive14.py", "math.ceil(0.1 * len(ms)) - 1", "math.ceil(0.1 * len(ms))"), True),
]


def unmark(d):
    """remove every not_regraded mark from the copy's logs (the "gate:" mutants' starting point)."""
    for name in LOGS[:2]:
        p = os.path.join(d, "logs", name)
        rows = [json.loads(x) for x in open(p)]
        for r in rows:
            r.pop("not_regraded", None)
        open(p, "w").writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def mark(d):
    unmark(d)
    jl("extras14_20261119.jsonl", is_("ci", "minimind-3"), lambda r: setk(r, ["not_regraded"], "a mutant's mark"))(d)


GATE = [("gate: no row marked passes", unmark, 0), ("gate: one row marked not regraded", mark, 1)]


def run(d, extra, allow=True):
    p = subprocess.run([sys.executable, "-B", "test_numbers14.py", "--logs", os.path.join(d, "logs"),
                        "--prereg", os.path.join(d, "prereg", "RC-12.draft.txt"),
                        "--notes", os.path.join(d, "rc12", "notes.txt"), "--pins", os.path.join(d, "rc12", "pins.json")]
                       + extra + (["--allow-not-regraded"] if allow else []), cwd=os.path.join(d, "rc12"),
                       capture_output=True, text=True, timeout=900)
    first = next((x for x in p.stdout.splitlines() if x.startswith("FAIL")), p.stdout.strip().splitlines()[-1:])
    return p.returncode, first


def fresh(tmp):
    d = tempfile.mkdtemp(dir=tmp)
    os.makedirs(os.path.join(d, "rc12"))
    os.makedirs(os.path.join(d, "logs"))
    os.makedirs(os.path.join(d, "prereg"))
    for f in COPY:
        shutil.copy(os.path.join(HERE, f), os.path.join(d, "rc12", f))
    for f in LOGS:
        shutil.copy(os.path.join(HERE, "logs", f), os.path.join(d, "logs", f))
    src = next((p for p in (os.path.join(HERE, "..", "prereg", f) for f in ("RC-12.md", "RC-12.draft.txt"))
                if os.path.exists(p)), None)       # the locked file once it exists
    shutil.copy(src, os.path.join(d, "prereg", "RC-12.draft.txt"))     # the scratch name the mutants use
    return d


def main():
    ap = argparse.ArgumentParser()
    for a in ("raw", "panel", "lik"):
        ap.add_argument("--" + a)
    a = ap.parse_args()
    raw = all((a.raw, a.panel, a.lik))
    extra = ["--raw", a.raw, "--panel", a.panel, "--lik", a.lik] if raw else []
    tmp = tempfile.mkdtemp()
    try:
        rc, first = run(fresh(tmp), extra)
        print(f"baseline: exit {rc} {first}")
        killed = survived = skipped = 0
        for name, fn, needs_raw in MUTANTS:
            if needs_raw and not raw:
                skipped += 1
                print(f"NOT RUN  {name} (needs --raw, --panel and --lik)")
                continue
            d = fresh(tmp)
            fn(d)
            rc_m, line = run(d, extra)
            ok = rc_m == 1
            killed, survived = killed + ok, survived + (not ok)
            print(f"{'KILLED' if ok else 'SURVIVED'} {name}: exit {rc_m}; {str(line)[:150]}")
        for name, fn, want in GATE:            # run without --allow-not-regraded
            d = fresh(tmp)
            fn(d)
            rc_g, line = run(d, extra, allow=False)
            ok = rc_g == want
            killed, survived = killed + ok, survived + (not ok)
            print(f"{'KILLED' if ok and want else 'PASSED' if ok else 'WRONG'} {name}: exit {rc_g} (want {want}); "
                  f"{str(line)[:150]}")
        print(f"mutation_numbers14: {killed} / {killed + survived} right ({len(GATE)} of them the gate's pass and fail), "
              f"{skipped} not run, baseline exit {rc}")
        return 0 if rc == 0 and survived == 0 else 1
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    sys.exit(main())
