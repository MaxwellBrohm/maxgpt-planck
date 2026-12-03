"""SCREENS2.txt THE RULE'S MONTE CARLO AND THE STILL OWED LISTS (2026-12-03): the owed Monte Carlo of the SEQUENTIAL RULE
(screens2_rulesim.py) and its recorded output (screens2_rulesim.json). Mac CPU, numpy, no model.
  crosscheck  batches of each CROSS kind read by analyze2.look1 and look2 themselves give this file's labels, with and
              without the pool, and every path the entry names is exercised (the JSON's crosscheck too)
  json        the JSON is this code's: its inputs are E3's committed values, its rows are ROWS and POOLROWS, its bound
              is analyze2_pool.mc_bound of the actual pairing, and its repro block is recomputed here
  claims      what the entry says the JSON shows: F(CHAT)'s false BETTER, false WORSE and border EQUAL under 0.025 in
              every row, no paired difference positive, the guard's false WORSE_PROSE under 0.025, UNSTABLE never
              BETTER or EQUAL
  numbers     every number in the entry's THE MONTE CARLO is one screens2_rulesim.figures prints, and the headline
              ones sit where the entry puts them
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze2_pool as PL  # noqa: E402
import screens2_rulesim as S  # noqa: E402

JS = json.load(open(os.path.join(os.path.dirname(HERE), "screens2_rulesim.json")))
F = S.figures(JS)
TITLE = "THE RULE'S MONTE CARLO AND THE STILL OWED LISTS (2026-12-03"
TXT = open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "SCREENS2.txt"), encoding="utf-8").read()


def entry() -> str:
    """The entry: its header lines, then its indented body up to the next entry's first line."""
    out, body = [], False
    for ln in TXT[TXT.index(TITLE):].split("\n"):
        if body and ln[:1].strip():
            break
        body = body or ln.startswith("  ")
        out.append(ln)
    return "\n".join(out)


SEC = entry()
FLAT = " ".join(SEC.split())
MC = " ".join(SEC[SEC.index("  THE MONTE CARLO"):SEC.index("  DECISIONS 4 TO 6")].split())


def test_crosscheck_against_the_analyzer():
    cc = S.crosscheck(8)
    assert cc["disagree"] == [] and cc["batches"] == 8 * len(S.CROSS) and cc["compared"] > 1000
    assert all(v > 0 for k, v in cc["paths"].items() if k != "cccc_only"), cc["paths"]
    cc5 = S.crosscheck(60, kinds=S.CROSS[:1])           # PROSE's pool failing, PROSE WORSE and CHAT BETTER
    assert cc5["disagree"] == [] and cc5["paths"]["cccc_only"] > 0, cc5["paths"]
    rec = JS["crosscheck"]
    assert rec["disagree"] == [] and rec["batches"] == 50 * len(S.CROSS) and all(v > 0 for v in rec["paths"].values())


def test_json_is_this_code():
    assert (JS["seed"], JS["reps"], JS["chunk"]) == (S.SEED, S.REPS, S.CHUNK)
    assert JS["rows_def"] == S.ROWS and JS["poolrows_def"] == S.POOLROWS and len(JS["rows"]) == len(S.ROWS)
    assert [r["row"] for r in JS["rows"]] == S.ROWS and all(r["reps"] == S.REPS for r in JS["rows"])
    assert JS["u"] == S.U and JS["sd_d"] == S.SDD and JS["init"] == S.INIT
    b = PL.mc_bound(S.pool_struct(S.blocks()["SIA"]["pool"]))
    assert JS["bound"]["bound"] == b["bound"] and JS["bound"]["df_eff_int"] == b["df_eff_int"] == 26
    assert JS["bound"]["contrasts"] == sorted(S.SIA) and len(JS["bound_unstable"]["contrasts"]) == 11
    un = S.bound(tuple(S.blocks(True)["SIA"]["pool"]))          # a diverged arm seed adds no residuals: S011 leaves
    assert un["contrasts"] == JS["bound_unstable"]["contrasts"] == sorted(set(S.SIA) - {S.UNSTABLE[0]})
    assert un["bound"] == JS["bound_unstable"]["bound"]
    assert S.run_row((0, S.ROWS[0], 2 * S.CHUNK, S.SEED)) == JS["repro"]


def test_the_records_claims_hold_in_the_json():
    n = JS["reps"]
    for r in JS["rows"]:
        w = r["row"]
        for side in ("with", "without"):
            for c, t in r["contrasts"][side].items():
                if w["unstable"] and c == S.UNSTABLE[0]:      # its +inf seed counts on the WORSE side (C7)
                    continue
                if w["mu"] == 0.0 and w["cost"] == 0.0:
                    assert t["chat"][S.BETTER] / n < 0.025 and t["chat"][S.WORSE] / n < 0.025 and t["pw"] / n < 0.025
                if w["mu"] == -0.01:
                    assert t["chat"][S.EQUAL] / n < 0.025
        assert all(a <= b for a, b in r["paired_B"].values()) or w["mu"] != 0.0
        assert float(F[f"{w['truth']}|{w['rho']}|{w['mu']}|{w['cost']}|{'U' if w['unstable'] else ''}|dB|mean"]) <= 0
        if w["unstable"]:
            t = r["contrasts"]["with"][S.UNSTABLE[0]]
            assert t["chat"][S.BETTER] == t["chat"][S.EQUAL] == 0 and t["v"][S.NOM] == t["v"][S.TIE] == 0


def test_every_number_of_the_monte_carlo_is_a_figure():
    assert all(len(ln) <= 119 and ln.isascii() for ln in SEC.splitlines())
    text = re.sub(r"\b[a-z]\w*_[\w.<>]*", " ", MC)
    nums = set(re.findall(r"(?<![\w.])(-?\d+\.\d+|\d{1,3}(?:,\d{3})+)(?![\w])", text))
    allowed = set(F.values()) | {f"{v}" for v in F.values()} | {
        "0.025", "0.05", "0.0500", "0.47", "0.89", "0.0227", "0.0268", "0.0826", "0.1153", "1.25", "1.5", "0.25", "0.75",
        "0.975", "0.8", "0.30", "0.085", "0.79", "0.0054", "0.0018", "0.0139", "0.0053", "0.0017", "0.0142", "0.0032",
        "0.0011", "0.0071", "0.0141", "0.5", "1,000,000", "25,000", "0.584", "12,000,000", "-0.25", "-0.5", "-0.75"}
    assert len(nums) > 120 and nums <= allowed, sorted(nums - allowed)


def test_headline_figures_sit_where_the_entry_says():
    u, s, x = "SIA at u|0.0|0.0|0.0|", "SIA|0.0|0.0|0.0|", "SIA x1.5|0.0|0.0|0.0|"
    for tag, name in ((s, "SIA"), (u, "SIA at u"), (x, "SIA x1.5")):
        assert f"{name} false BETTER {F[tag + '|with|B|mean']} ({F[tag + '|with|B|max']}" in MC, name
        assert f"against {F[tag + '|without|B|mean']} ({F[tag + '|without|B|max']})" in MC, name
        assert f"any of the 12 BETTER {F[tag + '|with|fam_any_B']} against {F[tag + '|without|fam_any_B']}" in MC
        assert f"difference {F[tag + '|dB|mean']} (SE {F[tag + '|dB|se']})" in MC, name
    assert (f"fails {F['pool0']}, {F['pool1']}, {F['pool2']}" in MC and
            f"{F['pool7']}, {F['pool8']}, {F['pool9']}, {F['pool10']}" in MC)
    assert f"({F['bound']} at df_eff {F['df_eff']}," in MC and f"= {F['thrA']}%" in MC and f"= {F['thrB']}%" in MC
    assert f"{F[u + '|only_with']} of {F[u + '|readings']} readings were BETTER only with the pool" in MC
    cc = JS["crosscheck"]
    assert f"{cc['batches']} batches (50 of each of {len(S.CROSS)} kinds)" in MC
    assert f"{cc['compared']:,} look-1 readings and every look-2 one, {len(cc['disagree'])} disagreements" in MC
    us = "SIA at u|0.0|0.0|0.0|U|S011|"
    assert (f"look 1 REJECT {F[us + 'l1_REJ']}" in MC and f"final INCONCLUSIVE {F[us + 'fin_INC']}" in MC and
            "never BETTER or EQUAL" in MC)
    assert f"seed {S.SEED}; 1,000,000 batches in every row; {len(S.ROWS)}" in MC
    assert f"rule rows and {len(S.POOLROWS)} pooled-check rows" in MC and "No HIGH." in MC


def test_decisions_and_open_c():
    for d in ("4 The pooled check keeps its registered bound.",
              "5 The PROSE guard keeps the registered re-read after any failed check (the new-init SD at df 4).",
              "6 An UNSTABLE contrast (a diverged arm seed) keeps extending to look 2 and keeps its place in Holm.",
              'verbatim "whatever you think makes the best final model."', "Max may overrule any of them before the freeze",
              "THE REGISTERED RULE STAYS AND THE RECORD DISCLOSES THE BEHAVIOUR"):
        assert d in FLAT, d
    assert "OPEN (c): STILL OPEN." in FLAT and "OPEN (c): CLOSED" not in FLAT
    from mutants_screens2 import MUTANTS_SCREENS2
    from mutants_screens2b import MUTANTS_SCREENS2B
    from mutants_screens2c import MUTANTS_SCREENS2C
    from mutants_screens2d import MUTANTS_SCREENS2D
    from mutants_screens2e import MUTANTS_SCREENS2E
    from mutants_screens2f import MUTANTS_SCREENS2F
    n2 = len(MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D + MUTANTS_SCREENS2E +
             MUTANTS_SCREENS2F)
    assert f"tests/mutants_screens2f.py: {len(MUTANTS_SCREENS2F)} mutants" in FLAT and f"its list is now {n2}" in FLAT
    names = [m[0] for m in MUTANTS_SCREENS2F]
    assert len(set(names)) == len(names)
    for n in ("rs_closed_pool_reopened", "rs_look2_reread_at_look1", "rs_name2_underscore_arm"):
        assert n in names and n in FLAT, n
