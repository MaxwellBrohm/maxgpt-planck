"""K1 build WP6: k1read.py gate (cap, k1b, floor) with the real reader on full-size hand fixtures (the registered
sample sizes: 147,456 FB-PROBE rows, 98,304 of them BIO, 8,192 name rows). Every number is computed by hand from the
fixture's rule; the K0-cap run and its rows are test_k1read's."""
import json
import math
import os
import re
import shutil

import numpy as np
import pytest

import analyze_k as A
import gen
import kcommon as K
import kconfig as KC
import k1read as R
import test_k1read as T
import world as Wd
from kfix import pools

LN2 = math.log(2)
WSHA = {"final": "f" * 64, "late": "e" * 64}
P2518, P8191 = 3_437_269 + 2518 * 192, 3_437_269 + 8191 * 192
S_FH = 15_500 * 6 * (11 - 2.5) + 46_500 * 6 * (11 - 6)
S_LATE = 62_000 * 6 * (11 - 10)
NAMES_FH = 62_000 * (math.log2(112 * 112) - 2)
STEPS = (7344, 7497)


def fb_blocks(w):
    return [b for b in T.blocks(w) if b[0] == "FB-PROBE"]


def fb_rows(path, w, isha, wsha, ce_of, right_of, conflict=False):
    """FB-PROBE rows in item order; right_of(block, fam, order, k) with k the BIO row's index in the file; conflict
    adds six right CONFLICT rows with fam bio, which no FB number may count."""
    k = 0
    with open(path, "w") as fh:
        for s, b, ents in fb_blocks(w):
            for p, e in enumerate(ents):
                for j in range(6):
                    for fam, o in (("bio", 0), ("bio", 1), ("qa", None)):
                        i = f"{s}.bio.{e}.{j}.{o}" if fam == "bio" else f"{s}.qa.{e}.{j}"
                        ok = right_of(b, fam, o, k)
                        ce = ce_of(b, p) * LN2 if fam == "bio" else 0.0
                        k += fam == "bio"
                        fh.write(json.dumps({"id": i, "set": s, "fam": fam, "ent": int(e), "attr": j, "gold": 9,
                                             "greedy": 9 if ok else 10, "gen": ok, "ce_full": ce, "ce_v": ce,
                                             "item_sha256": isha, "weights_sha256": wsha}) + "\n")
        for n in range(6 if conflict else 0):
            fh.write(json.dumps({"id": f"CONFLICT.{n}", "set": "CONFLICT", "fam": "bio", "ent": n, "attr": 0,
                                 "gold": 9, "greedy": 9, "gen": True, "ce_full": 0.0, "ce_v": 0.0,
                                 "item_sha256": "c" * 64, "weights_sha256": wsha}) + "\n")


def fb_names(path, w, isha, wsha):
    with open(path, "w") as fh:
        for s, b, ents in fb_blocks(w):
            for e in ents:
                fh.write(json.dumps({"id": f"{s}.name.{e}", "set": s, "fam": "name", "ent": int(e), "ce_m": LN2,
                                     "ce_l": LN2, "greedy_m": 0, "greedy_l": 0, "item_sha256": isha,
                                     "weights_sha256": wsha}) + "\n")


def add_k1(d, ids, fh_man, f0_man):
    """FH's and F0's fact manifests, and one small file per source FH's config names; every id lies in 1..ids, so
    FH's rows touched are ids by hand (PAD 0 excluded, role and end ids 3, 4, 5 inside)."""
    rec = json.dumps({"turns": [{"role": "user", "ids": [20, 11]}, {"role": "assistant", "ids": [21]}]}) + "\n"
    for arm, man in (("FH", fh_man), ("F0", f0_man)):
        os.makedirs(os.path.join(d, arm, "fact_bio"))
        os.makedirs(os.path.join(d, arm, "fact_qa"))
        with open(os.path.join(d, arm, "fact_bio", "manifest.json"), "w") as fh:
            json.dump(man, fh)
    np.arange(1, ids + 1, dtype=np.uint16).tofile(os.path.join(d, "FH", "fact_bio", "fact_bio-00000.bin"))
    open(os.path.join(d, "FH", "fact_qa", "fact_qa-00000.jsonl"), "w").write(rec)
    os.makedirs(os.path.join(d, "skill"))
    open(os.path.join(d, "skill", "skill-00000.jsonl"), "w").write(rec)
    sh = os.path.join(os.path.dirname(d), "shards", "starter_v0_8k")
    for name, kind, _ in gen.LANG:
        os.makedirs(os.path.join(sh, name))
        if kind == "chat":
            open(os.path.join(sh, name, f"{name}-00000.jsonl"), "w").write(rec)
        else:
            np.array([30, 31], dtype=np.uint16).tofile(os.path.join(sh, name, f"{name}-00000.bin"))
    return d


def k1_run(runs, name, cfg_path, src, state="SCORED", steps=STEPS, names=True):
    """runs/NAME: STATE, k_start naming the config, a log whose FB region ends at step 7490 and whose last record
    has drawn every written slot (FH's layout, F0's too), the final's rows and the late files at STEPS (linked)."""
    import runio
    d = os.path.join(runs, name)
    os.makedirs(d)
    open(os.path.join(d, state), "w").close()
    with open(os.path.join(d, "k_start.jsonl"), "w") as fh:
        fh.write(json.dumps({"event": "k_start", "config_sha256": R.cfg_sha(runio.load_yaml(cfg_path))}) + "\n")
    lay = Wd.layout(Wd.FactCfg(arm="FH"))
    reg = lay["bio_region"] * 16
    with open(os.path.join(d, "log.jsonl"), "w") as fh:
        for st, b, q in ((10, 16, 10), (7480, reg - 1, 0), (7490, reg, 0),
                         (7630, lay["bio_slots"] * 16, lay["qa_slots"] * 10)):
            fh.write(json.dumps({"step": st, "drawn_fact_bio": b, "drawn_fact_qa": q}) + "\n")
    os.symlink(src["final"], os.path.join(d, "k_eval.jsonl"))
    if names:
        os.symlink(src["names"], os.path.join(d, "k_names.jsonl"))
    for s in steps:
        os.symlink(src["late"], os.path.join(d, f"k_eval_ckpt_{s:08d}.jsonl"))
        if names:
            os.symlink(src["late_names"], os.path.join(d, f"k_names_ckpt_{s:08d}.jsonl"))
    return d


@pytest.fixture(scope="module")
def gx(tmp_path_factory):
    """Data roots with 2,518 and 8,191 rows touched by FH's files; FH's rows (final: test_k1read's FB-PROBE CEs, low
    2.5 and mid 6 bits a value; late: 10 bits), F0's rows (983 or 984 of 98,304 BIO rows right, every QA row right),
    name rows at 2 bits an entity; the configs k0cap_s200, k1_fh_s201, k1_f0_s201 and k1_f0_s202 at g 4; and the main
    runs dir holding k0cap_s200 (test_k1read's scenario A, CALIBRATED), k1_fh_s201, k1_f0_s201 (983) and k1_f0_s202
    (984)."""
    base = str(tmp_path_factory.mktemp("k1g"))
    w = Wd.make_world(pools())
    fh_man = {}
    for arm in ("FH", "F0"):
        c = Wd.FactCfg(arm=arm)
        fh_man[arm] = {"arm": arm, "cfg": vars(c), "layout": Wd.layout(c)}
    pl = Wd.plan(w, Wd.FactCfg(arm="FH"))
    fh_man["FH"]["plan_sha256"] = K.sha256_bytes(pl["bio"].tobytes() + pl["qa_ent"].tobytes() + pl["qa_attr"].tobytes())
    roots = {2518: T.data_root(base, 2518, w=w)}
    roots[8191] = T.data_root(os.path.join(base, "b"), 8191, evals_from=roots[2518])
    for ids, d in roots.items():
        add_k1(d, ids, fh_man["FH"], fh_man["F0"])
    man = json.load(open(os.path.join(roots[2518], "evals", "manifest.json")))["sets"]
    isha = {k: man[k]["sha256"] for k in ("fb_probe", "fb_probe_cap")}
    rows = os.path.join(base, "rows")
    os.makedirs(rows)
    f = lambda n: os.path.join(rows, n)                                                   # noqa: E731
    bits = lambda b, p: T.BITS[b][p % 2]                                                  # noqa: E731
    fb_rows(f("fh_final"), w, isha["fb_probe"], WSHA["final"], bits,
            lambda b, fam, o, k: T.right(b, fam, o), conflict=True)
    fb_rows(f("fh_late"), w, isha["fb_probe"], WSHA["late"], lambda b, p: 10, lambda b, fam, o, k: fam == "qa")
    for n in (983, 984):
        fb_rows(f(f"f0_{n}"), w, isha["fb_probe"], WSHA["final"], lambda b, p: 11,
                lambda b, fam, o, k, n=n: fam == "qa" or k < n, conflict=True)
    fb_rows(f("f0_late"), w, isha["fb_probe"], WSHA["late"], lambda b, p: 11, lambda b, fam, o, k: fam == "qa")
    fb_names(f("names_final"), w, isha["fb_probe"], WSHA["final"])
    fb_names(f("names_late"), w, isha["fb_probe"], WSHA["late"])
    cap = {"rows": f("cap_final"), "late_rows": f("cap_late"), "names": {T.CE_A: f("cap_names")},
           "late_names": {T.CE_A: f("cap_late_names")}}
    T.write_rows(cap["rows"], w, isha, T.WSHA["final"])
    T.write_rows(cap["late_rows"], w, isha, T.WSHA["late"])
    T.write_names(cap["names"][T.CE_A], w, isha, T.WSHA["final"], T.CE_A)
    T.write_names(cap["late_names"][T.CE_A], w, isha, T.WSHA["late"], T.CE_A)
    conf, k0g = T.configs(base)
    pb = {"every": KC.CKPT, "files": [{"file": f"{KC.ROOTREL}/data/k/evals/k_probe.jsonl", "sha256": "a" * 64}]}
    for n in ("k1_fh_s201", "k1_f0_s201", "k1_f0_s202"):
        with open(os.path.join(conf, f"{n}.yaml"), "w") as fh:
            fh.write(KC.text(n, 4.0, pb, "K1, test"))
    mp = pytest.MonkeyPatch()
    mp.setattr(KC, "CONF", conf)
    mp.setattr(KC, "READINGS", k0g)
    src = {"fh": {"final": f("fh_final"), "late": f("fh_late"), "names": f("names_final"),
                  "late_names": f("names_late")},
           983: {"final": f("f0_983"), "late": f("f0_late")}, 984: {"final": f("f0_984"), "late": f("f0_late")}}
    cfg = {n: os.path.join(conf, f"{n}.yaml") for n in ("k0cap_s200", "k1_fh_s201", "k1_f0_s201", "k1_f0_s202")}
    g = {"base": base, "roots": roots, "src": src, "cap": cap, "cfg": cfg, "isha": isha}
    g["runs"] = runs_with(g, base)
    yield g
    mp.undo()


def runs_with(g, base, cap_state="SCORED", fh_state="SCORED", f0_state="SCORED"):
    """BASE/runs: k0cap_s200 (scenario A), k1_fh_s201, k1_f0_s201 (983 right) and k1_f0_s202 (984 right)."""
    runs = T.run_dir(base, g["cap"], list(STEPS), T.CE_A, None, g["cfg"]["k0cap_s200"])
    if cap_state != "SCORED":
        os.rename(os.path.join(runs, "k0cap_s200", "SCORED"), os.path.join(runs, "k0cap_s200", cap_state))
    k1_run(runs, "k1_fh_s201", g["cfg"]["k1_fh_s201"], g["src"]["fh"], fh_state)
    k1_run(runs, "k1_f0_s201", g["cfg"]["k1_f0_s201"], g["src"][983], f0_state, names=False)
    k1_run(runs, "k1_f0_s202", g["cfg"]["k1_f0_s202"], g["src"][984], f0_state, names=False)
    return runs


def k0cap(path, r, lab=None, **kw):
    """A K0-cap line put on file by hand (WP5 writes it on the PC)."""
    return A.append_reading(str(path), {"reading": "K0-cap", "run": "k0cap_s200", "R_cap": r,
                                        "label": lab or (R.label(r) if r is not None else "DIVERGED"),
                                        "inputs": "9" * 64, **kw})


def gate(kind, runs, data, rd, run=None, capsys=None):
    rc = R.main(["gate", kind, *(["--run", run] if run else []), "--runs", runs, "--data", data, "--readings",
                 str(rd)])
    out = capsys.readouterr() if capsys else None
    return rc, out


def lines(rd, kind=None):
    return [r for r in map(json.loads, open(rd)) if kind is None or r["reading"] == kind] if os.path.exists(rd) else []


def test_thr_floor_and_bio_acc_by_hand():
    """E9 (a): CALIBRATED takes 0.50 whatever 0.6 x R_cap is; else 0.6 x R_cap; min(0.50, 0.6 x R_cap) beside.
    The floor's < 0.01 at its registered side; BIO_acc never counts a QA row."""
    a, b, c = R.thr_of(0.80, "CALIBRATED"), R.thr_of(0.60, "PARTIAL"), R.thr_of(0.40, "UNDER-LOADS")
    assert (a["thr"], a["term"], a["thr_min_formula"]) == (0.50, "absolute 0.50", pytest.approx(0.48))
    assert (b["thr"], b["term"], b["thr_min_formula"]) == (pytest.approx(0.36), "relative 0.6 x R_cap",
                                                          pytest.approx(0.36))
    assert (c["thr"], c["thr_min_formula"]) == (pytest.approx(0.24), pytest.approx(0.24))
    assert R.thr_of(0.75, "CALIBRATED")["thr"] == 0.50 and R.thr_of(0.75, "CALIBRATED")["thr_min_formula"] == \
        pytest.approx(0.45)
    assert R.floor_ok(0.0099) and not R.floor_ok(0.0100) and not R.floor_ok(0.5)
    rows = ([{"fam": "bio", "greedy": 9 if i < 983 else 10, "gold": 9} for i in range(98_304)]
            + [{"fam": "qa", "greedy": 9, "gold": 9}] * 49_152)
    assert R.bio_acc(rows) == (983 / 98_304, 98_304)
    assert R.bio_acc([]) == (None, 0)


def test_k1b_loaded_absolute_by_hand(gx, tmp_path, capsys):
    """K0-cap CALIBRATED at 0.80: thr 0.50 (the formula's 0.48 recorded beside). FH: S = 15,500 x 6 x 8.5 + 46,500 x
    6 x 5 = 2,185,500 over P_used 3,437,269 + 2,518 x 192, floor 0: 0.557 bits/param, LOADED, exit 0. Late steps
    (10 bits a value) read 372,000 / P_used, not loaded there, deciding nothing. A rerun appends nothing."""
    rd = tmp_path / "readings.jsonl"
    k0 = k0cap(rd, 0.80)
    rc, out = gate("k1b", gx["runs"], gx["roots"][2518], rd, capsys=capsys)
    assert rc == 0, out.err
    (r,) = lines(rd, "K1-b")
    assert (r["run"], r["seed"], r["g"], r["diverged"]) == ("k1_fh_s201", 201, 4.0, False)
    assert r["S_value_bits"] == pytest.approx(S_FH) and r["S_name_bits"] == pytest.approx(NAMES_FH)
    assert r["S_strata"]["low"]["value_bits"] == pytest.approx(15_500 * 6 * 8.5)
    assert r["pooled_value_bits"] == pytest.approx(62_000 * 6 * (11 - (2.5 + 6) / 2))
    assert (r["floor"], r["floor_source"]) == (0.0, "none: no F0 run before K1-b")
    assert (r["rows"], r["P_used"]) == (2518, P2518)
    assert r["bits_per_param"] == pytest.approx(S_FH / P2518) and 0.55 < r["bits_per_param"] < 0.56
    assert (r["thr"], r["term"], r["thr_min_formula"]) == (0.50, "absolute 0.50", pytest.approx(0.48))
    assert (r["R_cap"], r["k0cap_label"], r["k0cap_inputs"], r["k0cap_time"]) == (0.80, "CALIBRATED", "9" * 64,
                                                                                   k0["time"])
    assert (r["loaded"], r["label"]) == (True, "LOADED")
    assert r["nominal_share"] == r["nominal_share_net"] == pytest.approx(S_FH / 4_092_000)
    assert set(r["late"]) == {"7344", "7497"} and r["late_label"] is None
    for s, past in (("7344", -146), ("7497", 7)):
        lt = r["late"][s]
        assert lt["bits_per_param"] == pytest.approx(S_LATE / P2518) and lt["loaded_if_read_here"] is False
        assert (lt["steps_past_region"], lt["bio_acc"], lt["weights_sha256"]) == (past, 0.0, WSHA["late"])
    assert (r["fb_region_end_step"], r["final_steps_past_region"]) == (7490, 140)
    assert r["tail_fact_share"] == 0.5
    assert r["bio_acc"] == pytest.approx(0.75)
    assert (r["drawn"]["min"], r["drawn"]["max"], r["drawn"]["n_deviations"]) == (100, 100, 0)
    assert r["labels"] == [] and r["weights_sha256"] == WSHA["final"]
    assert r["item_sha256"] == {"FB-PROBE": gx["isha"]["fb_probe"]}
    assert "readings/K0-cap" in r["input_files"] and "root/data/k/FH/fact_bio/fact_bio-00000.bin" in r["input_files"]
    assert {f"run/k1_fh_s201/k_names{t}.jsonl" for t in ("", "_ckpt_00007344", "_ckpt_00007497")} <= set(
        r["input_files"])
    before = rd.read_text()
    rc, out = gate("k1b", gx["runs"], gx["roots"][2518], rd, capsys=capsys)
    assert rc == 0 and "already on file (same inputs)" in out.out and rd.read_text() == before


def test_k1b_reads_the_partial_line_never_the_run(gx, tmp_path, capsys):
    """The K0-cap line on file says PARTIAL (R_cap 0.60) while the runs dir's k0cap_s200 computes CALIBRATED: the
    gate takes the line's relative term, 0.36."""
    side = tmp_path / "side.jsonl"
    row, _ = R.cap(gx["runs"], gx["roots"][2518], str(side))
    assert row["label"] == "CALIBRATED"
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, 0.60)
    rc, out = gate("k1b", gx["runs"], gx["roots"][2518], rd, capsys=capsys)
    assert rc == 0, out.err
    (r,) = lines(rd, "K1-b")
    assert (r["R_cap"], r["k0cap_label"], r["term"]) == (0.60, "PARTIAL", "relative 0.6 x R_cap")
    assert r["thr"] == pytest.approx(0.36) and r["thr_min_formula"] == pytest.approx(0.36) and r["loaded"]


def test_k1b_late_values_under_the_relative_term(gx, tmp_path, capsys):
    """An UNDER-LOADS K0-cap line at 0.15: thr 0.6 x 0.15 = 0.09. The late checkpoints' 372,000 / P_used = 0.0949
    bits/param would read loaded there (above 0.09, below 0.50): printed, deciding nothing (E11)."""
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, 0.15)
    rc, out = gate("k1b", gx["runs"], gx["roots"][2518], rd, capsys=capsys)
    assert rc == 0, out.err
    (r,) = lines(rd, "K1-b")
    assert (r["term"], r["thr"], r["loaded"]) == ("relative 0.6 x R_cap", pytest.approx(0.09), True)
    for s in ("7344", "7497"):
        lt = r["late"][s]
        assert lt["bits_per_param"] == pytest.approx(S_LATE / P2518) and r["thr"] < lt["bits_per_param"] < 0.50
        assert lt["loaded_if_read_here"] is True


def test_k1b_not_loaded_exits_1_then_2_on_file(gx, tmp_path, capsys):
    """8,191 rows touched: 2,185,500 / (3,437,269 + 8,191 x 192) = 0.436 < 0.50: NOT-LOADED appended, exit 1. A rerun
    finds the failing line on file, appends nothing and exits 2 (R11)."""
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, 0.80)
    rc, out = gate("k1b", gx["runs"], gx["roots"][8191], rd, capsys=capsys)
    assert rc == 1, out.err
    (r,) = lines(rd, "K1-b")
    assert (r["P_used"], r["loaded"], r["label"]) == (P8191, False, "NOT-LOADED")
    assert r["bits_per_param"] == pytest.approx(S_FH / P8191) and r["bits_per_param"] < 0.5
    assert '"label": "NOT-LOADED"' in out.out
    before = rd.read_text()
    rc, out = gate("k1b", gx["runs"], gx["roots"][8191], rd, capsys=capsys)
    assert rc == 2 and "the K1-b line of k1_fh_s201 on file fails (NOT-LOADED)" in out.err
    assert rd.read_text() == before


def test_k1b_loaded_at_equality(gx, tmp_path, capsys):
    """x >= thr at its registered side: an R_cap (PARTIAL) whose 0.6 x R_cap equals FH's bits/param exactly."""
    probe = tmp_path / "probe.jsonl"
    k0cap(probe, 0.80)
    assert gate("k1b", gx["runs"], gx["roots"][8191], probe, capsys=capsys)[0] == 1
    x = lines(probe, "K1-b")[0]["bits_per_param"]
    r = x / R.REL
    for _ in range(8):
        if R.REL * r == x:
            break
        r = np.nextafter(r, np.inf if R.REL * r < x else -np.inf)
    assert R.REL * r == x and R.label(r) == "PARTIAL"
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, float(r))
    rc, out = gate("k1b", gx["runs"], gx["roots"][8191], rd, capsys=capsys)
    (row,) = lines(rd, "K1-b")
    assert (rc, row["thr"], row["bits_per_param"], row["loaded"]) == (0, x, x, True), out.err


def test_k1b_k0cap_line_refusals(gx, tmp_path, capsys):
    """No K0-cap line, two, one holding R_cap null (DIVERGED), one whose label is not its R_cap's: exit 2, nothing
    appended."""
    cases = [([], "0 K0-cap lines on file, not 1 \\(no K0-cap line: gate cap first\\)"),
             ([(0.80, None), (0.80, None)], "2 K0-cap lines on file, not 1"),
             ([(None, None)], "the K0-cap line holds R_cap null \\(label DIVERGED\\): a person decides"),
             ([(0.60, "CALIBRATED")], "the K0-cap line's label CALIBRATED is not its R_cap's PARTIAL")]
    for n, (k0s, msg) in enumerate(cases):
        rd = tmp_path / f"r{n}.jsonl"
        for r, lab in k0s:
            k0cap(rd, r, lab)
        before = rd.read_text() if rd.exists() else None
        rc, out = gate("k1b", gx["runs"], gx["roots"][2518], rd, capsys=capsys)
        assert rc == 2 and re.search(msg, out.err), (n, out.err)
        assert (rd.read_text() if rd.exists() else None) == before


def test_k1b_diverged_is_not_loaded(gx, tmp_path, capsys):
    runs = runs_with(gx, str(tmp_path), fh_state="DIVERGED")
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, 0.60)
    rc, out = gate("k1b", runs, gx["roots"][2518], rd, capsys=capsys)
    assert rc == 1, out.err
    (r,) = lines(rd, "K1-b")
    assert (r["diverged"], r["loaded"], r["label"], r["bits_per_param"]) == (True, False, "NOT-LOADED", None)
    assert r["thr"] == pytest.approx(0.36) and r["term"] == "relative 0.6 x R_cap"
    assert set(r["input_files"]) == {"config/k1_fh_s201.yaml", "run/k1_fh_s201/k_start.jsonl",
                                     "run/k1_fh_s201/DIVERGED", "readings/K0-cap"}


def test_k1b_other_inputs_refused(gx, tmp_path, capsys):
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, 0.80)
    assert gate("k1b", gx["runs"], gx["roots"][2518], rd, capsys=capsys)[0] == 0
    k1b = lines(rd, "K1-b")[0]
    rd.write_text("".join(json.dumps({**x, "inputs": "0" * 64} if x["reading"] == "K1-b" else x) + "\n"
                          for x in lines(rd)))
    before = rd.read_text()
    rc, out = gate("k1b", gx["runs"], gx["roots"][2518], rd, capsys=capsys)
    assert rc == 2 and "K1-b of k1_fh_s201 read twice on different inputs: a person decides" in out.err
    assert rd.read_text() == before and k1b["inputs"] != "0" * 64


@pytest.mark.parametrize("kind,run,name", [("cap", None, "k0cap_s200"), ("k1b", None, "k1_fh_s201"),
                                           ("floor", "k1_f0_s201", "k1_f0_s201")])
def test_a_gap_run_is_refused_at_every_gate(gx, tmp_path, capsys, kind, run, name):
    """R2: a GAP run is never read as DIVERGED: exit 2, the message names GAP, nothing appended."""
    runs = runs_with(gx, str(tmp_path))
    open(os.path.join(runs, name, "GAP"), "w").close()
    os.remove(os.path.join(runs, name, "SCORED"))
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, 0.80)
    before = rd.read_text()
    rc, out = gate(kind, runs, gx["roots"][2518], rd, run, capsys)
    assert rc == 2 and f"{name}: GAP (a second crash)" in out.err, out.err
    assert rd.read_text() == before


@pytest.mark.parametrize("kind,run", [("cap", None), ("k1b", None), ("floor", "k1_f0_s201")])
def test_a_torn_readings_file_is_refused_at_every_gate(gx, tmp_path, capsys, kind, run):
    """R11: a cut during an append leaves the last line without its newline; every gate exits 2 and the file keeps
    its bytes."""
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, 0.80)
    rd.write_text(rd.read_text() + '{"reading": "K1-')
    before = rd.read_bytes()
    rc, out = gate(kind, gx["runs"], gx["roots"][2518], rd, run, capsys)
    assert rc == 2 and "the last line is incomplete" in out.err, out.err
    assert rd.read_bytes() == before


def test_append_reading_refuses_a_torn_file_behind_the_reader(gx, tmp_path, capsys, monkeypatch):
    """With the reader's own torn-file check out of the way, analyze_k.append_reading still refuses: exit 2."""
    rd = tmp_path / "readings.jsonl"
    rd.write_text('{"reading": "K0-cap"}\n{"reading": "K1-')
    monkeypatch.setattr(R, "lines_of", lambda readings, kind: [])
    rc, out = gate("floor", gx["runs"], gx["roots"][2518], rd, "k1_f0_s201", capsys)
    assert rc == 2 and "the last line is incomplete; refusing to append" in out.err, out.err
    assert rd.read_text() == '{"reading": "K0-cap"}\n{"reading": "K1-'


def test_floor_passes_at_983_and_fails_at_984(gx, tmp_path, capsys):
    """BIO_acc over FB-PROBE's 98,304 BIO rows only: 983 right reads 0.00999 and passes, 984 reads 0.01001 and fails
    (exit 1); every QA row right and six right CONFLICT rows count for nothing. A rerun of the fail exits 2."""
    rd = tmp_path / "readings.jsonl"
    rc, out = gate("floor", gx["runs"], gx["roots"][2518], rd, "k1_f0_s201", capsys)
    assert rc == 0, out.err
    rc, out = gate("floor", gx["runs"], gx["roots"][2518], rd, "k1_f0_s202", capsys)
    assert rc == 1, out.err
    a, b = lines(rd, "K1-F0-floor")
    assert (a["run"], a["seed"], a["bio_acc"], a["n"], a["pass"]) == ("k1_f0_s201", 201, 983 / 98_304, 98_304, True)
    assert (b["run"], b["seed"], b["bio_acc"], b["n"], b["pass"]) == ("k1_f0_s202", 202, 984 / 98_304, 98_304, False)
    assert (a["threshold"], a["diverged"], a["g"]) == (0.01, False, 4.0)
    assert {s: (v["bio_acc"], v["steps_past_region"]) for s, v in a["late"].items()} == {"7344": (0.0, -146),
                                                                                         "7497": (0.0, 7)}
    assert [v["floor_pass_if_read_here"] for v in b["late"].values()] == [True, True]
    assert (a["fb_region_end_step"], a["final_steps_past_region"], a["late_label"]) == (7490, 140, None)
    before = rd.read_text()
    rc, out = gate("floor", gx["runs"], gx["roots"][2518], rd, "k1_f0_s202", capsys)
    assert rc == 2 and "the K1-F0-floor line of k1_f0_s202 on file fails" in out.err and rd.read_text() == before
    rc, out = gate("floor", gx["runs"], gx["roots"][2518], rd, "k1_f0_s201", capsys)
    assert rc == 0 and rd.read_text() == before


def test_a_diverged_f0_fails_the_floor(gx, tmp_path, capsys):
    runs = runs_with(gx, str(tmp_path), f0_state="DIVERGED")
    rd = tmp_path / "readings.jsonl"
    rc, out = gate("floor", runs, gx["roots"][2518], rd, "k1_f0_s201", capsys)
    assert rc == 1, out.err
    (r,) = lines(rd)
    assert (r["diverged"], r["pass"], r["bio_acc"]) == (True, False, None)


def test_gate_cap_exit_codes(gx, tmp_path, capsys):
    """gate cap: CALIBRATED on file, exit 0 (and 0 again on the rerun); a DIVERGED K0-cap, exit 1 when its line is
    appended and 2 when it is already on file."""
    rd = tmp_path / "ok.jsonl"
    assert gate("cap", gx["runs"], gx["roots"][2518], rd, capsys=capsys)[0] == 0
    assert gate("cap", gx["runs"], gx["roots"][2518], rd, capsys=capsys)[0] == 0
    assert [x["label"] for x in lines(rd)] == ["CALIBRATED"]
    runs = runs_with(gx, str(tmp_path / "d"), cap_state="DIVERGED")
    rd = tmp_path / "div.jsonl"
    rc, out = gate("cap", runs, gx["roots"][2518], rd, capsys=capsys)
    assert rc == 1 and [x["label"] for x in lines(rd)] == ["DIVERGED"], out.err
    rc, out = gate("cap", runs, gx["roots"][2518], rd, capsys=capsys)
    assert rc == 2 and "the K0-cap line of k0cap_s200 on file fails (DIVERGED)" in out.err


def test_run_flag_refusals(gx, tmp_path, capsys):
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, 0.80)
    before = rd.read_text()
    for kind, run, msg in (("cap", "k0cap_s200", "gate cap takes no --run"),
                           ("k1b", "k1_fh_s201", "gate k1b takes no --run"),
                           ("floor", None, "gate floor needs --run k1_f0_sS"),
                           ("floor", "k1_fh_s201", "gate floor reads an F0 run")):
        rc, out = gate(kind, gx["runs"], gx["roots"][2518], rd, run, capsys)
        assert rc == 2 and msg in out.err, (kind, run, out.err)
    assert rd.read_text() == before
    with pytest.raises(SystemExit) as e:
        R.main(["gate", "k1b", "--runs", gx["runs"], "--data", gx["roots"][2518]])
    assert e.value.code == 2 and "--readings" in capsys.readouterr().err


def _variant(gx, base, which, edit):
    """A runs dir whose k1_fh_s201 file WHICH is a copy edited line by line."""
    runs = runs_with(gx, base)
    f = os.path.join(runs, "k1_fh_s201", which)
    src = os.path.realpath(f)
    os.remove(f)
    with open(src) as a, open(f, "w") as b:
        for n, line in enumerate(a):
            o = edit(n, json.loads(line))
            if o is not None:
                b.write(json.dumps(o) + "\n")
    return runs


def test_fb_row_refusals(gx, tmp_path, capsys):
    cases = [("k_eval.jsonl", lambda n, o: None if n == 5 else o, "147455 FB-PROBE rows, not 147456"),
             ("k_eval_ckpt_00007497.jsonl", lambda n, o: {**o, "fam": "qa"} if n == 0 else o,
              "98303 FB-PROBE BIO rows, not 98304"),
             ("k_names.jsonl", lambda n, o: None if n == 9 else o, "k_names.jsonl: 8191 name rows, not 8192"),
             ("k_names_ckpt_00007344.jsonl", lambda n, o: {**o, "weights_sha256": "d" * 64} if n == 3 else o,
              "rows of one checkpoint carry 2 weights_sha256 values"),
             ("k_eval.jsonl", lambda n, o: {**o, "weights_sha256": "d" * 64} if o["set"] == "CONFLICT" else o,
              "rows of one checkpoint carry 2 weights_sha256 values"),
             ("k_eval.jsonl", lambda n, o: {**o, "item_sha256": "b" * 64} if o["set"] == "FB-PROBE" else o,
              "FB-PROBE was scored on item file b{64}, not the manifest's")]
    for n, (which, edit, msg) in enumerate(cases):
        runs = _variant(gx, str(tmp_path / str(n)), which, edit)
        rd = tmp_path / f"r{n}.jsonl"
        k0cap(rd, 0.80)
        rc, out = gate("k1b", runs, gx["roots"][2518], rd, capsys=capsys)
        assert rc == 2 and re.search(msg, out.err), (which, out.err)
        assert lines(rd, "K1-b") == []


def test_main_wraps_gate_errors(gx, tmp_path, capsys):
    """An error that is no ValueError (the readings path is a directory) exits 2 with the cause on stderr."""
    os.makedirs(tmp_path / "rd")
    try:
        rc, out = gate("k1b", gx["runs"], gx["roots"][2518], tmp_path / "rd", capsys=capsys)
    except Exception as e:
        pytest.fail(f"main let {e!r} out")
    assert rc == 2 and "k1read gate refused: IsADirectoryError" in out.err


def test_two_lines_of_one_run_on_file_are_refused(gx, tmp_path, capsys):
    """A second K1-b line of k1_fh_s201, or a second floor line of k1_f0_s201, on file: exit 2, nothing appended."""
    rd = tmp_path / "readings.jsonl"
    k0cap(rd, 0.80)
    assert gate("k1b", gx["runs"], gx["roots"][2518], rd, capsys=capsys)[0] == 0
    assert gate("floor", gx["runs"], gx["roots"][2518], rd, "k1_f0_s201", capsys)[0] == 0
    for kind, run, line in (("k1b", None, lines(rd, "K1-b")[0]), ("floor", "k1_f0_s201", lines(rd, "K1-F0-floor")[0])):
        with open(rd, "a") as fh:
            fh.write(json.dumps(line) + "\n")
        before = rd.read_text()
        rc, out = gate(kind, gx["runs"], gx["roots"][2518], rd, run, capsys)
        assert rc == 2 and f"2 {line['reading']} lines of {line['run']} on file: a person decides" in out.err, out.err
        assert rd.read_text() == before


def test_an_fb_probe_item_file_not_the_manifests_is_refused(gx, tmp_path, capsys):
    """evals/fb_probe.jsonl with one more (blank) line than the manifest's file: the rows read the same, the file's
    sha256 differs; gate k1b and gate floor refuse it (exit 2), nothing appended."""
    src = gx["roots"][2518]
    d = os.path.join(str(tmp_path), "planck", "data", "k")
    os.makedirs(os.path.join(d, "evals"))
    for e in os.listdir(src):
        if e != "evals":
            os.symlink(os.path.join(src, e), os.path.join(d, e))
    for e in os.listdir(os.path.join(src, "evals")):
        if e != "fb_probe.jsonl":
            os.symlink(os.path.join(src, "evals", e), os.path.join(d, "evals", e))
    shutil.copy(os.path.join(src, "evals", "fb_probe.jsonl"), os.path.join(d, "evals", "fb_probe.jsonl"))
    with open(os.path.join(d, "evals", "fb_probe.jsonl"), "a") as fh:
        fh.write("\n")
    os.symlink(os.path.join(os.path.dirname(src), "shards"), os.path.join(os.path.dirname(d), "shards"))
    for kind, run in (("k1b", None), ("floor", "k1_f0_s201")):
        rd = tmp_path / f"{kind}.jsonl"
        k0cap(rd, 0.80)
        rc, out = gate(kind, gx["runs"], d, rd, run, capsys)
        assert rc == 2 and "evals/fb_probe.jsonl is not the manifest's file" in out.err, (kind, out.err)
        assert lines(rd, "K1-b") == lines(rd, "K1-F0-floor") == []
