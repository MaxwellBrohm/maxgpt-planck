"""K1 build WP5: k1read.py cap, K0-cap's reading, on full-size hand fixtures (the sample sizes are registered, so the
row files are full size; every number below is computed by hand from the fixture's rule)."""
import json
import math
import os
import re
import shutil

import numpy as np
import pytest

import kcommon as K
import kconfig as KC
import kfacts as F
import k1read as R
import world as Wd
from kfix import pools

LN2 = math.log(2)
BITS = {"low_qa": (1, 3), "low_held": (2, 4), "high": (6, 6), "cap_qa": (7, 9), "cap_held": (8, 10)}
WSHA = {"final": "f" * 64, "late": "e" * 64}
LOG2_POOL = math.log2(112 * 112)
P2518 = 3_437_269 + 2518 * 192
VALUE = 15_500 * 6 * (11 - 2.5) + 46_500 * 6 * (11 - 6) + 62_000 * 6 * (11 - 8.5)


def names_bits(c_bits):
    return 124_000 * (LOG2_POOL - c_bits)


def blocks(w):
    qt = np.asarray(w.qa_train)
    lo, cp = np.arange(0, K.N_LOW), np.arange(K.N_HIGH, K.N_CAP)
    return [("FB-PROBE", "low_qa", lo[qt[lo]][:2048]), ("FB-PROBE", "low_held", lo[~qt[lo]][:2048]),
            ("FB-PROBE", "high", np.arange(K.N_LOW, K.N_LOW + 4096)),
            ("FB-PROBE-CAP", "cap_qa", cp[qt[cp]][:2048]), ("FB-PROBE-CAP", "cap_held", cp[~qt[cp]][:2048])]


def right(b, fam, o):
    """BIO: low order 0 right, mid all, cap_held order 0 (cap 0.25, so K0-cap's 0.5833 is not low's 0.5); QA: low_qa,
    high and cap_held right."""
    if fam == "bio":
        return b == "high" or (b.startswith("low") and o == 0) or (b == "cap_held" and o == 0)
    return b in ("low_qa", "high", "cap_held")


def write_items(d, w):
    out = {"fb_probe": [], "fb_probe_cap": []}
    for s, b, ents in blocks(w):
        f = out[F.SET_FILE[s]]
        for e in ents:
            for j in range(6):
                for o in range(2):
                    f.append(json.dumps({"set": s, "id": f"{s}.bio.{e}.{j}.{o}", "ent": int(e), "attr": j, "gold": 9,
                                         "block": b, "kind": "bio"}))
                f.append(json.dumps({"set": s, "id": f"{s}.qa.{e}.{j}", "ent": int(e), "attr": j, "gold": 9,
                                     "block": b, "kind": "qa"}))
    sha = {}
    for k, lines in out.items():
        p = os.path.join(d, k + ".jsonl")
        with open(p, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        sha[k] = K.sha256_file(p)
    return sha


def write_rows(path, w, isha, wsha):
    with open(path, "w") as fh:
        for s, b, ents in blocks(w):
            sh = isha[F.SET_FILE[s]]
            for p, e in enumerate(ents):
                ce = BITS[b][p % 2] * LN2
                for j in range(6):
                    for fam, o in (("bio", 0), ("bio", 1), ("qa", None)):
                        i = f"{s}.bio.{e}.{j}.{o}" if fam == "bio" else f"{s}.qa.{e}.{j}"
                        ok = right(b, fam, o)
                        fh.write(json.dumps({"id": i, "set": s, "fam": fam, "ent": int(e), "attr": j, "gold": 9,
                                             "greedy": 9 if ok else 10, "gen": ok, "ce_full": ce if fam == "bio"
                                             else 0.0, "ce_v": ce - LN2 if fam == "bio" else 0.0,
                                             "item_sha256": sh, "weights_sha256": wsha}) + "\n")


def write_names(path, w, isha, wsha, ce):
    with open(path, "w") as fh:
        for s, b, ents in blocks(w):
            for e in ents:
                fh.write(json.dumps({"id": f"{s}.name.{e}", "set": s, "fam": "name", "ent": int(e), "ce_m": ce,
                                     "ce_l": ce, "greedy_m": 0, "greedy_l": 0, "item_sha256": isha[F.SET_FILE[s]],
                                     "weights_sha256": wsha}) + "\n")


def data_root(base, ids, evals_from=None, w=None):
    """<base>/planck/data/k: evals (items written, or linked from evals_from), the CAP fact manifest with the real
    full-size plan's sha256, one token shard holding ids 1..ids and one chat record inside that range."""
    d = os.path.join(base, "planck", "data", "k")
    os.makedirs(os.path.join(d, "CAP", "fact_bio"))
    os.makedirs(os.path.join(d, "CAP", "fact_qa"))
    if evals_from:
        os.symlink(os.path.join(evals_from, "evals"), os.path.join(d, "evals"))
        shutil.copy(os.path.join(evals_from, "CAP", "fact_bio", "manifest.json"),
                    os.path.join(d, "CAP", "fact_bio", "manifest.json"))
    else:
        os.makedirs(os.path.join(d, "evals"))
        sha = write_items(os.path.join(d, "evals"), w)
        man = {"sets": {k: {"n": 0, "sha256": v} for k, v in sha.items()}}
        man["sets"]["k_probe"] = {"n": 1, "sha256": "a" * 64}
        with open(os.path.join(d, "evals", "manifest.json"), "w") as fh:
            json.dump(man, fh)
        c = Wd.FactCfg(arm="CAP")
        pl = Wd.plan(w, c)
        with open(os.path.join(d, "CAP", "fact_bio", "manifest.json"), "w") as fh:
            json.dump({"arm": "CAP", "cfg": vars(c), "layout": Wd.layout(c), "plan_sha256": K.sha256_bytes(
                pl["bio"].tobytes() + pl["qa_ent"].tobytes() + pl["qa_attr"].tobytes())}, fh)
    np.arange(1, ids + 1, dtype=np.uint16).tofile(os.path.join(d, "CAP", "fact_bio", "fact_bio-00000.bin"))
    with open(os.path.join(d, "CAP", "fact_qa", "fact_qa-00000.jsonl"), "w") as fh:
        fh.write(json.dumps({"turns": [{"role": "user", "ids": [10, 11]}, {"role": "assistant", "ids": [12]}]})
                 + "\n")
    return d


def configs(base):
    """A configs dir holding kconfig's own k0cap_s200.yaml (g 4), prereg.yaml and k_base.yaml (extends by path)."""
    c = os.path.join(base, "configs")
    os.makedirs(c)
    b5 = os.path.join(K.ROOT, "experiments", "E2_lr_transfer", "configs", "base5m.yaml")
    with open(os.path.join(c, "k_base.yaml"), "w") as fh:
        fh.write(KC.BASE_TEXT.replace("../../E2_lr_transfer/configs/base5m.yaml", b5))
    shutil.copy(os.path.join(K.ROOT, "experiments", "K", "configs", "prereg.yaml"), c)
    pb = {"every": KC.CKPT, "files": [{"file": f"{KC.ROOTREL}/data/k/evals/k_probe.jsonl", "sha256": "a" * 64}]}
    with open(os.path.join(c, "k0cap_s200.yaml"), "w") as fh:
        fh.write(KC.text("k0cap_s200", 4.0, pb, "K0-cap, test"))
    g = os.path.join(base, "k0g.jsonl")
    with open(g, "w") as fh:
        fh.write(json.dumps({"reading": "K0-g", "g": 4.0, "final": True}) + "\n")
    return c, g


def run_dir(base, src, steps, names_ce, late_ce=None, cfg_path=None, qa_drawn=None):
    """runs/k0cap_s200: SCORED, k_start naming the config's sha256, a log whose FB region ends at step 7490 and
    whose last record has drawn every written slot (QA: qa_drawn records if given), the final's rows and names, and
    the late files at STEPS (late rows linked to the final's: one rows file)."""
    import runio
    d = os.path.join(base, "runs", "k0cap_s200")
    os.makedirs(d)
    open(os.path.join(d, "SCORED"), "w").close()
    with open(os.path.join(d, "k_start.jsonl"), "w") as fh:
        fh.write(json.dumps({"event": "k_start", "config_sha256": R.cfg_sha(runio.load_yaml(cfg_path))}) + "\n")
    lay = Wd.layout(Wd.FactCfg(arm="CAP"))
    reg = lay["bio_region"] * 16
    with open(os.path.join(d, "log.jsonl"), "w") as fh:
        for st, b, q in ((10, 16, 10), (7480, reg - 1, 0), (7490, reg, 0),
                         (7630, lay["bio_slots"] * 16, (qa_drawn or lay["qa_slots"]) * 10)):
            fh.write(json.dumps({"step": st, "drawn_fact_bio": b, "drawn_fact_qa": q}) + "\n")
    os.symlink(src["rows"], os.path.join(d, "k_eval.jsonl"))
    os.symlink(src["names"][names_ce], os.path.join(d, "k_names.jsonl"))
    for s, ce in zip(steps, late_ce or [names_ce] * len(steps)):
        os.symlink(src["late_rows"], os.path.join(d, f"k_eval_ckpt_{s:08d}.jsonl"))
        os.symlink(src["late_names"][ce], os.path.join(d, f"k_names_ckpt_{s:08d}.jsonl"))
    return os.path.join(base, "runs")


CE_A, CE_B, CE_C = LN2, math.log(112), 10.0


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    """The shared files: one data root (2,518 rows), the final's and the late rows (full size), names files at three
    CEs for each, configs, and K0-g's line; kconfig's CONF and READINGS point at them for the module."""
    base = str(tmp_path_factory.mktemp("k1r"))
    w = Wd.make_world(pools())
    dr = data_root(base, 2518, w=w)
    man = json.load(open(os.path.join(dr, "evals", "manifest.json")))["sets"]
    isha = {k: man[k]["sha256"] for k in ("fb_probe", "fb_probe_cap")}
    rows = os.path.join(base, "rows")
    os.makedirs(rows)
    src = {"rows": os.path.join(rows, "final.jsonl"), "late_rows": os.path.join(rows, "late.jsonl"), "names": {},
           "late_names": {}}
    write_rows(src["rows"], w, isha, WSHA["final"])
    write_rows(src["late_rows"], w, isha, WSHA["late"])
    for ce in (CE_A, CE_B, CE_C):
        for k, ws in (("names", "final"), ("late_names", "late")):
            src[k][ce] = os.path.join(rows, f"{k}_{ce:.4f}.jsonl")
            write_names(src[k][ce], w, isha, WSHA[ws], ce)
    conf, k0g = configs(base)
    mp = pytest.MonkeyPatch()
    mp.setattr(KC, "CONF", conf)
    mp.setattr(KC, "READINGS", k0g)
    yield {"base": base, "data": dr, "src": src, "world": w, "isha": isha, "conf": conf,
           "cfg": os.path.join(conf, "k0cap_s200.yaml")}
    mp.undo()


def scenario(fx, tmp_path, steps=(7344, 7497), names_ce=CE_A, late_ce=None, ids=2518, qa_drawn=None):
    dr = fx["data"] if ids == 2518 else data_root(str(tmp_path), ids, evals_from=fx["data"])
    runs = run_dir(str(tmp_path), fx["src"], list(steps), names_ce, late_ce, fx["cfg"], qa_drawn)
    return runs, dr, str(tmp_path / "readings.jsonl")


def read(fx, runs, dr, rd):
    try:
        row, new = R.cap(runs, dr, rd)
    except ValueError as e:
        pytest.fail(f"cap refused a reading it must make: {e}")
    return row, new


@pytest.fixture(scope="module")
def read_a(fx, tmp_path_factory):
    """Scenario A: names CE ln 2 + ln 2 (2 bits an entity), 2,518 rows; late 7344 names CE 10 + 10 nats."""
    t = tmp_path_factory.mktemp("a")
    runs, dr, rd = scenario(fx, t, late_ce=[CE_C, CE_A])
    row, new = read(fx, runs, dr, rd)
    return {"row": row, "new": new, "runs": runs, "data": dr, "readings": rd, "dir": t}


def test_rows_flag_at_five_percent():
    """E7: 5% of 2,518 is 125.9 rows: 2,393 to 2,643 carry no flag, 2,392 and 2,644 do, each naming its side."""
    assert [R.rows_flag(n) for n in (2393, 2518, 2643)] == [None, None, None]
    assert R.rows_flag(2644) == f"{R.ROWS_FLAG} (2644 rows against about 2518; more: P_used higher, R_cap lower)"
    assert R.rows_flag(2392) == f"{R.ROWS_FLAG} (2392 rows against about 2518; fewer: P_used lower, R_cap higher)"


def test_cap_needs_its_readings_file(capsys):
    """cap files its line only where the gates and k1 read: no default readings file."""
    with pytest.raises(SystemExit) as e:
        R.parser().parse_args(["cap", "runs", "--data", "d"])
    assert e.value.code == 2 and "--readings" in capsys.readouterr().err


def test_label_boundaries():
    assert R.label(0.75) == "CALIBRATED" and R.label(0.7499999) == "PARTIAL"
    assert R.label(0.50) == "PARTIAL" and R.label(0.4999999) == "UNDER-LOADS"
    assert R.label(1.3) == "CALIBRATED" and R.label(-0.2) == "UNDER-LOADS"


def test_cap_calibrated_by_hand(fx, read_a):
    """R_cap = (value bits per stratum, summed + name term) / (3,437,269 + 2,518 x 192): value low 15,500 x 6 x
    (11 - 2.5), mid 46,500 x 6 x 5, cap 62,000 x 6 x 2.5; names 124,000 x (log2 112^2 - 2)."""
    r = read_a["row"]
    assert read_a["new"]
    on_file = [json.loads(x) for x in open(read_a["readings"])]
    assert on_file == [json.loads(json.dumps(r, sort_keys=True, default=str))]
    rcap = (VALUE + names_bits(2)) / P2518
    assert r["R_cap"] == pytest.approx(rcap) and r["label"] == "CALIBRATED" and 1.15 < rcap < 1.17
    assert (r["reading"], r["run"], r["seed"], r["g"], r["diverged"]) == ("K0-cap", "k0cap_s200", 200, 4.0, False)
    assert r["value_bits"] == pytest.approx(VALUE) and r["name_bits"] == pytest.approx(names_bits(2))
    assert r["latent_bits"] == pytest.approx(VALUE + 124_000 * 6)
    assert r["pooled_value_bits"] == pytest.approx(124_000 * 6 * (11 - (2.5 + 6 + 8.5) / 3))
    assert (r["rows"], r["P_used"], r["P_body"], r["rows_flag"]) == (2518, P2518, 3_437_269, False)
    st = r["strata"]
    for h, n, ce, bio, qa in (("low", 15_500, 2.5, 0.5, (1.0, 0.0)), ("mid", 46_500, 6, 1.0, (1.0, 1.0)),
                              ("cap", 62_000, 8.5, 0.25, (0.0, 1.0))):
        assert (st[h]["N"], st[h]["n"]) == (n, 4096)
        assert st[h]["value_bits"] == pytest.approx(n * 6 * (11 - ce))
        assert st[h]["latent_bits"] == pytest.approx(n * 6 * (12 - ce))
        assert st[h]["name_bits"] == pytest.approx(n * (LOG2_POOL - 2))
        assert (st[h]["bio_acc"], st[h]["qa_acc"]["train"], st[h]["qa_acc"]["held"]) == (bio, *qa)
        assert (st[h]["acc"]["n_bio"], st[h]["acc"]["n_qa_train"] + st[h]["acc"]["n_qa_held"]) == (4096 * 12, 4096 * 6)
    assert r["bio_acc"] == pytest.approx(1.75 / 3)
    assert r["weights_sha256"] == WSHA["final"]
    assert r["item_sha256"] == {"FB-PROBE": fx["isha"]["fb_probe"], "FB-PROBE-CAP": fx["isha"]["fb_probe_cap"]}
    assert set(r["late"]) == {"7344", "7497"} and r["late_label"] is None and r["late_labels"] == []
    l1, l2 = r["late"]["7344"], r["late"]["7497"]
    r1 = (VALUE + names_bits(20 / LN2)) / P2518
    assert l1["R_cap"] == pytest.approx(r1) and l1["label_if_read_here"] == "UNDER-LOADS" and r1 < 0.5
    assert l1["name_bits"] == pytest.approx(names_bits(20 / LN2)) and l1["value_bits"] == pytest.approx(VALUE)
    assert l2["R_cap"] == pytest.approx(rcap) and l2["label_if_read_here"] == "CALIBRATED"
    assert (l1["weights_sha256"], l1["bio_acc"], l1["strata"]["cap"]["bio_acc"]) == (WSHA["late"],
                                                                                  pytest.approx(1.75 / 3), 0.25)
    assert (r["fb_region_end_step"], l1["steps_past_region"], l2["steps_past_region"],
            r["final_steps_past_region"]) == (7490, -146, 7, 140)
    assert r["tail_fact_share"] == 1.0
    assert (r["drawn"]["min"], r["drawn"]["max"], r["drawn"]["qa_min"], r["drawn"]["n_deviations"]) == (100, 100,
                                                                                                         60, 0)
    assert r["labels"] == []
    h = F.histogram_bits(fx["world"], "CAP")
    assert r["histogram_bits"] == h and set(h["strata"]) == {"low", "mid", "cap"}
    pc = r["paired_low_minus_cap"]
    assert (pc["n"], pc["diff"], pc["pairs"]) == (4096 * 6, pytest.approx(6.0), [["low_qa", "cap_qa"],
                                                                                 ["low_held", "cap_held"]])
    assert pc["se"] == pytest.approx(0.0, abs=1e-12)
    assert len(r["inputs"]) == 64 and "run/k0cap_s200/k_names_ckpt_00007344.jsonl" in r["input_files"]
    assert "run/k0cap_s200/log.jsonl" in r["input_files"]


def test_cap_rerun_appends_nothing(read_a, capsys):
    before = open(read_a["readings"]).read()
    assert R.main(["cap", read_a["runs"], "--data", read_a["data"], "--readings", read_a["readings"]]) == 0
    assert "already on file (same inputs)" in capsys.readouterr().out
    assert open(read_a["readings"]).read() == before and before.count("\n") == 1


def test_cap_other_inputs_refused(fx, read_a, tmp_path, capsys):
    """The same run with other name rows (CE ln 112): the K0-cap line on file was read on other inputs."""
    runs, dr, _ = scenario(fx, tmp_path, names_ce=CE_B)
    rd = str(tmp_path / "readings.jsonl")
    shutil.copy(read_a["readings"], rd)
    before = open(rd).read()
    assert R.main(["cap", runs, "--data", dr, "--readings", rd]) == 2
    assert "K0-cap read twice on different inputs: a person decides" in capsys.readouterr().err
    assert open(rd).read() == before
    with open(rd, "a") as fh:
        fh.write(before)
    with pytest.raises(ValueError, match="2 K0-cap lines on file"):
        R.cap(read_a["runs"], read_a["data"], rd)


def test_cap_partial_rows_flag_final_weights(fx, tmp_path):
    """Scenario B: names CE ln 112 + ln 112 (0 name bits), 8,191 rows touched (P_used 3,437,269 + 8,191 x 192),
    late checkpoints at 7,497 and 7,630 (R7: the second is the final's weights)."""
    runs, dr, rd = scenario(fx, tmp_path, steps=(7497, 7630), names_ce=CE_B, ids=8191)
    r, _ = read(fx, runs, dr, rd)
    p = 3_437_269 + 8191 * 192
    assert (r["rows"], r["P_used"], r["rows_flag"]) == (8191, p, True)
    assert r["R_cap"] == pytest.approx(VALUE / p, abs=1e-9) and r["label"] == "PARTIAL"
    assert r["late_label"] == F.OFF_GRID and r["late_labels"] == [F.OFF_GRID, F.FINAL_WEIGHTS]
    assert set(r["late"]) == {"7497", "7630"} and r["late"]["7630"]["steps_past_region"] == 140
    flag = [x for x in r["labels"] if x.startswith(R.ROWS_FLAG)]
    assert len(flag) == 1 and "8191 rows against about 2518; more: P_used higher, R_cap lower" in flag[0]
    assert r["labels"] == [flag[0], F.OFF_GRID, F.FINAL_WEIGHTS]


def test_cap_under_loads_off_grid(fx, tmp_path):
    """Scenario C: names CE 10 + 10 nats, late checkpoints moved by a pause to 7,400 and 7,550, and the QA stream
    drawn to half its written records: the sampled QA-train entities short of 10 x 6 QA exposures are a DEVIATION
    (counted here from the plan itself), no stop."""
    lay = Wd.layout(Wd.FactCfg(arm="CAP"))
    q = lay["qa_slots"] // 2
    runs, dr, rd = scenario(fx, tmp_path, steps=(7400, 7550), names_ce=CE_C, qa_drawn=q)
    r, _ = read(fx, runs, dr, rd)
    rc = (VALUE + names_bits(20 / LN2)) / P2518
    assert r["R_cap"] == pytest.approx(rc) and r["label"] == "UNDER-LOADS"
    assert set(r["late"]) == {"7400", "7550"} and r["late_label"] == F.OFF_GRID
    assert (r["late"]["7400"]["steps_past_region"], r["late"]["7550"]["steps_past_region"]) == (-90, 60)
    w = fx["world"]
    qe = Wd.plan(w, Wd.FactCfg(arm="CAP"))["qa_ent"][:q]
    ents = np.concatenate([e for _, _, e in blocks(w)])
    cnt = np.bincount(qe[qe >= 0], minlength=K.N_CAP)
    dev = sorted(int(e) for e in ents if w.qa_train[e] and cnt[e] < 60)
    assert 0 < len(dev) < len(ents) and r["drawn"]["deviations"] == dev and r["drawn"]["min"] == 100
    assert r["labels"] == [F.OFF_GRID, f"DEVIATION: {len(dev)} sampled entities drawn fewer than E times"]


def test_cap_diverged(fx, tmp_path):
    runs, dr, rd = scenario(fx, tmp_path)
    d = os.path.join(runs, "k0cap_s200")
    os.rename(os.path.join(d, "SCORED"), os.path.join(d, "DIVERGED"))
    r, new = read(fx, runs, dr, rd)
    assert new and (r["diverged"], r["R_cap"], r["label"]) == (True, None, "DIVERGED")
    assert set(r["input_files"]) == {"config/k0cap_s200.yaml", "run/k0cap_s200/k_start.jsonl",
                                     "run/k0cap_s200/DIVERGED"}
    assert [json.loads(x)["label"] for x in open(rd)] == ["DIVERGED"]


def refused(capsys, runs, dr, rd, match):
    """main exits 2 with the cause on stderr and the readings file is never written."""
    rc = R.main(["cap", runs, "--data", dr, "--readings", rd])
    err = capsys.readouterr().err
    assert rc == 2 and re.search(match, err), err
    assert not os.path.exists(rd)


def test_cap_run_refusals(fx, tmp_path, capsys):
    runs, dr, rd = scenario(fx, tmp_path)
    d = os.path.join(runs, "k0cap_s200")
    os.remove(os.path.join(d, "SCORED"))
    refused(capsys, runs, dr, rd, "k0cap_s200: neither SCORED nor DIVERGED: refusing")
    open(os.path.join(d, "GAP"), "w").close()
    refused(capsys, runs, dr, rd, r"k0cap_s200: GAP \(a second crash\)")
    os.remove(os.path.join(d, "GAP"))
    for m in ("SCORED", "DIVERGED"):
        open(os.path.join(d, m), "w").close()
    refused(capsys, runs, dr, rd, "DIVERGED and SCORED: refusing")
    os.remove(os.path.join(d, "DIVERGED"))
    ks = open(os.path.join(d, "k_start.jsonl")).read()
    with open(os.path.join(d, "k_start.jsonl"), "a") as fh:
        fh.write(json.dumps({"event": "k_start", "config_sha256": "0" * 64}) + "\n")
    refused(capsys, runs, dr, rd, "k_start.jsonl names config 0{64}, not the checkout's")
    os.remove(os.path.join(d, "k_start.jsonl"))
    refused(capsys, runs, dr, rd, "no k_start.jsonl")
    open(os.path.join(d, "k_start.jsonl"), "w").write(ks)
    refused(capsys, runs, os.path.join(dr, "evals"), rd, "the data root must be <planck_root>/data/k")


def test_cap_item_file_refused(fx, tmp_path, capsys):
    """An item file that is not the manifest's (the manifest names another sha256 for fb_probe_cap)."""
    runs, dr, rd = scenario(fx, tmp_path)
    d = os.path.join(str(tmp_path), "other", "planck", "data", "k")
    os.makedirs(os.path.join(d, "evals"))
    os.symlink(os.path.join(dr, "CAP"), os.path.join(d, "CAP"))
    man = json.load(open(os.path.join(dr, "evals", "manifest.json")))
    man["sets"]["fb_probe_cap"]["sha256"] = "b" * 64
    json.dump(man, open(os.path.join(d, "evals", "manifest.json"), "w"))
    for x in R.CAP_ITEMS:
        os.symlink(os.path.join(dr, "evals", x + ".jsonl"), os.path.join(d, "evals", x + ".jsonl"))
    refused(capsys, runs, d, rd, "evals/fb_probe_cap.jsonl is not the manifest's file")


def test_cap_config_refusals(fx, tmp_path, monkeypatch, capsys):
    runs, dr, rd = scenario(fx, tmp_path)
    g2 = tmp_path / "k0g2.jsonl"
    g2.write_text(json.dumps({"reading": "K0-g", "g": 2.0, "final": True}) + "\n")
    monkeypatch.setattr(KC, "READINGS", str(g2))
    refused(capsys, runs, dr, rd, "not kconfig's config: k0cap_s200: LRs")
    monkeypatch.undo()
    conf = tmp_path / "conf"
    shutil.copytree(fx["conf"], conf)
    monkeypatch.setattr(KC, "READINGS", KC.READINGS)
    monkeypatch.setattr(KC, "CONF", str(conf))
    p = conf / "k0cap_s200.yaml"
    txt = p.read_text()
    p.write_text(txt.replace("seed: 200", "seed: 201"))
    refused(capsys, runs, dr, rd, "k0cap_s200: seed 201, not 200")
    p.unlink()
    refused(capsys, runs, dr, rd, "no config k0cap_s200.yaml")


def _variant(fx, tmp_path, name, edit, late=False):
    """A scenario-A run whose final (or 7,344) rows or names file is a copy edited line by line."""
    runs, dr, rd = scenario(fx, tmp_path)
    d = os.path.join(runs, "k0cap_s200")
    f = os.path.join(d, name.format(tag="_ckpt_00007344" if late else ""))
    src = os.path.realpath(f)
    os.remove(f)
    with open(src) as a, open(f, "w") as b:
        for n, line in enumerate(a):
            out = edit(n, json.loads(line))
            if out is not None:
                b.write(json.dumps(out) + "\n")
    return runs, dr, rd


def test_cap_row_refusals(fx, tmp_path, capsys):
    last = 147_456 + 73_728 - 1
    runs, dr, rd = _variant(fx, tmp_path / "a", "k_eval{tag}.jsonl", lambda n, o: None if n == last else o)
    refused(capsys, runs, dr, rd, r"rows per set \{'FB-PROBE': 147456, 'FB-PROBE-CAP': 73727\}, not")
    runs, dr, rd = _variant(fx, tmp_path / "b", "k_names{tag}.jsonl", lambda n, o: None if n == 5 else o, late=True)
    refused(capsys, runs, dr, rd, "k_names_ckpt_00007344.jsonl: 12287 name rows, not 12288")
    runs, dr, rd = _variant(fx, tmp_path / "c", "k_names{tag}.jsonl",
                            lambda n, o: {**o, "weights_sha256": "d" * 64} if n == 7 else o)
    refused(capsys, runs, dr, rd, "rows of one checkpoint carry 2 weights_sha256 values")
    runs, dr, rd = _variant(fx, tmp_path / "d", "k_eval{tag}.jsonl",
                            lambda n, o: {**o, "fam": "name"} if n == 3 else o)
    refused(capsys, runs, dr, rd, "a name row in a k_eval file")
    runs, dr, rd = _variant(fx, tmp_path / "e", "k_eval{tag}.jsonl",
                            lambda n, o: {**o, "item_sha256": "c" * 64} if o["set"] == "FB-PROBE-CAP" else o,
                            late=True)
    refused(capsys, runs, dr, rd, "FB-PROBE-CAP was scored on item file c{64}, not the manifest's")


def test_cap_late_refused(fx, tmp_path, capsys):
    runs, dr, rd = scenario(fx, tmp_path, steps=(7497,))
    refused(capsys, runs, dr, rd, "1 late checkpoints scored, not 2")


def test_cap_main_wraps_errors(fx, tmp_path, capsys):
    """A refusal and an error that is no ValueError (the readings path is a directory) both exit 2 with the cause on
    stderr; nothing escapes main."""
    assert R.main(["cap", str(tmp_path), "--data", str(tmp_path), "--readings", str(tmp_path / "r.jsonl")]) == 2
    assert "k1read cap refused: ValueError: k0cap_s200: neither SCORED nor DIVERGED" in capsys.readouterr().err
    runs, dr, _ = scenario(fx, tmp_path / "s")
    os.makedirs(tmp_path / "rd")
    try:
        rc = R.main(["cap", runs, "--data", dr, "--readings", str(tmp_path / "rd")])
    except Exception as e:
        pytest.fail(f"main let {e!r} out")
    assert rc == 2 and "k1read cap refused: IsADirectoryError" in capsys.readouterr().err


def test_item_index_refusal_names_the_files(tmp_path):
    """A (set, id) twice in the item files is refused naming them (the gates and k1 read FB-PROBE through it)."""
    ev = tmp_path / "evals"
    ev.mkdir()
    rec = {"set": "FB-PROBE", "id": "FB-PROBE.bio.0.0.0", "ent": 0, "block": "low_qa"}
    (ev / "fb_probe.jsonl").write_text(json.dumps(rec) + "\n")
    (ev / "fb_probe_cap.jsonl").write_text(json.dumps(rec) + "\n")
    ents = set()
    assert R.index_of(str(tmp_path), ("fb_probe",), ents) == {("FB-PROBE", "FB-PROBE.bio.0.0.0"): ("low_qa", 0)}
    assert ents == {0}
    with pytest.raises(ValueError) as e:
        R.index_of(str(tmp_path), ("fb_probe", "fb_probe_cap"), set())
    assert str(e.value) == ("evals/fb_probe.jsonl, evals/fb_probe_cap.jsonl: item ('FB-PROBE', 'FB-PROBE.bio.0.0.0') "
                            "twice")
