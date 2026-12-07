"""K1 build WP7: k1read.py k1 on a full-size synthetic nine-run tree (the registered counts: K-EVAL-ID 3,072, K-EVAL-S
1,536, K-EVAL-OOD 1,528, FB-PROBE 147,456, CONFLICT 1,024, K-DEV 2,048 rows, 8,192 name rows, two late checkpoints a
run). Every number is computed by hand from the fixture's rule; the K0-cap run and the FB helpers are test_k1read's and
test_k1gate's. The decisions on hand numbers are test_k1verdict's."""
import json
import math
import os
import re
import shutil

import numpy as np
import pytest

import check_k as CK
import kcommon as K
import kconfig as KC
import kfacts as F
import k1read as R
import pools as PL
import skill as Sk
import test_k1gate as G
import test_k1read as T
import world as Wd
from e3analyze import ub
from kfix import pools

WS = {"final": "f" * 64, "late": "e" * 64}
C_ID = {"F0": (410, 415, 405), "FL": (400, 410, 394), "FH": (379, 389, 384)}          # right of 512 a family
C_S = {"F0": (205, 207, 202), "FL": (200, 205, 197), "FH": (189, 194, 191)}           # right of 256 a family
BPB = {"CHAT": {"F0": (1.150, 1.156, 1.150), "FL": (1.150, 1.152, 1.148), "FH": (1.160, 1.163, 1.158)},
       "PROSE": {"F0": (1.380, 1.382, 1.378), "FL": (1.380, 1.382, 1.378), "FH": (1.380, 1.382, 1.378)}}
CE_FB = {"FH": {"low_qa": 2, "low_held": 3, "high": 6}, "FL": {"low_qa": 4, "low_held": 4, "high": 10.5},
         "F0": {"low_qa": 10.5, "low_held": 10.5, "high": 10.5}}
P2518 = 3_437_269 + 2518 * 192
K0_P = 4_000_000                                                                 # K0-cap's P_used on its line
S = {"FH": (15_500 * 6 * 8.5, 46_500 * 6 * 5), "FL": (15_500 * 6 * 7, 46_500 * 6 * 0.5),
     "F0": (15_500 * 6 * 0.5, 46_500 * 6 * 0.5)}
NAMES = {h: n * (math.log2(112 * 112) - 2) for h, n in (("low", 15_500), ("mid", 46_500))}
STEPS = [153 * k for k in range(1, 50)] + [7630]
K0_STRATA = {"low": {"N": 15_500, "value_bits": 15_500 * 6 * 9}, "mid": {"N": 46_500, "value_bits": 46_500 * 6 * 7},
             "cap": {"N": 62_000, "value_bits": 0.0}}
K0_LATE = {"7344": {"R_cap": 0.70, "strata": {"low": {"value_bits": 15_500 * 6 * 10},
                                              "mid": {"value_bits": 46_500 * 6 * 8}}},
           "7497": {"R_cap": 0.60, "strata": {"low": {"value_bits": 15_500 * 6 * 9},
                                              "mid": {"value_bits": 46_500 * 6 * 7}}}}


def fb_right(arm, late):
    if late:
        return (lambda b, fam, o, k: fam == "bio" and b == "low_held") if arm == "FH" else (lambda b, fam, o, k: False)
    if arm == "FH":
        return lambda b, fam, o, k: (b in ("low_qa", "high") or (b == "low_held" and o == 0)) if fam == "bio" \
            else b in ("low_qa", "high")
    if arm == "FL":
        return lambda b, fam, o, k: fam == "bio" and b == "low_qa"
    return lambda b, fam, o, k: False


def row(i, s, fam, right, isha, ws, **kw):
    return json.dumps({"id": i, "set": s, "fam": fam, "ent": kw.get("ent"), "attr": kw.get("attr"),
                       "gold": kw.get("gold", 9), "n_c": 8, "lik": 1.0 if right else 0.0,
                       "ce_c": 0.1 if right else 2.0, "greedy": kw.get("greedy", 9 if right else 10),
                       "ce_full": 0.0, "ce_v": 0.0, "argmax_v": 9, "gen": bool(right), "item_sha256": isha,
                       "weights_sha256": ws}) + "\n"


def ood_cells():
    return [(col, f, 256 // len(Sk.OOD_FAMS[col])) for col in Sk.OOD for f in Sk.OOD_FAMS[col]]


N_OOD = sum(n for _, _, n in ood_cells())
N_OOD_A = sum(n for _, f, n in ood_cells() if f == "A")


def write_items(ev):
    """K-EVAL-ID (512 a family), K-EVAL-S (256, the same ids), K-EVAL-OOD, CONFLICT and K-DEV item files: F's
    reference kind alternates; B's first 32 items form 8 cube groups of 4."""
    def meta(f, i):
        return {"kref": "ellipsis" if i % 2 else "alias"} if f == "F" else \
            {"struct": i < 32, "grp": i % 4 if i < 32 else None} if f == "B" else {}
    out = {}
    for name, s, n in (("k_eval_id", "K-EVAL-ID", 512), ("k_eval_s", "K-EVAL-S", 256)):
        out[name] = [{"set": s, "id": f"{f}.b0.i{i}", "fam": f, "meta": meta(f, i)} for f in R.FAMS for i in range(n)]
    out["k_eval_ood"] = [{"set": f"OOD-{c}", "id": f"{f}.b0.i{i}", "fam": f, "meta": {}} for c, f, n in ood_cells()
                         for i in range(n)]
    out["conflict"] = [{"set": "CONFLICT", "id": f"CONFLICT.{k}.{i}", "fam": k} for i in range(512)
                       for k in ("conflict", "consistent")]
    out["k_dev"] = [{"set": "K-DEV", "id": f"dev.{i}", "fam": "R"} for i in range(2048)]
    sha = {}
    for name, recs in out.items():
        K.write_jsonl(os.path.join(ev, name + ".jsonl"), recs)
        sha[name] = (len(recs), K.sha256_file(os.path.join(ev, name + ".jsonl")))
    return sha


def conflict_text(w, isha, ws):
    """Conflict i states entity lq[i // 2] (even i, a low_qa entity) or lh[i // 2] (odd i, low_held), attribute i % 6,
    with the value + 1; picks: i % 4 in (0, 1) the stated value, 2 the FB value, 3 another token. CONSISTENT twins
    right on even i."""
    bl = {b: e for _, b, e in G.fb_blocks(w)}
    out = []
    for i in range(512):
        e = int(bl["low_qa"][i // 2] if i % 2 == 0 else bl["low_held"][i // 2])
        j, true = i % 6, int(w.values[e, i % 6])
        pick = (true + 1, true + 1, true, -7)[i % 4]
        out.append(row(f"CONFLICT.conflict.{i}", "CONFLICT", "conflict", pick == true + 1, isha, ws, ent=e, attr=j,
                       gold=true + 1, greedy=pick))
        out.append(row(f"CONFLICT.consistent.{i}", "CONFLICT", "consistent", i % 2 == 0, isha, ws, ent=e, attr=j,
                       gold=true, greedy=true if i % 2 == 0 else -7))
    return "".join(out)


def skill_text(arm, k, sha, ws):
    out = []
    for name, s, n, c in (("k_eval_id", "K-EVAL-ID", 512, C_ID[arm][k]), ("k_eval_s", "K-EVAL-S", 256, C_S[arm][k])):
        out += [row(f"{f}.b0.i{i}", s, f, i < c, sha[name], ws) for f in R.FAMS for i in range(n)]
    out += [row(f"{f}.b0.i{i}", f"OOD-{col}", f, i < n // 2, sha["k_eval_ood"], ws) for col, f, n in ood_cells()
            for i in range(n)]
    return "".join(out)


def check_json(man):
    import oracles as O
    oo = {}
    for col, f, n in ood_cells():
        tab = {"n": n, "O2": 0.6}
        if f == "F":
            tab["SURFa"] = 0.9
        oo.setdefault(f"OOD-{col}", {"oracles": {}})["oracles"][f] = tab
    assert all(f in O.TH["O2"][0] for f in R.FAMS)
    return {"pass": True, "code_sha256": {c: K.sha256_file(os.path.join(K.HERE, c)) for c in CK.CHECK_CODE},
            "evals_sha256": {f"{n}.jsonl": s["sha256"] for n, s in man.items()},
            "ceilings": {f: {"k_eval_id": {"value": 0.5, "from": "gate"}, "k_eval_s": {"value": 0.55, "from": "ta"}}
                         for f in R.FAMS},
            "sets": {"k_eval_id": {"oracles": {"F": {"n": 512, "F-TURNK": 0.67}}}, **oo}}


def curve(arm, k):
    """K-PROBE LIK: FH at seeds 201 and 202 rises to 0.8 and ends at 0.7 over its last 10 readings (TRANSIENT on 2
    of 3); every other run sits at 0.8 from the 20th reading. BIO_acc 0.5 throughout."""
    out = []
    for n, st in enumerate(STEPS):
        v = min(0.8, 0.04 * (n + 1))
        if arm == "FH" and k < 2 and n >= 40:
            v = 0.7
        out.append(json.dumps({"step": st, "skill_lik": {"K-PROBE": v}, "fact_acc": {"K-PROBE": 0.5}}) + "\n")
    return "".join(out)


def bpb_text(arm, k):
    out = []
    for ck, stp in (("ckpt_00007497.pt", 7497), ("final_00007630.pt", 7630)):
        for s in ("CHAT", "PROSE"):
            v = BPB[s][arm][k] + (0.5 if ck.startswith("ckpt") else 0.0)
            out.append(json.dumps({"ckpt": ck, "step": stp, "set": s, "split": "all", "bpb": v}) + "\n")
    return "".join(out)


def build(base):
    """data root, configs, K0-g's line, runs/ with k0cap_s200 (test_k1read's scenario A: computes CALIBRATED) and the
    nine K1 runs, the queue log, K1 notes' FIXED line for E3."""
    w = Wd.make_world(pools())
    dr = T.data_root(base, 2518, w=w)
    man_arm = {}
    for arm in ("FH", "F0", "FL"):
        c = Wd.FactCfg(arm=arm)
        man_arm[arm] = {"arm": arm, "cfg": vars(c), "layout": Wd.layout(c)}
        if arm != "F0":
            pl = Wd.plan(w, c)
            man_arm[arm]["plan_sha256"] = K.sha256_bytes(pl["bio"].tobytes() + pl["qa_ent"].tobytes()
                                                         + pl["qa_attr"].tobytes())
    G.add_k1(dr, 2518, man_arm["FH"], man_arm["F0"])
    for sub in ("fact_bio", "fact_qa"):
        os.makedirs(os.path.join(dr, "FL", sub))
    json.dump(man_arm["FL"], open(os.path.join(dr, "FL", "fact_bio", "manifest.json"), "w"))
    np.arange(1, 2519, dtype=np.uint16).tofile(os.path.join(dr, "FL", "fact_bio", "fact_bio-00000.bin"))
    shutil.copy(os.path.join(dr, "FH", "fact_qa", "fact_qa-00000.jsonl"), os.path.join(dr, "FL", "fact_qa"))
    ev = os.path.join(dr, "evals")
    mp = os.path.join(ev, "manifest.json")
    man = json.load(open(mp))
    for name, (n, sh) in write_items(ev).items():
        man["sets"][name] = {"n": n, "sha256": sh}
    man["sets"]["fb_probe"]["n"], man["sets"]["fb_probe_cap"]["n"] = 147_456, 73_728
    json.dump(man, open(mp, "w"))
    sets = man["sets"]
    json.dump(check_json(sets), open(os.path.join(dr, "check.json"), "w"))
    sha = {k: v["sha256"] for k, v in sets.items()}
    rows = os.path.join(base, "rows")
    os.makedirs(rows)
    f = lambda n: os.path.join(rows, n)                                                   # noqa: E731
    fb = {}
    for arm in ("FH", "FL", "F0"):
        fb_rows(f(f"fb_{arm}"), w, sha["fb_probe"], WS["final"], arm, False)
        fb[arm] = open(f(f"fb_{arm}")).read()
    for arm in ("FH", "F0"):
        fb_rows(f(f"late_{arm}"), w, sha["fb_probe"], WS["late"], arm, True)
    G.fb_names(f("names_final"), w, sha["fb_probe"], WS["final"])
    G.fb_names(f("names_late"), w, sha["fb_probe"], WS["late"])
    tail = conflict_text(w, sha["conflict"], WS["final"]) + "".join(
        row(f"dev.{i}", "K-DEV", "R", False, sha["k_dev"], WS["final"]) for i in range(2048))
    cap = {"rows": f("cap_final"), "late_rows": f("cap_late"), "names": {T.CE_A: f("cap_names")},
           "late_names": {T.CE_A: f("cap_late_names")}}
    isha = {k: sha[k] for k in ("fb_probe", "fb_probe_cap")}
    T.write_rows(cap["rows"], w, isha, T.WSHA["final"])
    T.write_rows(cap["late_rows"], w, isha, T.WSHA["late"])
    T.write_names(cap["names"][T.CE_A], w, isha, T.WSHA["final"], T.CE_A)
    T.write_names(cap["late_names"][T.CE_A], w, isha, T.WSHA["late"], T.CE_A)
    conf, k0g = T.configs(base)
    pb = {"every": KC.CKPT, "files": [{"file": f"{KC.ROOTREL}/data/k/evals/k_probe.jsonl", "sha256": "a" * 64}]}
    for n in R.K1_RUNS:
        with open(os.path.join(conf, f"{n}.yaml"), "w") as fh:
            fh.write(KC.text(n, 4.0, pb, "K1, test"))
    runs = T.run_dir(base, cap, [7344, 7497], T.CE_A, None, os.path.join(conf, "k0cap_s200.yaml"))
    q = []
    for n, (arm, s) in R.K1_RUNS.items():
        k = R.SEEDS.index(s)
        with open(f(f"final_{n}"), "w") as fh:
            fh.write(skill_text(arm, k, sha, WS["final"]) + fb[arm] + tail)
        late = f("late_FH") if arm == "FH" else f("late_F0")
        d = G.k1_run(runs, n, os.path.join(conf, f"{n}.yaml"),
                     {"final": f(f"final_{n}"), "late": late, "names": f("names_final"), "late_names": f("names_late")})
        open(os.path.join(d, "k_probe.jsonl"), "w").write(curve(arm, k))
        open(os.path.join(d, "k_splits.jsonl"), "w").write(json.dumps(
            {"set": "K-EVAL-ID", "id": "R.b0.i0", "qi": 0, "item_sha256": sha["k_eval_id"],
             "weights_sha256": WS["final"]}) + "\n")
        open(os.path.join(d, "bpb.jsonl"), "w").write(bpb_text(arm, k))
        h = 1 + len(q) // 2
        q += [f"2026-12-10 {h:02d}:00:00 train {n}.yaml --require-committed\n",
              f"2026-12-10 {h:02d}:19:30 done {n} rc 0\n"]
    open(os.path.join(runs, "queue_k.txt"), "w").write("".join(q))
    notes = os.path.join(base, "K1notes.txt")
    open(notes, "w").write(f"FIXED\n  E3 results.json sha256 {K.sha256_file(R.E3_RESULTS)}\n")
    return {"base": base, "data": dr, "runs": runs, "conf": conf, "k0g": k0g, "notes": notes, "world": w,
            "sha": sha}


def fb_rows(path, w, isha, ws, arm, late):
    G.fb_rows(path, w, isha, ws, (lambda b, p: 10) if (late and arm == "FH") else (lambda b, p: CE_FB[arm][b]),
              fb_right(arm, late))


def k0line(rd, r=0.60):
    return G.k0cap(rd, r, strata=K0_STRATA, late=K0_LATE, tail_fact_share=1.0, P_used=K0_P)


def frames_stub(krows, items, lex):
    """This tree's items carry no turns: frames and a_splits are test_k1splits'; here each records, in its own
    shape, how many rows and items it read."""
    return {"K-EVAL-ID": {"R": {"matched": {"n": len(krows), "lik": None, "gen": None},
                                "crossed": {"n": len(items), "lik": None, "gen": None}}}}


def frames_lex(krows, items, lex):
    """frames_stub inside k1, refusing any lex but the pools' own."""
    if type(lex) is not PL.Lex:
        raise TypeError(f"frames given {type(lex).__name__}, not the pools' Lex")
    return frames_stub(krows, items, lex)


def a_stub(krows, items, lex):
    return {"K-EVAL-ID": {"A1H_context": {"in": {"n": sum(o["fam"] == "A" for o in krows), "lik": None}}}}


def join_stub(rows, krows, items):
    """split_join's shape over this tree's one split row a run (its items carry no turns)."""
    return {"n_items": len(items), "n_split_rows": len(rows), "n_final_greedy_differs": 0, "n_final_wrong_differs": 0}


def wrong_stub(rows, items, lex, krows):
    return {"final": {}, "earlier": {}}


def p_stub(rows, items):
    return {"K-EVAL-ID": {"4": {"n": len(rows), "marker": None, "n_final": 0}}}


def earlier_stub(rows):
    return {"K-EVAL-ID": {"P": {"n": len(rows), "lik": None, "ce_c": None}}}


def splits_of():
    """split_reports' record of a run on this tree, the readers stubbed."""
    n = 3072 + 1536 + N_OOD
    return {"frames": frames_stub([0] * n, [0] * n, None), "a_splits": a_stub([{"fam": "A"}] * (512 + 256 + N_OOD_A),
                                                                              [], None),
            "join": join_stub([0], None, [0] * n), "wrong_picks": wrong_stub(*[None] * 4),
            "p_by_distance": p_stub([0], None), "earlier": earlier_stub([0])}


@pytest.fixture(scope="module")
def kx(tmp_path_factory):
    base = str(tmp_path_factory.mktemp("k1k1"))
    mp = pytest.MonkeyPatch()
    b = build(base)
    mp.setattr(KC, "CONF", b["conf"])
    mp.setattr(KC, "READINGS", b["k0g"])
    mp.setattr(R, "K1_NOTES", b["notes"])
    mp.setattr(R.A, "frames", frames_lex)
    mp.setattr(R.A, "a_splits", a_stub)
    mp.setattr(R.A, "split_join", join_stub)
    mp.setattr(R.A, "wrong_picks", wrong_stub)
    mp.setattr(R.A, "p_by_distance", p_stub)
    mp.setattr(R.A, "earlier", earlier_stub)
    yield b
    mp.undo()


def k1(runs, data, rd, out, capsys=None):
    rc = R.main(["k1", runs, "--data", data, "--readings", str(rd), "--out", str(out)])
    return rc, (capsys.readouterr() if capsys else None)


@pytest.fixture(scope="module")
def red(kx, tmp_path_factory):
    """The reading: the K0-cap line on file says PARTIAL at 0.60 while runs/k0cap_s200 would compute CALIBRATED."""
    t = tmp_path_factory.mktemp("red")
    rd = t / "readings.jsonl"
    k0 = k0line(rd)
    rc = R.main(["k1", kx["runs"], "--data", kx["data"], "--readings", str(rd), "--out", str(t / "out")])
    lines = [json.loads(x) for x in open(rd)]
    return {"rc": rc, "rd": rd, "out": t / "out", "lines": lines, "k0": k0,
            "rec": lines[-1] if lines[-1]["reading"] == "K1" else None}


def test_k1_reading_by_hand(kx, red):
    assert red["rc"] == 0 and [x["reading"] for x in red["lines"]] == ["K0-cap", "K1"]
    r = red["rec"]
    assert (r["seeds"], r["g"], r["states"]) == ([201, 202, 203], 4.0, {n: "SCORED" for n in R.K1_RUNS})
    m = r["manip"]
    assert (m["R_cap"], m["k0cap_label"], m["term"]) == (0.60, "PARTIAL", "relative 0.6 x R_cap")
    assert m["thr"] == pytest.approx(0.36) and (r["k0cap_inputs"], r["k0cap_time"]) == ("9" * 64, red["k0"]["time"])
    assert (r["rows_touched"], m["P_used"]) == ({"FH": 2518, "FL": 2518}, {"FH": P2518, "FL": P2518})
    for s in ("201", "202", "203"):
        x = m["seeds"][s]
        assert x["x_FH"] == pytest.approx((sum(S["FH"]) - sum(S["F0"])) / P2518)
        assert x["x_FL"] == pytest.approx((S["FL"][0] - S["F0"][0]) / P2518)
        assert (x["F0_bio_acc"], x["floor_pass"], x["loaded_FH"], x["loaded_FL"]) == (0.0, True, True, True)
    assert m["LOADED_FH"] and m["LOADED_FL"] and m["floor_failed"] == []
    assert r["verdict_raw"] == {"S_ID": "LOWER", "S_ID_S": "LOWER"} and r["verdict"] == "CROWD-OUT"
    f0_late = (15_500 + 46_500) * 3
    for s in ("201", "202", "203"):
        for pos, st in zip(R.LATE_POS, (7344, 7497)):
            x = m["seeds"][s]["late"][pos]
            assert x["steps"] == {"F0": st, "FH": st, "FL": st} and (x["labels"], x["reason"]) == ([], {})
            assert (x["floor_FH"], x["floor_FL"]) == (pytest.approx(f0_late), pytest.approx(15_500 * 3))
            assert (x["x_FH"], x["x_FL"]) == (pytest.approx((62_000 * 6 - f0_late) / P2518), pytest.approx(0.0))
            assert x["loaded_if_read_here"] == {"FH": False, "FL": False}
    k = r["kr"]["S_ID"]["FH-F0"]
    assert k["dbar"] == pytest.approx(-26 / 512) and k["df"] == 4 and k["ce_c"]["dbar"] == pytest.approx(1.9 * 26 / 512)
    assert r["kr"]["S_ID_S"]["FH-F0"]["dbar"] == pytest.approx(-40 / 3 / 256)
    assert r["k1x_trigger"] is True and r["gap_B"] == pytest.approx(31 / 512)
    assert r["monotone"]["monotone"] is True and r["monotone"]["FL_loaded"] is True
    assert r["verdict_note"] == R.FINAL_CKPT
    assert r["labels"][:2] == ["K0-cap PARTIAL", "LOADED(FH) term: relative 0.6 x R_cap"]
    assert "GENERAL-LANGUAGE COST (F(CHAT))" in r["labels"] and "GENERAL-LANGUAGE COST (F(PROSE))" not in r["labels"]
    assert [x for x in r["labels"] if x.startswith("TRANSIENT")] == ["TRANSIENT(FH)"]
    assert not [x for x in r["labels"] if x.startswith("DEVIATION")]
    assert len(r["holm"]["k1n_126_family"]["p"]) == 12 and len(r["holm"]["spec_479_all"]["p"]) == 28
    assert r["e3_sha256"] == K.sha256_file(R.E3_RESULTS) and len(r["inputs"]) == 64
    assert "readings/K0-cap" in r["input_files"] and "e3/results.json" in r["input_files"]


def test_k1_reports_by_hand(kx, red):
    r, w = red["rec"], kx["world"]
    fa = r["fact"]["fact"]
    v = fa["FH 201"]
    assert (v["S_low"], v["S_mid"]) == (pytest.approx(S["FH"][0]), pytest.approx(S["FH"][1]))
    assert (v["latent_low"], v["names_low"], v["names_mid"]) == (pytest.approx(S["FH"][0]), pytest.approx(NAMES["low"]),
                                                                 pytest.approx(NAMES["mid"]))
    assert v["bio_acc"] == pytest.approx(86_016 / 98_304)
    hi = [e for _, b, e in G.fb_blocks(w) if b == "high"][0]
    ht = int(np.sum(np.asarray(w.qa_train)[hi]))
    assert v["qa_train"] == 1.0 and v["qa_held"] == pytest.approx((4096 - ht) * 6 / (12_288 + (4096 - ht) * 6))
    assert v["histogram_bits"] == F.histogram_bits(w, "FH") and fa["F0 202"]["histogram_bits"] is None
    assert fa["FL 203"]["histogram_bits"]["strata"].keys() == {"low"}
    assert (v["drawn"]["min"], v["drawn"]["n_deviations"], fa["FL 201"]["drawn"]["min"]) == (100, 0, 100)
    assert fa["F0 201"]["drawn"] is None
    per = v["acc_strata"]
    assert (per["low"]["bio_acc"], per["low"]["qa_train_acc"], per["low"]["qa_held_acc"]) == (0.75, 1.0, 0.0)
    assert (per["mid"]["bio_acc"], per["mid"]["qa_train_acc"], per["mid"]["qa_held_acc"]) == (1.0, 1.0, 1.0)
    assert (per["low"]["n_bio"], per["mid"]["n_bio"]) == (4096 * 12, 4096 * 12)
    d = r["fact"]["dilution"]
    assert d["201"]["final"] == {"low": pytest.approx(51), "mid": pytest.approx(30)}
    assert d["201"]["late"]["7344"] == {"low": pytest.approx(6), "mid": pytest.approx(6)}
    assert d["201"]["tail_fact_share"] == 0.5
    k0_lm = (15_500 * 54 + 46_500 * 42, 15_500 * 60 + 46_500 * 48)
    assert d["K0-cap"] == {"final": {"low": 54, "mid": 42}, "late": {"7344": {"low": 60, "mid": 48},
                                                                     "7497": {"low": 54, "mid": 42}},
                           "totals": {"final": {"bits_low_mid": k0_lm[0], "bits_per_param_low_mid": k0_lm[0] / K0_P,
                                                "R_cap": 0.60},
                                      "7344": {"bits_low_mid": k0_lm[1], "bits_per_param_low_mid": k0_lm[1] / K0_P,
                                               "R_cap": 0.70},
                                      "7497": {"bits_low_mid": k0_lm[0], "bits_per_param_low_mid": k0_lm[0] / K0_P,
                                               "R_cap": 0.60}},
                           "tail_fact_share": 1.0}
    fh_lm = sum(S["FH"])
    t = d["201"]["totals"]
    assert t["final"] == {"bits_low_mid": pytest.approx(fh_lm), "bits_per_param_low_mid": pytest.approx(fh_lm / P2518)}
    assert set(t) == {"final", "7344", "7497"} and t["7344"] == t["7497"] == {
        "bits_low_mid": pytest.approx(62_000 * 6), "bits_per_param_low_mid": pytest.approx(62_000 * 6 / P2518)}
    c = r["conflict"]["FH 201"]
    assert c["final"]["all"] == {"n": 512, "follow": 0.5, "memory": 0.25, "other": 0.25}
    assert c["final"]["known"] == {"n": 256, "follow": 0.5, "memory": 0.5, "other": 0.0}
    assert c["final"]["unknown"] == {"n": 256, "follow": 0.5, "memory": 0.0, "other": 0.5}
    assert c["late_step"] == 7344 and c["late"]["known"] == {"n": 256, "follow": 0.5, "memory": 0.0, "other": 0.5}
    assert c["final"]["consistent"] == {"n": 512, "acc": 0.5}
    assert r["conflict"]["F0 201"]["final"]["known"]["n"] == 0
    lt = r["fact"]["late"]["FH 202"]
    assert {s: (x["steps_past_region"], x["bio_acc"]) for s, x in lt["late"].items()} == {
        "7344": (-146, 0.25), "7497": (7, 0.25)}
    assert (lt["final_steps_past_region"], lt["tail_fact_share"], lt["late_label"]) == (140, 0.5, None)
    assert "floor_pass_if_read_here" not in lt["late"]["7344"]
    l0 = r["fact"]["late"]["F0 203"]["late"]
    assert {s: (x["bio_acc"], x["floor_pass_if_read_here"]) for s, x in l0.items()} == {"7344": (0.0, True),
                                                                                       "7497": (0.0, True)}
    kp = r["fact"]["k_probe"]["FH 201"]
    assert kp["bio_last5_past_region"] == 2 and [s for s, _ in kp["bio_last5"]] == STEPS[-5:]
    assert kp["half_final_step"] == {"skill_lik": STEPS[8], "fact_bio_acc": STEPS[0]}
    assert kp["course"]["final"] == pytest.approx(0.7)
    assert kp["bio_final"] == 0.5
    assert kp["skill_curve"] == [[st, pytest.approx(min(0.8, 0.04 * (n + 1)) if n < 40 else 0.7)]
                                 for n, st in enumerate(STEPS)]
    assert kp["fact_curve"] == [[st, 0.5] for st in STEPS]
    assert r["fact"]["k_probe"]["F0 202"]["skill_curve"][-1] == [7630, pytest.approx(0.8)]
    assert r["bpb"]["runs"]["FH 202"] == {"CHAT": 1.163, "PROSE": 1.382}
    lc = r["bpb"]["cost"]
    sd = ub(7) * 0.002421576463370409 * (1.150 + 1.156 + 1.150) / 3
    assert (lc["F(CHAT)"]["worse"], lc["F(PROSE)"]["worse"]) == (True, False)
    assert lc["F(CHAT)"]["sd_ref"] == pytest.approx(sd, rel=1e-6) and lc["F(CHAT)"]["dbar"] == pytest.approx(0.025 / 3)
    fr = r["ceilings"]["K-EVAL-ID"]
    assert (fr["R"]["ceiling"], fr["R"]["ceiling_from"], fr["F"]["F-TURNK"]) == (0.5, "gate", 0.67)
    assert fr["R"]["runs"]["FH 201"]["lik"] == pytest.approx(379 / 512) and fr["R"]["runs"]["FH 201"]["chance"] == 0.125
    assert fr["F"]["marks"] == R.F_MARKS and set(fr["F"]["runs"]["F0 201"]["by_kref"]) == {"alias", "ellipsis"}
    assert fr["B"]["runs"]["FH 203"]["B_groups"]["n"] == 8
    assert r["ceilings"]["K-EVAL-S"]["U"]["ceiling_from"] == "ta"
    o = r["ood"]["FH 201"]["VALH"]["F"]
    assert (o["lik"], o["rule"], o["rule_value"], o["mark"], o["mark_value"]) == (pytest.approx(21 / 42), "O2", 0.6,
                                                                                    "SURFa", 0.9)
    assert r["hours"]["runs"]["k1_fh_s201"] == {"hours": pytest.approx(0.325), "train_lines": 1}
    assert r["splits"] == {n: splits_of() for n in R.K1_RUNS}


def test_k1_outputs_and_no_physics_wording(red):
    """results.json is the line on file; tables.txt under the relative term holds no "1 bit/param"."""
    on_file = json.loads(json.dumps(red["rec"], sort_keys=True))
    assert json.load(open(red["out"] / "results.json")) == on_file
    tab = (red["out"] / "tables.txt").read_text()
    assert tab.startswith("K1 reading") and "VERDICT CROWD-OUT (" + R.FINAL_CKPT + ")" in tab
    assert "1 bit/param" not in tab and "of R_cap" in tab
    assert "K-PROBE curves FH 201: skill LIK 153 0.0400, 306 0.0800, " in tab and "; fact BIO_acc 153 0.5000, " in tab
    assert ("bits on low and mid K0-cap: final 2790000 bits, 0.6975 bits/param (R_cap 0.6000), 7344 3162000 bits, "
            "0.7905 bits/param (R_cap 0.7000)") in tab
    assert "Holm k1n_126_family (K1 notes" in tab and "Holm spec_479_all (SPEC 10" in tab
    assert re.search(r"\nlate F0 203: step 7344 S \d+ BIO_acc 0\.0000 past region -146 floor pass True, step 7497 S \d+ "
                     r"BIO_acc 0\.0000 past region 7 floor pass True; ", tab)
    assert re.search(r"\nlate FH 201: step 7344 ", tab) and not re.search(r"\nlate F[HL] [^\n]*floor pass", tab)
    assert ("\n  seed 202 late later (deciding nothing, E11): steps FH 7497 FL 7497 F0 7497; x_FH 0.0474 (F0 floor "
            "186000) loaded_if_read_here False; x_FL 0.0000 (F0 floor 46500) loaded_if_read_here False\n") in tab
    assert "half-final step skill LIK 1377, fact BIO_acc 153; course " in tab
    assert R.K1X_FLOOR not in tab
    note = {"sentence": R.K1X_FLOOR, "FH_loaded": {"201": True, "202": False, "203": True}}
    tab = R.render(json.loads(json.dumps({**red["rec"], "k1x_floor_note": note})))
    assert ("K1-X trigger True, gap(B) 0.0605\n  K1-X trigger read under F0-NOT-AT-FLOOR: FH's LOADED status rests on "
            "a failed floor; a person decides; FH LOADED per seed: 201 True, 202 False, 203 True\n") in tab


def test_k1_rerun_appends_nothing(kx, red, tmp_path, capsys):
    before = red["rd"].read_text()
    rc, out = k1(kx["runs"], kx["data"], red["rd"], tmp_path / "o2", capsys)
    assert rc == 0 and "already on file (same inputs)" in out.out and red["rd"].read_text() == before
    assert (tmp_path / "o2").is_dir() and sorted(os.listdir(tmp_path / "o2")) == ["results.json", "tables.txt"]
    for x in ("results.json", "tables.txt"):
        assert (tmp_path / "o2" / x).read_bytes() == (red["out"] / x).read_bytes()


def test_k1_labels_a_short_draw_and_moved_late_steps(kx, tmp_path):
    """k1_fh_s201's last log record has drawn 100 bio docs (its sampled entities fall short of E: E29 (a)'s
    DEVIATION), and its late pair is 7344 and 7630 (off the grid, E34; 7630 the final's step, R7): the K1 line
    carries the three labels, and no other run's."""
    def edit(d):
        recs = [json.loads(x) for x in open(os.path.join(d, "log.jsonl"))]
        recs[-1]["drawn_fact_bio"] = 100 * 16
        os.remove(os.path.join(d, "log.jsonl"))
        open(os.path.join(d, "log.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in recs))
        for x in ("k_eval", "k_names"):
            src = os.path.realpath(os.path.join(d, f"{x}_ckpt_00007497.jsonl"))
            os.remove(os.path.join(d, f"{x}_ckpt_00007497.jsonl"))
            os.symlink(src, os.path.join(d, f"{x}_ckpt_00007630.jsonl"))
    runs = runs_variant(kx, str(tmp_path), "k1_fh_s201", edit)
    rd = tmp_path / "readings.jsonl"
    k0line(rd)
    rc, _ = k1(runs, kx["data"], rd, tmp_path / "out")
    assert rc == 0
    r = [json.loads(x) for x in open(rd)][-1]
    n = r["fact"]["fact"]["FH 201"]["drawn"]["n_deviations"]
    assert n > 0 and r["fact"]["fact"]["FH 202"]["drawn"]["n_deviations"] == 0
    assert [x for x in r["labels"] if x.startswith(("k1_", R.DEVIATION))] == [
        f"{R.DEVIATION}: k1_fh_s201, {n} sampled entities drawn fewer than E times",
        f"k1_fh_s201: {F.OFF_GRID}", f"k1_fh_s201: {F.FINAL_WEIGHTS}"]
    assert set(r["fact"]["late"]["FH 201"]["late"]) == {"7344", "7630"}
    assert [x for x in r["labels"] if R.LATE_DIFFER in x] == [
        f"seed 201 later late step: {R.LATE_DIFFER} (arm FH 7630, F0 7497)"]
    la = r["manip"]["seeds"]["201"]["late"]["later"]
    assert la["steps"] == {"F0": 7497, "FH": 7630, "FL": 7497} and la["labels"] == [
        f"{R.LATE_DIFFER} (arm FH 7630, F0 7497)"]
    tab = (tmp_path / "out" / "tables.txt").read_text()
    assert "\n  seed 201 late later (deciding nothing, E11): steps FH 7630 FL 7497 F0 7497; " in tab
    assert f"loaded_if_read_here False; {R.LATE_DIFFER} (arm FH 7630, F0 7497)\n" in tab


def runs_variant(kx, base, name, edit):
    """A runs dir linking every run of kx's but NAME, whose dir links each file of kx's and then is edited."""
    new = os.path.join(base, "runs")
    os.makedirs(new)
    for e in os.listdir(kx["runs"]):
        if e != name:
            os.symlink(os.path.join(kx["runs"], e), os.path.join(new, e))
    if name:
        os.makedirs(os.path.join(new, name))
        for e in os.listdir(os.path.join(kx["runs"], name)):
            os.symlink(os.path.realpath(os.path.join(kx["runs"], name, e)), os.path.join(new, name, e))
        edit(os.path.join(new, name))
    return new


def data_variant(kx, base, check=None):
    d = os.path.join(base, "planck", "data", "k")
    os.makedirs(d)
    for e in os.listdir(kx["data"]):
        if e != "check.json":
            os.symlink(os.path.join(kx["data"], e), os.path.join(d, e))
    os.symlink(os.path.join(os.path.dirname(kx["data"]), "shards"), os.path.join(os.path.dirname(d), "shards"))
    c = json.load(open(os.path.join(kx["data"], "check.json")))
    json.dump(check(c) if check else c, open(os.path.join(d, "check.json"), "w"))
    return d


def refused(kx, tmp_path, capsys, match, runs=None, data=None, k0=True):
    rd = tmp_path / "readings.jsonl"
    if k0:
        k0line(rd)
    before = rd.read_text() if rd.exists() else None
    rc, out = k1(runs or kx["runs"], data or kx["data"], rd, tmp_path / "out", capsys)
    assert rc == 2 and re.search(match, out.err), out.err
    assert (rd.read_text() if rd.exists() else None) == before and not (tmp_path / "out").exists()


def test_refused_without_a_k0cap_line(kx, tmp_path, capsys):
    refused(kx, tmp_path, capsys, r"0 K0-cap lines on file, not 1", k0=False)


def test_refused_until_all_nine_are_scored_or_diverged(kx, tmp_path, capsys):
    """R2: a GAP run is never read as DIVERGED; a run with no SCORED or DIVERGED, or missing, is refused too."""
    def gap(d):
        os.remove(os.path.join(d, "SCORED"))
        open(os.path.join(d, "GAP"), "w").close()
    refused(kx, tmp_path / "a", capsys, r"k1_fl_s203: GAP \(a second crash\)",
            runs=runs_variant(kx, str(tmp_path / "a"), "k1_fl_s203", gap))
    refused(kx, tmp_path / "b", capsys, r"k1_fh_s202: neither SCORED nor DIVERGED",
            runs=runs_variant(kx, str(tmp_path / "b"), "k1_fh_s202", lambda d: os.remove(os.path.join(d, "SCORED"))))
    runs = runs_variant(kx, str(tmp_path / "c"), None, None)
    os.remove(os.path.join(runs, "k1_f0_s202"))
    refused(kx, tmp_path / "c", capsys, r"k1_f0_s202: missing from", runs=runs)


def test_refused_on_another_config_seed(kx, tmp_path, capsys, monkeypatch):
    conf = tmp_path / "conf"
    shutil.copytree(kx["conf"], conf)
    p = conf / "k1_fh_s203.yaml"
    p.write_text(p.read_text().replace("seed: 203", "seed: 201"))
    monkeypatch.setattr(KC, "CONF", str(conf))
    refused(kx, tmp_path, capsys, r"k1_fh_s203: seed 201, not 203")


def test_refused_on_another_check_code_or_eval_files(kx, tmp_path, capsys):
    """R10: a check.json written by other gate code is refused before any OOD column is read; one read on other
    eval files too."""
    def code(c):
        c["code_sha256"]["cues.py"] = "0" * 64
        return c

    def evals(c):
        c["evals_sha256"]["k_eval_s.jsonl"] = "0" * 64
        return c
    refused(kx, tmp_path / "a", capsys, r"check.json was written by other gate code than this checkout's .*\(R10\)",
            data=data_variant(kx, str(tmp_path / "a"), code))
    refused(kx, tmp_path / "b", capsys, r"check.json's eval files \(evals_sha256\) are not the manifest's",
            data=data_variant(kx, str(tmp_path / "b"), evals))


def test_refused_on_another_e3_results(kx, tmp_path, capsys, monkeypatch):
    """E3's results.json must carry the sha256 the FIXED log records; a notes file with none, or two, is refused."""
    n = tmp_path / "notes.txt"
    n.write_text("FIXED\n  E3 results.json sha256 " + "0" * 64 + "\n")
    monkeypatch.setattr(R, "K1_NOTES", str(n))
    refused(kx, tmp_path / "a", capsys, r"E3's results.json sha256 [0-9a-f]{64} is not the one the FIXED log records "
                                         r"\(0{64}\)")
    n.write_text("FIXED\n")
    refused(kx, tmp_path / "b", capsys, r"K1 notes' FIXED log records 0 lines")


def test_refused_on_counts(kx, tmp_path, capsys):
    """A final file one K-EVAL-S row short, and a names file one row short (each on the first run read)."""
    def short_eval(d):
        p = os.path.join(d, "k_eval.jsonl")
        src = os.path.realpath(p)
        os.remove(p)
        with open(src) as a, open(p, "w") as b:
            for n, line in enumerate(a):
                if n != 3_100:
                    b.write(line)

    def short_names(d):
        p = os.path.join(d, "k_names_ckpt_00007497.jsonl")
        lines = open(os.path.realpath(p)).readlines()
        os.remove(p)
        open(p, "w").write("".join(lines[1:]))
    refused(kx, tmp_path / "a", capsys, r"k1_f0_s201/k_eval.jsonl: rows per item file .*'k_eval_s': 1535.*not the "
                                         r"manifest's", runs=runs_variant(kx, str(tmp_path / "a"), "k1_f0_s201",
                                                                          short_eval))
    refused(kx, tmp_path / "b", capsys, r"8191 name rows in k_names_ckpt_00007497.jsonl, not 8192",
            runs=runs_variant(kx, str(tmp_path / "b"), "k1_f0_s201", short_names))


def test_refused_on_other_inputs(kx, red, tmp_path, capsys):
    """A K1 line on file read on other inputs: refused, nothing appended."""
    rd = tmp_path / "readings.jsonl"
    rd.write_text("".join(json.dumps({**x, "inputs": "0" * 64} if x["reading"] == "K1" else x) + "\n"
                          for x in red["lines"]))
    before = rd.read_text()
    rc, out = k1(kx["runs"], kx["data"], rd, tmp_path / "out", capsys)
    assert rc == 2 and "K1 of k1_{f0,fl,fh}_s{201,202,203} read twice on different inputs: a person decides" in out.err
    assert rd.read_text() == before


def test_k1_reads_every_runs_splits(kx, red, tmp_path, monkeypatch):
    """WP9: every run gets split_reports on its final skill rows and its own k_splits.jsonl, which is in the inputs
    digest (k1_fh_s202's changed: other inputs). split_reports itself is test_k1splits' (this tree's items carry no
    turns)."""
    seen = []
    stub = {"join": {"n_items": 7, "n_split_rows": 9, "n_final_greedy_differs": 0, "n_final_wrong_differs": 0},
            "wrong_picks": {}, "frames": {}, "a_splits": {}, "p_by_distance": {}, "earlier": {}}

    def fake(path, krows, items, lex, wsha, shas, where):
        seen.append((os.path.basename(os.path.dirname(path)), os.path.basename(path), where, wsha, len(krows),
                     {o["set"] for o in krows}, len(items), shas.get("K-EVAL-S"), min(lex.attr)))
        return stub
    monkeypatch.setattr(R, "split_reports", fake)

    def edit(d):
        os.remove(os.path.join(d, "k_splits.jsonl"))
        open(os.path.join(d, "k_splits.jsonl"), "w").write("{}\n")
    runs = runs_variant(kx, str(tmp_path), "k1_fh_s202", edit)
    rd = tmp_path / "readings.jsonl"
    k0line(rd)
    rc, _ = k1(runs, kx["data"], rd, tmp_path / "out")
    r = json.loads(rd.read_text().splitlines()[-1])
    assert rc == 0 and r["reading"] == "K1" and r["inputs"] != red["rec"]["inputs"]
    n_ood = sum(n for _, _, n in ood_cells())
    assert sorted(seen) == sorted((n, "k_splits.jsonl", n, WS["final"], 3072 + 1536 + n_ood,
                                   {"K-EVAL-ID", "K-EVAL-S"} | {f"OOD-{c}" for c in Sk.OOD}, 3072 + 1536 + n_ood,
                                   kx["sha"]["k_eval_s"], min(set(pools()["A"].tolist()) | set(pools()["AH"].tolist())))
                                  for n in R.K1_RUNS)
    assert r["splits"] == {n: stub for n in R.K1_RUNS}
    assert [n for n in R.K1_RUNS if f"run/{n}/k_splits.jsonl" not in r["input_files"]] == []
    tab = (tmp_path / "out" / "tables.txt").read_text()
    assert "splits k1_fh_s202: 7 items, 9 question rows; 0 final split rows" in tab


def test_k1_refuses_a_run_without_splits(kx, tmp_path, capsys):
    """R16: a SCORED K1 run without k_splits.jsonl was scored by other code: refused by its name, nothing appended."""
    runs = runs_variant(kx, str(tmp_path), "k1_fl_s202", lambda d: os.remove(os.path.join(d, "k_splits.jsonl")))
    rd = tmp_path / "readings.jsonl"
    k0line(rd)
    before = rd.read_text()
    rc, out = k1(runs, kx["data"], rd, tmp_path / "out", capsys)
    assert rc == 2 and "k1read k1 refused: ValueError: k1_fl_s202: SCORED without k_splits.jsonl: " in out.err
    assert "(R16)" in out.err and rd.read_text() == before


def test_k1_reads_a_diverged_run_without_splits(kx, tmp_path, capsys):
    """R16 refuses only a SCORED run without k_splits.jsonl: a DIVERGED run is never scored, so it has none and is
    read. R12: F0 seed 202 diverged leaves both arms' late x None there, the reason named in tables.txt."""
    def diverge(d):
        os.remove(os.path.join(d, "SCORED"))
        os.remove(os.path.join(d, "k_splits.jsonl"))
        open(os.path.join(d, "DIVERGED"), "w").close()
    runs = runs_variant(kx, str(tmp_path), "k1_f0_s202", diverge)
    rd = tmp_path / "readings.jsonl"
    k0line(rd)
    rc, out = k1(runs, kx["data"], rd, tmp_path / "out", capsys)
    assert rc == 0, out.err
    r = json.loads(rd.read_text().splitlines()[-1])
    assert r["reading"] == "K1" and r["verdict"] == "NOT-LOADED" and r["manip"]["seeds"]["202"]["late"]["later"]["reason"] == {
        "FH": "F0 seed 202 DIVERGED", "FL": "F0 seed 202 DIVERGED"}
    tab = (tmp_path / "out" / "tables.txt").read_text()
    for pos, st in (("earlier", 7344), ("later", 7497)):
        assert (f"\n  seed 202 late {pos} (deciding nothing, E11): steps FH {st} FL {st} F0 None; x_FH None (F0 floor "
                "None) loaded_if_read_here None (F0 seed 202 DIVERGED); x_FL None (F0 floor None) loaded_if_read_here "
                "None (F0 seed 202 DIVERGED)\n") in tab


def test_k1_names_the_run_of_a_short_probe_curve(kx, tmp_path, capsys):
    """A K-PROBE file of 4 checkpoints: course's refusal names the run."""
    def edit(d):
        lines = open(os.path.join(d, "k_probe.jsonl")).read().splitlines(True)[:4]
        os.remove(os.path.join(d, "k_probe.jsonl"))
        open(os.path.join(d, "k_probe.jsonl"), "w").write("".join(lines))
    runs = runs_variant(kx, str(tmp_path), "k1_f0_s203", edit)
    rd = tmp_path / "readings.jsonl"
    k0line(rd)
    rc, out = k1(runs, kx["data"], rd, tmp_path / "out", capsys)
    assert rc == 2 and ("k1read k1 refused: ValueError: k1_f0_s203: time course needs at least 5 checkpoints, got 4"
                        in out.err)


def raised(fn, *a) -> str:
    try:
        fn(*a)
    except Exception as e:                          # the refusal's text, so another error fails the test's assert
        return f"{type(e).__name__}: {e}"
    return "not refused"


def test_drawn_ents_per_arm():
    """E29 counts the probe entities inside the arm's trained strata: FL low, FH low and mid."""
    ents = {0, K.N_LOW - 1, K.N_LOW, K.N_HIGH - 1, K.N_HIGH, K.N_CAP - 1}
    assert R.drawn_ents("FL", ents) == [0, K.N_LOW - 1]
    assert R.drawn_ents("FH", ents) == [0, K.N_LOW - 1, K.N_LOW, K.N_HIGH - 1]


def test_probe_report_by_hand(tmp_path):
    """Skill 0, 0.25 and then 0.5 five times: final 0.5, half 0.25 reached at step 200 exactly. BIO_acc i / 8 at step
    100 (i + 1): final (the mean of the last 5) 0.5, half reached at step 300 (R15, labelled by its curve). BIO_acc's
    last 5 are steps 300 to 700; with the FB region ending at step 600, one of them (700) lies past it."""
    p = tmp_path / "k_probe.jsonl"
    sk = [0.0, 0.25, 0.5, 0.5, 0.5, 0.5, 0.5]
    p.write_text("".join(json.dumps({"step": 100 * (i + 1), "skill_lik": {"K-PROBE": v}, "fact_acc": {"K-PROBE":
                                                                                                     i / 8}}) + "\n"
                         for i, v in enumerate(sk)))
    r = R.probe_report(str(p), 600)
    assert (r["half_final_step"], r["course"]["final"]) == ({"skill_lik": 200, "fact_bio_acc": 300}, 0.5)
    assert r["skill"] == [(100 * (i + 1), v) for i, v in enumerate(sk)]
    assert r["fact"] == [(100 * (i + 1), i / 8) for i in range(7)]
    assert [s for s, _ in r["bio_last5"]] == [300, 400, 500, 600, 700] and r["bio_last5_past_region"] == 1
    assert r["bio_final"] == pytest.approx(sum(range(2, 7)) / 8 / 5)


def test_bpb_final_lines(tmp_path):
    """The final checkpoint's split "all" CHAT and PROSE lines; another split's final line and a rolling
    checkpoint's are beside them, never read; two final "all" lines of a set, or none, are refused."""
    p = tmp_path / "bpb.jsonl"
    def line(ck, s, v, sp="all"):
        return json.dumps({"ckpt": ck, "set": s, "split": sp, "bpb": v}) + "\n"
    base = line("ckpt_00007497.pt", "CHAT", 9.0) + line("final_00007630.pt", "CHAT", 1.1) + line(
        "final_00007630.pt", "PROSE", 1.3) + line("final_00007630.pt", "CHAT", 7.0, "assistant")
    p.write_text(base)
    try:
        got = R.bpb_final(str(p), "k1_fh_s201")
    except ValueError as e:
        pytest.fail(f"bpb_final refused a file it must read: {e}")
    assert got == {"CHAT": 1.1, "PROSE": 1.3}
    p.write_text(base + line("final_00007630.pt", "PROSE", 1.4))
    assert raised(R.bpb_final, str(p), "k1_fh_s201") == "ValueError: k1_fh_s201: bpb.jsonl holds two final PROSE lines"
    p.write_text(line("final_00007630.pt", "CHAT", 1.1))
    assert raised(R.bpb_final, str(p), "k1_fh_s201") == (
        "ValueError: k1_fh_s201: bpb.jsonl has no final CHAT and PROSE lines")


def test_queue_hours_from_the_first_train_line(tmp_path):
    """A crash resume puts a second train line in the queue log: hours run from the first to the done line."""
    (tmp_path / "queue_k.txt").write_text(
        "2026-12-10 01:00:00 train k1_fh_s201.yaml --require-committed\n"
        "2026-12-10 01:10:00 train k1_fh_s201.yaml --require-committed --resume\n"
        "2026-12-10 01:40:00 done k1_fh_s201 rc 0\n")
    h = R.queue_hours(str(tmp_path))
    assert h["runs"] == {"k1_fh_s201": {"hours": pytest.approx(40 / 60), "train_lines": 2}}


def test_scan_refuses_rows_without_weights(tmp_path):
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "manifest.json").write_text(json.dumps({"sets": {"k_dev": {"sha256": "d" * 64}}}))
    p = tmp_path / "k_eval.jsonl"
    p.write_text("".join(json.dumps({"id": f"dev.{i}", "set": "K-DEV", "fam": "R", "item_sha256": "d" * 64}) + "\n"
                         for i in range(2)))
    assert raised(R.scan, str(p), {"k_dev": 2}, str(tmp_path), "k1_f0_s201") == (
        "ValueError: k1_f0_s201: rows of one checkpoint carry 1 weights_sha256 values")


def test_fb_side_name_row_refusals(tmp_path):
    """fb_side's name rows: 8,192 rows of FB-PROBE on its item file and the checkpoint's weights; a set or a weights
    sha other than those is refused before any join."""
    def names(**kw):
        p = tmp_path / "k_names.jsonl"
        p.write_text("".join(json.dumps({"id": f"FB-PROBE.name.{e}", "set": "FB-PROBE", "ent": e,
                                         "item_sha256": "a" * 64, "weights_sha256": "f" * 64, **kw}) + "\n"
                             for e in range(8192)))
        return str(p)
    call = lambda p: R.fb_side([], p, {}, None, "k1_fh_s201", "f" * 64, "a" * 64)          # noqa: E731
    assert raised(call, names(set="FB-PROBE-CAP")) == (
        "ValueError: k1_fh_s201: name rows and value rows were scored on different item files")
    assert raised(call, names(item_sha256="b" * 64)) == (
        "ValueError: k1_fh_s201: name rows and value rows were scored on different item files")
    assert raised(call, names(weights_sha256="e" * 64)) == (
        "ValueError: k1_fh_s201: rows of one checkpoint carry 2 weights_sha256 values (names)")
    assert raised(call, names()) == "ValueError: k1_fh_s201: 0 FB-PROBE BIO rows, not 98304"


def test_conflict_key_without_bio_rows():
    class W:
        values = {(1, 2): 5}
    rows = [{"fam": "conflict", "ent": 1, "attr": 2, "greedy": 6, "gold": 6}]
    assert R.conflict_rates(rows, {(1, 2): True}, W(), "k1_fh_s201")["known"] == {"n": 1, "follow": 1.0, "memory": 0.0,
                                                                                  "other": 0.0}
    assert raised(R.conflict_rates, rows, {(1, 3): True}, W(), "k1_fh_s201") == (
        "ValueError: k1_fh_s201: CONFLICT key (1, 2) has no FB-PROBE BIO rows")
