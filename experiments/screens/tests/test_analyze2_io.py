"""SCREENS2 analyzer I/O (analyze2.py) on a synthetic runs tree (bpb.jsonl files only; no model).
  picks       C3 through batch 1's c3_pick for every arm with code; --picks refuses an undecided arm
  replay      B1's REPLAY GATE before anything: base2 beyond the replay bar prints no arm verdict
  look 1      every contrast at seeds 101-105; SIA family contrasts wait for the complete pool; the pooled check runs
              once over the family's contributing contrasts (never a reported-only one, never seeds 106-110);
              --pool-record reads a closed pool's outcome; the extension record leaves "entry" empty
  look 2      a contrast is read only with its replays inside the bar and one fingerprint per pair (a reference rerun
              _rr<n> at the arm's fingerprint is used); a look-2 INCONCLUSIVE is final; Holm over the 19 once all
              are final; an RC-12 file anywhere refuses
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze as AN  # noqa: E402
import analyze2 as Z  # noqa: E402
import screens2_lib as L2  # noqa: E402
import screens2_reg as R  # noqa: E402
import screens_lib as L  # noqa: E402

E3 = json.load(open(os.path.join(L.E3D, "results.json")))
P3 = json.load(open(os.path.join(L.E3D, "results_part3.json")))
BASE = {"CHAT": 1.15, "PROSE": 1.38, "cccc": 1.2, "gutenberg": 1.5, "wikimedia": 1.4}
G = {f"{s}.{a}": 1.0 for s in L2.ORDER2 for a in L2.SCREENS2[s]["arms"] if L2.has_code(s, a)}
JIT = [0.0002, -0.0001, 0.0001, -0.0002, 0.0, 0.0001, -0.0001, 0.0002, -0.0002, 0.0]


def put(runs, name, shift=0.0, i=0, fp=None):
    d = os.path.join(runs, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "bpb.jsonl"), "w") as f:
        for k, v in BASE.items():
            f.write(json.dumps({"ckpt": "final_00007630", "split": "all", "set": k,
                                "bpb": v * (1 + shift + JIT[i % 10])}) + "\n")
    if fp:
        with open(os.path.join(d, "fingerprint.json"), "w") as f:
            f.write(json.dumps({"commit": fp, "code_list_sha256": "x"}))


def tree(tmp_path, shifts=None, seeds=(101, 102, 103, 104, 105), skip=(), fp="c1"):
    runs, runs1 = str(tmp_path / "SCREENS2"), str(tmp_path / "SCREENS")
    for i, s in enumerate(seeds):
        put(runs1, f"base_s{s}", 0.0, i)
        names = {"base2", "base2v8"} | {R.run_name(k, G, s).rsplit("_s", 1)[0] for k in G}
        for n in names:
            run = f"{n}_s{s}"
            if run not in skip:
                put(runs, run, (shifts or {}).get(n, 0.0), i + (0 if n.startswith("base2") else 3), fp)
    return runs, runs1


def test_picks_and_refusal(tmp_path):
    runs = str(tmp_path / "SCREENS2")
    for k in G:
        sid, a = k.split(".")
        for j, g in enumerate((0.5, 1.0, 2.0)):
            put(runs, f"{sid.lower()}_{a}_g{L.num(g)}_s1", [0.01, 0.0, 0.01][j])
    pk = Z.picks(runs)
    assert set(pk) == set(G) and all(v["decided"] and v["pick"] == 1.0 for v in pk.values())
    pk["S011.mult"]["decided"] = False
    with pytest.raises(AN.Refused):
        Z.decided(pk)


def test_replay_gate_withholds_every_verdict(tmp_path):
    runs, runs1 = tree(tmp_path, {"base2": 0.01})
    out = Z.look1(runs, runs1, G, E3, P3)
    assert out["flag"] and out["contrasts"] == {}


def test_look1_reads_pool_once_and_waits(tmp_path):
    runs, runs1 = tree(tmp_path, {"s010_relu2_g1": 0.006, "s011_mult_g1": -0.006}, skip=("s020_post_g1_s105",))
    out = Z.look1(runs, runs1, G, E3, P3)
    assert out["contrasts"]["S010"]["verdict"] == "REJECT" and "S011" not in out["contrasts"]
    assert out["waiting"]["S011"].startswith("SIA family") and out["waiting"]["S020 V1"] == "look 1 not complete"
    assert "pooled_sia_check" not in out
    runs, runs1 = tree(tmp_path / "b", {"s010_relu2_g1": 0.006, "s011_mult_g1": -0.006})
    out = Z.look1(runs, runs1, G, E3, P3)
    pc = out["pooled_sia_check"]
    assert pc["bound"]["contrasts"] == sorted(R.SIA_POOL) and pc["bound"]["df"] == 48
    assert out["contrasts"]["S011"]["verdict"] == "NOMINATE" and out["contrasts"]["S019 replication"]["family"] is False
    rec = {"outcome": {"CHAT": {"ok": False, "sd_rel": 0.004, "df_eff": 24}, "PROSE": {"ok": True, "sd_rel": 0.0,
                                                                                     "df_eff": 24}}}
    out2 = Z.look1(runs, runs1, G, E3, P3, rec)
    assert out2["pooled_sia_check"]["from_record"] and "noise check failed (pooled SIA)" in out2["contrasts"]["S011"]["labels"]
    assert "noise check failed (pooled SIA)" not in out2["contrasts"]["S019 replication"]["labels"]


def test_extension_record_and_look2(tmp_path):
    split = [-0.01, -0.01, -0.01, -0.01, 0.005]
    runs, runs1 = tree(tmp_path)
    for i, s in enumerate((101, 102, 103, 104, 105)):            # S010: INCONCLUSIVE at look 1 (one seed across)
        put(runs, f"s010_relu2_g1_s{s}", split[i], i + 3, "c1")
    out = Z.look1(runs, runs1, G, E3, P3)
    assert out["extends"] == ["S010"] and out["contrasts"]["S010"]["extends"]
    p = tmp_path / "look2.json"
    assert Z.main(["look1", "--runs", runs, "--runs1", runs1, "--picks", str(write_picks(tmp_path)),
                   "--look2-out", str(p), "--out", str(tmp_path / "l1.json")]) == 0
    assert json.load(open(p))["entry"] == "" and json.load(open(p))["extends"] == ["S010"]
    rec = json.load(open(tmp_path / "l1.json"))
    assert Z.look2(runs, rec, E3, P3)["unread"]["S010"]["why"].startswith("replay missing")
    for r in ("base2_s101", "s010_relu2_g1_s101"):
        put(runs, f"{r}_rp1", -0.01 if r.startswith("s010") else 0.0, 3 if r.startswith("s010") else 0, "c2")
    for i, s in enumerate(R.SEEDS_L2):
        put(runs, f"base2_s{s}", 0.0, i + 5, "c1")
        put(runs, f"s010_relu2_g1_s{s}", -0.008, i + 8, "c2")             # the arm at another fingerprint
    o = Z.look2(runs, rec, E3, P3)
    assert o["unread"]["S010"]["seeds_across_fingerprints"] == list(R.SEEDS_L2)
    for i, s in enumerate(R.SEEDS_L2):
        put(runs, f"base2_s{s}_rr1", 0.0, i + 5, "c2")
    o = Z.look2(runs, rec, E3, P3)
    c = o["contrasts"]["S010"]
    assert c["look"] == 2 and c["final"] and c["pairs"][106] == ("s010_relu2_g1_s106", "base2_s106_rr1")
    assert c["verdict"] == "NOMINATE" and c["readings"]["CHAT"]["need"] == 9 and c["seeds"] == list(range(101, 111))
    assert "holm" in o and o["holm"]["S010"]["note"] == Z.A2.HOLM_LOOK2 and not o["holm"]["S010"]["holds"]


def write_picks(tmp_path):
    p = tmp_path / "picks.json"
    p.write_text(json.dumps({k: {"decided": True, "pick": g} for k, g in G.items()}))
    return p


def test_rc12_refuses(tmp_path):
    runs, runs1 = tree(tmp_path)
    open(os.path.join(runs, "s011_mult_g1_s103", "rc12_eval.jsonl"), "w").close()
    with pytest.raises(AN.Refused):
        Z.look1(runs, runs1, G, E3, P3)
