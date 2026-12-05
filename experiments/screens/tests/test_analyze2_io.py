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
        names = {"base2", "base2v8", "base2m8"} | {R.run_name(k, G, s).rsplit("_s", 1)[0] for k in G}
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
    assert R.REPORTED["S020 replication"] == ("S020.raw", "BASE", "SIA")              # round 2, M1's reported row
    assert out["contrasts"]["S020 replication"]["family"] is False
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


def gap_run(runs, name, fp=None):
    """A GAP run (DEVIATION 1 (3)): its directory holds GAP and no final bpb."""
    d = os.path.join(runs, name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "GAP"), "w").close()
    if fp:
        with open(os.path.join(d, "fingerprint.json"), "w") as f:
            f.write(json.dumps({"commit": fp, "code_list_sha256": "x"}))


def test_gap_seed_is_read_without_it(tmp_path):
    """Critique round 5, finding 1: a GAP ends its seed (B9 as C9, E2's policy: the stage decides without it), so a GAP
    on a SIA family arm run or on base2 neither withholds the family nor leaves contrasts unread; k1 is 4. A run that
    is only missing (no GAP) still waits."""
    runs, runs1 = tree(tmp_path, {"s011_mult_g1": -0.006}, skip=("s011_mult_g1_s103",))
    out = Z.look1(runs, runs1, G, E3, P3)
    assert out["waiting"]["S011"] == "look 1 not complete" and "pooled_sia_check" not in out
    gap_run(runs, "s011_mult_g1_s103", "c1")
    out = Z.look1(runs, runs1, G, E3, P3)
    s11 = out["contrasts"]["S011"]
    assert "S011" not in out["waiting"] and s11["seeds"] == [101, 102, 104, 105] and s11["gap_seeds"] == [103]
    assert "pooled_sia_check" in out and not [c for c in R.SIA_POOL if c not in out["contrasts"]]
    assert abs(s11["readings"]["CHAT"]["c"] - Z.A2.Q.bounds(7, 4, 10)["c1"]) < 1e-12     # spends at 4/10
    runs, runs1 = tree(tmp_path / "b", skip=("base2_s104",))
    gap_run(runs, "base2_s104", "c1")
    out = Z.look1(runs, runs1, G, E3, P3)
    assert out["contrasts"]["S010"]["seeds"] == [101, 102, 103, 105] and out["contrasts"]["S010"]["gap_seeds"] == [104]
    assert not [c for c in R.CONTRASTS if c in out["waiting"]]


def ext_tree(tmp_path, arm_fp="c2", rep_fp="c2"):
    """S010 INCONCLUSIVE at look 1 (one seed across), its look-2 runs and replays at the given fingerprints."""
    split = [-0.01, -0.01, -0.01, -0.01, 0.005]
    runs, runs1 = tree(tmp_path)
    for i, s in enumerate((101, 102, 103, 104, 105)):
        put(runs, f"s010_relu2_g1_s{s}", split[i], i + 3, "c1")
    rec = Z.look1(runs, runs1, G, E3, P3)
    assert rec["extends"] == ["S010"]
    for r in ("base2_s101", "s010_relu2_g1_s101"):
        put(runs, f"{r}_rp1", -0.01 if r.startswith("s010") else 0.0, 3 if r.startswith("s010") else 0, rep_fp)
    for i, s in enumerate(R.SEEDS_L2):
        put(runs, f"base2_s{s}", 0.0, i + 5, arm_fp)
        put(runs, f"s010_relu2_g1_s{s}", -0.008, i + 8, arm_fp)
    return runs, rec


def test_look2_gap_seed_is_read_without_it(tmp_path):
    runs, rec = ext_tree(tmp_path)
    gap_run(runs, "s010_relu2_g1_s107", "c2")
    c = Z.look2(runs, rec, E3, P3)["contrasts"]["S010"]
    assert c["gap_seeds"] == [107] and c["seeds"] == [101, 102, 103, 104, 105, 106, 108, 109, 110]
    assert c["readings"]["CHAT"]["need"] == 8 and c["final"]


def test_every_replay_is_read(tmp_path):
    """Critique round 5, finding 2: an earlier replay outside B1's bar is a FLAG that a later replay inside it does not
    clear; only a dated entry does (replay_resolved). Every replay is listed."""
    runs, rec = ext_tree(tmp_path, arm_fp="c3")
    sd = E3["replay"]["F(CHAT)"]["sigma_rep_rel"]
    put(runs, "base2_s101_rp1", 8 * sd, 0, "c2")                     # outside the bar, at the first fingerprint
    put(runs, "base2_s101_rp2", 0.0, 0, "c3")
    put(runs, "s010_relu2_g1_s101_rp2", -0.01, 3, "c3")
    o = Z.look2(runs, rec, E3, P3)
    u = o["unread"]["S010"]
    assert u["why"].startswith("replay") and "S010" not in o["contrasts"]
    assert [n["replay"] for n in u["replays"] if isinstance(n, dict) and n.get("run") == "base2_s101"] == [
        "base2_s101_rp1", "base2_s101_rp2"]
    assert [n["flag"] for n in u["replays"] if isinstance(n, dict) and n.get("replay") == "base2_s101_rp1"]
    o = Z.look2(runs, {**rec, "replay_resolved": {"base2_s101_rp1": "A DATED ENTRY"}}, E3, P3)
    assert o["contrasts"]["S010"]["verdict"] and "S010" not in o["unread"]


def test_a_replay_at_each_look2_fingerprint(tmp_path):
    runs, rec = ext_tree(tmp_path, arm_fp="c3", rep_fp="c2")     # look-2 runs at c3, replays only at c2
    u = Z.look2(runs, rec, E3, P3)["unread"]["S010"]
    assert any(isinstance(n, dict) and n.get("fingerprints") for n in u["replays"])
    for r in ("base2_s101", "s010_relu2_g1_s101"):
        put(runs, f"{r}_rp2", -0.01 if r.startswith("s010") else 0.0, 3 if r.startswith("s010") else 0, "c3")
    assert "S010" in Z.look2(runs, rec, E3, P3)["contrasts"]


def test_arm_and_reference_replays_are_each_needed(tmp_path):
    """ARM REPLAYS (round 3, N5) in the analyzer: base2_s101, the arm's s101 and a non-base2 reference's s101 (S012's
    base2v8) each need their own replay; any one missing leaves the contrast unread."""
    runs, _ = tree(tmp_path)
    rec = {"picks": G, "engine2": dict(L2.ENGINE2)}
    a, r = R.runs_of("S012", G, L2.ENGINE2, 101)
    assert r == "base2v8_s101"
    for name in ("base2_s101", a, r):
        put(runs, f"{name}_rp1", 0.0, 0 if name.startswith("base2") else 3, "c1")
    assert Z.replays_ok(runs, "S012", rec, E3)[0] is True
    for gone in (a, r):
        os.rename(os.path.join(runs, f"{gone}_rp1"), os.path.join(runs, f"x{gone}"))
        ok, notes = Z.replays_ok(runs, "S012", rec, E3)
        assert ok is False and f"{gone}: no scored replay (LOOK-2 ENVIRONMENT / ARM REPLAYS)" in notes
        os.rename(os.path.join(runs, f"x{gone}"), os.path.join(runs, f"{gone}_rp1"))


def test_look2_holds_the_pooled_outcome_and_holm_waits_for_19(tmp_path):
    """POOLED SIA CHECK ACROSS LOOKS: the outcome decided once on look 1 holds at look 2 (a failed CHAT pool re-reads a
    SIA contrast at the pooled SD, df_eff). Holm waits for every one of the 19 to be final (critique round 5, 3)."""
    runs, _ = tree(tmp_path, {"s011_mult_g1": -0.006}, seeds=(101, 102, 103, 104, 105, 106, 107, 108, 109, 110))
    put(runs, "base2_s101_rp1", 0.0, 0, "c1")
    put(runs, "s011_mult_g1_s101_rp1", -0.006, 3, "c1")
    fail = {"CHAT": {"ok": False, "sd_rel": 0.004, "df_eff": 24}, "PROSE": {"ok": True, "sd_rel": 0.0, "df_eff": 24}}
    rec = {"picks": G, "engine2": dict(L2.ENGINE2), "extends": ["S011"], "waiting": {},
           "contrasts": {"S011": {"seeds": [101, 102, 103, 104, 105]}}, "pooled_sia_check": {"outcome": fail}}
    o = Z.look2(runs, rec, E3, P3)
    c = o["contrasts"]["S011"]
    assert Z.A2.POOLED in c["labels"] and c["readings"]["CHAT"]["sd_rel"] == 0.004 and c["readings"]["CHAT"]["df"] == 24
    assert "holm" not in o and len(o["holm_withheld"]["not_final"]) == 18


def write_picks(tmp_path):
    p = tmp_path / "picks.json"
    p.write_text(json.dumps({k: {"decided": True, "pick": g} for k, g in G.items()}))
    return p


def test_rc12_refuses(tmp_path):
    runs, runs1 = tree(tmp_path)
    open(os.path.join(runs, "s011_mult_g1_s103", "rc12_eval.jsonl"), "w").close()
    with pytest.raises(AN.Refused):
        Z.look1(runs, runs1, G, E3, P3)


def test_a_closed_pool_record_is_read_and_never_reopened(tmp_path, monkeypatch):
    """POOLED SIA CHECK ACROSS LOOKS: a pool closed by a dated entry (--pool-record) is read as recorded even once every
    SIA family look 1 is complete; no new pooled check runs, so a contrast finishing later never reopens it (STILL
    OWED's mutant "a contrast finishing after the pool closed reopening it"; SCREENS2.txt THE RULE'S MONTE CARLO)."""
    runs, runs1 = tree(tmp_path, {"s011_mult_g1": -0.006})
    called = []
    monkeypatch.setattr(Z.PL, "mc_bound", lambda *a, **k: called.append(1) or {})
    fail = {"CHAT": {"ok": False, "sd_rel": 0.004, "df_eff": 24}, "PROSE": {"ok": True, "sd_rel": 0.0, "df_eff": 24}}
    out = Z.look1(runs, runs1, G, E3, P3, {"outcome": fail, "entry": "a dated entry"})
    assert called == [] and out["pooled_sia_check"]["from_record"] and out["pooled_sia_check"]["outcome"] == fail
    c = out["contrasts"]["S011"]
    assert Z.A2.POOLED in c["labels"] and c["readings"]["CHAT"]["sd_rel"] == 0.004

def s010_read(runs, rec, **extra):
    """S010's look-2 reading, asserted read (not left unread) first."""
    o = Z.look2(runs, {**rec, **extra}, E3, P3)
    assert "S010" in o["contrasts"], o["unread"].get("S010")
    return o, o["contrasts"]["S010"]

def diverged_run(runs, name, fp=None, gap_too=False):
    """A run that DIVERGED (C7): DIVERGED in its directory (gap_too: GAP as well, a DIVERGED+GAP run)."""
    d = os.path.join(runs, name)
    os.makedirs(d, exist_ok=True)
    for f in ("DIVERGED",) + (("GAP",) if gap_too else ()):
        open(os.path.join(d, f), "w").close()
    if fp:
        with open(os.path.join(d, "fingerprint.json"), "w") as f:
            f.write(json.dumps({"commit": fp, "code_list_sha256": "x"}))

def test_a_replay_is_read_against_its_anchor(tmp_path):
    """REPLAY ANCHOR (critique round 6, MEDIUM-1): a GAP at base2_s101 (or a divergence at the arm's s101) moves that
    run's replays to its lowest scored look-1 seed; the look-1 record and the extension record name the anchors, look 2
    reads the replays against them, and a replay of the GAP run itself is not read. No scored look-1 seed: no anchor."""
    split = [-0.01, -0.01, -0.01, -0.01, 0.005]
    runs, runs1 = tree(tmp_path, skip=("base2_s101",))
    gap_run(runs, "base2_s101", "c1")
    for i, s in enumerate((101, 102, 103, 104, 105)):
        put(runs, f"s010_relu2_g1_s{s}", split[i], i + 3, "c1")
    rec = Z.look1(runs, runs1, G, E3, P3)
    assert rec["extends"] == ["S010"] and rec["contrasts"]["S010"]["gap_seeds"] == [101]
    assert rec["replay_anchors"] == {"base2_s101": "base2_s102", "s010_relu2_g1_s101": "s010_relu2_g1_s101"}
    p = tmp_path / "look2.json"
    assert Z.main(["look1", "--runs", runs, "--runs1", runs1, "--picks", str(write_picks(tmp_path)),
                   "--look2-out", str(p)]) == 0
    assert json.load(open(p)).get("replay_anchors") == rec["replay_anchors"]
    put(runs, "base2_s101_rp1", 0.0, 0, "c2")              # a replay of the GAP run itself: nothing to read it against
    put(runs, "s010_relu2_g1_s101_rp1", -0.01, 3, "c2")
    for i, s in enumerate(R.SEEDS_L2):
        put(runs, f"base2_s{s}", 0.0, i + 5, "c2")
        put(runs, f"s010_relu2_g1_s{s}", -0.008, i + 8, "c2")
    u = Z.look2(runs, rec, E3, P3)["unread"]["S010"]
    assert "base2_s102: no scored replay (LOOK-2 ENVIRONMENT / ARM REPLAYS)" in u["replays"]
    put(runs, "base2_s102_rp1", 0.0, 1, "c2")
    _, c = s010_read(runs, rec)
    assert [n["replay"] for n in c["replays"]] == ["base2_s102_rp1", "s010_relu2_g1_s101_rp1"] and c["final"]
    runs, runs1 = tree(tmp_path / "b")
    for i, s in enumerate((101, 102, 103, 104, 105)):
        put(runs, f"s010_relu2_g1_s{s}", split[i], i + 3, "c1")
    diverged_run(runs, "s010_relu2_g1_s101", "c1")
    rec = Z.look1(runs, runs1, G, E3, P3)
    assert rec["extends"] == ["S010"] and "UNSTABLE" in rec["contrasts"]["S010"]["labels"]
    assert rec["replay_anchors"] == {"base2_s101": "base2_s101", "s010_relu2_g1_s101": "s010_relu2_g1_s102"}
    for s in (101, 102, 103, 104, 105):
        gap_run(runs, f"s012_top_g1_s{s}")
    for r in ("base2_s101", "base2v8_s101"):                 # S012's other two runs have their replays
        put(runs, f"{r}_rp1", 0.0, 0, "c1")
    ok, notes = Z.replays_ok(runs, "S012", {"picks": G, "engine2": dict(L2.ENGINE2)}, E3)
    assert [n["replay"] for n in notes if isinstance(n, dict)] == ["base2_s101_rp1", "base2v8_s101_rp1"]
    assert not ok and ("s012_top_g1_s101: no look-1 seed of it was scored, so its replay has no anchor (REPLAY ANCHOR)"
                       in notes)

def test_look2_reference_gap_and_a_look1_gap_carried(tmp_path):
    """Critique round 6, F1 (NOT CONFIRMED, two test gaps): a GAP on a look-2 REFERENCE run ends its seed as an arm's
    does, and a contrast whose look 1 lost a seed to a GAP spends look 2 at its own k1 4 (bounds(df, 4, k2))."""
    runs, rec = ext_tree(tmp_path)
    gap_run(runs, "base2_s108", "c2")
    _, c = s010_read(runs, rec)
    assert c["gap_seeds"] == [108] and 108 not in c["seeds"] and c["readings"]["CHAT"]["need"] == 8 and c["final"]
    split = [-0.01, -0.01, -0.01, -0.01, 0.005]
    runs, runs1 = tree(tmp_path / "b", skip=("base2_s104",))
    gap_run(runs, "base2_s104", "c1")
    for i, s in enumerate((101, 102, 103, 104, 105)):
        put(runs, f"s010_relu2_g1_s{s}", split[i], i + 3, "c1")
    rec = Z.look1(runs, runs1, G, E3, P3)
    assert rec["extends"] == ["S010"] and rec["contrasts"]["S010"]["seeds"] == [101, 102, 103, 105]
    put(runs, "base2_s101_rp1", 0.0, 0, "c2")
    put(runs, "s010_relu2_g1_s101_rp1", -0.01, 3, "c2")
    for i, s in enumerate(R.SEEDS_L2):
        put(runs, f"base2_s{s}", 0.0, i + 5, "c2")
        put(runs, f"s010_relu2_g1_s{s}", -0.008, i + 8, "c2")
    _, c = s010_read(runs, rec)
    ch = c["readings"]["CHAT"]
    assert c["seeds"] == [101, 102, 103, 105, 106, 107, 108, 109, 110] and c["gap_seeds"] == [104]
    assert abs(ch["c"] - Z.A2.Q.bounds(ch["df"], 4, 9)["c2"]) < 1e-12
    assert abs(ch["c"] - Z.A2.Q.bounds(ch["df"], 5, 9)["c2"]) > 1e-4

def test_a_gap_replay_and_a_resolved_one(tmp_path):
    """Critique round 6, F2 (NOT CONFIRMED, three test gaps) and LOW-1: a GAP replay is listed and never blocks; a FLAG
    replay that a dated entry resolves is listed with that entry and counts at its fingerprint; an empty, blank or
    non-text entry resolves nothing (as check2 wants the extension record's entry filled)."""
    runs, rec = ext_tree(tmp_path, arm_fp="c3", rep_fp="c3")
    gap_run(runs, "base2_s101_rp2", "c3")
    _, c = s010_read(runs, rec)
    assert {"run": "base2_s101", "replay": "base2_s101_rp2", "gap": True} in c["replays"]
    sd = E3["replay"]["F(CHAT)"]["sigma_rep_rel"]
    put(runs, "base2_s101_rp1", 8 * sd, 0, "c3")          # outside the bar: base2's only scored replay at c3
    for bad in ({}, {"base2_s101_rp1": ""}, {"base2_s101_rp1": None}, {"base2_s101_rp1": "  "}, {"base2_s101_rp1": 1}):
        assert "S010" in Z.look2(runs, {**rec, "replay_resolved": bad}, E3, P3)["unread"], bad
    _, c = s010_read(runs, rec, replay_resolved={"base2_s101_rp1": "A DATED ENTRY"})
    note = [n for n in c["replays"] if isinstance(n, dict) and n.get("replay") == "base2_s101_rp1"]
    assert note[0].get("resolved_by") == "A DATED ENTRY" and note[0]["flag"] and note[0]["fingerprint"][0] == "c3"

def test_a_diverged_gap_run_reads_as_diverged(tmp_path):
    """Critique round 6, LOW-2: a run that DIVERGED and is also a GAP reads as diverged (+inf, C7) at both looks, as
    batch 1's analyze.final reads it; it is never dropped as a GAP seed."""
    runs, runs1 = tree(tmp_path, {"s011_mult_g1": -0.006})
    diverged_run(runs, "s011_mult_g1_s103", "c1", gap_too=True)
    s11 = Z.look1(runs, runs1, G, E3, P3)["contrasts"]["S011"]
    assert s11["gap_seeds"] == [] and 103 in s11["seeds"] and "UNSTABLE" in s11["labels"]
    runs, rec = ext_tree(tmp_path / "b")
    diverged_run(runs, "s010_relu2_g1_s107", "c2", gap_too=True)
    _, c = s010_read(runs, rec)
    assert c["gap_seeds"] == [] and 107 in c["seeds"] and "UNSTABLE" in c["labels"] and c["verdict"] != "NOMINATE"
    # critique round 7, LOW-3: a DIVERGED+GAP replay is a diverged replay, a FLAG until a dated entry resolves it (a
    # GAP replay alone is listed only)
    runs, rec = ext_tree(tmp_path / "c")
    diverged_run(runs, "base2_s101_rp2", "c2", gap_too=True)
    u = Z.look2(runs, rec, E3, P3)["unread"]["S010"]
    assert [n["gate"]["seeds"] for n in u["replays"] if isinstance(n, dict) and n.get("flag")] == [[]]
    s010_read(runs, rec, replay_resolved={"base2_s101_rp2": "A DATED ENTRY"})

def test_a_look2_nominate_is_labelled_while_holm_waits(tmp_path, monkeypatch):
    """Critique round 6, LOW-4: while Holm is withheld (a family contrast not final), a look-2 NOMINATE still carries
    B7's structural label (its p is at least 0.031), so its ledger row has it even if Holm never runs."""
    runs, rec = ext_tree(tmp_path)
    o = Z.look2(runs, rec, E3, P3)
    assert o["contrasts"]["S010"]["verdict"] == "NOMINATE" and "holm" in o and "holm_withheld" not in o
    o = Z.look2(runs, {**rec, "contrasts": {c: r for c, r in rec["contrasts"].items() if c != "S009"}}, E3, P3)
    assert "holm" not in o and o["holm_withheld"]["not_final"] == ["S009"]
    assert o["holm_withheld"]["look2_notes"] == {"S010": Z.HOLM_WITHHELD} and "at least 0.031" in Z.HOLM_WITHHELD
    # critique round 7, LOW-2: the label's whole clause, and a look-2 TIE carries no label (a NOMINATE only)
    assert Z.HOLM_WITHHELD.endswith("holds under Holm only if every other contrast is rejected first (B7)")
    for i, s in enumerate(R.SEEDS_L2):
        put(runs, f"s010_relu2_g1_s{s}", 0.0, i + 8, "c2")
    o = Z.look2(runs, {**rec, "contrasts": {c: r for c, r in rec["contrasts"].items() if c != "S009"}}, E3, P3)
    assert o["contrasts"]["S010"]["verdict"] == "TIE" and o["holm_withheld"]["look2_notes"] == {}
    # critique round 9, LOW-2: a look-2 INCONCLUSIVE carries no label (look-2 arm seeds 0.02 worse, built from runs)
    for i, s in enumerate(R.SEEDS_L2):
        put(runs, f"s010_relu2_g1_s{s}", 0.02, i + 8, "c2")
    o = Z.look2(runs, {**rec, "contrasts": {c: r for c, r in rec["contrasts"].items() if c != "S009"}}, E3, P3)
    assert o["contrasts"]["S010"]["verdict"] == "INCONCLUSIVE" and o["holm_withheld"]["look2_notes"] == {}
    # critique round 8, LOW-2: a look-2 REJECT carries no label either (C7's verdict stubbed: under this fixture's noise
    # no all-positive look-1 split is INCONCLUSIVE, so a natural look-2 REJECT of an extended contrast is not built here)
    monkeypatch.setattr(Z.A2.A, "arm_verdict", lambda r: ("REJECT", []))
    o = Z.look2(runs, {**rec, "contrasts": {c: r for c, r in rec["contrasts"].items() if c != "S009"}}, E3, P3)
    assert o["contrasts"]["S010"]["verdict"] == "REJECT" and o["holm_withheld"]["look2_notes"] == {}
