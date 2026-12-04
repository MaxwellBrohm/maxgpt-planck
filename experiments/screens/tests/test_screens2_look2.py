"""SCREENS2 registry additions of 2026-10-19 (screens2_reg.py, screens2_lib.py, screens2.py; SCREENS2.txt B2, B4 (5),
B7, SEQUENTIAL RULE, LOOK-2 ENVIRONMENT, ARM REPLAYS; S019 and S020 notes). No model.
  contrasts   B7's family of 19 in registry order, each arm and reference as the notes pair them; the 12-contrast
              SIA pool; the reported (no rule) contrasts outside the family.
  look 2      seeds 106-110 refused by check2 without a look-1 extension on record (screens2_reg.LOOK2_FILE); with
              one, exactly the extending contrasts' arms and references get them; replays only of the targets
              (base2_s101, each extending arm and each non-base2 reference); the look-2 plan runs the replays first,
              then seed-major with each seed's references before its arms.
  forms       s019_ac is S004's arm and s020_raw S007's, key for key (name, out_dir, seed and LRs aside); S019's two
              arms and S020's three share one engine setting (refused otherwise).
  prereg      the generated text reads the SEQUENTIAL RULE and the 19-contrast family, not the draft's "final at k 5".
"""
import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import screens2_lib as L2  # noqa: E402
import screens2_reg as R  # noqa: E402
import screens_lib as L  # noqa: E402
from test_screens2 import ARMS, P, runs, scratch, variant  # noqa: E402,F401

PICKS = {f"{s}.{a}": 1.0 for s, a in ARMS}
PICKS["S019.acd"] = 2.0


def write_look2(tmp_path, monkeypatch, extends, picks=PICKS, engine2=None):
    p = tmp_path / "look2_extends.json"
    p.write_text(json.dumps({"extends": extends, "picks": picks, "engine2": engine2 or dict(L2.ENGINE2),
                             "entry": "LOOK 1 READING (test)"}))
    monkeypatch.setattr(R, "LOOK2_FILE", str(p))
    return p


def test_family_and_pool():
    assert list(R.CONTRASTS) == ["S009", "S010", "S011", "S012", "S013 dwa", "S013 hc4", "S014", "S015", "S016",
                                 "S017", "S018 D1", "S018 D2", "S018 D3", "S019 E1", "S019 E2", "S020 V1", "S020 V2",
                                 "S020 V3", "S021 H1"]
    assert R.SIA_POOL == ["S011", "S012", "S013 dwa", "S013 hc4", "S014", "S017", "S018 D2", "S019 E1", "S019 E2",
                          "S020 V1", "S020 V2", "S020 V3"]
    assert R.CONTRASTS["S019 E1"][:2] == ("S019.acd", "S019.ac") and R.CONTRASTS["S020 V2"][:2] == ("S020.kv", "S020.raw")
    assert R.CONTRASTS["S018 D2"][:2] == ("S018.smear7", "S018.base7") and set(R.REPORTED).isdisjoint(R.CONTRASTS)
    assert R.runs_of("S013 hc4", PICKS, L2.ENGINE2, 103) == ("s013_hc4_g1_s103", "base2v8_s103")
    assert R.runs_of("S019 E1", PICKS, L2.ENGINE2, 101) == ("s019_acd_g2_s101", "s019_ac_g1_s101")


def test_seed_106_refused_without_a_recorded_extension(scratch, monkeypatch):
    tmp_path, s2 = scratch
    monkeypatch.setattr(R, "LOOK2_FILE", str(tmp_path / "none.json"))
    s2.main(["build"])
    for src in ("s019_acd_g1_s1", "base2_s101"):
        msg = variant(tmp_path, src, lambda t: re.sub(r"_s1(01)?\n", "_s106\n", t).replace("seed: 101", "seed: 106")
                      .replace("seed: 1\n", "seed: 106\n"))
        assert "seed 106" in msg and "look-2" in msg, msg


def test_look2_runs_replays_and_plan(scratch, monkeypatch):
    tmp_path, s2 = scratch
    s2.main(["build"])
    assert s2.main(["seeds", "--pick", *[f"{k}={g}" for k, g in PICKS.items()]]) == 0
    write_look2(tmp_path, monkeypatch, ["S019 E1", "S013 hc4"])
    assert s2.main(["look2"]) == 0
    got = runs(tmp_path, "screens2_look2")
    reps = ["base2_s101_rp1", "s019_acd_g2_s101_rp1", "s019_ac_g1_s101_rp1", "s013_hc4_g1_s101_rp1", "base2v8_s101_rp1"]
    seeds = [x for s in R.SEEDS_L2 for x in (f"s019_ac_g1_s{s}", f"base2v8_s{s}", f"s019_acd_g2_s{s}",
                                            f"s013_hc4_g1_s{s}")]
    assert got == reps + seeds
    txt = open(tmp_path / "plans2" / "screens2_look2.txt").read()
    assert "wait_mark SCREENS2 SCREENS2 SEEDS DONE" in txt and txt.rstrip().endswith("mark SCREENS2 LOOK2 DONE")
    assert all(L2.check2(p, P) == [] for p in L2.all_configs2())
    f, g = (L.flat(L.resolve(L2.find2(n)[0])) for n in ("s019_ac_g1_s101_rp1", "s019_ac_g1_s101"))
    assert {k for k in set(f) | set(g) if f.get(k) != g.get(k)} == {"name", "out_dir"}
    assert f["out_dir"].endswith("runs/SCREENS2/s019_ac_g1_s101_rp1")
    for bad in ("base2_s106", "s011_mult_g1_s106", "s019_acd_g1_s106"):      # E1 needs no base2; S011 did not extend
        m = L2.NAME2_RE.match(bad)
        assert not R.allowed_seed(bad, int(m["seed"]), R.load_look2()), bad
    for bad in ("s011_mult_g1_s101_rp1", "base2_s102_rp1"):
        assert not R.allowed_seed(bad, 101 if "s101" in bad else 102, R.load_look2()), bad
    assert R.allowed_seed("s019_ac_g1_s106_rr1", 106, R.load_look2())           # a reference reruns
    assert not R.allowed_seed("s019_acd_g2_s106_rr1", 106, R.load_look2())      # an arm never does


def test_replay_anchors_in_the_record(scratch, monkeypatch):
    """REPLAY ANCHOR (critique round 6, MEDIUM-1): the extension record's replay_anchors (analyze2's look 1 writes them)
    move a run's replays to its lowest scored look-1 seed; the plan replays the anchor, check2 allows that replay at
    its seed and refuses the s101 one, and an anchor that is not the same run at a look-1 seed is refused."""
    tmp_path, s2 = scratch
    s2.main(["build"])
    assert s2.main(["seeds", "--pick", *[f"{k}={g}" for k, g in PICKS.items()]]) == 0
    p = write_look2(tmp_path, monkeypatch, ["S019 E1", "S013 hc4"])
    d = {**json.loads(p.read_text()),
         "replay_anchors": {"base2_s101": "base2_s102", "s019_acd_g2_s101": "s019_acd_g2_s103"}}
    p.write_text(json.dumps(d))
    lk = R.load_look2()
    assert R.allowed_seed("base2_s102_rp1", 102, lk) and R.allowed_seed("s019_acd_g2_s103_rp1", 103, lk)
    assert not R.allowed_seed("base2_s101_rp1", 101, lk) and not R.allowed_seed("s019_acd_g2_s101_rp1", 101, lk)
    assert s2.main(["look2"]) == 0
    assert runs(tmp_path, "screens2_look2")[:5] == ["base2_s102_rp1", "s019_acd_g2_s103_rp1", "s019_ac_g1_s101_rp1",
                                                    "s013_hc4_g1_s101_rp1", "base2v8_s101_rp1"]
    assert all(L2.check2(x, P) == [] for x in L2.all_configs2())
    f = L.flat(L.resolve(L2.find2("base2_s102_rp1")[0]))
    assert f["seed"] == 102 and f["out_dir"].endswith("runs/SCREENS2/base2_s102_rp1")
    # critique round 8, LOW-3: a replay is never an anchor
    for bad in ({"base2_s101": "base2_s106"}, {"base2_s101": "base2v8_s102"}, {"base2_s102": "base2_s103"},
                {"base2_s101": "base2_s102_rp1"}):
        p.write_text(json.dumps({**d, "replay_anchors": bad}))
        with pytest.raises(ValueError, match="REPLAY ANCHOR"):
            R.load_look2()

def test_look2_needs_a_recorded_extension(scratch, monkeypatch):
    tmp_path, s2 = scratch
    write_look2(tmp_path, monkeypatch, [])
    with pytest.raises(SystemExit, match="no extending contrast"):
        s2.main(["look2"])
    p = write_look2(tmp_path, monkeypatch, ["S019 replication"])
    with pytest.raises(ValueError, match="not batch 2 family"):
        R.load_look2(str(p))


EXPD = L.EXPD      # the real experiments/ (the scratch fixture patches L.EXPD)


@pytest.mark.parametrize("arm,batch1", [("s020_raw_g1_s1", "S007_smeared_key/configs/s007_smear_g1_s1.yaml"),
                                        ("s019_ac_g1_s1", "S004_canon/configs/s004_canonac_g1_s1.yaml")])
def test_rerun_forms_equal_batch1_arms(scratch, arm, batch1):
    tmp_path, s2 = scratch
    s2.main(["build"])
    a = L.flat(L.resolve(L2.find2(arm)[0]))
    b = L.flat(L.resolve(os.path.join(EXPD, batch1)))
    mt = L2.NAME2_RE.match(arm)
    eng = L2.engine2(mt["sid"].upper(), mt["arm"])   # 2026-11-29: S019 runs at v8 (ENGINE2), batch 1's S004 at 16
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diff <= {"name", "out_dir", "seed"} | set(L.LRK) | set(eng) and all(a[k] == v for k, v in eng.items())
    assert {k for k in a if k.startswith("model.")} == {k for k in b if k.startswith("model.")}


def test_one_setting_per_group(scratch, monkeypatch):
    tmp_path, s2 = scratch
    s2.main(["build"])
    monkeypatch.setitem(L2.ENGINE2, "S019.acd", "v4")   # 2026-11-29: both S019 arms are at v8 (ENGINE2), so v4 splits
    assert "not at one engine setting" in " ".join(L2.check2(L2.find2("s019_ac_g1_s1")[0], P))
    monkeypatch.setitem(L2.ENGINE2, "S019.acd", "v8")
    monkeypatch.setitem(L2.ENGINE2, "S020.kv", "v8")
    assert "not at one engine setting" in " ".join(L2.check2(L2.find2("s020_post_g1_s1")[0], P))


def test_arm_without_code_gets_no_config(scratch, monkeypatch, capsys):
    tmp_path, s2 = scratch
    real = L2.has_code
    monkeypatch.setattr(L2, "has_code", lambda sid, a: sid != "S020" and real(sid, a))
    s2.main(["build"])
    assert not any("s020_" in r for r in runs(tmp_path, "screens2_select"))
    assert "no config for S020.raw" in capsys.readouterr().out


def test_prereg_reads_the_sequential_rule(scratch):
    tmp_path, s2 = scratch
    assert s2.main(["build"]) == 0
    for sid in [None, *L2.SCREENS2]:
        txt = open(os.path.join(L2.config_dir2(sid), "prereg.yaml")).read()
        assert "SEQUENTIAL RULE" in txt and "19 contrasts" in txt and "c1" in txt and "seeds 106..110" in txt
        assert "final at k 5" not in txt and "13 contrasts" not in txt and "S017 is SIA" in txt
