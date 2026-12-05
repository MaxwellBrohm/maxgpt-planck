"""SCREENS2's S021 tools (2026-11-21): the engine setting gate, the smoke configs, the own-BASE check and the C6 jobs.
No model trained (one tiny PaTH model for path2's readings).
  setting    S021 gets no config until ENGINE2 names it at m8 or m4 (SETTING_FIRST: its notes' ENGINE, a logged edit
             after its smoke); then build writes its g-checks at that setting (mask engine) and check2 passes them;
             check2 refuses an S021 config at any other setting; an arm with an unknown model key has no code.
  smoke      screens2.py smoke writes the arm's g 1 seed 1 config and base2<S>_s101 only in an exported tree.
  own BASE   analyze2.look1's OWN BASE CHECK: base2m8 inside B1's bar against batch 1's s005_base reads H1; outside it
             holds H1 back (a FLAG) and nothing else; at m4, or with no s005_base run, it does not apply.
  C6         diag_runner2 gives S021's arm and its own BASE the path2 job; path2 reads beta and attended distance, and
             padding in a batch moves no reading (2026-11-22).
"""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze2 as Z  # noqa: E402
import screens2_lib as L2  # noqa: E402
import screens_lib as L  # noqa: E402
from test_analyze2_io import E3, P3, G, put, tree  # noqa: E402
from test_screens2 import runs, scratch  # noqa: E402,F401

P = L.params()


@pytest.fixture
def engine(monkeypatch):
    e = dict(L2.ENGINE2)
    monkeypatch.setattr(L2, "ENGINE2", e)
    return e


def test_s021_waits_on_its_setting(scratch, engine, capsys):
    tmp_path, s2 = scratch
    assert L2.ENGINE2["S021.path"] == "m8" and L2.has_code("S021", "path")    # logged 2026-12-02 (the 5070 kit)
    engine.pop("S021.path")                                                     # the gate itself, before that edit
    assert not L2.has_code("S021", "path")
    assert s2.main(["build"]) == 0
    assert not any(r.startswith("s021") for r in runs(tmp_path, "screens2_select"))
    assert "no config for S021.path: its engine setting waits on its smoke" in capsys.readouterr().out
    engine["S021.path"] = "m8"
    assert L2.has_code("S021", "path") and s2.main(["build"]) == 0
    sel = [r for r in runs(tmp_path, "screens2_select") if r.startswith("s021")]
    assert sel == ["s021_path_g0.5_s1", "s021_path_g1_s1", "s021_path_g2_s1"]
    f = L.flat(L.resolve(L2.find2("s021_path_g1_s1")[0]))
    assert (f["model.path_attn"], f["model.mlp_hidden"], f["train.doc_attn"], f["train.micro_batch"],
            f["train.grad_accum"]) == (True, 465, "mask", 8, 2)
    assert L2.check2(L2.find2("s021_path_g1_s1")[0], P) == []
    engine["S021.path"] = "v8"
    assert not L2.has_code("S021", "path")
    assert "S021.path runs only at" in " ".join(L2.check2(L2.find2("s021_path_g1_s1")[0], P))


def test_unknown_model_key_has_no_code(monkeypatch):
    monkeypatch.setitem(L2.SCREENS2, "S099", {"dir": "S099_x", "cls": "SIA", "arms": {"x": {"model.not_a_field": 1}}})
    assert not L2.has_code("S099", "x") and L2.has_code("S011", "mult")


def test_smoke_configs_only_in_an_exported_tree(scratch, engine, monkeypatch):
    tmp_path, s2 = scratch
    (tmp_path / "checkout").mkdir()
    (tmp_path / "checkout" / ".git").write_text("gitdir: elsewhere\n")    # a worktree's .git is a file
    assert not s2.exported_tree(str(tmp_path / "checkout")) and s2.exported_tree(str(tmp_path))
    monkeypatch.setattr(s2, "exported_tree", lambda: False)
    with pytest.raises(SystemExit, match="exported tree"):
        s2.main(["smoke", "S021.path", "--setting", "m8"])
    monkeypatch.setattr(s2, "exported_tree", lambda: True)
    with pytest.raises(SystemExit, match="not a registered choice"):
        s2.main(["smoke", "S021.path", "--setting", "v8"])
    engine.pop("S021.path")                     # before the logged edit: the smoke's own configs
    assert s2.main(["smoke", "S021.path", "--setting", "m8"]) == 0
    for n in ("s021_path_g1_s1", "base2m8_s101"):
        assert L2.check2(L2.find2(n)[0], P) == []
    assert L.flat(L.resolve(L2.find2("base2m8_s101")[0]))["train.doc_attn"] == "mask"
    assert "eager smoke at m8 (never read)" in open(L2.find2("s021_path_g1_s1")[0]).read()


def test_smoke_after_the_logged_edit_runs_builds_config(scratch, engine, monkeypatch):
    """2026-12-02: once ENGINE2 logs S021.path at m8, the smoke (a kit rerun's step E) runs build's own g 1 config,
    byte for byte, and refuses a setting other than the logged one."""
    tmp_path, s2 = scratch
    assert engine["S021.path"] == "m8" and s2.main(["build"]) == 0
    built = open(L2.find2("s021_path_g1_s1")[0]).read()
    monkeypatch.setattr(s2, "exported_tree", lambda: True)
    with pytest.raises(SystemExit, match="would contradict it"):
        s2.main(["smoke", "S021.path", "--setting", "m4"])
    assert s2.main(["smoke", "S021.path", "--setting", "m8"]) == 0
    assert open(L2.find2("s021_path_g1_s1")[0]).read() == built and "B3 g-check" in built
    assert L2.check2(L2.find2("base2m8_s101")[0], P) == []


def own_tree(tmp_path, shift=0.0, s005=True):
    g = {**G, "S021.path": 1.0}
    rs, rs1 = tree(tmp_path)
    for i, s in enumerate((101, 102, 103, 104, 105)):
        put(rs, f"base2m8_s{s}", shift, i)
        put(rs, f"s021_path_g1_s{s}", 0.0, i + 3)
        if s005:
            put(rs1, f"s005_base_s{s}", 0.0, i)
    return rs, rs1, g


@pytest.mark.parametrize("shift,s005,setting,read,applies", [
    (0.0, True, "m8", True, True), (0.012, True, "m8", False, True), (0.012, False, "m8", True, False),
    (0.012, True, "m4", True, False)], ids=["inside", "outside", "no_s005", "m4"])
def test_own_base_check(tmp_path, engine, shift, s005, setting, read, applies):
    engine["S021.path"] = setting
    rs, rs1, g = own_tree(tmp_path, shift, s005)
    if setting == "m4":
        for i, s in enumerate((101, 102, 103, 104, 105)):
            put(rs, f"base2m4_s{s}", shift, i)
    out = Z.look1(rs, rs1, g, E3, P3)
    ob = out["own_base_checks"]["S021 H1"]
    assert ob["applies"] is applies and ob["flag"] is (applies and not read)
    assert ("S021 H1" in out["contrasts"]) is read
    assert ("OWN BASE CHECK" in out["waiting"].get("S021 H1", "")) is (not read)
    assert "S011" in out["contrasts"] and "S010" in out["contrasts"]          # nothing else is held back
    assert set(ob["minus_base2"]) == {101, 102, 103, 104, 105}


@pytest.mark.parametrize("lost,mark,h1_seeds,s010_seeds,bar", [
    ("base2_s103", "DIVERGED", [101, 102, 103, 104, 105], [101, 102, 104, 105], [101, 102, 103, 104, 105]),
    ("base2m8_s103", "DIVERGED", [101, 102, 104, 105], [101, 102, 103, 104, 105], [101, 102, 104, 105]),
    ("base2m8_s103", "GAP", [101, 102, 104, 105], [101, 102, 103, 104, 105], [101, 102, 104, 105])],
    ids=["base2", "base2m8", "base2m8_gap"])
def test_a_diverged_base_seed_in_the_own_base_check(tmp_path, engine, lost, mark, h1_seeds, s010_seeds, bar):
    """Critique round 7, MEDIUM: one diverged base2 or base2m8 seed at 101-105 crashed look 1 (KeyError in the OWN BASE
    CHECK's base2m8 - base2 report), so no look-1 record was written. C9 drops a diverged BASE seed: look 1 reads, the
    report and the bar leave the seed out, and the contrasts paired with that BASE drop it. Critique round 9, LOW-1: a
    base2m8 seed that is a GAP leaves the bar too (it was not scored)."""
    rs, rs1, g = own_tree(tmp_path)
    for f in os.listdir(os.path.join(rs, lost)):
        os.remove(os.path.join(rs, lost, f))
    open(os.path.join(rs, lost, mark), "w").close()
    out = Z.look1(rs, rs1, g, E3, P3)
    ob = out["own_base_checks"]["S021 H1"]
    assert ob["applies"] and not ob["flag"] and set(ob["minus_base2"]) == {101, 102, 104, 105}
    assert out["contrasts"]["S021 H1"]["seeds"] == h1_seeds and out["contrasts"]["S010"]["seeds"] == s010_seeds
    assert ob["gate"]["seeds"] == bar        # the bar drops a seed where base2m8 or s005_base was not scored


def test_the_own_base_bar_keeps_a_seed_where_only_base2_diverged(tmp_path, engine):
    """Critique round 8, NOT CONFIRMED: the OWN BASE CHECK's bar is base2m8 against batch 1's s005_base, so a diverged
    base2 seed leaves it on all five seeds (only the base2m8 minus base2 report drops it). Here 4 and 5 seeds read
    differently: base2m8 is 4 SD above s005_base at four seeds and 16 SD below at s103, a mean of 0 on five seeds
    (inside the bar, H1 read) and t far above the bar on the other four (a FLAG)."""
    rs, rs1, g = own_tree(tmp_path)
    sd = E3["replay"]["F(CHAT)"]["sigma_rep_rel"]
    for i, s in enumerate((101, 102, 103, 104, 105)):
        put(rs, f"base2m8_s{s}", (-16 if s == 103 else 4) * sd, i)
    for f in os.listdir(os.path.join(rs, "base2_s103")):
        os.remove(os.path.join(rs, "base2_s103", f))
    open(os.path.join(rs, "base2_s103", "DIVERGED"), "w").close()
    out = Z.look1(rs, rs1, g, E3, P3)
    ob = out["own_base_checks"]["S021 H1"]
    assert ob["gate"]["seeds"] == [101, 102, 103, 104, 105] and abs(ob["gate"]["CHAT"]["t"]) < 1e-6
    assert ob["applies"] and not ob["flag"] and set(ob["minus_base2"]) == {101, 102, 104, 105}
    assert out["contrasts"]["S021 H1"]["seeds"] == [101, 102, 103, 104, 105]
    assert "S021 H1" not in out["waiting"]


def test_c6_jobs_and_path2(scratch, engine):
    tmp_path, s2 = scratch
    engine["S021.path"] = "m8"
    assert s2.main(["build"]) == 0
    s2.base2(101, P, "m8")
    import diag2_lib as D2
    import diag_runner2 as R2
    from model import build_model
    from testutil import scramble, tiny
    assert R2.jobs_of("s021_path_g1_s1")[-1] == "path2" and R2.jobs_of("base2m8_s101")[-1] == "path2"
    assert "path2" not in R2.jobs_of("base2_s101") + R2.jobs_of("s011_mult_g1_s1")
    torch.manual_seed(0)
    m = scramble(build_model(tiny(path_attn=True, seq_len=128)), 1)
    rows = [list(range(5, 75)), list(range(10, 40))]
    out = D2.path2(m, rows, "cpu", batch_tokens=64)
    assert len(out["attended_distance"]) == 2 and len(out["beta_mean"][0]) == 1
    assert all(0 < b < 2 for x in out["beta_mean"] for b in x) and all(0 <= x <= 1 for y in out["beta_gt1_share"] for x in y)
    assert out["distance_queries"] == [6, 6] and all(0 < d < 70 for x in out["attended_distance"] for d in x)
    # 2026-11-22 (the port's verify: d_path2_beta_all_tokens survived, since batch_tokens 64 never pads): padding moves
    # no reading. Both rows in one batch (the 30-token row padded to 70) read as each row alone.
    together = D2.path2(m, rows, "cpu", batch_tokens=8192)
    assert together.keys() == out.keys()
    for k in out:
        a, b = (torch.tensor(x, dtype=torch.float64) for x in (together[k], out[k]))
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), (k, together[k], out[k])
    base = D2.path2(scramble(build_model(tiny(seq_len=128)), 1), rows, "cpu")
    assert set(base) == {"attended_distance", "distance_queries"}
