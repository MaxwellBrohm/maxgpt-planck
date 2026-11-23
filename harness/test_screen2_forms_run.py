"""SCREENS batch 2, run level: S019 (model.canon "ACD") and S020 (model.smear_site, model.smear_value). CPU, train.main
on the synthetic data (test_screen2_run.py's helpers).
  off       the new fields at their defaults (smear_site "raw", smear_value false) == absent: 20 steps, bitwise; and
            the absent run, S004's arm (canon "AC") and S007's arm (smear_key, raw) each == the same config on the
            pre-flag commit's harness (198d0cd; skipped without git or the commit, e.g. in a mutation_check scratch
            copy), so s019_ac's and s020_raw's batch 2 runs are S004's and S007's forms unchanged. Each form on
            changes the run, and model_cfg carries its keys.
  resume    20 + resume + 20 == 40 bitwise with each form on (per-matrix and batched optimizer).
"""
from __future__ import annotations

import os

import pytest

import train
from make_fake_data import make
from test_screen2_run import PREFLAG2, cfg
from test_screen_canon_run import assert_same_run, git_tree, outcome, run_in

HERE = os.path.dirname(os.path.abspath(__file__))
ON = {"canon_acd": {"model": {"canon": "ACD"}},
      "smear_post": {"model": {"smear_key": True, "smear_site": "post_norm"}},
      "smear_kv": {"model": {"smear_key": True, "smear_value": True}}}
FORMER = {"absent": {}, "s004_ac": {"model": {"canon": "AC"}}, "s007_raw": {"model": {"smear_key": True}}}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("forms_data")
    make(str(d), docs=150, chats=120)
    return str(d)


def test_defaults_equal_absent(tmp_path, data):
    a = cfg(tmp_path, "absent", data, {}, 20)
    b = cfg(tmp_path, "defaults", data, {"model": {"smear_site": "raw", "smear_value": False}}, 20)
    c = cfg(tmp_path, "s007_defaults", data, {"model": {"smear_key": True, "smear_site": "raw", "smear_value": False}}, 20)
    d = cfg(tmp_path, "s007", data, FORMER["s007_raw"], 20)
    assert all(train.main([x]) == 0 for x in (a, b, c, d))
    assert_same_run(outcome(a), outcome(b), 20)
    assert_same_run(outcome(d), outcome(c), 20)


@pytest.mark.parametrize("form", list(ON))
def test_on_changes_the_run_and_is_recorded(tmp_path, data, form):
    ref = FORMER["s004_ac"] if form == "canon_acd" else FORMER["s007_raw"]
    a, b = cfg(tmp_path, "ref", data, ref, 20), cfg(tmp_path, "on", data, ON[form], 20)
    assert train.main([a]) == 0 and train.main([b]) == 0
    ra, rb = outcome(a), outcome(b)
    assert [r["loss"] for r in ra[1]] != [r["loss"] for r in rb[1]]
    assert all(rb[0]["model_cfg"][k] == v for k, v in ON[form]["model"].items())
    assert "smear_site" not in ra[0]["model_cfg"] and "smear_value" not in ra[0]["model_cfg"]


@pytest.mark.parametrize("name", list(FORMER))
def test_former_forms_equal_preflag_commit(tmp_path, data, name):
    old = tmp_path / "preflag_harness"
    old.mkdir()
    if git_tree(PREFLAG2, str(old)) is None:
        pytest.skip(f"git or commit {PREFLAG2} unavailable")
    assert "smear_value" not in (old / "config.py").read_text()
    a = cfg(tmp_path, "preflag", data, FORMER[name], 20)
    b = cfg(tmp_path, "now", data, FORMER[name], 20)
    run_in(str(old), a)
    run_in(HERE, b)
    assert_same_run(outcome(a), outcome(b), 20)


RESUME = [(f, o) for f in ON for o in (None, {"lr": 3e-3, "batched": True})]


@pytest.mark.parametrize("form,optim", RESUME, ids=[f"{f}-{'batched' if o else 'ref'}" for f, o in RESUME])
def test_resume_20_plus_20_equals_40(tmp_path, data, form, optim):
    straight = cfg(tmp_path, "straight", data, ON[form], optim=optim)
    split = cfg(tmp_path, "split", data, ON[form], optim=optim)
    assert train.main([straight]) == 0 and train.main([split, "--max-steps", "20"]) == 0
    assert train.main([split]) == 0
    a, b = outcome(straight), outcome(split)
    assert a[0]["step"] == 40
    assert_same_run(a, b, 40)
