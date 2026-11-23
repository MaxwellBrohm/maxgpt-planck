"""SCREENS batch 2, S021 PaTH (model.path_attn), run level. CPU, train.main on the synthetic data (test_screen2_run.py's
helpers).
  off       path_attn false == absent (20 steps, bitwise) and == the same absent config on the pre-flag commit's harness
            (198d0cd; skipped without git or the commit, e.g. in a mutation_check scratch copy; git runs with every
            GIT_* variable removed from its environment).
  on        changes the run; model_cfg records path_attn.
  resume    20 + resume + 20 == 40 bitwise with PaTH on (per-matrix and batched optimizer).
"""
from __future__ import annotations

import os
import subprocess

import pytest

import train
from make_fake_data import make
from test_screen2_run import PREFLAG2, cfg
from test_screen_canon_run import assert_same_run, outcome, run_in

HERE = os.path.dirname(os.path.abspath(__file__))
ON = {"model": {"path_attn": True}}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("path_data")
    make(str(d), docs=150, chats=120)
    return str(d)


def preflag_tree(commit: str, dest: str) -> str | None:
    """harness/*.py at commit into dest, git with no GIT_* variable; None when git or the commit is unavailable."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*a):
        try:
            return subprocess.run(["git", "-C", HERE, *a], capture_output=True, timeout=30, env=env)
        except (OSError, subprocess.TimeoutExpired):
            return None
    ls = git("ls-tree", "--name-only", "--full-tree", commit, "harness/")
    if ls is None or ls.returncode != 0:
        return None
    for name in (n for n in ls.stdout.decode().split() if n.endswith(".py")):
        blob = git("show", f"{commit}:{name}")
        if blob is None or blob.returncode != 0:
            return None
        with open(os.path.join(dest, os.path.basename(name)), "wb") as f:
            f.write(blob.stdout)
    return dest


def test_off_equals_absent_and_on_differs(tmp_path, data):
    a = cfg(tmp_path, "absent", data, {}, 20)
    b = cfg(tmp_path, "off", data, {"model": {"path_attn": False}}, 20)
    c = cfg(tmp_path, "on", data, ON, 20)
    assert all(train.main([x]) == 0 for x in (a, b, c))
    ra, rb, rc = outcome(a), outcome(b), outcome(c)
    assert_same_run(ra, rb, 20)
    assert "path_attn" not in rb[0]["model_cfg"] and rc[0]["model_cfg"]["path_attn"] is True
    assert [r["loss"] for r in ra[1]] != [r["loss"] for r in rc[1]]


def test_off_equals_preflag_commit(tmp_path, data):
    old = tmp_path / "preflag_harness"
    old.mkdir()
    if preflag_tree(PREFLAG2, str(old)) is None:
        pytest.skip(f"git or commit {PREFLAG2} unavailable")
    assert "path_attn" not in (old / "config.py").read_text()
    a = cfg(tmp_path, "preflag", data, {}, 20)
    b = cfg(tmp_path, "now_off", data, {"model": {"path_attn": False}}, 20)
    run_in(str(old), a)
    run_in(HERE, b)
    assert_same_run(outcome(a), outcome(b), 20)


@pytest.mark.parametrize("optim", [None, {"lr": 3e-3, "batched": True}], ids=["ref", "batched"])
def test_resume_20_plus_20_equals_40(tmp_path, data, optim):
    straight = cfg(tmp_path, "straight", data, ON, optim=optim)
    split = cfg(tmp_path, "split", data, ON, optim=optim)
    assert train.main([straight]) == 0 and train.main([split, "--max-steps", "20"]) == 0
    assert train.main([split]) == 0
    a, b = outcome(straight), outcome(split)
    assert a[0]["step"] == 40
    assert_same_run(a, b, 40)
