"""SCREENS batch 2, run level, every flag (S010 mlp_act, S011 multipliers, S013 dwa and hyper_connections, S014
role_segments, S015 meta_tokens, S016 mos, S012 train.top, S017 train.span_curriculum). CPU, train.main on the
synthetic data.
  off      the flag at its off value == the flag absent: 20 steps, bitwise log records, weights, optimizer, loader,
           model_cfg; and == the pre-flag commit's harness (git show; skipped without git or the commit, e.g. in a
           mutation_check scratch copy unless GIT_DIR is set). The flag on changes the run (the probe can see it).
  record   on: model_cfg carries the flag (model flags); S012: n_params stays BASE's, the head is training-only
           (start record, checkpoint "top", log top_*), the model state has BASE's keys; S017: the start record.
  resume   20 + resume + 20 == 40 bitwise with the flag on (per-matrix optimizer; batched too for S011's own group
           and S012's head). A checkpoint resumed with train.top switched is refused.
"""
from __future__ import annotations

import os

import pytest
import yaml

import runio
import train
from make_fake_data import make
from test_screen_canon_run import assert_same_run, git_tree, outcome, run_in
from testutil import read_jsonl, write_run

HERE = os.path.dirname(os.path.abspath(__file__))
PREFLAG2 = "198d0cd"   # the harness commit before any batch 2 flag (harness/ there equals 77ab43f's)
FLAGS = {   # name: (on overrides, off overrides)
    "relu2": ({"model": {"mlp_act": "relu2", "mlp_hidden": 96}}, {"model": {"mlp_act": "swiglu"}}),
    "multipliers": ({"model": {"multipliers": True}}, {"model": {"multipliers": False}}),
    "dwa": ({"model": {"dwa": True}}, {"model": {"dwa": False}}),
    "hc4": ({"model": {"hyper_connections": 4}}, {"model": {"hyper_connections": 0}}),
    "role_segments": ({"model": {"role_segments": [2, 3, 4, 6]}}, {"model": {"role_segments": []}}),
    "meta_tokens": ({"model": {"meta_tokens": 5}}, {"model": {"meta_tokens": 0}}),
    "mos2": ({"model": {"mos": 2}}, {"model": {"mos": 0}}),
    "top": ({"train": {"top": True}}, {"train": {"top": False}}),
    "span": ({"train": {"span_curriculum": {"short": 24, "until_step": 15}}}, {"train": {"span_curriculum": None}}),
}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("b2_data")
    make(str(d), docs=150, chats=120)
    return str(d)


def cfg(tmp, name, data, over, steps=None, optim=None):
    o = {k: dict(v) for k, v in over.items()}
    if steps:
        o["train"] = {**o.get("train", {}), "total_steps": steps}
    if optim:
        o["optim"] = optim
    return write_run(str(tmp / name), data, **o)


@pytest.mark.parametrize("flag", list(FLAGS))
def test_off_equals_absent_and_on_differs(tmp_path, data, flag):
    on, off = FLAGS[flag]
    a, b, c = cfg(tmp_path, "absent", data, {}, 20), cfg(tmp_path, "off", data, off, 20), cfg(tmp_path, "on", data, on, 20)
    assert train.main([a]) == 0 and train.main([b]) == 0 and train.main([c]) == 0
    ra, rb, rc = outcome(a), outcome(b), outcome(c)
    assert_same_run(ra, rb, 20)
    assert [r["loss"] for r in rc[1]] != [r["loss"] for r in ra[1]]
    start = [r for r in read_jsonl(os.path.join(tmp_path, "runs.jsonl")) if r.get("event") == "start"]
    sa, sc = start[0], start[2]
    if "model" in on:
        keys = set(on["model"]) - {"mlp_hidden"}
        assert keys.isdisjoint(ra[0]["model_cfg"]) and all(rc[0]["model_cfg"][k] == on["model"][k] for k in keys)
    if flag == "top":
        assert rc[0]["model_cfg"] == ra[0]["model_cfg"] and set(rc[0]["model"]) == set(ra[0]["model"])
        assert sc["n_params"] == sa["n_params"] and sc["top"] == {"window": 64, "weight": 1.0,
                                                                   "training_only_params": 256 * 32}
        assert "top" in rc[0] and "mtp" not in rc[0] and rc[0]["top_params"] == 256 * 32
        assert all(r["top_w"] == 1.0 and r["top_n"] > 0 and r["top_loss"] > 0 for r in rc[1])
        assert not any(k.startswith("mtp_") for r in rc[1] for k in r)
    else:
        assert "top" not in sc and "top" not in rc[0]
    if flag == "span":
        assert sc["span_curriculum"] == {"short": 24, "until_step": 15} and "span_curriculum" not in sa
    for k in ("top", "span_curriculum"):
        assert k not in sa


@pytest.mark.parametrize("flag", list(FLAGS))
def test_off_equals_preflag_commit_20_steps(tmp_path, data, flag):
    old = tmp_path / "preflag_harness"
    old.mkdir()
    if git_tree(PREFLAG2, str(old)) is None:
        pytest.skip(f"git or commit {PREFLAG2} unavailable")
    assert "hyper_connections" not in (old / "config.py").read_text()
    a = cfg(tmp_path, "preflag", data, {}, 20)
    b = cfg(tmp_path, "now_off", data, FLAGS[flag][1], 20)
    run_in(str(old), a)
    run_in(HERE, b)
    assert_same_run(outcome(a), outcome(b), 20)


RESUME = [(f, None) for f in FLAGS] + [("multipliers", {"lr": 3e-3, "batched": True}),
                                       ("top", {"lr": 3e-3, "batched": True})]


@pytest.mark.parametrize("flag,optim", RESUME, ids=[f"{f}-{'batched' if o else 'ref'}" for f, o in RESUME])
def test_resume_20_plus_20_equals_40(tmp_path, data, flag, optim):
    on = FLAGS[flag][0]
    if flag == "span":     # the switch at step 15 falls inside the first leg; a second case puts it in the second
        on = {"train": {"span_curriculum": {"short": 24, "until_step": 25}}}
    straight, split = cfg(tmp_path, "straight", data, on, optim=optim), cfg(tmp_path, "split", data, on, optim=optim)
    assert train.main([straight]) == 0 and train.main([split, "--max-steps", "20"]) == 0
    assert train.main([split]) == 0
    a, b = outcome(straight), outcome(split)
    assert a[0]["step"] == 40
    assert_same_run(a, b, 40)


@pytest.mark.parametrize("first,second", [(True, False), (False, True)])
def test_top_switch_refused_on_resume(tmp_path, data, first, second):
    path = cfg(tmp_path, "run", data, {"train": {"top": first}})
    assert train.main([path, "--max-steps", "10"]) == 0
    y = runio.load_yaml(path)
    y["train"]["top"] = second
    with open(path, "w") as f:
        yaml.safe_dump(y, f)
    with pytest.raises(ValueError, match="train.top"):
        train.main([path])
