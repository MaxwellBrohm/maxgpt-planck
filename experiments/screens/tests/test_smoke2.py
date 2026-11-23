"""smoke2.py's verdict on the CPU (2026-11-22, port review finding 1). Until then a 300-step smoke could never pass: the
falling-loss rule wanted 40 logged losses, and the trainer logs every train.log_every steps (10 in every batch 2 config,
from E2's base5m.yaml) and at the stop step, so 300 steps give 30. Every step D smoke of pc2/s2cuda.sh but S017's
would have exited 1 and step E would have read "setting none", a false FLAG for S021.
  rule      falling = at least MIN_LOG_RECORDS (20) logged losses and the first third's mean above the last third's.
  cadence   every config s2cuda.sh smokes resolves a log_every that gives at least 20 records at its step count.
  run       smoke2.main end to end: the real harness trainer, 300 steps at log_every 10 on synthetic data, on the CPU
            (torch.cuda's memory calls are faked, train.main gets --device cpu): 30 records, pass, exit 0.
"""
from __future__ import annotations

import json
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SX = os.path.dirname(HERE)
EXP = os.path.dirname(SX)
sys.path.insert(0, SX)
import smoke2  # noqa: E402  (gate_smoke puts harness/ on sys.path)

import runio  # noqa: E402
import train  # noqa: E402
from make_fake_data import make  # noqa: E402
from testutil import write_run  # noqa: E402

SCRIPT = os.path.join(SX, "pc2", "s2cuda.sh")
# every smoke of s2cuda.sh: (config under experiments/, steps). S021's two configs are written on the PC by
# "screens2.py smoke" from configs2/base2_s101.yaml's train block, so base2_s101 stands in for them here.
SMOKES = {"S019_canon_acd/configs/s019_ac_g1_s1.yaml": 300, "S019_canon_acd/configs/s019_acd_g1_s1.yaml": 300,
          "S020_smear_forms/configs/s020_raw_g1_s1.yaml": 300, "S020_smear_forms/configs/s020_post_g1_s1.yaml": 300,
          "S020_smear_forms/configs/s020_kv_g1_s1.yaml": 300, "S017_seqlen_curr/configs/s017_span_g1_s1.yaml": 3830,
          "screens/configs2/base2_s101.yaml": 300}
G = 2 ** 30


def falling_curve(n: int, noise: float = 0.0) -> list[float]:
    return [9.0 - 3.0 * k / n + (noise if k % 2 else -noise) for k in range(n)]


def log_of(losses: list[float], every: int = 10) -> list[dict]:
    return [{"step": every * (k + 1), "loss": x, "tok_per_s": 1.0} for k, x in enumerate(losses)]


def test_the_rule_reads_a_third_against_a_third_with_at_least_20_records():
    assert smoke2.MIN_LOG_RECORDS == 20
    assert smoke2.loss_falling(falling_curve(30))
    assert smoke2.loss_falling(falling_curve(20))
    assert not smoke2.loss_falling(falling_curve(19))              # too few records: never a pass
    assert not smoke2.loss_falling([])
    assert not smoke2.loss_falling([5.0] * 30)                     # flat
    assert not smoke2.loss_falling(list(reversed(falling_curve(30))))   # rising
    assert smoke2.loss_falling(falling_curve(30, noise=0.4))       # noisy but falling by thirds
    # the thirds, not the halves or the single ends
    assert not smoke2.loss_falling([3.0] * 10 + [9.0] * 5 + [1.0] * 5 + [4.0] * 10)   # the halves fall, the thirds rise
    assert not smoke2.loss_falling([9.0] + [1.0] * 9 + [5.0] * 10 + [6.0] * 9 + [2.0])   # the ends fall, the thirds rise


def test_the_verdict_wants_every_part():
    log = log_of(falling_curve(30))
    good = dict(rc=0, selftest={"leak": "ok"}, fit="ok", switch_step=None)
    v = smoke2.judge(log, **good)
    assert v == {"losses_finite": True, "loss_falling": True, "switch_reached": True, "pass": True}
    assert not smoke2.judge(log, **{**good, "rc": 1})["pass"]
    assert not smoke2.judge(log, **{**good, "selftest": None})["pass"]
    for fit in ("edge", "over"):
        assert not smoke2.judge(log, **{**good, "fit": fit})["pass"]
    assert not smoke2.judge(log_of([5.0] * 30), **good)["pass"]
    bad = log_of(falling_curve(29) + [math.nan])
    assert not smoke2.judge(bad, **good)["losses_finite"] and not smoke2.judge(bad, **good)["pass"]
    err = log + [{"step": 301, "error": "non-finite loss"}]
    assert not smoke2.judge(err, **good)["losses_finite"] and not smoke2.judge(err, **good)["pass"]
    assert not smoke2.judge([], **good)["pass"]
    assert smoke2.judge(log, **{**good, "switch_step": 290})["switch_reached"]          # last record 300 > 290
    v = smoke2.judge(log, **{**good, "switch_step": 300})
    assert not v["switch_reached"] and not v["pass"]


def test_the_table_is_the_scripts_smokes():
    t = open(SCRIPT).read()
    for rel in SMOKES:
        if not rel.startswith("screens/"):
            assert rel in t, rel
    assert 'smoke "$a" 300' in t and "smoke S017_seqlen_curr/configs/s017_span_g1_s1.yaml 3830" in t
    assert "smoke S021_path_attn/configs/s021_path_g1_s1.yaml 300" in t and 'smoke screens/configs2/base2${st}_s101.yaml 300' in t


@pytest.mark.parametrize("rel", sorted(SMOKES))
def test_every_smoke_config_logs_enough_records(rel):
    """log_every as train.py resolves it (default 10), the trainer's cadence (every log_every steps and the stop
    step): at least MIN_LOG_RECORDS records at the step count s2cuda.sh gives that config."""
    cfg = runio.load_yaml(os.path.join(EXP, rel))
    every = int((cfg.get("train") or {}).get("log_every", 10))
    steps = SMOKES[rel]
    n = sum(1 for s in range(1, steps + 1) if s % every == 0 or s == steps)
    assert n >= smoke2.MIN_LOG_RECORDS, (rel, every, n)
    assert smoke2.judge(log_of(falling_curve(n), every), rc=0, selftest={}, fit="ok", switch_step=None)["pass"]


def test_a_300_step_cpu_smoke_at_log_every_10_passes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    make(str(data), docs=150, chats=120)
    cfg = write_run(str(tmp_path / "run"), str(data), seed=1,
                    train={"total_steps": 1000, "log_every": 10, "ckpt_every": 1000, "keep_last": 1})
    real = train.main
    monkeypatch.setattr(train, "main", lambda argv: real(["cpu" if x == "cuda" else x for x in argv]))
    monkeypatch.setattr(train, "run_selftests", train.run_selftests)      # smoke2 swaps in its spy; undone after
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (8 * G, 12 * G))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a: 1 * G)
    out = tmp_path / "smoke.json"
    rc = smoke2.main([cfg, "--scratch", str(tmp_path), "--steps", "300", "--out", str(out)])
    res = json.loads(out.read_text())
    recs = [json.loads(x) for x in open(tmp_path / "run" / "out" / "log.jsonl") if '"loss"' in x]
    assert [r["step"] for r in recs] == list(range(10, 301, 10))           # the trainer's cadence: 30 records
    assert res["loss_falling"] and res["losses_finite"] and res["selftest"] is not None, res
    assert res["mem_fit"] == "ok" and res["last_step"] == 300
    assert res["pass"] and rc == 0, res
    assert not list((tmp_path / "run" / "out").glob("*.pt"))               # checkpoints deleted after
