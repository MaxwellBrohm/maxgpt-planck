"""Batch 2's eager smoke of one arm at its own 5M config (SCREENS2 ORDER 0: "one eager smoke per flag (labelled smoke,
never read: mem_fit, tok/s, leak self-test, finite falling loss)"; S017's switch at until_step on CUDA). PC, CUDA,
under gpu.lock (s2cuda.sh holds it). A smoke: its numbers are never read as a result.

  python smoke2.py CONFIG --scratch SCRATCH_ROOT --steps 300 --out smoke.json
Runs harness train.main on the config as written (eager, its engine) for --steps steps (the schedule stays the full
7,630-step WSD). planck_root must resolve inside SCRATCH_ROOT (a copy of the tree whose planck_root holds the data
linked read only), so no checkpoint or runs.jsonl line lands in a real run directory; refused otherwise, and refused
when out_dir is not empty. Logged: rc, the start record's engine keys, the leak self-test's result (train.py's own
run_selftests, captured), finite losses, falling loss (loss_falling: at least MIN_LOG_RECORDS logged losses and the
mean of the first third above the last third's; 300 steps at log_every 10 give 30 records), median
tok/s per stage (before and after a span switch when the config has one), peak reserved GiB, free and reserved
before the build, and mem_fit as pc/bench_micro.py defines it ("over" when the peak reservation exceeds free +
reserved before the build, "edge" under 0.5 GiB left, else "ok"). Exit 0 = pass (rc 0, self-test passed, losses finite
and falling, mem_fit ok, and a switch step reached when the config has one), else 1. Checkpoints are deleted after.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate_smoke as GS  # noqa: E402  (paths(): the scratch-root refusals; it puts harness/ on sys.path)

# 2026-11-22 (port review finding 1): the rule wanted 40 logged losses, but the trainer logs every train.log_every steps
# (10 in every batch 2 config) and at the stop step, so a 300-step smoke has 30 and could never pass.
MIN_LOG_RECORDS = 20


def loss_falling(losses: list[float]) -> bool:
    """at least MIN_LOG_RECORDS logged losses, and the mean of the first third above the mean of the last third."""
    n = len(losses)
    if n < MIN_LOG_RECORDS:
        return False
    k = n // 3
    return st.fmean(losses[:k]) > st.fmean(losses[-k:])


def judge(log: list[dict], rc: int, selftest, fit: str, switch_step: int | None) -> dict:
    """the smoke's verdict from its log.jsonl records: finite, falling, switch reached, pass."""
    recs = [r for r in log if "loss" in r]
    losses = [r["loss"] for r in recs]
    finite = bool(losses) and all(math.isfinite(x) for x in losses) and not any("error" in r for r in log)
    falling = loss_falling(losses)
    reached = switch_step is None or (bool(recs) and recs[-1]["step"] > switch_step)
    return {"losses_finite": finite, "loss_falling": falling, "switch_reached": reached,
            "pass": rc == 0 and selftest is not None and finite and falling and fit == "ok" and reached}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out_dir, rj = GS.paths(a.config, a.scratch)
    import torch
    import runio
    import train
    G = 2 ** 30
    free0, total = torch.cuda.mem_get_info()
    res0 = torch.cuda.memory_reserved()
    seen = {}
    real = train.run_selftests

    def spy(*x, **k):
        seen["selftest"] = real(*x, **k)
        return seen["selftest"]

    train.run_selftests = spy
    t0 = time.time()
    try:
        rc = train.main([a.config, "--device", "cuda", "--max-steps", str(a.steps), "--no-resume"])
    except Exception as e:                       # a refusal or a crash is a failed smoke, recorded
        rc, seen["error"] = 99, f"{type(e).__name__}: {e}"
    secs = time.time() - t0
    peak = torch.cuda.max_memory_reserved()
    log = [json.loads(x) for x in open(os.path.join(out_dir, "log.jsonl"))] if os.path.exists(
        os.path.join(out_dir, "log.jsonl")) else []
    recs = [r for r in log if "loss" in r]
    start = ([json.loads(x) for x in open(rj) if '"event": "start"' in x] or [{}])[-1] if os.path.exists(rj) else {}
    span = (runio.load_yaml(a.config).get("train") or {}).get("span_curriculum")
    sw = span["until_step"] if span else None
    tps = {"stage_1": [r["tok_per_s"] for r in recs[2:] if sw is None or r["step"] < sw],
           "stage_2": [r["tok_per_s"] for r in recs if sw is not None and r["step"] > sw]}
    fit = "over" if peak > free0 + res0 else ("edge" if (free0 + res0 - peak) / G < 0.5 else "ok")
    losses = [r["loss"] for r in recs]
    verdict = judge(log, rc, seen.get("selftest"), fit, sw)
    out = {"config": os.path.relpath(os.path.abspath(a.config), os.path.realpath(a.scratch)), "steps": a.steps, "rc": rc,
           "seconds": round(secs, 1), "last_step": recs[-1]["step"] if recs else 0, "error": seen.get("error"),
           "start": {k: start.get(k) for k in ("run", "n_params", "doc_attn", "compile", "optim_batched", "top",
                                              "span_curriculum", "batch_tokens", "precision")},
           "selftest": seen.get("selftest"), "losses_finite": verdict["losses_finite"],
           "loss_falling": verdict["loss_falling"],
           "loss_first_last": [losses[0], losses[-1]] if losses else None,
           "tok_per_s_median": {k: (st.median(v) if v else None) for k, v in tps.items()},
           "switch_step": sw, "switch_reached": verdict["switch_reached"],
           "peak_reserved_gib": round(peak / G, 2), "free_before_gib": round(free0 / G, 2),
           "reserved_before_gib": round(res0 / G, 2), "total_gib": round(total / G, 2), "mem_fit": fit,
           "torch": torch.__version__, "cuda": torch.version.cuda, "label": "smoke (never read)"}
    out["pass"] = verdict["pass"]
    for p in glob.glob(os.path.join(out_dir, "*.pt")):
        os.remove(p)
    with open(a.out, "w") as f:
        f.write(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: out[k] for k in ("config", "pass", "mem_fit", "tok_per_s_median", "peak_reserved_gib")}))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
