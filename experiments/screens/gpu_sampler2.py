"""SCREENS2 S017's GPU-process sampler (experiments/S017_seqlen_curr/notes.txt Q2, critique R12: "Every GPU process seen
during the run that does not hold gpu.lock (the queue samples nvidia-smi each log interval) is recorded against that
seed"). queue_screens2.sh starts it beside every batch 2 run (S017's Q2 reads it; every other run's file is reported).

  python gpu_sampler2.py OUT_DIR --own CONFIG_PATH [--every 30] [--proc /proc] [--smi nvidia-smi]
Every EVERY s until OUT_DIR/SAMPLER_STOP exists (the queue writes it when the run returns) or its parent is gone, one
line to OUT_DIR/gpu_others.jsonl: the time; the card's memory.used and utilization.gpu; nvidia-smi's compute apps (on
WSL these usually list nothing, so they are kept but not relied on); and every process under PROC whose open files
include a GPU device (/dev/dxg on WSL, /dev/nvidia*), each marked own when its command line names CONFIG_PATH (the run's
train.py, which holds gpu.lock through the queue) or is this sampler, the queue or a scorer of this run. "others" is
the list of the rest: the non-lock GPU processes Q2 records against the seed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

GPU_DEV = ("/dev/dxg", "/dev/nvidia")


def gpu_procs(proc: str) -> list[dict]:
    out = []
    if not os.path.isdir(proc):          # no procfs (the Mac tests): the card line and nvidia-smi's list only
        return out
    for pid in (p for p in os.listdir(proc) if p.isdigit()):
        fd = os.path.join(proc, pid, "fd")
        try:
            links = [os.readlink(os.path.join(fd, f)) for f in os.listdir(fd)]
            with open(os.path.join(proc, pid, "cmdline"), "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except OSError:
            continue
        if any(x.startswith(GPU_DEV) for x in links):
            out.append({"pid": int(pid), "cmd": cmd[:300]})
    return out


def smi(exe: str, args: list[str]) -> list[str]:
    try:
        r = subprocess.run([exe, *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except (OSError, subprocess.TimeoutExpired):
        return []


def sample(own: str, out_dir: str, proc: str, exe: str) -> dict:
    card = smi(exe, ["--query-gpu=memory.used,utilization.gpu"])
    apps = smi(exe, ["--query-compute-apps=pid,process_name,used_memory"])
    mine = (own, "gpu_sampler2.py", "queue_screens2.sh", os.path.basename(out_dir.rstrip("/")))
    ps = gpu_procs(proc)
    for p in ps:
        p["own"] = any(m and m in p["cmd"] for m in mine)
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card[0] if card else None, "compute_apps": apps,
            "gpu_procs": ps, "others": [p for p in ps if not p["own"]]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--own", required=True)
    ap.add_argument("--every", type=float, default=30.0)
    ap.add_argument("--proc", default="/proc")
    ap.add_argument("--smi", default="nvidia-smi")
    ap.add_argument("--max-samples", type=int, default=0)     # tests only
    a = ap.parse_args(argv)
    parent, n = os.getppid(), 0
    stop = os.path.join(a.out, "SAMPLER_STOP")
    while True:                          # one sample first, so a run shorter than the interval is still recorded
        rec = sample(a.own, a.out, a.proc, a.smi)
        with open(os.path.join(a.out, "gpu_others.jsonl"), "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        n += 1
        if (a.max_samples and n >= a.max_samples) or os.path.exists(stop) or os.getppid() != parent:
            break
        t = time.time()
        while time.time() - t < a.every and not os.path.exists(stop):
            time.sleep(min(1.0, a.every))
    return 0


if __name__ == "__main__":
    sys.exit(main())
