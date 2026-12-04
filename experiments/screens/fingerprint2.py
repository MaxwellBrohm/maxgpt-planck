"""SCREENS2 LOOK-2 ENVIRONMENT (experiments/SCREENS2.txt, SEQUENTIAL RULE, round 2, L5): every batch 2 run records an
environment fingerprint in its run directory, written by queue_screens2.sh before the run trains (and again, compared,
when a cut run resumes: a resumed run whose fingerprint changed is a FLAG, exit 4).

  python fingerprint2.py write OUT_DIR --code CODE_ROOT --hashes CODE_SHA256_FILE
  python fingerprint2.py same RUN_DIR_A RUN_DIR_B          exit 0 equal, 1 different or missing
  python fingerprint2.py gate RUNS_ROOT RUN                 exit 0, or 1 (why on stdout): a look-2 run (seed 106-110,
                         or a _rr rerun) trains only when base2_s101 and its own s101 run each have a SCORED replay
                         <run>_rp<n> at the fingerprint RUN has just recorded (LOOK-2 ENVIRONMENT, ARM REPLAYS: a
                         fingerprint change before a later look-2 run needs new replays first), <run> being the s101
                         run's REPLAY ANCHOR in the committed extension record (screens2_reg.LOOK2_FILE, critique
                         round 6: its lowest scored look-1 seed; s101 when the record names none)
fingerprint.json: the commit the run's code clone is at, the sha256 of the queue's code hash list (every .py, .yaml,
.sh, .txt the runs use: qlib_screens2.sh code_hashes_screens2), torch, CUDA, cuDNN, the GPU name and its driver.
The PAIR key is everything but the time; analyze2.py pairs a look-2 arm and reference seed only when equal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

KEYS = ("commit", "code_list_sha256", "torch", "cuda", "cudnn", "gpu", "driver")


def gather(code: str, hashes: str) -> dict:
    import torch
    commit = subprocess.run(["git", "-C", code, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(hashes, "rb") as f:
        lst = hashlib.sha256(f.read()).hexdigest()
    gpu = driver = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        if out:
            parts = [x.strip() for x in out[0].split(",", 1)]
            gpu, driver = parts[0], (parts[1] if len(parts) > 1 else None)
    except (OSError, subprocess.TimeoutExpired):
        pass
    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return {"commit": commit, "code_list_sha256": lst, "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": cudnn, "gpu": gpu, "driver": driver}


def key(fp: dict) -> tuple:
    return tuple(fp.get(k) for k in KEYS)


def load(run_dir: str) -> dict | None:
    p = os.path.join(run_dir, "fingerprint.json")
    return json.load(open(p)) if os.path.isfile(p) else None


def write(out: str, fp: dict) -> int:
    """A first write records fp; a later one (a resume) must equal it, else nothing is written and the exit is 4."""
    import time
    os.makedirs(out, exist_ok=True)
    old = load(out)
    if old is not None:
        if key(old) != key(fp):
            print(f"FLAG: {out} was trained at fingerprint {old}, the resume would run at {fp}", file=sys.stderr)
            return 4
        return 0
    tmp = os.path.join(out, "fingerprint.json.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps({**fp, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(out, "fingerprint.json"))
    return 0


def gate(root: str, run: str) -> tuple[bool, str]:
    import re
    m = re.match(r"^(?P<stem>.+)_s(?P<seed>\d+)(?:_rr\d+)?$", run)
    if not m or not 106 <= int(m["seed"]) <= 110:
        return True, "not a look-2 run"
    fp = load(os.path.join(root, run))
    if fp is None:
        return False, f"{run} has no fingerprint.json"
    import screens2_reg as R
    anchors = R.load_look2().get("replay_anchors") or {}      # REPLAY ANCHOR (critique round 6): s101 when not named
    for s101 in sorted({"base2_s101", f"{m['stem']}_s101"}):
        anc = anchors.get(s101, s101)
        reps = [x for x in os.listdir(root) if x.startswith(anc + "_rp") and
                os.path.exists(os.path.join(root, x, "SCORED")) and load(os.path.join(root, x)) is not None and
                key(load(os.path.join(root, x))) == key(fp)]
        if not reps:
            return False, f"no SCORED replay of {anc} at this fingerprint (screens2.py look2 --replay N first)"
    return True, "replays at this fingerprint exist"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("out")
    w.add_argument("--code", required=True)
    w.add_argument("--hashes", required=True)
    s = sub.add_parser("same")
    s.add_argument("a")
    s.add_argument("b")
    gt = sub.add_parser("gate")
    gt.add_argument("root")
    gt.add_argument("run")
    a = ap.parse_args(argv)
    if a.cmd == "gate":
        ok, why = gate(a.root, a.run)
        print(why)
        return 0 if ok else 1
    if a.cmd == "write":
        return write(a.out, gather(a.code, a.hashes))
    fa, fb = load(a.a), load(a.b)
    return 0 if fa is not None and fb is not None and key(fa) == key(fb) else 1


if __name__ == "__main__":
    sys.exit(main())
