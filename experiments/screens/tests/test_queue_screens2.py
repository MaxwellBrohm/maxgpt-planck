"""Batch 2's queue (queue_screens2.sh, qlib_screens2.sh, screens2_waiter.sh) end to end on the Mac: a committed stub code
tree (real copies of the queue scripts, E2's queue_lib.sh, score_sync.py, bpb_lines.py, durable.py, gpu_sampler2.py and
fingerprint2.py; stubs for train.py, preflight.py, bpb.py and screens2.py check) and stub flock, df, sha256sum and
nvidia-smi on PATH. No model, no GPU.
  queue    its own state under runs/SCREENS2 (log queue_screens2.txt, marks, status): a wait_mark on batch 1's form, the
           runs trained and scored in plan order, marks written, batch 1's runs/SCREENS untouched; every run gets
           fingerprint.json and gpu_others.jsonl (the sampler stopped when the run returns); a check refusal, a look-2
           run without its replays, and a resume at another fingerprint each stop the queue with a logged reason
  waiter   DONE on a clean end, AGAIN after "gpu.lock not free after 2 h" (at most S2_MAXR times), GIVEUP otherwise
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SX = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SX))
REAL = ["experiments/screens/queue_screens2.sh", "experiments/screens/qlib_screens.sh", "experiments/screens/qlib_screens2.sh",
        "experiments/screens/score_sync.py", "experiments/screens/gpu_sampler2.py", "experiments/screens/fingerprint2.py",
        "experiments/screens/screens2_reg.py", "experiments/screens/screens2_waiter.sh", "experiments/E2_lr_transfer/queue_lib.sh",
        "experiments/E2_lr_transfer/bpb_lines.py", "harness/durable.py"]
TRAIN = '''import os, re, sys
cfg = sys.argv[1]; out = re.search(r"^out_dir: (.+)$", open(cfg).read(), re.M)[1]
os.makedirs(out, exist_ok=True)
open(os.path.join(os.environ["STUB_LOG"]), "a").write("train " + os.path.basename(cfg) + "\\n")
for n in ("ckpt_00007344", "ckpt_00007497", "final_00007630"):
    open(os.path.join(out, n + ".pt"), "w").write("x")
'''
PREFLIGHT = '''import json, sys
a = sys.argv; out = a[a.index("--out") + 1]
json.dump({"runs": [{"refusals": [], "schedule": {"mode": "full"}}]}, open(out, "w"))
'''
BPB = '''import json, os, sys
a = sys.argv[1:]; out = a[a.index("--out") + 1]; ck = os.path.basename(a[0])[:-3]
sets = {s: {"bits": 100.0, "bytes": 80, "tokens": 30, "windows": 2, "bpb": 1.25, "truncated": 0}
        for s in ("oasst2", "cccc", "gutenberg", "wikimedia")}
json.dump({"checkpoint": ck + ".pt", "step": int(ck.split("_")[1]), "tokens_trained": 1, "evalset_sha256": "e" * 64,
           "tokenizer": {"sha256": "t" * 64}, "precision": "fp32", "max_windows": None, "sets": sets}, open(out, "w"))
'''
CHECK = '''import os, sys
sys.exit(1 if sys.argv[2] in os.environ.get("STUB_REFUSE", "").split(",") else 0)
'''


def git(cwd, *a):
    env = {**os.environ, "DEVELOPER_DIR": "/Library/Developer/CommandLineTools", "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=fixture", "-c", "init.defaultBranch=main", *a],
                          cwd=cwd, env=env, capture_output=True, text=True, check=True).stdout.strip()


def tree(tmp, runs, ph):
    code = tmp / "code"
    for rel in REAL:
        os.makedirs(code / os.path.dirname(rel), exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), code / rel)
    for rel, txt in (("harness/train.py", TRAIN), ("experiments/E2_lr_transfer/preflight.py", PREFLIGHT),
                     ("data_prep/bpb.py", BPB), ("experiments/screens/screens2.py", CHECK)):
        os.makedirs(code / os.path.dirname(rel), exist_ok=True)
        (code / rel).write_text(txt)
    for r in runs:
        d = code / ("experiments/screens/configs2" if r.startswith("base2") else "experiments/S011_multipliers/configs")
        os.makedirs(d, exist_ok=True)
        (d / f"{r}.yaml").write_text(f"name: {r}\nout_dir: {ph}/runs/SCREENS2/{r}\n")
    git(code, "init", "-q")
    git(code, "add", "-A")
    git(code, "commit", "-q", "-m", "fixture")
    return code


def stubs(tmp, wait_rc=0):
    b = tmp / "bin"
    os.makedirs(b, exist_ok=True)
    files = {"flock": f'#!/bin/sh\ncase "$*" in *"-w 7200"*) exit {wait_rc};; esac\nexit 0\n',
             "sha256sum": '#!/bin/sh\nexec shasum -a 256 "$@"\n', "df": '#!/bin/sh\necho Avail; echo 100G\n',
             "nvidia-smi": '#!/bin/sh\ncase "$*" in *temperature*) echo 50;; *name,driver*) echo "TestGPU, 5";;\n'
                           '  *compute-apps*) ;; *memory.used,util*) echo "100, 5";; *) echo 100;; esac\n'}
    for n, t in files.items():
        (b / n).write_text(t)
        os.chmod(b / n, 0o755)


def run(tmp, plan_lines, runs, refuse="", wait_rc=0, waiter=False, maxr="2"):
    ph = tmp / "ph"
    code = tree(tmp, runs, ph)
    stubs(tmp, wait_rc)
    plans = code / "experiments" / "screens" / "plans2"
    os.makedirs(plans, exist_ok=True)
    (plans / "p.txt").write_text("\n".join(plan_lines) + "\n")
    git(code, "add", "-A")
    git(code, "commit", "-q", "-m", "plan")
    env = {**os.environ, "PLANCK_HOME": str(ph), "PLANCK_PY": sys.executable, "PLANCK_NVIDIA_SMI": "nvidia-smi",
           "PATH": f"{tmp / 'bin'}:{os.environ['PATH']}", "QUEUE_POLL_S": "0", "QUEUE_WAIT_S": "0", "SAMPLER_EVERY": "0.2",
           "STUB_LOG": str(tmp / "stub.log"), "STUB_REFUSE": refuse, "S2_HOME": str(ph), "S2_MAXR": maxr,
           "DEVELOPER_DIR": "/Library/Developer/CommandLineTools"}
    os.makedirs(ph / "runs" / "SCREENS2" / "marks", exist_ok=True)
    os.makedirs(ph / "logs", exist_ok=True)
    (ph / "runs" / "SCREENS2" / "marks" / "SCREENS2_PRECONDITIONS_OK").touch()
    sx = code / "experiments" / "screens"
    cmd = (["/bin/bash", str(sx / "screens2_waiter.sh"), str(code), "p"] if waiter else
           ["/bin/bash", str(sx / "queue_screens2.sh"), "--code", str(code), "--plan", str(plans / "p.txt")])
    rc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120).returncode
    log = (ph / "runs" / "SCREENS2" / "queue_screens2.txt").read_text()
    wlog = (ph / "logs" / "screens2_waiter.log").read_text() if waiter else ""
    return rc, log, wlog, ph


PLAN = ["# fixture", "wait_mark SCREENS2 SCREENS2 PRECONDITIONS OK", "train base2_s101", "train s011_mult_g1_s101",
        "mark SCREENS2 SEEDS DONE"]


def test_queue_runs_marks_and_records(tmp_path):
    rc, log, _, ph = run(tmp_path, PLAN, ["base2_s101", "s011_mult_g1_s101"])
    assert rc == 0 and "seen SCREENS2: SCREENS2 PRECONDITIONS OK" in log and log.rstrip().endswith("plan finished: p.txt")
    out = ph / "runs" / "SCREENS2"
    assert (out / "marks" / "SCREENS2_SEEDS_DONE").exists() and not (ph / "runs" / "SCREENS").exists()
    for r in ("base2_s101", "s011_mult_g1_s101"):
        assert (out / r / "SCORED").exists() and (out / r / "SAMPLER_STOP").exists()
        fp = json.load(open(out / r / "fingerprint.json"))
        assert len(fp["commit"]) == 40 and fp["gpu"] == "TestGPU" and fp["driver"] == "5"
        recs = [json.loads(x) for x in open(out / r / "gpu_others.jsonl")]
        assert recs and all("others" in x and x["card"] == "100, 5" for x in recs)
    st = [json.loads(x) for x in open(out / "status.jsonl")]
    assert [s["run"] for s in st] == ["base2_s101", "s011_mult_g1_s101"] and all(s["exp"] == "SCREENS2" for s in st)


def test_check_refusal_stops(tmp_path):
    rc, log, _, ph = run(tmp_path, PLAN, ["base2_s101", "s011_mult_g1_s101"], refuse="s011_mult_g1_s101")
    assert rc == 1 and "screens2 check refused s011_mult_g1_s101" in log and "queue stops at: train s011" in log


def test_look2_run_needs_its_replays(tmp_path):
    plan = PLAN[:2] + ["train base2_s106"]
    rc, log, _, ph = run(tmp_path, plan, ["base2_s106"])
    assert rc == 1 and "look-2 gate refused base2_s106: no SCORED replay of base2_s101" in log
    plan = PLAN[:2] + ["train base2_s101", "train base2_s101_rp1", "train base2_s106"]
    rc, log, _, ph = run(tmp_path / "b", plan, ["base2_s101", "base2_s101_rp1", "base2_s106"])
    assert rc == 0 and (ph / "runs" / "SCREENS2" / "base2_s106" / "SCORED").exists()


def test_resume_at_another_fingerprint_stops(tmp_path):
    ph = tmp_path / "ph"
    d = ph / "runs" / "SCREENS2" / "base2_s101"
    os.makedirs(d)
    (d / "fingerprint.json").write_text(json.dumps({"commit": "0" * 40, "code_list_sha256": "x"}))
    rc, log, _, _ = run(tmp_path, PLAN, ["base2_s101", "s011_mult_g1_s101"])
    assert rc == 1 and "fingerprint changed" in log


def test_waiter_done_again_giveup(tmp_path):
    rc, _, wlog, _ = run(tmp_path, PLAN, ["base2_s101", "s011_mult_g1_s101"], waiter=True)
    assert rc == 0 and "DONE [" in wlog
    rc, log, wlog, _ = run(tmp_path / "b", PLAN, ["base2_s101", "s011_mult_g1_s101"], wait_rc=1, waiter=True)
    assert rc == 1 and wlog.count("AGAIN [") == 3 and "relaunch 2 of p" in wlog and "GIVEUP: 2 relaunches" in wlog
    assert log.count("gpu.lock not free after 2 h") == 3
    rc, _, wlog, _ = run(tmp_path / "c", PLAN, ["base2_s101", "s011_mult_g1_s101"], refuse="base2_s101", waiter=True)
    assert rc == 1 and "GIVEUP [" in wlog and "relaunch" not in wlog
