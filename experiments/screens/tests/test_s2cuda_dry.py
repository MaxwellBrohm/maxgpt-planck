"""pc2/s2cuda.sh's control flow, dry on the Mac (2026-11-22): the real script against fakes of the PC (HOME, the kit
dir, nvidia-smi, flock, df and the venv's python). No GPU and no model: the fake python answers each step the way the
scenario says, and its smoke2.py refuses an out_dir that is not empty, as gate_smoke.paths does on the PC.
  pass       every step as wanted, S021 fits at m8: "RESULT E setting m8" and "DONE ok"; m4 is never tried.
  m4         the arm is "over" at m8 and fits at m4: "RESULT E setting m4" and "DONE ok" (until 2026-11-22 the m8 smoke's
             run directory made smoke2.py refuse the m4 smoke, so a registered fallback read as "none", a FLAG).
  none       the arm fits at neither: "RESULT E setting none" and "DONE NOT OK".
  b_passes   mutant B passes the parity check (it must fail it): "DONE NOT OK".
  stop       ~/planck/STOP present: nothing runs, "DONE NOT OK".
  b_crash    mutant B's parity run dies in a traceback (rc 1, no "[default_parity] FAIL" line): no catch, "DONE NOT OK"
             (2026-11-22, port review note 4: rc 1 alone read a crash as the mutant caught).
  gpu_busy   the GPU stays above 3,000 MiB under the lock: 30 checks, then "DONE NOT OK" with nothing run (2026-11-22,
             port review note 5: the guard retried forever).
  C bits     (2026-11-30, review nit 1) step C runs test_screen2_path_speed.py in its own pytest process and logs
             "RESULT C bits" with the count of "BITS CHANGED" and "BITS NONDETERMINISTIC" failures and of CUDA-only
             skips; a changed bit, an undecided (nondeterministic) case or a skipped CUDA case is "DONE NOT OK".
Runs under bash (the PC's WSL bash is 5.x; the Mac's PATH bash is 5.x, /bin/bash 3.2 is run too).
"""
from __future__ import annotations

import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SX = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SX))
SCRIPT = os.path.join(SX, "pc2", "s2cuda.sh")
ROPE = "        cos, sin = precompute_rope(cfg.head_dim, cfg.seq_len + cfg.meta_tokens, cfg.rope_theta)"

FAKE_PY = r'''#!{py}
import json, os, sys
a = sys.argv[1:]
sc = json.load(open(os.environ["S2DRY_SCENARIO"]))
log = open(os.environ["S2DRY_CALLS"], "a")
log.write(" ".join(a) + "\n")
if a[0] == "-c" and "import torch" in a[1]:
    print("python 3 torch fake cuda fake"); sys.exit(0)
if a[0] == "-c":
    sys.argv = ["-c"] + a[2:]; exec(compile(a[1], "<-c>", "exec")); sys.exit(0)
if a[0] == "-":
    sys.argv = ["-"] + a[1:]; exec(compile(sys.stdin.read(), "<stdin>", "exec")); sys.exit(0)
if a[0] == "default_parity.py":
    mut = "/mut_b/" in a[a.index("--new") + 1]
    if mut and sc.get("B_crash"):
        print("Traceback (most recent call last):\nRuntimeError: CUDA error: out of memory"); sys.exit(1)
    rc = sc["B_rc"] if mut else sc["A_rc"]
    print("parity", "mutant" if mut else "new"); print("[default_parity] " + ("PASS" if rc == 0 else "FAIL")); sys.exit(rc)
if a[:2] == ["-m", "pytest"]:
    f = a[-1]
    print("fake pytest", f); print(sc.get("pytest_out", {}).get(f, ""), end="")
    print("fake summary " + f); sys.exit(sc.get("pytest_rc_of", {}).get(f, sc.get("pytest_rc", 0)))
if a[0] == "screens2.py":
    st = a[a.index("--setting") + 1]
    open(os.environ["S2DRY_SETTING"], "w").write(st)
    for p in ("../S021_path_attn/configs/s021_path_g1_s1.yaml", f"configs2/base2{st}_s101.yaml"):
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write("fake\n")
    sys.exit(0)
if a[0] == "smoke2.py":
    cfg, scratch, out = a[1], a[a.index("--scratch") + 1], a[a.index("--out") + 1]
    name = os.path.basename(cfg)[:-5]
    od = os.path.join(scratch, "planck_root", "runs", "SCREENS2", name)
    if os.path.isdir(od) and os.listdir(od):
        print(f"refusing: {od} is not empty (a smoke starts fresh)"); sys.exit(1)
    os.makedirs(od, exist_ok=True); open(os.path.join(od, "log.jsonl"), "w").write("{}\n")
    fit = "ok"
    if name == "s021_path_g1_s1":
        fit = sc["fit"][open(os.environ["S2DRY_SETTING"]).read()]
    d = {"mem_fit": fit, "losses_finite": True, "loss_falling": True, "pass": fit == "ok"}
    open(out, "w").write(json.dumps(d) + "\n"); print(json.dumps(d)); sys.exit(0 if d["pass"] else 1)
print("fake python: unexpected", a); sys.exit(3)
'''
FAKES = {
    "nvidia-smi": "#!/bin/sh\necho \"${S2DRY_SMI:-40, 500}\"\n",
    "flock": "#!/bin/sh\nexit 0\n",
    "df": "#!/bin/sh\necho Avail\necho 500G\n",
}


def tgz(path: str, files: dict[str, bytes], dirs: list[str]) -> None:
    with tarfile.open(path, "w:gz") as t:
        for d in dirs:
            i = tarfile.TarInfo("./" + d)
            i.type, i.mode = tarfile.DIRTYPE, 0o755
            t.addfile(i)
        for n, b in files.items():
            i = tarfile.TarInfo("./" + n)
            i.size, i.mode = len(b), 0o644
            t.addfile(i, io.BytesIO(b))


def setup(tmp_path, scenario: dict, stop: bool = False):
    home, kit, fb = tmp_path / "home", tmp_path / "kit", tmp_path / "fakebin"
    for d in (home / "planck" / "logs", home / "planck" / "locks", home / "planck" / "data", home / "planck" / "venv" / "bin",
              kit, fb):
        d.mkdir(parents=True)
    if stop:
        (home / "planck" / "STOP").write_text("")
    model = open(os.path.join(ROOT, "harness", "model.py"), "rb").read()
    assert model.decode().count(ROPE) == 1
    tgz(str(kit / "s2cuda_ref.tgz"), {"COMMIT": b"ref\n", "harness/model.py": model}, ["harness"])
    tgz(str(kit / "s2cuda_new.tgz"), {"COMMIT": b"new\n", "harness/model.py": model},
        ["harness", "experiments", "experiments/screens", "experiments/screens/configs2", "experiments/S021_path_attn",
         "experiments/S021_path_attn/configs"])
    subprocess.run(["shasum", "-a", "256", "s2cuda_ref.tgz", "s2cuda_new.tgz"], cwd=kit, check=True,
                   stdout=open(kit / "s2cuda.sha256", "w"))
    shutil.copy(SCRIPT, kit / "s2cuda.sh")
    py = home / "planck" / "venv" / "bin" / "python"
    py.write_text(FAKE_PY.replace("{py}", sys.executable))
    for n, body in FAKES.items():
        (fb / n).write_text(body)
    for f in [py] + [fb / n for n in FAKES]:
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    sc = tmp_path / "scenario.json"
    sc.write_text(json.dumps(scenario))
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(HOME=str(home), PATH=f"{fb}:{os.environ['PATH']}", S2DRY_SCENARIO=str(sc),
               S2DRY_CALLS=str(tmp_path / "calls.txt"), S2DRY_SETTING=str(tmp_path / "setting.txt"))
    return home, kit, env


def run(tmp_path, scenario, bash="bash", stop=False, timeout=300, **extra) -> tuple[str, str]:
    home, kit, env = setup(tmp_path, scenario, stop)
    env.update(extra)
    subprocess.run([bash, str(kit / "s2cuda.sh")], env=env, capture_output=True, text=True, timeout=timeout)
    log = (home / "planck" / "logs" / "s2cuda.log").read_text()
    calls = (tmp_path / "calls.txt").read_text() if (tmp_path / "calls.txt").exists() else ""
    return log, calls


def results(log: str) -> list[str]:
    return [line.split(" ", 2)[2] for line in log.splitlines() if " RESULT " in line or " DONE " in line]


OK = {"A_rc": 0, "B_rc": 1, "fit": {"m8": "ok", "m4": "ok"}}


@pytest.mark.parametrize("bash", ["bash", "/bin/bash"])
def test_all_pass_at_m8(tmp_path, bash):
    if not shutil.which(bash):
        pytest.skip(f"{bash} unavailable")
    log, calls = run(tmp_path, OK, bash)
    r = results(log)
    assert "RESULT E setting m8 (want m8 or m4; none is a FLAG for S021)" in r and r[-1] == "DONE ok", log
    assert "--setting m4" not in calls
    assert sum(1 for x in r if x.startswith("RESULT D ")) == 8    # 5 arms, S017, then the arm and base2m8
    (w,) = list((tmp_path / "home" / "planck" / "dev").iterdir())
    assert "        torch.rand(1)\n" + ROPE in (w / "mut_b" / "harness" / "model.py").read_text()   # mutant B applied


def test_m4_fallback_when_m8_is_over(tmp_path):
    log, calls = run(tmp_path, {**OK, "fit": {"m8": "over", "m4": "ok"}})
    r = results(log)
    assert "RESULT E m8 arm: mem_fit finite falling = over True True" in r
    assert "RESULT E m4 arm: mem_fit finite falling = ok True True" in r, log
    assert "RESULT E setting m4 (want m8 or m4; none is a FLAG for S021)" in r and r[-1] == "DONE ok", log


def test_none_fits_is_a_flag(tmp_path):
    log, _ = run(tmp_path, {**OK, "fit": {"m8": "over", "m4": "over"}})
    r = results(log)
    assert "RESULT E setting none (want m8 or m4; none is a FLAG for S021)" in r and r[-1] == "DONE NOT OK", log


def test_mutant_b_passing_fails_the_kit(tmp_path):
    log, _ = run(tmp_path, {**OK, "B_rc": 0})
    r = results(log)
    assert any(x.startswith("RESULT B rc 0 (want 1 and a FAIL line)") for x in r) and r[-1] == "DONE NOT OK"


def test_a_crashed_mutant_b_is_no_catch(tmp_path):
    log, _ = run(tmp_path, {**OK, "B_crash": True})
    r = results(log)
    assert any(x.startswith("RESULT B rc 1 (want 1 and a FAIL line) RuntimeError") for x in r), log
    assert r[-1] == "DONE NOT OK", log


def test_a_busy_gpu_stops_after_30_checks(tmp_path):
    log, calls = run(tmp_path, OK, timeout=60, S2DRY_SMI="40, 5000", S2CUDA_GPU_WAIT_S="0")
    assert log.count("gpu.lock held but GPU 40 C, 5000 MiB in use") == 30, log[-2000:]
    assert "STOP: GPU hot or busy at 30 checks under the lock" in log and log.rstrip().endswith("DONE NOT OK")
    assert "default_parity.py" not in calls and " RESULT " not in log


def test_stop_file_runs_nothing(tmp_path):
    log, calls = run(tmp_path, OK, stop=True)
    assert "STOP: ~/planck/STOP present" in log and log.rstrip().endswith("DONE NOT OK") and calls == ""

BITS = "test_screen2_path_speed.py"
CHANGED = ("E           AssertionError: BITS CHANGED logits cuda T 300 C 64 torch.float32: V1 repeats bitwise here and the "
           "new form differs (a real change)\n")
UNDECIDED = ("E           AssertionError: BITS NONDETERMINISTIC model cuda: V1 against V1 differs on this device (run-to-run "
             "nondeterminism, not a code change; the test cannot decide)\n")
SKIPS = "SKIPPED [24] test_screen2_path_speed.py:144: CUDA only (the 5070: kit step C)\n"

def test_c_bits_runs_in_its_own_process(tmp_path):
    log, calls = run(tmp_path, OK)
    assert f"-m pytest -q -p no:cacheprovider -rs {BITS}\n" in calls        # alone: CUBLAS_WORKSPACE_CONFIG takes effect
    r = results(log)
    assert f"RESULT C bits rc 0 (want 0) changed 0 nondeterministic 0 cuda-skips 0 (want 0 0 0) fake summary {BITS}" in r
    assert r[-1] == "DONE ok", log

@pytest.mark.parametrize("out,rc,want", [(CHANGED, 1, "changed 1 nondeterministic 0 cuda-skips 0"),
                                         (UNDECIDED, 1, "changed 0 nondeterministic 1 cuda-skips 0"),
                                         (CHANGED + UNDECIDED, 1, "changed 1 nondeterministic 1 cuda-skips 0"),
                                         (SKIPS, 0, "changed 0 nondeterministic 0 cuda-skips 1")])
def test_c_bits_red_or_skipped_is_not_ok(tmp_path, out, rc, want):
    log, _ = run(tmp_path, {**OK, "pytest_out": {BITS: out}, "pytest_rc_of": {BITS: rc}})
    r = results(log)
    assert f"RESULT C bits rc {rc} (want 0) {want} (want 0 0 0) fake summary {BITS}" in r, log
    assert r[-1] == "DONE NOT OK", log
