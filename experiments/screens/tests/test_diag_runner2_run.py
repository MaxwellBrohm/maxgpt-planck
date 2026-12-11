"""diag_runner2.run() on a fixture runs root (B6-PREP, 2026-12-11): the GAP refusal and that a refusal does not stop
the pass, resume (done jobs skipped, nothing rewritten), the exit codes 0, 1, 2 and 3 with their precedence, the
--only list, the --plans list, the --budget-s stop and the next call, and the code sha256s in every written JSON.
No model is loaded. The checkpoints are real files (torch.save of a step, the run's committed model_cfg and a
one-tensor state dict), read by the runner's own torch.load, final_ckpt, check_ck and sha256. Two seams are stubbed:
bpb.load_model (returns a token naming the checkpoint) and diag_runner2.compute (returns a result naming the run and
job, and raises where a case says so). The stub checks what it is handed (the job is one of jobs_of(run), the model
token is the one load_model gave for that run's checkpoint, the state dict is the checkpoint's), and every test
compares the written results and the stub's call list with what the case expects, so the stub cannot turn a wrong
call, a skipped job or a lost write into a pass. The readings themselves are tested in test_diag_runner2.py and
test_diag_runner.py, not here.
  ~/.venvs/planck/bin/python -m pytest -q experiments/screens/tests/test_diag_runner2_run.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import diag_runner as DR  # noqa: E402
import diag_runner2 as R2  # noqa: E402
import diag_lib as DL  # noqa: E402
import bpb  # noqa: E402  (data_prep, on the path diag_runner set)

BOTH = "screens2_seeds,screens2_look2"
CODE14 = ["experiments/screens/diag_runner.py", "experiments/screens/diag_lib.py", "data_prep/bpb.py",
          "data_prep/bpb_hd.py", "data_prep/evalwin.py", "harness/attn_diag.py", "harness/induction.py",
          "harness/model.py", "harness/blocks.py", "experiments/screens/diag_runner2.py",
          "experiments/screens/diag2_lib.py", "harness/arch2.py", "harness/config.py", "harness/path.py"]
FIELDS = {"run", "exp", "job", "checkpoint", "checkpoint_sha256", "step", "device", "torch", "code_sha256", "seconds",
          "evalset_sha256", "tokenizer_sha256", "result"}
FIN = "final_00007630.pt"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def save(root, run, cfg_of=None, step=7630, marker=None):
    d = os.path.join(root, "SCREENS2", run)
    os.makedirs(d, exist_ok=True)
    torch.save({"step": step, "model_cfg": R2.wanted_cfg(cfg_of or run), "model": {"w": torch.full((2,), 7.0)}},
               os.path.join(d, FIN))
    if marker:
        open(os.path.join(d, marker), "w").close()
    return d


def c6(root, run, job):
    return os.path.join(root, "SCREENS2", run, "c6", f"{job}.json")


def outputs(root):
    """{(run, job): (bytes, mtime_ns)} of every c6 file under root."""
    out, base = {}, os.path.join(root, "SCREENS2")
    for r in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        d = os.path.join(base, r, "c6")
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            p = os.path.join(d, f)
            out[(r, f[:-5])] = (open(p, "rb").read(), os.stat(p).st_mtime_ns)
    return out


class Stub:
    """The two seams. fail: {(run, job)} whose compute raises. tick: fake seconds each compute call adds to clock."""

    def __init__(self, fail=(), clock=None, tick=0.0):
        self.fail, self.clock, self.tick = set(fail), clock, tick
        self.loads, self.calls = [], []

    def load_model(self, ckp, device):
        run = os.path.basename(os.path.dirname(ckp))
        assert os.path.basename(ckp) == FIN and device == "cuda"
        self.loads.append(run)
        return ("MODEL", run), ("CFG", run), None

    def compute(self, job, model, cfg, sd, device, evalset, cache):
        run = model[1]
        assert model == ("MODEL", run) and cfg == ("CFG", run) and self.loads[-1] == run
        assert job in R2.jobs_of(run) and torch.equal(sd["w"], torch.full((2,), 7.0)) and device == "cuda"
        self.calls.append((run, job))
        if self.clock is not None:
            self.clock[0] += self.tick
        if (run, job) in self.fail:
            raise RuntimeError(f"stub failure {run} {job}")
        return {"stub": [run, job]}


@pytest.fixture
def world(tmp_path, monkeypatch):
    assert R2.compute.__module__ == "diag_runner2" and R2.compute.__name__ == "compute"   # the real seam is patched
    stub = Stub()
    monkeypatch.setattr(bpb, "load_model", stub.load_model)
    monkeypatch.setattr(R2, "compute", stub.compute)
    ev = tmp_path / "ev"
    ev.mkdir()
    (ev / "manifest.json").write_text(json.dumps({"evalset_sha256": DL.EVALSET_SHA}))
    return str(tmp_path / "runs"), str(ev), stub, monkeypatch


def cli(root, ev, only, *extra, plans=BOTH):
    args = ["run", "--runs-root", root, "--evalset", ev, "--device", "cuda", "--only", ",".join(only)]
    return R2.main(args + (["--plans", plans] if plans else []) + list(extra))


def test_gap_is_refused_and_the_pass_goes_on(world, capsys):
    root, ev, stub, _ = world
    for r in ("base2_s101", "base2_s102", "base2_s101_rp1"):
        save(root, r)
    gap = save(root, "s021_path_g1_s101", marker="GAP")
    save(root, "s019_ac_g1_s101", cfg_of="base2v8_s101")              # a checkpoint of another config
    only = ["base2_s101", "s009_qkshare_g1_s101", "s019_ac_g1_s101", "s021_path_g1_s101", "base2_s102",
            "base2_s101_rp1"]
    assert cli(root, ev, only) == 2
    out = capsys.readouterr().out
    assert "REFUSED s021_path_g1_s101: GAP in its run directory" in out
    assert "REFUSED s009_qkshare_g1_s101: no run directory" in out
    assert "REFUSED s019_ac_g1_s101: checkpoint step 7630, model_cfg differs" in out
    assert not os.path.exists(os.path.join(gap, "c6")) and sorted(os.listdir(gap)) == ["GAP", FIN]
    assert stub.loads == ["base2_s101", "base2_s102", "base2_s101_rp1"]       # refused runs are never loaded
    want = [(r, j) for r in stub.loads for j in R2.jobs_of(r)]
    assert stub.calls == want and sorted(outputs(root)) == sorted(want)


def test_resume_skips_done_jobs_and_rewrites_nothing(world):
    root, ev, stub, _ = world
    for r in ("base2_s101", "s010_relu2_g2_s101", "base2_s102"):
        save(root, r)
    done = R2.jobs_of("s010_relu2_g2_s101")
    assert done == ["modules2", "ind", "hd", "attn", "dyn2"]
    for j in done:
        os.makedirs(os.path.dirname(c6(root, "s010_relu2_g2_s101", j)), exist_ok=True)
        open(c6(root, "s010_relu2_g2_s101", j), "w").write('{"sentinel": 1}\n')
    os.makedirs(os.path.dirname(c6(root, "base2_s102", "hd")))
    open(c6(root, "base2_s102", "hd"), "w").write('{"sentinel": 2}\n')
    before = outputs(root)
    only = ["base2_s101", "s010_relu2_g2_s101", "base2_s102"]
    assert cli(root, ev, only) == 0
    after = outputs(root)
    assert all(after[k] == before[k] for k in before)                         # bytes and mtimes kept
    assert stub.loads == ["base2_s101", "base2_s102"]                         # the done run is not even loaded
    assert stub.calls == [("base2_s101", j) for j in R2.jobs_of("base2_s101")] + [
        ("base2_s102", j) for j in ("modules2", "ind", "attn")]
    first = dict(after)
    stub.loads.clear(), stub.calls.clear()
    assert cli(root, ev, only) == 0 and stub.loads == [] and stub.calls == [] and outputs(root) == first
    os.remove(c6(root, "base2_s101", "attn"))                                 # a lost file is redone alone
    assert cli(root, ev, only) == 0 and stub.calls == [("base2_s101", "attn")]
    again = outputs(root)
    assert [k for k in again if again[k] != first.get(k)] == [("base2_s101", "attn")]


def test_exit_codes_and_their_precedence(world, capsys):
    root, ev, stub, mp = world
    for r in ("base2_s101", "base2_s102", "s019_ac_g1_s106"):
        save(root, r)
    save(root, "s021_path_g1_s101", marker="GAP")
    stub.fail = {("s019_ac_g1_s106", "hd")}
    assert cli(root, ev, ["base2_s101"]) == 0
    assert cli(root, ev, ["base2_s102", "s019_ac_g1_s106"]) == 1               # a job raised; the rest ran
    out = capsys.readouterr().out
    assert "FAILED s019_ac_g1_s106 hd: RuntimeError: stub failure s019_ac_g1_s106 hd" in out
    got = {j for r, j in outputs(root) if r == "s019_ac_g1_s106"}
    assert got == {"modules2", "ind", "attn"} and not os.path.exists(c6(root, "s019_ac_g1_s106", "hd"))
    assert cli(root, ev, ["s021_path_g1_s101", "s019_ac_g1_s106"]) == 2        # 2 over 1
    assert stub.calls[-1] == ("s019_ac_g1_s106", "hd") and not os.path.exists(c6(root, "s019_ac_g1_s106", "hd"))
    assert R2.main(["run", "--runs-root", root, "--plans", BOTH]) == 2          # no --evalset
    assert R2.main(["run", "--evalset", ev, "--plans", BOTH]) == 2              # no --runs-root
    save(root, "base2_s103")
    n, tok = len(outputs(root)), DL.TOK_SHA
    mp.setattr(DL, "TOK_SHA", "1" * 64)                                        # another tokenizer: refused, nothing
    assert cli(root, ev, ["base2_s103"]) == 2 and len(outputs(root)) == n
    assert "REFUSED tokenizer" in capsys.readouterr().out
    mp.setattr(DL, "TOK_SHA", tok)
    ev_other = os.path.join(os.path.dirname(ev), "ev2")
    os.makedirs(ev_other)
    open(os.path.join(ev_other, "manifest.json"), "w").write(json.dumps({"evalset_sha256": "0" * 64}))
    assert cli(root, ev_other, ["base2_s103"]) == 2 and len(outputs(root)) == n  # another eval set: refused
    assert "REFUSED eval set" in capsys.readouterr().out
    assert cli(root, ev, ["base2_s103"]) == 0 and len(outputs(root)) == n + 4    # the right pins: it runs


def test_only_and_plans(world, capsys):
    root, ev, stub, _ = world
    for r in ("base2_s101", "s019_ac_g1_s106"):
        save(root, r)
    only = ["not_a_run", "base2_s101", "s019_ac_g1_s106"]
    assert cli(root, ev, only, plans=None) == 0                               # default --plans: screens2_seeds only
    out = capsys.readouterr().out
    assert stub.loads == ["base2_s101"] and "not_a_run" not in out and "s019_ac_g1_s106" not in out
    assert {r for r, _ in outputs(root)} == {"base2_s101"}                    # a name in no plan: silently skipped
    assert cli(root, ev, only) == 0 and stub.loads == ["base2_s101", "s019_ac_g1_s106"]   # both plans: the look-2 run
    os.remove(c6(root, "s019_ac_g1_s106", "ind"))
    os.remove(c6(root, "base2_s101", "ind"))
    assert cli(root, ev, only, plans="screens2_look2") == 0                   # that plan alone: its run only
    assert stub.loads == ["base2_s101", "s019_ac_g1_s106", "s019_ac_g1_s106"]
    assert R2.plan_runs(BOTH.split(","))[:3] == ["base2_s101", "base2m8_s101", "base2v8_s101"]
    assert R2.plan_runs(BOTH.split(","))[155:157] == ["base2_s101_rp1", "s009_qkshare_g1_s101_rp1"]
    assert len(R2.plan_runs(BOTH.split(","))) == 191 and "not_a_run" not in R2.plan_runs(BOTH.split(","))


def test_budget_stop_and_the_next_call(world, capsys):
    root, ev, stub, mp = world
    clock = [1000.0]
    mp.setattr(R2, "time", type("T", (), {"time": staticmethod(lambda: clock[0])}))
    stub.clock, stub.tick = clock, 100.0                                      # 100 fake s per job, 400 per run
    for r in ("base2_s101", "base2v8_s101", "base2_s102"):
        save(root, r)
    only = ["base2_s101", "base2v8_s101", "base2_s102"]
    assert cli(root, ev, only, "--budget-s", "150") == 3
    assert "budget: 400 s spent: stopping before base2v8_s101" in capsys.readouterr().out
    one = outputs(root)
    assert {r for r, _ in one} == {"base2_s101"} and stub.loads == ["base2_s101"]
    assert cli(root, ev, only, "--budget-s", "150") == 3                      # the next call resumes, one run on
    two = outputs(root)
    assert {r for r, _ in two} == {"base2_s101", "base2v8_s101"} and all(two[k] == one[k] for k in one)
    assert cli(root, ev, only, "--budget-s", "150") == 0 and stub.loads == only
    assert sorted(stub.calls) == sorted((r, j) for r in only for j in R2.jobs_of(r))
    save(root, "base2_s103")
    save(root, "s021_path_g1_s101", marker="GAP")
    save(root, "base2_s104")
    assert cli(root, ev, ["s021_path_g1_s101", "base2_s103", "base2_s104"], "--budget-s", "150") == 2   # 2 over 3


def test_budget_below_start_up_never_progresses(world, capsys):
    """With the real clock a budget under the runner's start-up (pins, code sha256s) stops before every run, and the
    next call does the same: unlike diag_runner.py, diag_runner2 has no "one run per call first" guard."""
    root, ev, stub, _ = world
    save(root, "base2_s101")
    assert cli(root, ev, ["base2_s101"], "--budget-s", "0") == 3
    assert cli(root, ev, ["base2_s101"], "--budget-s", "0") == 3
    assert outputs(root) == {} and stub.loads == [] and capsys.readouterr().out.count("budget: ") == 2


def test_every_json_carries_the_code_and_pin_sha256s(world):
    root, ev, stub, _ = world
    for r in ("base2_s101", "s021_path_g2_s101", "s016_mos_g2_s101"):
        save(root, r)
    assert R2.CODE == CODE14
    want_code = {p: sha(os.path.join(DR.ROOT, p)) for p in CODE14}
    assert cli(root, ev, ["base2_s101", "s021_path_g2_s101", "s016_mos_g2_s101"]) == 0
    out = outputs(root)
    assert sorted(out) == sorted((r, j) for r in ("base2_s101", "s021_path_g2_s101", "s016_mos_g2_s101")
                                 for j in R2.jobs_of(r))
    assert {j for r, j in out if r == "s021_path_g2_s101"} >= {"path2"} and ("s016_mos_g2_s101", "dyn2") in out
    for (r, j), (b, _) in out.items():
        js = json.loads(b)
        ck = os.path.join(root, "SCREENS2", r, FIN)
        assert set(js) == FIELDS and js["code_sha256"] == want_code, (r, j)
        assert (js["run"], js["exp"], js["job"], js["checkpoint"], js["step"]) == (r, "SCREENS2", j, FIN, 7630)
        assert js["checkpoint_sha256"] == sha(ck) and js["device"] == "cuda" and js["result"] == {"stub": [r, j]}
        assert js["tokenizer_sha256"] == DL.TOK_SHA == sha(DL.TOK_FILE) and js["evalset_sha256"] == DL.EVALSET_SHA
        assert root not in b.decode() and os.path.expanduser("~") not in b.decode()
