"""diag_runner2.run() on a fixture runs root (B6-PREP, 2026-12-11; fix pass 2026-12-12). What the tests assert, each
with the mutant of mutants_b6run.py it is watched failing on: each refusal of final_ckpt (GAP, DIVERGED,
rc12_eval.jsonl, no final, two finals, a wrongly named final) and check_ck's step and config refusals, each with the
pass going on; resume (done jobs skipped, nothing rewritten); the exit codes 0, 1, 2 and 3 and the precedences 2 over
1, 2 over 3 and 1 over 3; a job raising RuntimeError or AssertionError; --only, --plans, --device, the --budget-s stop
and the next call, a done run not stopping on the budget; the code and pin sha256s in the JSONs the tests write; and
the registered pass from the two plan files (190 runs without the GAP run, the joined list's length and sha256, the
per-job counts with dyn2 on 31 and path2 on 14, their sum 805, path2 for S021's own BASE).
No model is loaded. The checkpoints are real files (torch.save of a step, the run's committed model_cfg and a
one-tensor state dict), read by the runner's own torch.load, final_ckpt, check_ck and sha256. Two seams are stubbed:
bpb.load_model (returns a token naming the checkpoint) and diag_runner2.compute (returns a result naming the run and
job, and raises where a case says so). The stub checks what it is handed (the checkpoint's name and the device given
to load_model; the job is one of jobs_of(run), the model token is the one load_model gave for that run's checkpoint,
the state dict is the checkpoint's, the device and the eval set are the call's, the cache is a dict) and records
each failed check in stub.bad instead of raising, so run()'s "except Exception" cannot turn one into a FAILED line;
each test that uses the stub asserts stub.bad empty at its end. Of these checks, the eval set's and load_model's
device are the ones a mutant breaks (c_evalset_wrong, c_device_load_cuda). cli() returns the name of an exception
that escapes main() instead of raising it, so such an escape fails the exit-code assertion (b6r_no_final_accepted,
c_except_runtime_only). The readings themselves are tested in test_diag_runner2.py and test_diag_runner.py, not here.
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
GAPRUN = "s021_path_g1_s101"
ONLY_SHA = "98409e580d1eaa4bef41b1d7f90afe1ece6347003b80943c0ec35529829a1d7e"   # the entry's --only list


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def save(root, run, cfg_of=None, step=7630, marker=None, name=FIN):
    d = os.path.join(root, "SCREENS2", run)
    os.makedirs(d, exist_ok=True)
    torch.save({"step": step, "model_cfg": R2.wanted_cfg(cfg_of or run), "model": {"w": torch.full((2,), 7.0)}},
               os.path.join(d, name))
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
    """The two seams. fail: {(run, job): exception class} whose compute raises. tick: fake seconds each compute call
    adds to clock. bad: every failed check of the stub's own, recorded and never raised."""

    def __init__(self, ev, fail=None, clock=None, tick=0.0):
        self.ev, self.device, self.fail, self.clock, self.tick = ev, "cuda", dict(fail or {}), clock, tick
        self.loads, self.calls, self.bad = [], [], []

    def check(self, ok, what):
        if not ok:
            self.bad.append(what)

    def load_model(self, ckp, device):
        run = os.path.basename(os.path.dirname(ckp))
        self.check(os.path.basename(ckp) == FIN, f"load_model got {os.path.basename(ckp)}")
        self.check(device == self.device, f"load_model device {device}, not {self.device}")
        self.loads.append(run)
        return ("MODEL", run), ("CFG", run), None

    def compute(self, job, model, cfg, sd, device, evalset, cache):
        run = model[1]
        self.check(model == ("MODEL", run) and cfg == ("CFG", run) and self.loads[-1:] == [run], f"model {run} {job}")
        self.check(job in R2.jobs_of(run), f"job {job} not in jobs_of({run})")
        self.check(isinstance(sd, dict) and "w" in sd and torch.equal(sd["w"], torch.full((2,), 7.0)), f"sd {run}")
        self.check(device == self.device, f"compute device {device}, not {self.device}")
        self.check(evalset == self.ev, f"compute evalset {evalset}, not {self.ev}")
        self.check(type(cache) is dict, f"compute cache {type(cache).__name__}")
        self.calls.append((run, job))
        if self.clock is not None:
            self.clock[0] += self.tick
        if (run, job) in self.fail:
            raise self.fail[(run, job)](f"stub failure {run} {job}")
        return {"stub": [run, job]}


@pytest.fixture
def world(tmp_path, monkeypatch):
    assert R2.compute.__module__ == "diag_runner2" and R2.compute.__name__ == "compute"   # the real seam is patched
    ev = tmp_path / "ev"
    ev.mkdir()
    (ev / "manifest.json").write_text(json.dumps({"evalset_sha256": DL.EVALSET_SHA}))
    stub = Stub(str(ev))
    monkeypatch.setattr(bpb, "load_model", stub.load_model)
    monkeypatch.setattr(R2, "compute", stub.compute)
    return str(tmp_path / "runs"), str(ev), stub, monkeypatch


def cli(root, ev, only, *extra, plans=BOTH, device="cuda"):
    """main()'s exit code; an exception escaping main() (a traceback, exit 1 as a process) comes back as its name."""
    args = ["run", "--runs-root", root, "--evalset", ev, "--device", device, "--only", ",".join(only)]
    try:
        return R2.main(args + (["--plans", plans] if plans else []) + list(extra))
    except Exception as e:
        return f"raised {type(e).__name__}: {e}"


REFUSALS = [   # id, markers in the run directory, {final file: its step}, the refusal after "REFUSED <run>: "
    ("markgap", ["GAP"], {FIN: 7630}, "GAP in its run directory"),
    ("markdiverged", ["DIVERGED"], {FIN: 7630}, "DIVERGED in its run directory"),
    ("markrc12", ["rc12_eval.jsonl"], {FIN: 7630}, "rc12_eval.jsonl in its run directory"),
    ("nofinal", ["ckpt_00007000.pt"], {}, "[], want exactly final_00007630.pt"),
    ("twofinals", [], {"final_00003815.pt": 3815, FIN: 7630},
     "['final_00003815.pt', 'final_00007630.pt'], want exactly final_00007630.pt"),
    ("wrongname", [], {"final_00007629.pt": 7630}, "['final_00007629.pt'], want exactly final_00007630.pt"),
]


@pytest.mark.parametrize("markers,finals,why", [c[1:] for c in REFUSALS], ids=[c[0] for c in REFUSALS])
def test_gap_is_refused_and_the_pass_goes_on(world, capsys, markers, finals, why):
    root, ev, stub, _ = world
    for r in ("base2_s101", "base2_s102", "base2_s101_rp1"):
        save(root, r)
    bad = os.path.join(root, "SCREENS2", GAPRUN)
    os.makedirs(bad)
    for name, step in finals.items():
        save(root, GAPRUN, step=step, name=name)
    for m in markers:
        open(os.path.join(bad, m), "w").close()
    save(root, "s019_ac_g1_s101", cfg_of="base2v8_s101")              # a checkpoint of another config
    save(root, "base2_s103", step=7629)                                # a checkpoint of another step
    only = ["base2_s101", "s009_qkshare_g1_s101", "s019_ac_g1_s101", GAPRUN, "base2_s102", "base2_s103",
            "base2_s101_rp1"]
    assert cli(root, ev, only) == 2
    out = capsys.readouterr().out
    assert f"REFUSED {GAPRUN}: {why}\n" in out
    assert "REFUSED s009_qkshare_g1_s101: no run directory" in out
    assert "REFUSED s019_ac_g1_s101: checkpoint step 7630, model_cfg differs" in out
    assert "REFUSED base2_s103: checkpoint step 7629, model_cfg differs from its config in []" in out
    assert not os.path.exists(os.path.join(bad, "c6")) and sorted(os.listdir(bad)) == sorted(markers + list(finals))
    assert stub.loads == ["base2_s101", "base2_s102", "base2_s101_rp1"]       # refused runs are never loaded
    want = [(r, j) for r in stub.loads for j in R2.jobs_of(r)]
    assert stub.calls == want and sorted(outputs(root)) == sorted(want)
    assert stub.bad == []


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
    assert stub.bad == []


def test_exit_codes_and_their_precedence(world, capsys):
    root, ev, stub, mp = world
    for r in ("base2_s101", "base2_s102", "s019_ac_g1_s106"):
        save(root, r)
    save(root, GAPRUN, marker="GAP")
    stub.fail = {("s019_ac_g1_s106", "hd"): RuntimeError, ("s019_ac_g1_s106", "attn"): AssertionError}
    assert cli(root, ev, ["base2_s101"]) == 0
    assert cli(root, ev, ["base2_s102", "s019_ac_g1_s106"]) == 1               # two jobs raised; the rest ran
    out = capsys.readouterr().out
    assert "FAILED s019_ac_g1_s106 hd: RuntimeError: stub failure s019_ac_g1_s106 hd" in out
    assert "FAILED s019_ac_g1_s106 attn: AssertionError: stub failure s019_ac_g1_s106 attn" in out
    got = {j for r, j in outputs(root) if r == "s019_ac_g1_s106"}
    assert got == {"modules2", "ind"} and not os.path.exists(c6(root, "s019_ac_g1_s106", "hd"))
    assert cli(root, ev, [GAPRUN, "s019_ac_g1_s106"]) == 2                     # 2 over 1
    assert stub.calls[-2:] == [("s019_ac_g1_s106", "hd"), ("s019_ac_g1_s106", "attn")]
    assert not os.path.exists(c6(root, "s019_ac_g1_s106", "hd"))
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
    assert stub.bad == []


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
    assert stub.bad == []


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
    save(root, GAPRUN, marker="GAP")
    save(root, "base2_s104")
    assert cli(root, ev, [GAPRUN, "base2_s103", "base2_s104"], "--budget-s", "150") == 2   # 2 over 3
    save(root, "base2_s105")
    save(root, "base2v8_s105")
    stub.fail = {("base2_s105", "hd"): RuntimeError}
    capsys.readouterr()
    assert cli(root, ev, ["base2_s105", "base2v8_s105"], "--budget-s", "150") == 1        # 1 over 3
    out = capsys.readouterr().out
    assert "FAILED base2_s105 hd" in out and "budget: 400 s spent: stopping before base2v8_s105" in out
    assert stub.bad == []


def test_budget_below_start_up_never_progresses(world, capsys):
    """With the real clock a budget under the runner's start-up (pins, code sha256s) stops before every run, and the
    next call does the same: unlike diag_runner.py, diag_runner2 has no "one run per call first" guard. A run whose
    jobs are all done is skipped before the budget is checked, so the same budget then ends with exit 0."""
    root, ev, stub, _ = world
    save(root, "base2_s101")
    assert cli(root, ev, ["base2_s101"], "--budget-s", "0") == 3
    assert cli(root, ev, ["base2_s101"], "--budget-s", "0") == 3
    assert outputs(root) == {} and stub.loads == [] and capsys.readouterr().out.count("budget: ") == 2
    assert cli(root, ev, ["base2_s101"]) == 0 and len(outputs(root)) == 4
    assert cli(root, ev, ["base2_s101"], "--budget-s", "0") == 0                 # done: no budget stop
    assert "budget: " not in capsys.readouterr().out and stub.loads == ["base2_s101"]
    assert stub.bad == []


def test_every_json_carries_the_code_and_pin_sha256s(world):
    root, ev, stub, _ = world
    runs = ("base2_s101", "base2m8_s101", "s021_path_g2_s101", "s016_mos_g2_s101")
    for r in runs:
        save(root, r)
    assert R2.CODE == CODE14
    want_code = {p: sha(os.path.join(DR.ROOT, p)) for p in CODE14}
    assert cli(root, ev, list(runs)) == 0
    out = outputs(root)
    assert sorted(out) == sorted((r, j) for r in runs for j in R2.jobs_of(r))
    assert ("s021_path_g2_s101", "path2") in out and ("base2m8_s101", "path2") in out   # S021's arm and own BASE
    assert ("s016_mos_g2_s101", "dyn2") in out
    for (r, j), (b, _) in out.items():
        js = json.loads(b)
        ck = os.path.join(root, "SCREENS2", r, FIN)
        assert set(js) == FIELDS and js["code_sha256"] == want_code, (r, j)
        assert (js["run"], js["exp"], js["job"], js["checkpoint"], js["step"]) == (r, "SCREENS2", j, FIN, 7630)
        assert js["checkpoint_sha256"] == sha(ck) and js["device"] == "cuda" and js["result"] == {"stub": [r, j]}
        assert js["tokenizer_sha256"] == DL.TOK_SHA == sha(DL.TOK_FILE) and js["evalset_sha256"] == DL.EVALSET_SHA
        assert root not in b.decode() and os.path.expanduser("~") not in b.decode()
    save(root, "base2_s102")
    stub.device = "cpu"                                                        # --device reaches load_model too
    assert cli(root, ev, ["base2_s102"], device="cpu") == 0
    assert {json.loads(b)["device"] for (r, _), (b, _) in outputs(root).items() if r == "base2_s102"} == {"cpu"}
    assert stub.bad == []


def test_the_registered_pass_totals():
    """The entry's run list and counts, from the two plan files as the runner walks them."""
    runs = [r for r in R2.plan_runs(BOTH.split(",")) if r != GAPRUN]
    text = ",".join(runs)
    assert (len(runs), len(text), hashlib.sha256(text.encode()).hexdigest()) == (190, 3334, ONLY_SHA)
    jobs = {r: R2.jobs_of(r) for r in runs}
    count = {j: sum(j in v for v in jobs.values()) for j in ("modules2", "ind", "hd", "attn", "dyn2", "path2")}
    assert count == {"modules2": 190, "ind": 190, "hd": 190, "attn": 190, "dyn2": 31, "path2": 14}
    assert sum(len(v) for v in jobs.values()) == 805
    assert R2.jobs_of("base2m8_s101") == ["modules2", "ind", "hd", "attn", "path2"]     # S021's own BASE
