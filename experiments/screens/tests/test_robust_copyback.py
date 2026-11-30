"""robust_copyback.sh (SCREENS.txt AMENDMENT SEEDS-103-105's copy-back, two phases) on a fixture HOME with the PC's real
layout: ~/planck/runs/SCREENS (the 60 run directories with made-up files, a queue log and a code list the fixture
repo's registered tree satisfies) and ~/planck/qcode/<commit12>/ clones made as launch_screens.sh and chain_waiter.sh
make them. Each phase runs under every bash present (PATH bash and /bin/bash) and its output is fed to robust_read.py
record, check and read. Made-up values only; written 2026-11-30 before any robustness value was read.
  ~/.venvs/planck/bin/python -m pytest -q experiments/screens/tests/test_robust_copyback.py
"""
import hashlib, json, os, shutil, subprocess, sys  # noqa: E401

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import robust_read as R  # noqa: E402
import screens_lib as L  # noqa: E402
import test_robust_read as TR  # noqa: E402

SCRIPT = os.path.join(L.HERE, "robust_copyback.sh")
BASHES = sorted({os.path.realpath(b) for b in (shutil.which("bash"), "/bin/bash") if b and os.path.exists(b)})
RECORDS = {"queue_screens.txt", "queue_sha256.txt", "state.txt", "rc12.txt", "final_sha256.txt", "no_final.txt"}
LIST = f"code_lists/code_sha256_{TR.T_LIST}.txt"
VALUE_NAMES = ("bpb.jsonl", "diag.jsonl", "log.jsonl", ".json", ".tar")
REC_PATHS = ["harness/train.py"]                     # the C6 code files the fixture record hashes (git show)
NO_FINAL = {"s001_nogate_g1_s103": "DIVERGED", "s002_novres_g1_s105": "DIVERGED+GAP", "s007_smear_g1_s104": "GAP",
            "s003_adamw_e3_r2_s104": "none", "s004_canonac_g1_s105": "absent"}


def env(home, out):
    e = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return dict(e, HOME=str(home), OUT=str(out), COPYFILE_DISABLE="1")     # macOS tar: no AppleDouble entries


def clone(src, dst, rev):
    """launch_screens.sh's and chain_waiter.sh's clone: git clone of the bundle into qcode/<commit12>, checkout REF."""
    TR.gitc(os.path.dirname(dst), "clone", "-q", src, dst)
    TR.gitc(dst, "checkout", "-q", rev)


def make_home(root, no_final=None):
    """-> (home, repo, one, want, record code): the PC's ~/planck as the scripts leave it."""
    repo, one, two, want = TR.code_repo(root)
    code = {p: hashlib.sha256(TR.CODE_FILES[p].encode()).hexdigest() for p in REC_PATHS}
    home = root / "home"
    runs = home / "planck" / "runs" / "SCREENS"
    TR.tree(runs, code_new=code)
    for n in R.READ_RUNS:
        (runs / n / R.FINAL).write_bytes(n.encode())       # its sha256 is TR.ck_of(n), the C6 JSONs' checkpoint
        (runs / n / "train.out").write_text("not copied\n")
        os.makedirs(runs / n / "bpb", exist_ok=True)
        (runs / n / "bpb" / "final_00007630.json").write_text("{}\n")
    for n, st in (no_final or {}).items():          # never scored; C6 JSONs kept only for the GAP run (check 2)
        for f in [R.FINAL, "bpb.jsonl"]:
            os.remove(runs / n / f)
        if st != "GAP":
            shutil.rmtree(runs / n / "c6")
        if st == "absent":
            shutil.rmtree(runs / n)
        for m in ("DIVERGED", "GAP"):
            if m in st.split("+"):
                (runs / n / m).write_text("")
    os.makedirs(runs / "other_s1")                            # a run directory the reading never opens
    copy = TR.queue_copy(root, one)                           # the same queue log and code list the PC queue wrote
    shutil.copy(os.path.join(copy, "queue_screens.txt"), runs / "queue_screens.txt")
    shutil.copy(os.path.join(copy, LIST), runs / os.path.basename(LIST))
    os.makedirs(home / "planck" / "logs")
    (home / "planck" / "logs" / "robust_waiter.log").write_text("step 3: the C6 runner's robust group\n")
    qc = home / "planck" / "qcode"
    os.makedirs(qc)
    clone(repo, str(qc / one[:12]), one)                      # the robust clone: plans under experiments/screens
    other = qc / two[:12]                                     # not a robust clone: robustness_k5.txt at its root only
    clone(repo, str(other), two)
    os.remove(other / "experiments/screens/plans/robustness_k5.txt")
    os.makedirs(other / "plans")
    (other / "plans" / "robustness_k5.txt").write_text("not where the queue reads a plan\n")
    return home, repo, one, want, code


def run(bash, home, out, *args):
    return subprocess.run([bash, SCRIPT, *args], env=env(home, out), capture_output=True, text=True)


def snap(d):
    out = {}
    for b, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(b, f)
            out[os.path.relpath(p, d)] = open(p, "rb").read()
    return out


def both_phases(tmp, home):
    """records then runs under every bash; asserts what each phase writes and that every bash writes the same."""
    got = []
    for i, bash in enumerate(BASHES):
        out = tmp / f"out{i}"
        r = run(bash, home, out, "records")
        assert r.returncode == 0, r.stderr
        rec = snap(out)
        assert set(rec) == RECORDS | {LIST}, sorted(rec)                       # records only
        assert not [p for p in rec if p.endswith(VALUE_NAMES)]
        r = run(bash, home, out, "runs")
        assert r.returncode == 0, r.stderr
        full = snap(out)
        assert set(full) == set(rec) | {"robust_runs.tar", "files_sha256.txt"}
        assert {p: full[p] for p in rec} == rec                                # runs changes nothing else
        lst = subprocess.run(["tar", "-tf", str(out / "robust_runs.tar")], capture_output=True, text=True, check=True)
        got.append((rec, full["files_sha256.txt"], lst.stdout))
    assert all(g == got[0] for g in got), "the bashes wrote different files"
    return tmp / "out0"


def test_the_clone_layout_is_the_launchers():
    for f, line in (("launch_screens.sh", "Q=$HOME/planck/qcode/${REF:0:12}"), ("chain_waiter.sh", "Q=$P/qcode/${REF:0:12}")):
        t = open(os.path.join(L.HERE, f)).read()
        assert line in t and "XREL=experiments/screens" in t and '"$Q/$XREL/plans/$PLAN.txt"' in t, f
    assert '"${q}experiments/screens/plans/robustness_k5.txt"' in open(SCRIPT).read()


def test_two_bashes_present():
    assert len(BASHES) == 2, BASHES          # PATH bash 5.x and /bin/bash 3.2 on this Mac


def test_both_phases_then_record_check_and_read(tmp_path, monkeypatch, capsys):
    home, repo, one, want, code = make_home(tmp_path)
    out = both_phases(tmp_path, home)
    st = (out / "state.txt").read_text()
    assert st.endswith(f"robust clones:\n{home}/planck/qcode/{one[:12]}/ {one}\n"), st       # the robust clone only
    assert (out / "rc12.txt").read_text() == "" and (out / "no_final.txt").read_text() == ""
    assert (out / "final_sha256.txt").read_text() == "".join(
        f"{TR.ck_of(n)}  {n}/{R.FINAL}\n" for s in (103, 104, 105) for n in R.READ_RUNS
        if n.endswith(f"_s{s}") and n in R.ROBUST_C6)
    rec = R.record(str(out / "final_sha256.txt"), one, repo, REC_PATHS, str(out / "no_final.txt"))
    assert rec["code_sha256"] == code and rec["no_final"] == {} and len(rec["ckpt_sha256"]) == 30
    rf = tmp_path / "rec.json"
    rf.write_text(json.dumps(rec))
    monkeypatch.setattr(R, "REGISTERED", want)
    assert R.main(["check", "--record-robust", str(rf), "--queue-copy", str(out), "--repo", repo]) == 0
    assert capsys.readouterr().out == (f"check passed: commit {one}, runs 33, sessions 1, lists compared 1, no-final "
                                       "runs 0 []\n")
    runs = tmp_path / "runs"
    os.makedirs(runs)
    subprocess.run(["tar", "-xf", str(out / "robust_runs.tar"), "-C", str(runs)], check=True)
    assert not (runs / "base_s103" / R.FINAL).exists() and not (runs / "base_s103" / "train.out").exists()
    _, rec_old, _ = TR.tree(tmp_path / "unused")
    real = R.pinned
    monkeypatch.setattr(R, "pinned", lambda p: rec_old if p == R.C6REC else real(p))
    j = tmp_path / "o.json"
    assert R.main(["read", "--runs", str(runs), "--record-robust", str(rf), "--queue-copy", str(out), "--repo", repo,
                   "--out", str(j)]) == 0
    res = json.load(open(j))
    assert res["code_records"]["ok"] and res["code_records"]["no_final"] == {} and res["code_records"]["run_files"] > 0
    assert all(c["ok"] for n, c in res["c6"]["checks"].items() if n in R.ROBUST_C6)
    assert res["table"]["verdicts"]["S007.smear"]["k5"] == "NOMINATE"


def test_a_run_with_no_final_is_recorded_and_read_at_the_seeds_present(tmp_path, monkeypatch):
    home, repo, one, want, code = make_home(tmp_path, NO_FINAL)
    out = both_phases(tmp_path, home)
    order = [n for n in R.READ_RUNS if n in NO_FINAL]                 # the script's order: seed, then arm
    assert (out / "no_final.txt").read_text() == "".join(f"{n} {NO_FINAL[n]}\n" for n in order)
    assert not [ln for ln in (out / "final_sha256.txt").read_text().splitlines() if ln.split("  ")[1].split("/")[0] in NO_FINAL]
    rec = R.record(str(out / "final_sha256.txt"), one, repo, REC_PATHS, str(out / "no_final.txt"))
    assert rec["no_final"] == NO_FINAL and len(rec["ckpt_sha256"]) == 25
    monkeypatch.setattr(R, "REGISTERED", want)
    g = R.code_check(str(out), repo, rec)
    assert g["ok"] and g["no_final"] == NO_FINAL
    runs = tmp_path / "runs"
    os.makedirs(runs)
    subprocess.run(["tar", "-xf", str(out / "robust_runs.tar"), "-C", str(runs)], check=True)
    _, rec_old, _ = TR.tree(tmp_path / "unused")
    real = R.pinned
    monkeypatch.setattr(R, "pinned", lambda p: rec_old if p == R.C6REC else real(p))
    res = R.read(str(runs), rec, str(out), repo=repo, want=want)
    assert res["code_records"]["no_final"] == NO_FINAL
    k5 = res["verdicts"]["k5"]["contrasts"]
    assert "seeds missing [104]" in k5["S007.smear"]["labels"] and k5["S007.smear"]["readings"]["CHAT"]["k"] == 4
    for blk in ("k5", "k3"):
        assert "seeds missing [104]" in res["verdicts"][blk]["contrasts"]["S003.adamw"]["labels"]
        assert "seeds missing [104]" in res["verdicts"][blk]["contrasts"]["S007.smear"]["labels"]
    chk = res["c6"]["checks"]
    for n in NO_FINAL:                     # C6 check 2 (or 1, no JSON) fails by itself: no value of the run is read
        assert not chk[n]["ok"], n
    assert any(w.startswith("check 2: ") for w in chk["s007_smear_g1_s104"]["why"])
    hd = res["c6"]["metrics"]["HD_asst"]["contrasts"]["S007.smear"]
    assert hd["reading"] == "descriptive" and hd["why"] == ["value missing at seeds [104]"]
    assert hd["arm"][104] is None and hd["arm"][105] is not None


def test_usage_and_the_runs_phase_alone_are_refused(tmp_path):
    home, *_ = make_home(tmp_path)
    for bash in BASHES:
        for args in ((), ("both",), ("records", "runs"), ("RECORDS",)):
            out = tmp_path / "usage"
            r = run(bash, home, out, *args)
            assert r.returncode == 2 and r.stderr.startswith("usage: robust_copyback.sh records|runs") and not out.exists()
        out = tmp_path / "alone"
        r = run(bash, home, out, "runs")
        assert r.returncode == 1 and "run \"robust_copyback.sh records\" first" in r.stderr and not out.exists()
        assert run(bash, home, out, "records").returncode == 0
        os.remove(out / "no_final.txt")
        before = snap(out)
        r = run(bash, home, out, "runs")
        assert r.returncode == 1 and "no_final.txt missing" in r.stderr and snap(out) == before
        shutil.rmtree(out)


def test_records_write_rc12_and_are_made_fresh(tmp_path, monkeypatch, capsys):
    home, repo, one, want, code = make_home(tmp_path)
    runs = home / "planck" / "runs" / "SCREENS"
    (runs / "other_s1" / "rc12_eval.jsonl").write_text("")
    out = tmp_path / "o"
    os.makedirs(out)
    (out / "robust_runs.tar").write_text("an old tar")
    for bash in BASHES:
        assert run(bash, home, out, "records").returncode == 0
        assert (out / "rc12.txt").read_text() == "other_s1\n" and not (out / "robust_runs.tar").exists()
    rf = tmp_path / "rec.json"
    rf.write_text(json.dumps(R.record(str(out / "final_sha256.txt"), one, repo, REC_PATHS, str(out / "no_final.txt"))))
    monkeypatch.setattr(R, "REGISTERED", want)
    assert R.main(["check", "--record-robust", str(rf), "--queue-copy", str(out), "--repo", repo]) == 3
    assert capsys.readouterr().err == ("refused: queue code records: rc12.txt lists run directories holding "
                                       "rc12_eval.jsonl (C2): ['other_s1']\n")
