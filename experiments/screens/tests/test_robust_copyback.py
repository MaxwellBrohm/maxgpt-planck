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
# three code lists on the PC: the robustness start's, an earlier session's own (2 s before its start line), and an
# orphan after the plan finished (a queue cut within seconds of its start: its list on disk, its start line lost)
EARLIER, ORPHAN = "20261010_195958", "20261012_120000"
LIST = f"code_lists/code_sha256_{TR.T_LIST}.txt"
LISTS = {f"code_lists/code_sha256_{s}.txt" for s in (TR.T_LIST, EARLIER, ORPHAN)}
VALUE_NAMES = ("bpb.jsonl", "diag.jsonl", "log.jsonl", ".json", ".tar")
TARRED = ("bpb.jsonl", "diag.jsonl", "log.jsonl", "DIVERGED", "GAP", "rc12_eval.jsonl")     # and c6/*.json
REC_PATHS = ["harness/train.py"]                     # the C6 code files the fixture record hashes (git show)
# runs with no final checkpoint, in every state: arms, S005's pair, and S006's g 1 runs (the onset rule alone reads
# those); with each, what the reading must say it did with the run (C7, the onset rule, C6), written out by hand from
# the registered rules. Seeds 104 and 105 of S005 are lost on both sides, so S005 has one seed left at k = 3.
SCORED = ("s004_canonac_g1_s103", "s004_canonac_g1_s104", "s005_forget_g1_s103", "s005_base_s103",
          "s006_mtp_g1_s104")            # bpb.jsonl whole: scored, then the final left the PC
NO_DIAG = ("s005_forget_g1_s103", "base_s104")       # no diag.jsonl: a scored S005 arm, and the shared BASE at seed 104
FLAT_IND = ("s006_mtp_g1_s104",)         # scored, a whole diag.jsonl whose IND never rises: no onset to read
NOT, NOVAL, K3 = "does not read this run", "reads no value of it", "; at k = 3 {} has fewer than 2 seeds left and reads no seed"
S5 = K3.format("S005.forget")
PAIR = "has its onset, but the run it is paired with at seed {} has none: no difference is read there"
HOW = {
    "s001_nogate_g1_s103": ("DIVERGED", "seed 103 scores +inf in S001.nogate (diverged, never dropped)", NOT, NOVAL),
    "s002_novres_g1_s105": ("DIVERGED+GAP", "seed 105 scores +inf in S002.novres (diverged, never dropped)", NOT, NOVAL),
    "s003_adamw_e3_r2_s104": ("none", "seed 104 is missing from S003.adamw", NOT, NOVAL),
    "s004_canonac_g1_s103": ("none", "seed 103 is read in S004.canonac (its bpb.jsonl holds its final rows)",
                             "reads its onset", NOVAL),
    "s004_canonac_g1_s104": ("none", "seed 104 is read in S004.canonac (its bpb.jsonl holds its final rows)",
                             PAIR.format(104), NOVAL),            # base_s104 has no diag.jsonl
    "s005_forget_g1_s103": ("none", "seed 103 is read in S005.forget (its bpb.jsonl holds its final rows)" + S5,
                            "has no onset of it (diag incomplete)", NOVAL),
    "s005_base_s103": ("none", "seed 103 is read in S005.forget (its bpb.jsonl holds its final rows)" + S5,
                       PAIR.format(103), NOVAL),                   # its arm at 103 has no diag.jsonl
    "s004_canonac_g1_s105": ("absent", "seed 105 is missing from S004.canonac", "has no onset of it (missing)", NOVAL),
    # the blocks, not the run's own files: a DIVERGED arm whose BASE diverged is dropped, one whose BASE is missing is missing
    "s005_forget_g1_s104": ("DIVERGED", "seed 104 is dropped from S005.forget (its BASE diverged)" + S5,
                            "has no onset of it (diverged)", NOVAL),
    "s005_forget_g1_s105": ("DIVERGED", "seed 105 is missing from S005.forget" + S5, "has no onset of it (diverged)", NOVAL),
    "s005_base_s104": ("DIVERGED", "seed 104 is dropped from S005.forget (its BASE diverged)" + S5,
                       "has no onset of it (diverged)", NOVAL),
    "s005_base_s105": ("GAP", "seed 105 is missing from S005.forget" + S5, "has no onset of it (missing)", NOVAL),
    "s006_mtp_g1_s103": ("DIVERGED", NOT, "has no onset of it (diverged)", NOT),
    "s006_mtp_g1_s104": ("none", NOT, "has no onset of it (final IND <= 0)", NOT),
    "s006_mtp_g1_s105": ("GAP", NOT, "has no onset of it (missing)", NOT),
    "s007_smear_g1_s104": ("GAP", "seed 104 is missing from S007.smear", "has no onset of it (missing)", NOVAL),
}
NO_FINAL = {n: h[0] for n, h in HOW.items()}


def env(home, out):
    e = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return dict(e, HOME=str(home), OUT=str(out), COPYFILE_DISABLE="1")     # macOS tar: no AppleDouble entries


def clone(src, dst, rev):
    """launch_screens.sh's and chain_waiter.sh's clone: git clone of the bundle into qcode/<commit12>, checkout REF."""
    TR.gitc(os.path.dirname(dst), "clone", "-q", src, dst)
    TR.gitc(dst, "checkout", "-q", rev)


def tarred(home):
    """What the runs phase must tar, listed here from the fixture tree: each of the 60 runs' value and marker files."""
    runs, out = home / "planck" / "runs" / "SCREENS", []
    for n in R.READ_RUNS:
        out += [f"{n}/{f}" for f in TARRED if (runs / n / f).exists()]
        c6 = runs / n / "c6"
        out += [f"{n}/c6/{f}" for f in (os.listdir(c6) if c6.is_dir() else []) if f.endswith(".json")]
    return sorted(out)


def make_home(root, no_final=None, scored=(), no_diag=(), flat_ind=()):
    """-> (home, repo, one, want, record code): the PC's ~/planck as the scripts leave it. scored: the no_final runs
    whose bpb.jsonl stays; no_diag: runs left without diag.jsonl; flat_ind: runs whose diag.jsonl reads IND 0 at every
    step."""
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
    for n, st in (no_final or {}).items():          # never scored (but scored); C6 JSONs kept only for a GAP run (check 2)
        for f in [R.FINAL] + ([] if n in scored else ["bpb.jsonl"]):
            os.remove(runs / n / f)
        if st != "GAP" and (runs / n / "c6").is_dir():       # S006's g 1 runs have no C6 JSON
            shutil.rmtree(runs / n / "c6")
        if st == "absent":
            shutil.rmtree(runs / n)
        for m in ("DIVERGED", "GAP"):
            if m in st.split("+"):
                (runs / n / m).write_text("")
    for n in no_diag:
        os.remove(runs / n / "diag.jsonl")
    for n in flat_ind:
        rows = [json.loads(x) for x in (runs / n / "diag.jsonl").read_text().splitlines()]
        (runs / n / "diag.jsonl").write_text("".join(json.dumps(dict(r, ind=0.0)) + "\n" for r in rows))
    os.makedirs(runs / "other_s1")                            # a run directory the reading never opens
    ok = {p: hashlib.sha256(TR.CODE_FILES[p].encode()).hexdigest() for p in TR.LISTED}
    copy = TR.queue_copy(root, one, lists={TR.T_LIST: ok, EARLIER: ok, ORPHAN: dict(ok, **{"harness/train.py": "0" * 64})})
    shutil.copy(os.path.join(copy, "queue_screens.txt"), runs / "queue_screens.txt")       # the PC queue's log and lists
    for p in LISTS:
        shutil.copy(os.path.join(copy, p), runs / os.path.basename(p))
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
        assert r.stdout.endswith(", code lists 3\n"), r.stdout
        rec = snap(out)
        assert set(rec) == RECORDS | LISTS, sorted(rec)                        # records only, every code list
        assert not [p for p in rec if p.endswith(VALUE_NAMES)]
        r = run(bash, home, out, "runs")
        assert r.returncode == 0, r.stderr
        full = snap(out)
        assert set(full) == set(rec) | {"robust_runs.tar", "files_sha256.txt"}
        assert {p: full[p] for p in rec} == rec                                # runs changes nothing else
        lst = subprocess.run(["tar", "-tf", str(out / "robust_runs.tar")], capture_output=True, text=True, check=True)
        assert sorted(lst.stdout.split()) == tarred(home)                      # every value and marker file, nothing else
        assert sorted(ln.split("  ", 1)[1] for ln in full["files_sha256.txt"].decode().splitlines()) == tarred(home)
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
        if n.endswith(f"_s{s}") and n in R.ROBUST_RUNS)
    rec = R.record(str(out / "final_sha256.txt"), one, repo, REC_PATHS, str(out / "no_final.txt"))
    assert rec["code_sha256"] == code and rec["no_final"] == {} and len(rec["ckpt_sha256"]) == 33
    assert "s006_mtp_g1_s103" in rec["ckpt_sha256"]              # the 30 C6 runs and S006's g 1 at seeds 103 to 105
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
    home, repo, one, want, code = make_home(tmp_path, NO_FINAL, SCORED, NO_DIAG, FLAT_IND)
    out = both_phases(tmp_path, home)
    assert {"s004_canonac_g1_s104/bpb.jsonl", "s004_canonac_g1_s104/diag.jsonl", "base_s104/bpb.jsonl"} <= set(tarred(home))
    assert not {"base_s104/diag.jsonl", "s005_forget_g1_s103/diag.jsonl"} & set(tarred(home))
    assert {"s001_nogate_g1_s103/DIVERGED", "s002_novres_g1_s105/GAP", "s007_smear_g1_s104/GAP", "s005_base_s104/DIVERGED",
            "s006_mtp_g1_s103/DIVERGED", "s006_mtp_g1_s103/diag.jsonl", "s005_base_s105/GAP",
            "s004_canonac_g1_s103/bpb.jsonl"} <= set(tarred(home)) and "s003_adamw_e3_r2_s104/bpb.jsonl" not in tarred(home)
    order = [n for n in R.READ_RUNS if n in NO_FINAL]                 # the script's order: seed, then arm
    assert (out / "no_final.txt").read_text() == "".join(f"{n} {NO_FINAL[n]}\n" for n in order)
    assert not [ln for ln in (out / "final_sha256.txt").read_text().splitlines() if ln.split("  ")[1].split("/")[0] in NO_FINAL]
    rec = R.record(str(out / "final_sha256.txt"), one, repo, REC_PATHS, str(out / "no_final.txt"))
    assert rec["no_final"] == NO_FINAL and len(rec["ckpt_sha256"]) == 17 == 33 - len(NO_FINAL)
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
    assert not [n for n in chk if n.startswith("s006_mtp_g1")] and len([n for n in NO_FINAL if n in R.ROBUST_C6]) == 13
    for n in NO_FINAL:                     # C6 check 2 (or 1, no JSON) fails by itself: no value of the run is read
        assert n not in R.ROBUST_C6 or not chk[n]["ok"], n
    assert any(w.startswith("check 2: ") for w in chk["s007_smear_g1_s104"]["why"])
    hd = res["c6"]["metrics"]["HD_asst"]["contrasts"]["S007.smear"]
    assert hd["reading"] == "descriptive" and hd["why"] == ["value missing at seeds [104]"]
    assert hd["arm"][104] is None and hd["arm"][105] is not None
    # the flag of each run says what the reading did with it (HOW, written by hand), and the blocks say the same
    t = res["table"]
    assert t["no_final"] == dict(sorted(NO_FINAL.items())) and len(NO_FINAL) == 16
    assert t["no_final_read"] == {n: dict(zip(("state", "c7", "onset", "c6"), h)) for n, h in sorted(HOW.items())}
    assert t["flags_to_max"][:16] == [f"{n}: no final checkpoint on the PC ({h[0]}). C7: {h[1]}. Onset rule: {h[2]}. C6: {h[3]}."
                                      for n, h in sorted(HOW.items())]
    assert ("RUNS WITH NO FINAL CHECKPOINT\n" + "".join(f"  {n}: {st}\n" for n, st in sorted(NO_FINAL.items()))
            + "FLAGS TO MAX\n") in R.text(t)
    inf = float("inf")
    for blk, i103, i105 in (("k5", 2, 4), ("k3", 0, 2)):
        c = res["verdicts"][blk]["contrasts"]
        for key, i in (("S001.nogate", i103), ("S002.novres", i105)):      # DIVERGED, DIVERGED+GAP: +inf, never dropped
            assert "UNSTABLE" in c[key]["labels"] and not c[key]["seeds_missing"] and not c[key]["dropped_base_diverged"]
            d = c[key]["readings"]["CHAT"]["d"]
            assert d[i] == inf and inf not in d[:i] + d[i + 1:] and len(d) == len(c[key]["seeds"]), (blk, key, d)
        s5 = c["S005.forget"]            # 104: both diverged, dropped with its BASE; 105: BASE GAP, missing; never +inf
        assert s5["dropped_base_diverged"] == [104] and 104 not in s5["seeds"] and 105 not in s5["seeds"]
        assert s5["seeds_missing"] == [105] and "seeds missing [105]" in s5["labels"] and "UNSTABLE" not in s5["labels"]
        s4 = c["S004.canonac"]                              # absent: missing; none but scored: read
        assert s4["seeds_missing"] == [105] and {103, 104} <= set(s4["seeds"]) and "UNSTABLE" not in s4["labels"]
        assert c["S003.adamw"]["seeds_missing"] == [104] and c["S007.smear"]["seeds_missing"] == [104]
    k5, k3 = (res["verdicts"][b]["contrasts"]["S005.forget"] for b in ("k5", "k3"))
    assert k5["seeds"] == [101, 102, 103] and len(k5["readings"]["CHAT"]["d"]) == 3 and "fewer than 2 seeds" not in k5["labels"]
    assert k3["seeds"] == [103] and k3["readings"] == {} and k3["verdict"] == "INCONCLUSIVE"      # what the flags' K3 says
    assert "fewer than 2 seeds" in k3["labels"]
    assert [k for b in ("k5", "k3") for k, c in res["verdicts"][b]["contrasts"].items() if not c["readings"]] == ["S005.forget"]
    on = res["onsets"]["contrasts"]
    assert on["S006.mtp"]["reading"] == "descriptive" and on["S006.mtp"]["arm_onset_half"][102] is not None
    assert {"s006_mtp_g1_s103 diverged", "s006_mtp_g1_s104 final IND <= 0", "s006_mtp_g1_s105 missing"} <= set(on["S006.mtp"]["why"])
    assert [on["S006.mtp"]["arm_onset_half"][s] for s in (103, 104, 105)] == [None, None, None]
    s4 = on["S004.canonac"]          # 103: arm and BASE both have an onset; 104: the arm has one, base_s104 has none
    assert s4["arm_onset_half"][103] is not None and s4["base_onset_half"][103] is not None
    assert s4["arm_onset_half"][104] is not None and s4["base_onset_half"][104] is None and s4["arm_onset_half"][105] is None
    assert {"base_s104 diag incomplete", "s004_canonac_g1_s105 missing"} <= set(s4["why"])
    assert not [w for w in s4["why"] if w.startswith(("s004_canonac_g1_s103", "s004_canonac_g1_s104"))]
    assert "s007_smear_g1_s104 missing" in on["S007.smear"]["why"]
    sd = res["onsets"]["s005_descriptive"]      # S005's pair: no difference at any of 103 to 105 (at 103 the arm has no diag)
    assert [sd["states"][s] for s in (103, 104, 105)] == [["diag incomplete", "ok"], ["diverged", "diverged"],
                                                          ["diverged", "missing"]]
    assert sd["base_onset_half"][103] is not None and sd["arm_onset_half"][103] is None and len(sd["d"]) == 2
    for m in ("IND", "HD_asst"):                            # C6 reads no run without a final
        assert res["c6"]["metrics"][m]["contrasts"]["S004.canonac"]["why"] == ["value missing at seeds [103, 104, 105]"]
        assert res["c6"]["metrics"][m]["contrasts"]["S005.forget"]["why"] == ["value missing at seeds [103, 104, 105]"]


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


def test_the_default_out_is_outside_every_checkout(tmp_path):
    home, *_ = make_home(tmp_path)
    e = env(home, "unused")
    del e["OUT"]
    for bash in BASHES:
        beside = set(os.listdir(L.HERE))
        r = subprocess.run([bash, SCRIPT, "records"], env=e, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert (home / "planck" / "robust_copy" / "queue_screens.txt").is_file()
        assert set(os.listdir(L.HERE)) == beside                  # nothing written beside the script
        shutil.rmtree(home / "planck" / "robust_copy")


def test_records_write_rc12_and_are_made_fresh(tmp_path, monkeypatch, capsys):
    home, repo, one, want, code = make_home(tmp_path)
    runs = home / "planck" / "runs" / "SCREENS"
    (runs / "other_s1" / "rc12_eval.jsonl").write_text("")
    (runs / "base_s101" / "rc12_eval.jsonl").write_text("")
    out = tmp_path / "o"
    os.makedirs(out)
    (out / "robust_runs.tar").write_text("an old tar")
    for bash in BASHES:
        assert run(bash, home, out, "records").returncode == 0
        assert (out / "rc12.txt").read_text() == "base_s101\nother_s1\n" and not (out / "robust_runs.tar").exists()
    rf = tmp_path / "rec.json"
    rf.write_text(json.dumps(R.record(str(out / "final_sha256.txt"), one, repo, REC_PATHS, str(out / "no_final.txt"))))
    monkeypatch.setattr(R, "REGISTERED", want)
    assert R.main(["check", "--record-robust", str(rf), "--queue-copy", str(out), "--repo", repo]) == 3
    assert capsys.readouterr().err == ("refused: queue code records: rc12.txt lists run directories holding "
                                       "rc12_eval.jsonl (C2): ['base_s101', 'other_s1']\n")
    assert "base_s101/rc12_eval.jsonl" in tarred(home)            # the runs phase tars it: the read's own guard sees it
    both_phases(tmp_path, home)
