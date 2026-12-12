"""reg2_lines.py (batch 2's registry lines, models/MODELS.md section 16) on a fixture copy tree built from the four
plans2 plans, and models/registry.jsonl's batch 2 lines against the plans and this tree's configs. No model, nothing
on the PC. The 255 committed lines are pinned by one sha256 (PIN_SHA256, test_the_committed_lines_are_pinned), taken
with files[].sha256 and files[].bytes set to null in each line so that the PC's fill (registry.py verify --where pc
--fill, which writes only those two fields) does not turn it red; this needs no REG2_COPIES. With REG2_COPIES=<the
Mac's copy of runs/SCREENS2> set, the committed lines must also equal the generator's output on that copy, byte for
byte.
  ~/.venvs/planck/bin/python -B -m pytest -q experiments/screens/tests/test_reg2_lines.py
"""
import hashlib, json, os, re, shutil, sys  # noqa: E401

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import reg2_lines as G  # noqa: E402

sys.path.insert(0, os.path.join(G.ROOT, "models"))
import registry as R  # noqa: E402

GAP = "s021_path_g1_s101"
COMMITS = {"screens2_select": "a" * 40, "screens2_ext1": "b" * 40, "screens2_seeds": "c" * 40, "screens2_look2": "d" * 40}
PIN_SHA256 = "cd316088a408888fb64242b8ee2f8c3cc34964cc564546ff1d799cbfa9f0dd09"
STARTS = {"screens2_select": "2026-12-05 03:40:01", "screens2_ext1": "2026-12-06 09:04:35",
          "screens2_seeds": "2026-12-06 19:44:52", "screens2_look2": "2026-12-10 13:27:34"}


def plan_lines(plan):
    return [ln.split()[1] for ln in open(os.path.join(G.ROOT, "experiments", "screens", "plans2", plan + ".txt"))
            if ln.split()[:1] == ["train"]]


def make_copies(d):
    """A copy tree as the PC's runs/SCREENS2 small files look: one folder per plan run, the queue log, code lists."""
    q = []
    for plan in G.PLANS:
        t0 = STARTS[plan]
        cl = f"code_sha256_{t0[:10].replace('-', '')}_{t0[11:].replace(':', '')}.txt"
        open(os.path.join(d, cl), "w").write(f"code list of {plan}\n")
        clsha = hashlib.sha256(open(os.path.join(d, cl), "rb").read()).hexdigest()
        q.append(f"{t0} queue start: exp SCREENS2, plan {plan}.txt (sha256 0123456789abcdef), code commit "
                 f"{COMMITS[plan]}")
        for i, run in enumerate(plan_lines(plan)):
            rd = os.path.join(d, run)
            os.makedirs(rd)
            gap = run == GAP
            open(os.path.join(rd, "GAP" if gap else "SCORED"), "w").write("x\n")
            step = 6273 if gap else 7630
            ck = f"ckpt_{step:08d}.pt" if gap else f"final_{step:08d}.pt"
            json.dump({"path": ck, "step": step}, open(os.path.join(rd, "latest.json"), "w"))
            last = 6400 if gap else 7630
            with open(os.path.join(rd, "log.jsonl"), "w") as f:
                f.write(json.dumps({"time": "2026-12-07T10:00:00-0500", "step": 10, "tokens": 300000}) + "\n")
                f.write(json.dumps({"time": "2026-12-07T12:13:19-0500", "step": last, "tokens": 247000000 + i}) + "\n")
            open(os.path.join(rd, "train.out"), "w").write(f"[train] {run}: 5,010,133 params, cuda/bf16, steps\n")
            json.dump({"commit": COMMITS[plan], "code_list_sha256": clsha}, open(os.path.join(rd, "fingerprint.json"), "w"))
            day = t0[:10]
            q.append(f"{day} 10:00:00 train {run}.yaml --require-committed")
            if gap:
                open(os.path.join(rd, "crashes.txt"), "w").write("two cuts\n")
                q.append(f"{day} 11:20:10 train {run}.yaml --require-committed")
                q.append(f"{day} 12:17:18 GAP {run}: second crash (a cut, counted as a crash)")
            else:
                q.append(f"{day} 10:18:00 done {run} rc 0")
    open(os.path.join(d, G.QUEUE), "w").write("\n".join(q) + "\n")
    return d


@pytest.fixture(scope="module")
def copies(tmp_path_factory):
    return make_copies(str(tmp_path_factory.mktemp("copies")))


@pytest.fixture(scope="module")
def lines(copies):
    return G.build(copies)


def at(cfg, dotted):
    for k in dotted.split("."):
        cfg = cfg[k]
    return cfg


def check_arm_keys(e, run, cfg):
    """hparams.arm_keys names exactly the arm's registered keys (screens2_lib.SCREENS2), each with the run's resolved
    config value at that dotted key."""
    n = G.parse_name(run)
    want = set(G.L2.SCREENS2[n["sid"]]["arms"][n["arm"]]) if n["sid"] else set()
    ak = e["hparams"]["arm_keys"]
    assert set(ak) == want, run
    for k, v in ak.items():
        assert v == at(cfg, k), (run, k, v)


def committed():
    return [json.loads(x) for x in open(os.path.join(G.ROOT, "models", "registry.jsonl"))
            if x.strip() and json.loads(x)["experiment"] == "SCREENS2"]


def test_one_line_per_train_line_of_each_plan(lines):
    for plan in G.PLANS:
        want = plan_lines(plan)
        got = [e["locations"][0].rsplit("/", 1)[1] for e in lines if f"(plan {plan}," in e["notes"]]
        assert got == want and len(want) == {"screens2_select": 54, "screens2_ext1": 10, "screens2_seeds": 155,
                                             "screens2_look2": 36}[plan], plan
    assert len(lines) == 255


def test_ids_unique_and_the_scheme(lines):
    assert len({e["id"] for e in lines}) == 255
    for e in lines:
        run = e["locations"][0].rsplit("/", 1)[1]
        m = re.fullmatch(r"(?:(s0\d\d)_([a-z0-9]+)_g([0-9.]+)|base2([a-z0-9]*))_s(\d+)(_rp\d+)?", run)
        arm = f"{m[1].upper()}_{m[2]}" if m[1] else "BASE" + (f"_{m[4]}" if m[4] else "")
        tag = (f"g{m[3]}_" if m[1] else "") + f"s{m[5]}" + (m[6] or "")
        end = "/killed-20261207T121319" if run == GAP else "/final"
        assert e["id"] == f"SCREENS2/{arm}/{tag}{end}" and e["arm"] == arm and e["seed"] == int(m[5]), run


def test_every_line_validates_with_the_registry(lines):
    reg = R.load(os.path.join(G.ROOT, "models", "registry.jsonl"))
    old = [e for e in reg if e["experiment"] != "SCREENS2"]
    assert R.validate_all(old + lines) == []
    for e in lines:
        assert R.validate_entry(e) == [] and e["release"] == "never" and e["created"] is None
        assert [f["sha256"] for f in e["files"]] == [None] and [f["bytes"] for f in e["files"]] == [None]


def test_roles(lines):
    by = {e["locations"][0].rsplit("/", 1)[1]: e for e in lines}
    sel = plan_lines("screens2_select") + plan_lines("screens2_ext1")
    assert {by[r]["role"] for r in sel} == {"lr_search"}
    seeds = plan_lines("screens2_seeds")
    ind = [r for r in seeds if by[r]["role"] == "ind_matched_lr"]
    assert len(ind) == 50 and all("_g1_s" in r for r in ind)
    for r in ind:      # the pick comes first in the plan, at the same seed and arm, and not at g 1
        prev = seeds[seeds.index(r) - 1]
        assert prev.split("_g")[0] == r.split("_g")[0] and prev.rsplit("_s", 1)[1] == r.rsplit("_s", 1)[1]
        assert by[prev]["role"] == "scored" and "_g1_s" not in prev
    plan_of = {r: p for p in G.PLANS for r in plan_lines(p)}
    for r, e in by.items():
        if r == GAP:
            continue
        if e["role"] == "ind_matched_lr":
            assert e["result"].startswith("IND-only run at g 1 ") and "B6-READ" in e["result"], r
        else:
            assert e["result"].startswith(G.READ[plan_of[r]] + "; the queue scored it"), r
    look2 = plan_lines("screens2_look2")
    assert [r for r in look2 if by[r]["role"] == "replay"] == [r for r in look2 if r.endswith("_rp1")]
    assert len([r for r in look2 if by[r]["role"] == "replay"]) == 6


def test_the_gap_line(lines):
    (g,) = [e for e in lines if e["status"] != "success"]
    assert g["locations"] == [f"pc:~/planck/runs/SCREENS2/{GAP}"] and g["status"] == "failure"
    assert g["run"]["state"] == "killed" and g["files"] == [{"path": "ckpt_00006273.pt", "bytes": None, "sha256": None}]
    assert g["hparams"]["final_step"] == 6273 and g["hparams"]["tokens_seen"] is None
    assert g["run"]["ended"] == "2026-12-07T12:13:19-05:00" and g["result"].startswith("not scored: GAP")
    assert g["notes"].count("tokens_seen") == 1 and "hparams.tokens_seen is null" in g["notes"]
    for e in lines:
        if e is not g:
            assert e["files"][0]["path"] == "final_00007630.pt" and e["run"]["state"] == "completed"
            assert "tokens_seen from log.jsonl's last event" in e["notes"]


def test_config_hash_commit_and_code_list(lines, copies):
    for e in lines:
        run = e["locations"][0].rsplit("/", 1)[1]
        path, cfg = G.config_of(run)
        assert e["config_sha256"] == hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
        plan = e["notes"].split("(plan ", 1)[1].split(",", 1)[0]
        assert e["code"]["git_commit"] == COMMITS[plan]
        cl = e["code"]["digest_source"].rsplit("/", 1)[1]
        assert e["code"]["digest_sha256"] == hashlib.sha256(open(os.path.join(copies, cl), "rb").read()).hexdigest()
        assert e["hparams"]["lr"] == cfg["optim"]["lr"] and e["params_body"] == e["params_total"] - 8192 * 192
        check_arm_keys(e, run, cfg)
        prov = cfg["provenance"]
        assert e["tokenizer"] == {"id": prov["tokenizer"], "sha256": prov["tokenizer_sha256"]}, run
        assert e["code"]["relation"] == "pre_run", run
        last = json.loads(open(os.path.join(copies, run, "log.jsonl")).read().splitlines()[-1])
        day = STARTS[plan][:10]
        assert e["run"]["started"] == f"{day}T10:00:00-05:00"
        if run != GAP:
            assert e["hparams"]["tokens_seen"] == last["tokens"] and e["run"]["ended"] == f"{day}T10:18:00-05:00"


@pytest.mark.skipif(shutil.which("git") is None or not os.path.isdir(os.path.join(G.ROOT, ".git"))
                    and not os.path.isfile(os.path.join(G.ROOT, ".git")), reason="no git checkout here")
def test_check_commits_refuses_a_config_changed_since_the_runs_commit():
    es = committed()[:3]
    assert len(es) == 3 and G.check_commits(es) == []
    old = dict(es[0], code=dict(es[0]["code"], git_commit="93ea41c"))   # a commit before batch 2's configs existed
    assert G.check_commits([old])


@pytest.mark.parametrize("damage", ["no_folder", "no_latest", "no_marker", "no_done_line", "fingerprint_commit",
                                    "gap_no_crashes", "start_names_another_plan", "scored_with_crashes"])
def test_a_run_missing_from_the_copies_is_refused(copies, tmp_path, damage):
    d = str(tmp_path / "c")
    shutil.copytree(copies, d)
    run = "s015_meta_g1_s103"
    if damage == "gap_no_crashes":       # the GAP run trained twice, so its crashes.txt must be there
        run = GAP
        os.remove(os.path.join(d, run, "crashes.txt"))
    elif damage == "scored_with_crashes":   # a SCORED run that trained once: a crashes.txt there is refused too
        assert not os.path.exists(os.path.join(d, run, "crashes.txt"))
        open(os.path.join(d, run, "crashes.txt"), "w").write("one cut\n")
    elif damage == "start_names_another_plan":   # the seeds queue's start line names look2's plan
        run = plan_lines("screens2_seeds")[0]
        q = os.path.join(d, G.QUEUE)
        txt = open(q).read()
        assert txt.count("plan screens2_seeds.txt ") == 1
        open(q, "w").write(txt.replace("plan screens2_seeds.txt ", "plan screens2_look2.txt "))
    elif damage == "no_folder":
        shutil.rmtree(os.path.join(d, run))
    elif damage == "no_latest":
        os.remove(os.path.join(d, run, "latest.json"))
    elif damage == "no_marker":
        os.remove(os.path.join(d, run, "SCORED"))
    elif damage == "no_done_line":
        q = os.path.join(d, G.QUEUE)
        kept = [x for x in open(q) if f"done {run} rc 0" not in x]
        open(q, "w").write("".join(kept))
    else:
        fp = os.path.join(d, run, "fingerprint.json")
        json.dump(dict(json.load(open(fp)), commit="e" * 40), open(fp, "w"))
    with pytest.raises(G.Refused, match=run):
        G.build(d)


def test_the_committed_lines():
    es = committed()
    want = [r for p in G.PLANS for r in plan_lines(p)]
    assert [e["locations"][0].rsplit("/", 1)[1] for e in es] == want
    roles = G.roles([(p, r) for p in G.PLANS for r in plan_lines(p)])
    assert len({e["id"] for e in es}) == 255
    for e in es:
        run = e["locations"][0].rsplit("/", 1)[1]
        n = G.parse_name(run)
        assert e["id"] == n["id"] + ("/killed-20261207T121319" if run == GAP else "/final") and e["role"] == roles[run]
        path, cfg = G.config_of(run)
        assert e["config_sha256"] == hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
        assert R.validate_entry(e) == []
        check_arm_keys(e, run, cfg)
    (g,) = [e for e in es if e["status"] == "failure"]
    assert g["files"][0]["path"] == "ckpt_00006273.pt" and g["run"]["state"] == "killed"
    assert R.validate_all(R.load(os.path.join(G.ROOT, "models", "registry.jsonl"))) == []


def test_the_committed_lines_are_pinned():
    """The 255 SCREENS2 lines of models/registry.jsonl, in order, each in registry.py's own form (dumps), hashed with
    files[].sha256 and files[].bytes set to null: the PC's fill writes only those two fields (regtools.verify), so the
    fill leaves this pin green, and an edit of any other byte of the 255 lines turns it red. Not REG2_COPIES-gated."""
    raw = [x.rstrip("\n") for x in open(os.path.join(G.ROOT, "models", "registry.jsonl"))
           if x.strip() and json.loads(x)["experiment"] == "SCREENS2"]
    assert len(raw) == 255
    out = []
    for x in raw:
        e = json.loads(x)
        assert R.dumps(e) == x
        for f in e["files"]:
            f["sha256"], f["bytes"] = None, None
        out.append(R.dumps(e) + "\n")
    assert hashlib.sha256("".join(out).encode()).hexdigest() == PIN_SHA256


@pytest.mark.skipif(not os.environ.get("REG2_COPIES"), reason="REG2_COPIES (the Mac's copy of runs/SCREENS2) not set")
def test_the_committed_lines_are_the_generators_output_on_the_copies():
    got = [R.dumps(e) for e in G.build(os.environ["REG2_COPIES"])]
    have = [x.rstrip("\n") for x in open(os.path.join(G.ROOT, "models", "registry.jsonl")) if '"SCREENS2"' in x]
    assert have == got
