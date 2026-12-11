"""models/registry.jsonl against batch 2's C6 pass (SCREENS2.txt B6; the batch 2 form of test_registry_c6_inputs.py):
every checkpoint diag_runner2.py scores is a registered final, at the run folder the runner reads
(pc:~/planck/runs/SCREENS2/<run>), with the one file the runner opens (final_00007630.pt, diag_runner2.final_ckpt).
The run list is an input: REG2_C6_LIST names the file the B6 entry's --only list was written to (run names, one per
line or comma-separated; '#' starts a comment), so this test and the c6 command read the same list. Unset, the list is
diag_runner2.plan_runs over screens2_seeds and screens2_look2 minus every run the copies mark GAP by name in the
registry (a failure line), which is the 190 the c6 pass scores. REG2_C6_REQUIRE_SHA=1 also wants each final's sha256
recorded (after registry.py verify --where pc --fill on the PC). No model, nothing on the PC.
  REG2_C6_LIST=<list> ~/.venvs/planck/bin/python -B -m pytest -q experiments/screens/tests/test_registry_c6_inputs2.py
"""
import json, os, re, sys  # noqa: E401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import diag_runner2 as DR2  # noqa: E402
import screens_lib as L  # noqa: E402

REG = os.path.join(L.ROOT, "models", "registry.jsonl")


def lines2():
    return [json.loads(x) for x in open(REG) if x.strip() and json.loads(x)["experiment"] == DR2.EXP]


def by_location():
    out = {}
    for e in lines2():
        for loc in e["locations"]:
            out.setdefault(loc, []).append(e)
    return out


def gap_runs():
    return {e["locations"][0].rsplit("/", 1)[1] for e in lines2() if e["status"] == "failure"}


def c6_list():
    path = os.environ.get("REG2_C6_LIST")
    if not path:
        return [r for r in DR2.plan_runs(["screens2_seeds", "screens2_look2"]) if r not in gap_runs()]
    names = []
    for ln in open(path):
        names += [x for x in re.split(r"[,\s]+", ln.split("#", 1)[0]) if x]
    return names


def test_the_list_is_190_distinct_plan_runs_without_the_gap():
    runs = c6_list()
    plan = DR2.plan_runs(["screens2_seeds", "screens2_look2"])
    assert len(runs) == len(set(runs)) == 190 and set(runs) <= set(plan)
    assert set(plan) - set(runs) == {"s021_path_g1_s101"}


def test_every_checkpoint_the_c6_pass_scores_is_a_registered_final():
    loc = by_location()
    need_sha = os.environ.get("REG2_C6_REQUIRE_SHA") == "1"
    for r in c6_list():
        es = [e for e in loc.get(f"pc:~/planck/runs/{DR2.EXP}/{r}", []) if e["kind"] == "from_scratch"]
        assert len(es) == 1, (r, len(es))
        e = es[0]
        assert [f["path"] for f in e["files"]] == [f"final_{DR2.STEP:08d}.pt"], r
        assert e["id"].endswith("/final") and e["status"] == "success" and e["run"]["state"] == "completed", r
        assert e["hparams"]["final_step"] == DR2.STEP, r
        sha = e["files"][0]["sha256"]
        assert (sha is None and not need_sha) or re.fullmatch(r"[0-9a-f]{64}", sha or ""), r
