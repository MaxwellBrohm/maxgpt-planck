"""models/registry.jsonl's lines for the 33 runs of plan robustness_k5 (SCREENS.txt AMENDMENT SEEDS-103-105; registered
2026-12-02, ROBUSTNESS CLOSED, models/MODELS.md section 15): one saved final each, at the run folder, with the sha256 the
PC computed (robust_out/final_sha256.txt, the copy of the file ROBUSTNESS READING, THE READ pins), train.py's hash of the
committed config, the queue's commit, start and end inside the queue's session and in the plan's order, and the
fields of the same run at seed 101 but name, seed and times. No model, nothing on the PC.
  ~/.venvs/planck/bin/python -m pytest -q experiments/screens/tests/test_registry_robust.py
"""
import datetime as dt, hashlib, json, os, sys  # noqa: E401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import robust_lib as RB  # noqa: E402
import screens_lib as L  # noqa: E402

REG = os.path.join(L.ROOT, "models", "registry.jsonl")
FINALS = os.path.join(L.HERE, "robust_out", "final_sha256.txt")
COMMIT = "198d0cd75103832dca1c61d975a3e6ff776691e0"
SESSION = ("2026-10-12T00:57:33-04:00", "2026-10-12T17:32:46-04:00")    # the queue start line and its mark
SAME = ("experiment", "arm", "role", "kind", "base_model", "params_total", "params_body", "params_source", "tokenizer",
        "data", "hparams", "status", "release")


def saved():
    out = {}
    for ln in open(REG):
        if ln.strip():
            e = json.loads(ln)
            if e["experiment"] == "SCREENS" and e["kind"] == "from_scratch" and e["locations"]:
                out.setdefault(e["locations"][0].rsplit("/", 1)[1], []).append(e)
    return out


def test_the_copy_is_the_file_the_read_pins():
    sec = " ".join(RB.entry_text().split("\nROBUSTNESS READING, THE READ (", 1)[1].split("\n\n", 1)[0].split())
    assert f"final_sha256.txt {L.sha256(FINALS)}" in sec
    rows = [ln.split() for ln in open(FINALS)]
    assert sorted(r[1] for r in rows) == sorted(f"{r}/final_00007630.pt" for r in RB.NEW) and len(rows) == 33


def test_each_robustness_run_has_one_saved_final():
    got, pc = saved(), {r.split("/")[0]: s for s, r in (ln.split() for ln in open(FINALS))}
    assert set(RB.NEW) <= set(got) and all(len(got[r]) == 1 for r in RB.NEW)
    for r in RB.NEW:
        (e,) = got[r]
        (ref,) = got[RB.SEED_RE.sub("_s101", r)]
        s = int(r[-3:])
        assert e["seed"] == s and e["id"] == ref["id"].replace("s101/final", f"s{s}/final") and e["id"] != ref["id"]
        assert {k: e[k] for k in SAME} == {k: ref[k] for k in SAME}, r
        assert e["files"] == [{"path": "final_00007630.pt", "bytes": None, "sha256": pc[r]}], r
        assert e["locations"] == [f"pc:~/planck/runs/SCREENS/{r}"] and e["created"] is None
        assert "files.bytes is null" in e["notes"] and "created is null" in e["notes"]
        assert e["result"].startswith("read 2026-11-30 in the robustness reading") and \
            e["result"].endswith("no value of it is copied into this entry")
        assert ("for S006's onset only" in e["result"]) == (e["role"] == "ind_matched_lr") == r.startswith("s006_mtp_g1")
    assert len({e[0]["files"][0]["sha256"] for r, e in got.items() if r in RB.NEW}) == 33


def test_config_hash_code_and_times():
    sys.path.insert(0, os.path.join(L.ROOT, "harness"))
    import runio
    got = saved()
    t = lambda x: dt.datetime.fromisoformat(x)  # noqa: E731
    last = t(SESSION[0])
    digests = set()
    for r in RB.NEW:                                   # seed-major, the plan's order
        (e,) = got[r]
        cfg = runio.load_yaml(L.find(r)[0])
        assert e["config_sha256"] == hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
        rel = os.path.relpath(L.find(r)[0], L.ROOT)
        assert e["config_source"] == f"pc:~/planck/runs/runs.jsonl start event ({rel} at {COMMIT[:7]})"
        assert e["code"]["git_commit"] == COMMIT and e["code"]["relation"] == "pre_run"
        assert e["code"]["digest_source"] == "pc:~/planck/runs/SCREENS/code_sha256_20261012_005733.txt"
        digests.add(e["code"]["digest_sha256"])
        assert last <= t(e["run"]["started"]) < t(e["run"]["ended"]) <= t(SESSION[1]), r
        last = t(e["run"]["ended"])
        assert e["hparams"]["lr"] == cfg["optim"]["lr"] and cfg["seed"] == e["seed"]
    assert len(digests) == 1
