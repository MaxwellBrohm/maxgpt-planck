"""S017's Q2 tools and LOOK-2 ENVIRONMENT's fingerprint (gpu_sampler2.py, s017_q2.py, fingerprint2.py). No model, no GPU.
  sampler    a fake /proc: processes with /dev/dxg or /dev/nvidia* open are GPU processes; the run's own train.py (its
             config path in the command line) is own, anything else is listed under "others"; the stop file ends it
  q2         per-stage medians from log.jsonl (the last record of a repeated step), stage tokens, T and the saving per
             seed; a seed whose run saw a non-lock GPU process is marked and the summary given without it too
  gate       a look-2 run trains only with SCORED replays of base2_s101 and of its own s101 run at its fingerprint
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fingerprint2 as FP  # noqa: E402
import gpu_sampler2 as GS  # noqa: E402
import s017_q2 as Q2  # noqa: E402


def fake_proc(root, procs):
    for pid, (cmd, dev) in procs.items():
        d = root / str(pid) / "fd"
        os.makedirs(d)
        (root / str(pid) / "cmdline").write_bytes(cmd.replace(" ", "\0").encode())
        os.symlink(dev, d / "3")


def test_sampler_marks_own_and_others(tmp_path):
    proc, out = tmp_path / "proc", tmp_path / "s017_span_g1_s101"
    os.makedirs(out)
    fake_proc(proc, {11: ("python train.py /q/cfg/s017_span_g1_s101.yaml --device cuda", "/dev/dxg"),
                     12: ("python /home/x/video-editor/train.py", "/dev/nvidia0"),
                     13: ("bash idle", "/dev/null")})
    assert GS.main([str(out), "--own", "/q/cfg/s017_span_g1_s101.yaml", "--proc", str(proc), "--smi", "true",
                    "--max-samples", "2", "--every", "0"]) == 0
    recs = [json.loads(x) for x in open(out / "gpu_others.jsonl")]
    assert len(recs) == 2 and {p["pid"] for p in recs[0]["gpu_procs"]} == {11, 12}
    assert [p["pid"] for p in recs[0]["others"]] == [12]
    (out / "SAMPLER_STOP").touch()
    assert GS.main([str(out), "--own", "x", "--proc", str(proc), "--smi", "true", "--every", "5"]) == 0
    assert len(open(out / "gpu_others.jsonl").read().splitlines()) == 3      # one sample, then the stop file


def log(run, rows, others=None):
    os.makedirs(run, exist_ok=True)
    with open(run / "log.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(run / "gpu_others.jsonl", "w") as f:
        f.write(json.dumps({"others": [{"cmd": c} for c in (others or [])]}) + "\n")


def rows(t1, t2):
    out, tok = [], 0
    for s in range(10, 7631, 10):
        tok += 1000
        out.append({"step": s, "tokens": tok, "tok_per_s": t1 if s < 3815 else t2})
    return out + [{"step": 3800, "tokens": 381000, "tok_per_s": t1}]          # a resumed run repeats a step


def test_q2_per_stage_and_marks(tmp_path):
    for s in Q2.SEEDS:
        log(tmp_path / f"base2_s{s}", rows(100.0, 100.0))
        log(tmp_path / f"s017_span_g1_s{s}", rows(125.0, 100.0), ["python video-editor/train.py"] if s == 103 else [])
    r = Q2.q2(str(tmp_path), 1.0)
    one = r["per_seed"][101]
    assert one["arm"]["median_1"] == 125.0 and one["arm"]["tokens_1"] == 381000 and one["arm"]["median_2"] == 100.0
    assert abs(one["saving_h"] - (381000 / 100 - 381000 / 125) / 3600) < 1e-12 and one["saving_pct"] > 0
    assert r["per_seed"][103]["marked"] and r["without_marked_seeds"]["seeds"] == [101, 102, 104, 105]
    assert r["saving_every_seed"] and r["all_seeds"]["faster"] == 5


def put_run(root, name, fp, scored=True):
    d = root / name
    os.makedirs(d, exist_ok=True)
    (d / "fingerprint.json").write_text(json.dumps(fp))
    if scored:
        (d / "SCORED").touch()


def test_fingerprint_gate(tmp_path):
    a, b = {"commit": "a", "torch": "2"}, {"commit": "b", "torch": "2"}
    put_run(tmp_path, "s019_acd_g2_s106", a, False)
    assert not FP.gate(str(tmp_path), "s019_acd_g2_s106")[0]
    put_run(tmp_path, "base2_s101_rp1", a)
    put_run(tmp_path, "s019_acd_g2_s101_rp1", b)
    ok, why = FP.gate(str(tmp_path), "s019_acd_g2_s106")
    assert not ok and "s019_acd_g2_s101" in why
    put_run(tmp_path, "s019_acd_g2_s101_rp2", a)
    assert FP.gate(str(tmp_path), "s019_acd_g2_s106")[0] and FP.gate(str(tmp_path), "s019_acd_g2_s103")[0]
    put_run(tmp_path, "base2_s107_rr1", a, False)
    put_run(tmp_path, "base2_s108_rr1", {"commit": "c", "torch": "2"}, False)
    assert FP.gate(str(tmp_path), "base2_s107_rr1")[0] and not FP.gate(str(tmp_path), "base2_s108_rr1")[0]
    put_run(tmp_path, "s019_acd_g2_s101_rp3", a, scored=False)
    assert FP.main(["same", str(tmp_path / "base2_s101_rp1"), str(tmp_path / "s019_acd_g2_s101_rp2")]) == 0
    assert FP.main(["same", str(tmp_path / "base2_s101_rp1"), str(tmp_path / "s019_acd_g2_s101_rp1")]) == 1


def test_fingerprint_gate_reads_the_replay_anchor(tmp_path, monkeypatch):
    """REPLAY ANCHOR (critique round 6, MEDIUM-1): when the committed extension record names base2_s102 as the anchor
    of base2_s101, a look-2 run needs a SCORED replay of base2_s102 at its fingerprint; base2_s101's no longer serves."""
    import screens2_reg as R
    rec = tmp_path / "look2_extends.json"
    rec.write_text(json.dumps({"extends": ["S010"], "picks": {}, "engine2": {}, "entry": "LOOK 1 READING (test)",
                               "replay_anchors": {"base2_s101": "base2_s102"}}))
    monkeypatch.setattr(R, "LOOK2_FILE", str(rec))
    root, a = tmp_path / "runs", {"commit": "a", "torch": "2"}
    put_run(root, "base2_s106", a, False)
    put_run(root, "base2_s101_rp1", a)
    ok, why = FP.gate(str(root), "base2_s106")
    assert not ok and "no SCORED replay of base2_s102" in why
    put_run(root, "base2_s102_rp1", a)
    assert FP.gate(str(root), "base2_s106")[0]


def test_fingerprint_resume_flag(tmp_path):
    assert FP.write(str(tmp_path / "r"), {"commit": "a"}) == 0 and FP.write(str(tmp_path / "r"), {"commit": "a"}) == 0
    assert FP.write(str(tmp_path / "r"), {"commit": "b"}) == 4
    assert json.load(open(tmp_path / "r" / "fingerprint.json"))["commit"] == "a"
