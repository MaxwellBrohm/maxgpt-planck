"""K1 build WP11: k1read.py fixed (K1 notes' FIXED block) and registry (the lines owed for K0's 11 runs), on hand
fixtures: a data root of manifests only, the checkout's own E2, E3 and tokenizer files, kconfig's own configs."""
import datetime
import hashlib
import json
import os
import shutil
import subprocess

import pytest

import check_k as CK
import kcommon as K
import kconfig as KC
import k1read as R

LANG = ("cccc", "dolly", "gutenberg", "irc", "oasst2", "stackexchange", "wikimedia")
STREAMS = ("skill",) + tuple(f"{a}/{s}" for a in ("CAP", "F0", "FH", "FL") for s in ("fact_bio", "fact_qa"))
TABLE = {"0.5": {"199": 2.4162, "200": 1.787}, "1": {"199": 3.0144, "200": 1.7853},
         "2": {"199": 0.7949, "200": 1.5418}, "4": {"199": 0.4395, "200": 0.4067}}
MEAN = {"0.5": 2.1016, "1": 2.3999, "2": 1.1684, "4": 0.4231}
SMOKE = {"reading": "K0-smoke", "pass": True, "time": "2026-12-04T07:04:45-0500", "tok_per_s": 217616.55,
         "hours_7630": 0.32393, "gpu_mem_max_mib": 9810}
COMMITS = ("1" * 40, "2" * 40)


def refused(fn, *a, **kw) -> str:
    try:
        fn(*a, **kw)
    except Exception as e:                          # a refusal's own text, or an unforeseen error's: both are read
        return f"{type(e).__name__}: {e}"
    return "not refused"


def value(fn, *a):
    try:
        return fn(*a)
    except Exception as e:                          # read as a value, so a refusal fails the test's own assert
        return f"{type(e).__name__}: {e}"


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def config(c, n):
    pb = {"every": KC.CKPT, "files": [{"file": f"{KC.ROOTREL}/data/k/evals/k_probe.jsonl", "sha256": "a" * 64}]}
    with open(os.path.join(c, n + ".yaml"), "w") as f:
        f.write(KC.text(n, 4.0, pb, "test"))


def build(base):
    """<base>/planck/data/k: 11 eval entries, a manifest per stream directory, check.json passed by this checkout's
    check code; the starter manifest; configs (kconfig's k0cap and nine K1 at g 4), plans and readings."""
    pr = os.path.join(base, "planck")
    d = os.path.join(pr, "data", "k")
    sets = {n: {"n": i + 1, "sha256": f"{i:x}" * 64} for i, n in enumerate(
        ("conflict", "fb_probe", "k2_a", "k2_b", "k5", "k_dev", "k_eval_id", "k_eval_ood", "k_eval_s", "k_probe"))}
    sets["fb_probe_cap"] = {"n": 73728, "sha256": R.FB_CAP_SHA}
    wjson(os.path.join(d, "evals", "manifest.json"), {"sets": sets})
    mans = {}
    for i, s in enumerate(STREAMS):
        wjson(os.path.join(d, s, "manifest.json"), {"files": {f"{s.split('/')[-1]}-0000{j}.bin": f"{i}{j}" * 32
                                                              for j in range(2)}})
        mans[s] = K.sha256_file(os.path.join(d, s, "manifest.json"))
    wjson(os.path.join(pr, R.LANG_MAN), {"sources": list(LANG)})
    ceil = {f: {"k_eval_id": {"value": 0.5, "from": "gate"}, "train": {"value": 0.625, "from": f"{f}-RULE"}}
            for f in "RUBFAP"}
    wjson(os.path.join(d, "check.json"), {
        "pass": True, "fails": [], "ceilings": ceil, "data_manifests": mans, "sets": check_sets(),
        "fact_purity": {"FL": {"skill_or_heldout_token": 0, "non_low_name_in_FL": 0}, "F0": {"fb_name_in_F0": 0}},
        "code_sha256": {c: K.sha256_file(os.path.join(K.HERE, c)) for c in CK.CHECK_CODE},
        "evals_sha256": {f"{n}.jsonl": s["sha256"] for n, s in sets.items()}})
    c = os.path.join(base, "configs")
    os.makedirs(c)
    b5 = os.path.join(K.ROOT, "experiments", "E2_lr_transfer", "configs", "base5m.yaml")
    with open(os.path.join(c, "k_base.yaml"), "w") as f:
        f.write(KC.BASE_TEXT.replace("../../E2_lr_transfer/configs/base5m.yaml", b5))
    shutil.copy(os.path.join(K.ROOT, "experiments", "K", "configs", "prereg.yaml"), c)
    for n in R.FIXED_RUNS:
        config(c, n)
    for n in ("k0_smoke_s200", "k0g_g4_s200"):
        shutil.copy(os.path.join(K.ROOT, "experiments", "K", "configs", n + ".yaml"), c)
    p = os.path.join(base, "plans")
    os.makedirs(p)
    for n in R.FIXED_PLANS:
        with open(os.path.join(p, n), "w") as f:
            f.write(f"plan {n}\n")
    rd = os.path.join(base, "readings.jsonl")
    with open(rd, "w") as f:
        for r in (SMOKE, {"reading": "K0-g", "g": 4.0, "final": True, "table": TABLE, "mean": MEAN}):
            f.write(json.dumps(r) + "\n")
    return d, c, p, rd


def check_sets():
    """check.json's per-set reports as check_k writes them (purity.accept's oracles, balance, purity): the training
    stream, the 6 eval sets of check_k.EVAL_SPLIT the manifest names, one OOD column (no balance rule there)."""
    out = {}
    for i, n in enumerate(("skill_train", "k_eval_id", "k_eval_s", "k_dev", "k_probe", "k2_a", "k2_b", "OOD-VALH")):
        out[n] = {"pass": True, "fails": [], "n": 10 + i,
                  "oracles": {f: {"O2": round(0.1 * (j + 1) + i / 100, 4), "O1": 0.5, "IDEAL": 1.0, "n": 64 + j}
                              for j, f in enumerate("PARUBF" if i % 2 else "RUBFAP")},
                  "balance": {} if n.startswith("OOD") else {"R.last": [0.25, 0.2501], "F.last_k2": [0.5, 0.5, 40 + i]},
                  "purity": {"fb_or_filler_name": 0, "heldout_token": 0, "kevs_triple": 0,
                             "candidate_not_one_token": 0, "round_trip": 0}}     # the train split's own order
    return out


def mutants_file(path, edit=None):
    """The tally lines of every K mutation list of this checkout, all killed (edit: {list: line} replaces)."""
    lines = {n: f"{n}: killed {k}, SURVIVED 0, INVALID 0, not run 0 of {k}" for n, k in R.mutant_lists().items()}
    lines.update(edit or {})
    with open(path, "w") as f:
        f.write("".join(x + "\n" for x in lines.values() if x is not None))
    return str(path)


PY = {"harness": ["harness/runio.py", "harness/budget.py"], "data_prep": ["data_prep/bpb.py"],
      "experiments/K/code": ["experiments/K/code/kfacts.py", "experiments/K/code/tests/conftest.py",
                             "experiments/K/code/kcommon.py"]}


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    base = str(tmp_path_factory.mktemp("k1rec"))
    d, c, p, rd = build(base)
    mp = pytest.MonkeyPatch()
    mp.setattr(KC, "CONF", c)
    mp.setattr(KC, "PLANS", p)
    mp.setattr(KC, "READINGS", rd)
    yield {"base": base, "data": d, "conf": c, "plans": p, "readings": rd,
           "lines": R.fixed_lines(d, COMMITS[0], PY, mutants=mutants_file(os.path.join(base, "mutants.txt")))}
    mp.undo()


def sha(p):
    return hashlib.sha256(open(os.path.join(K.ROOT, p), "rb").read()).hexdigest()


def test_fixed_block_by_hand(fx):
    L = fx["lines"]
    assert L[0].endswith(f"code commit {COMMITS[0]})")
    want = {d: hashlib.sha256("".join(f"{sha(x)}  {x}\n" for x in sorted(ps)).encode()).hexdigest()
            for d, ps in PY.items()}
    assert [x for x in L if x.startswith("    ") and " files, " in x] == [
        "    harness: 2 files, " + want["harness"], "    data_prep: 1 files, " + want["data_prep"],
        "    experiments/K/code: 3 files, " + want["experiments/K/code"]]
    i = L.index("    each experiments/K/code .py file but tests:")
    assert L[i + 1:i + 3] == [f"      kcommon.py {sha('experiments/K/code/kcommon.py')}",
                              f"      kfacts.py {sha('experiments/K/code/kfacts.py')}"]
    assert L[i + 3] == f"  Tokenizer: {K.TOK_REL} {K.TOK_SHA256}"
    e3 = sha("experiments/E3_seed_noise/results.json")
    assert R.E3_FIXED.findall("\n".join(L)) == [e3]
    j = L.index(f"  E3 results.json sha256 {e3}")
    assert L[j + 1].startswith("    F(CHAT): SD_d 0.002777, SD_d_rel 0.002422, df 7, u 1.3533")
    assert L[j + 2].startswith("    F(PROSE): SD_d 0.002017, SD_d_rel 0.001460, df 7, u 1.3533")
    assert L[j - 1] == (f"  E2 results.json {sha('experiments/E2_lr_transfer/results.json')}: stage C pick eta_5 "
                        "0.003, r_5 1 (E3's recheck CONFIRM)")
    k = L.index("  g_K 4 (the final K0-g pick); the K0-g table (K-DEV objective, seed 199, seed 200, mean):")
    assert L[k + 1:k + 5] == ["    g 0.5: 2.4162 1.7870 2.1016", "    g 1: 3.0144 1.7853 2.3999",
                              "    g 2: 0.7949 1.5418 1.1684", "    g 4: 0.4395 0.4067 0.4231"]
    smoke = [x for x in L if x.startswith("  Smoke:")]
    assert smoke == ["  Smoke: K0-smoke pass true (2026-12-04T07:04:45-0500): 217616.55 tok/s, 0.3239 h a 7,630-step "
                     "run (SPEC 13's T 0.31 replaced), GPU memory 9810 MiB"]


def test_fixed_block_items_shards_configs(fx):
    L, d = fx["lines"], fx["data"]
    assert "    fb_probe_cap n 73728 " + R.FB_CAP_SHA in L
    assert "    k_probe n 10 " + "9" * 64 in L
    heads = [x for x in L if x.startswith("    ") and " (arms " in x or x.startswith("    LANG (")]
    ms = {s: K.sha256_file(os.path.join(d, s, "manifest.json")) for s in STREAMS}
    assert heads == [f"    {s} (arms {s.split('/')[0]}): manifest {ms[s]}, 2 files" for s in STREAMS[1:]] + [
        f"    skill (arms F0 FH FL): manifest {ms['skill']}, 2 files",
        f"    LANG (7 sources, arms F0 FH FL): {R.LANG_MAN} "
        f"{K.sha256_file(os.path.join(fx['base'], 'planck', R.LANG_MAN))}"]
    i = L.index(heads[2])
    assert L[i + 1:i + 3] == ["      fact_bio-00000.bin " + "30" * 32, "      fact_bio-00001.bin " + "31" * 32]
    assert "      R: k_eval_id 0.5000 (gate), train 0.6250 (R-RULE)" in L
    import runio
    cl = [x for x in L if x.startswith("    k0cap_s200 ") or x.startswith("    k1_")]
    assert [x.split()[0] for x in cl] == list(R.FIXED_RUNS)
    p = os.path.join(fx["conf"], "k1_fl_s202.yaml")
    assert f"    k1_fl_s202 {K.sha256_file(p)} {R.cfg_sha(runio.load_yaml(p))}" in cl
    assert f"    plans/k1b.txt {K.sha256_file(os.path.join(fx['plans'], 'k1b.txt'))}" in L
    assert L[-1].startswith("  K0-cap label: appended after gate cap")


def test_fixed_block_is_what_k1_reads(fx, tmp_path, monkeypatch):
    n = tmp_path / "notes.txt"
    n.write_text("K1 notes\n" + "\n".join(fx["lines"]) + "\n")
    monkeypatch.setattr(R, "K1_NOTES", str(n))
    assert R.e3_noise()[1] == sha("experiments/E3_seed_noise/results.json")


def edit(path, fn):
    with open(path) as f:
        o = json.load(f)
    fn(o)
    with open(path, "w") as f:
        json.dump(o, f)


def test_fixed_refusals(fx, tmp_path, monkeypatch):
    base = str(tmp_path)
    d, c, p, rd = build(base)
    monkeypatch.setattr(KC, "CONF", c)
    monkeypatch.setattr(KC, "PLANS", p)
    monkeypatch.setattr(KC, "READINGS", rd)
    run = lambda: refused(R.fixed_lines, d, COMMITS[0], PY, mutants=mutants_file(tmp_path / "m.txt"))
    assert run() == "not refused"
    edit(os.path.join(d, "check.json"), lambda o: o.update(fails=["x"]))
    assert run() == "ValueError: check.json: pass True, 1 fails: not accepted"
    edit(os.path.join(d, "check.json"), lambda o: o.update(fails=[], **{"pass": False}))
    assert run() == "ValueError: check.json: pass False, 0 fails: not accepted"
    edit(os.path.join(d, "check.json"), lambda o: o.update(**{"pass": True}))
    edit(os.path.join(d, "FL", "fact_qa", "manifest.json"), lambda o: o["files"].update(x="0" * 64))
    assert run() == "ValueError: FL/fact_qa/manifest.json is not the manifest gen.py check read (check.json " \
                    "data_manifests)"
    edit(os.path.join(d, "check.json"), lambda o: o["data_manifests"].update(
        {"FL/fact_qa": K.sha256_file(os.path.join(d, "FL", "fact_qa", "manifest.json"))}))
    assert run() == "not refused"
    for f, k in (("evals/manifest.json", "sets"), ("check.json", "evals_sha256")):
        edit(os.path.join(d, f), lambda o: o[k].update(
            {("fb_probe_cap" if k == "sets" else "fb_probe_cap.jsonl"): {"n": 1, "sha256": "e" * 64}
             if k == "sets" else "e" * 64}))
    assert run() == "ValueError: evals/manifest.json: fb_probe_cap is not FB-PROBE-CAP's fixed file"


def test_fixed_refusals_configs_plans_readings(fx, tmp_path, monkeypatch):
    base = str(tmp_path)
    d, c, p, rd = build(base)
    monkeypatch.setattr(KC, "CONF", c)
    monkeypatch.setattr(KC, "PLANS", p)
    monkeypatch.setattr(KC, "READINGS", rd)
    run = lambda: refused(R.fixed_lines, d, COMMITS[0], PY, mutants=mutants_file(tmp_path / "m.txt"))
    os.unlink(os.path.join(p, "k1b.txt"))
    assert run() == "ValueError: plans/k1b.txt: absent (kconfig.py k1 first)"
    os.unlink(os.path.join(c, "k1_fh_s203.yaml"))
    assert run() == "ValueError: k1_fh_s203: no config k1_fh_s203.yaml in the checkout (kconfig.py k1 first)"
    t = open(os.path.join(c, "k1_fh_s202.yaml")).read()
    with open(os.path.join(c, "k1_fh_s202.yaml"), "w") as f:
        f.write(t.replace("seed: 202", "seed: 203"))
    assert run().startswith("ValueError: k1_fh_s202: ")
    with open(rd, "w") as f:
        f.write(json.dumps({**SMOKE, "pass": False}) + "\n")
        f.write(json.dumps({"reading": "K0-g", "g": 4.0, "final": True, "table": TABLE, "mean": MEAN}) + "\n")
    config(c, "k1_fh_s202")
    config(c, "k1_fh_s203")
    with open(os.path.join(p, "k1b.txt"), "w") as f:
        f.write("plan\n")
    assert run() == f"ValueError: {rd}: no passed K0-smoke line"
    with open(rd, "w") as f:
        f.write(json.dumps(SMOKE) + "\n")
        f.write(json.dumps({"reading": "K0-g", "g": 2.0, "final": False, "table": TABLE, "mean": MEAN}) + "\n")
    assert run() == f"ValueError: {rd}: no final K0-g pick"


def test_fixed_refuses_another_tokenizer(fx, tmp_path):
    t = tmp_path / K.TOK_REL
    t.parent.mkdir(parents=True)
    t.write_bytes(open(os.path.join(K.ROOT, K.TOK_REL), "rb").read() + b" ")
    msg = refused(R.fixed_lines, fx["data"], COMMITS[0], {d: [] for d in R.CODE_DIRS}, root=str(tmp_path),
                  mutants=mutants_file(tmp_path / "m.txt"))
    assert msg.startswith(f"ValueError: {K.TOK_REL}: sha256 ") and msg.endswith(f"is not SPEC 1's {K.TOK_SHA256}")


def test_fixed_acceptance_report(fx):
    """R14: every set's every oracle per family (RUBFAP order, oracles sorted, n with them), its balance rates and
    purity counts, then the fact streams' purity, in sets' sorted order; the ceilings after."""
    L, head = fx["lines"], "    every oracle per family and column, balance rates, purity counts (check.json sets):"
    assert head in L
    i = L.index(head)
    sets = check_sets()
    want = []
    for n in sorted(sets):
        k = ("skill_train", "k_eval_id", "k_eval_s", "k_dev", "k_probe", "k2_a", "k2_b", "OOD-VALH").index(n)
        for f in "RUBFAP":
            j = ("PARUBF" if k % 2 else "RUBFAP").index(f)
            want.append(f"      {n} {f}: IDEAL 1.0000, O1 0.5000, O2 {0.1 * (j + 1) + k / 100:.4f}, n {64 + j}")
        want.append(f"      {n} balance: " + ("none (no balance rule on this set)" if n.startswith("OOD") else
                                              f"F.last_k2 0.5000 / 0.5000 / {40 + k}, R.last 0.2500 / 0.2501"))
        want.append(f"      {n} purity: candidate_not_one_token 0, fb_or_filler_name 0, heldout_token 0, "
                    "kevs_triple 0, round_trip 0")
    want += ["      fact purity F0: fb_name_in_F0 0", "      fact purity FL: non_low_name_in_FL 0, skill_or_heldout_token 0"]
    assert L[i + 1:i + 1 + len(want)] == want
    assert L[i + 1 + len(want)] == "    ceilings (check.json, value and source):"
    assert L[i - 1].startswith("  SPEC 5 acceptance: check.json ") and L[i - 1].endswith(", kcommon.py)")


def test_acceptance_balance_tuples_print_as_lists():
    """check_k.run's in-memory report holds balance rates as tuples, its check.json as lists: the same lines."""
    fp = {"F0": {"fb_name_in_F0": 0}}
    lists = R.acceptance_lines({"sets": check_sets(), "fact_purity": fp}, {})
    tup = check_sets()
    for s in tup.values():
        s["balance"] = {k: tuple(v) for k, v in s["balance"].items()}
    assert R.acceptance_lines({"sets": tup, "fact_purity": fp}, {}) == lists
    assert "      k_eval_id balance: F.last_k2 0.5000 / 0.5000 / 41, R.last 0.2500 / 0.2501" in lists


def test_fixed_mutant_results(fx):
    """R14: one tally line per K mutation list of this checkout (tests/mutation_k*.py), each list's own size."""
    import mutation_k1
    L, head = fx["lines"], "  Mutant results (the K mutation lists run whole, every mutant killed):"
    assert head in L
    i = L.index(head)
    got = L[i + 1:i + 10]
    names = sorted(os.path.basename(x) for x in os.listdir(os.path.join(K.HERE, "tests"))
                   if x.startswith("mutation_k") and x.endswith(".py"))
    assert [x.split(":")[0].strip() for x in got] == names and len(names) == 9
    n = len(mutation_k1.M)
    assert f"    mutation_k1.py: killed {n}, SURVIVED 0, INVALID 0, not run 0 of {n}" in got
    assert L[i - 1].startswith("      P: ")


def test_fixed_acceptance_refusals(fx, tmp_path, monkeypatch):
    """R14: check.json without a set check_k writes, without a set's oracles, balance or purity, without fact_purity,
    or without any OOD column: refused, the missing key named."""
    d, c, p, rd = build(str(tmp_path))
    monkeypatch.setattr(KC, "CONF", c)
    monkeypatch.setattr(KC, "PLANS", p)
    monkeypatch.setattr(KC, "READINGS", rd)
    m = mutants_file(tmp_path / "m.txt")
    cj = os.path.join(d, "check.json")
    run = lambda: refused(R.fixed_lines, d, COMMITS[0], PY, mutants=m)                 # noqa: E731
    assert run() == "not refused"
    for k in R.ACCEPT_KEYS:
        edit(cj, lambda o: o["sets"]["k_eval_s"].pop(k))
        assert run() == f"ValueError: check.json: sets.k_eval_s lacks {k}: no SPEC 5 acceptance report without it (R14)"
        edit(cj, lambda o: o["sets"]["k_eval_s"].update({k: check_sets()["k_eval_s"][k]}))
    edit(cj, lambda o: o["sets"].pop("k_dev"))
    assert run() == "ValueError: check.json: sets lacks k_dev: no SPEC 5 acceptance report without it (R14)"
    edit(cj, lambda o: o["sets"].update(k_dev=check_sets()["k_dev"], **{"OOD-X": o["sets"].pop("OOD-VALH")}))
    assert run() == "not refused"
    edit(cj, lambda o: o["sets"].pop("OOD-X"))
    assert run() == "ValueError: check.json: sets lacks OOD-*: no SPEC 5 acceptance report without it (R14)"
    edit(cj, lambda o: o["sets"].update({"OOD-VALH": check_sets()["OOD-VALH"]}) or o["sets"].pop("skill_train"))
    assert run() == "ValueError: check.json: sets lacks skill_train: no SPEC 5 acceptance report without it (R14)"
    edit(cj, lambda o: o["sets"].update(skill_train=check_sets()["skill_train"]) or o.pop("fact_purity"))
    assert run() == "ValueError: check.json lacks fact_purity: no SPEC 5 acceptance report without it (R14)"


def test_fixed_mutants_refusals(fx, tmp_path):
    """R14's --mutants file: refused on a survivor, an INVALID, a "not run" above 0, a list missing, a line of another
    form, a list not in this checkout or given twice, a total that is not the list's size."""
    n = R.mutant_lists()["mutation_k1b.py"]
    run = lambda e: refused(R.mutant_lines, mutants_file(tmp_path / "m.txt", e))          # noqa: E731
    p = str(tmp_path / "m.txt")
    assert run({}) == "not refused"
    assert run({"mutation_k1b.py": f"mutation_k1b.py: killed {n - 1}, SURVIVED 1, INVALID 0, not run 0 of {n}"}) == (
        f"ValueError: {p}: mutation_k1b.py reads SURVIVED 1: not accepted")
    assert run({"mutation_k1b.py": f"mutation_k1b.py: killed {n - 2}, SURVIVED 0, INVALID 2, not run 0 of {n}"}) == (
        f"ValueError: {p}: mutation_k1b.py reads INVALID 2: not accepted")
    assert run({"mutation_k1b.py": f"mutation_k1b.py: killed {n - 3}, SURVIVED 0, INVALID 0, not run 3 of {n}"}) == (
        f"ValueError: {p}: mutation_k1b.py reads not run 3: not accepted")
    assert run({"mutation_k1b.py": None}) == f"ValueError: {p}: no tally line for mutation_k1b.py"
    assert run({"mutation_k1b.py": f"mutation_k1b.py: killed {n} of {n}"}) == (
        f"ValueError: {p}: 'mutation_k1b.py: killed {n} of {n}' is not a tally line '<list>: killed N, SURVIVED S, "
        "INVALID I, not run R of T'")
    good = f"mutation_k1b.py: killed {n}, SURVIVED 0, INVALID 0, not run 0 of {n}"
    for bad in ("x " + good, good + " x"):
        assert run({"mutation_k1b.py": bad}) == (
            f"ValueError: {p}: {bad!r} is not a tally line '<list>: killed N, SURVIVED S, INVALID I, not run R of T'")
    assert run({"mutation_k9.py": "mutation_k9.py: killed 1, SURVIVED 0, INVALID 0, not run 0 of 1"}) == (
        f"ValueError: {p}: mutation_k9.py is not a K mutation list of this checkout")
    assert run({"x": f"mutation_k1b.py: killed {n}, SURVIVED 0, INVALID 0, not run 0 of {n}"}) == (
        f"ValueError: {p}: mutation_k1b.py given twice")
    assert run({"mutation_k1b.py": f"mutation_k1b.py: killed {n - 1}, SURVIVED 0, INVALID 0, not run 0 of {n - 1}"}) == (
        f"ValueError: {p}: mutation_k1b.py reads killed {n - 1} of {n - 1}; the list holds {n}")
    assert run({"mutation_k1b.py": f"mutation_k1b.py: killed {n - 1}, SURVIVED 0, INVALID 0, not run 0 of {n}"}) == (
        f"ValueError: {p}: mutation_k1b.py reads killed {n - 1} of {n}; the list holds {n}")


def test_fixed_needs_the_mutants_file(fx, capsys):
    assert R.main(["fixed", "--data", fx["data"]]) == 2
    assert "fixed needs --data DATA_ROOT and --mutants FILE" in capsys.readouterr().err


def test_cap_label_line(tmp_path):
    rd = tmp_path / "r.jsonl"
    line = {"reading": "K0-cap", "run": "k0cap_s200", "R_cap": 0.6, "label": "PARTIAL", "inputs": "d" * 64}
    rd.write_text(json.dumps(line) + "\n")
    assert R.cap_label_line(str(rd)) == (f"  K0-cap label PARTIAL (R_cap 0.6000, the K0-cap line of runs/K/"
                                         f"readings.jsonl, inputs {'d' * 64})")
    rd.write_text(json.dumps(line) + "\n" + json.dumps(line) + "\n")
    assert refused(R.cap_label_line, str(rd)).startswith("ValueError: ")


def git_ok():
    try:
        return subprocess.run(["git", "--version"], capture_output=True).returncode == 0
    except OSError:
        return False


@pytest.mark.skipif(not git_ok(), reason="no usable git here")
def test_tracked_refuses_a_changed_checkout(tmp_path):
    r = str(tmp_path)
    g = lambda *a: subprocess.run(["git", "-C", r, *a], check=True, capture_output=True)
    g("init", "-q")
    for p in ("harness/a.py", "harness/b.txt", "data_prep/c.py", "experiments/K/code/d.py", "other/e.py"):
        os.makedirs(os.path.dirname(os.path.join(r, p)), exist_ok=True)
        with open(os.path.join(r, p), "w") as f:
            f.write(p + "\n")
    g("add", ".")
    g("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-q", "--no-verify",
      "-m", "t")
    head = subprocess.run(["git", "-C", r, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert R.tracked(r) == (head, {"harness": ["harness/a.py"], "data_prep": ["data_prep/c.py"],
                                   "experiments/K/code": ["experiments/K/code/d.py"]})
    with open(os.path.join(r, "other", "e.py"), "a") as f:
        f.write("x\n")
    assert R.tracked(r)[0] == head
    with open(os.path.join(r, "data_prep", "c.py"), "a") as f:
        f.write("x\n")
    assert refused(R.tracked, r).startswith("ValueError: the checkout has changes under harness, data_prep")


# registry


QLOG = ["2026-12-04 07:00:58 queue start: exp K, plan k0.txt (sha256 0123456789abcdef), code commit "
        f"{COMMITS[0]}, data D",
        "2026-12-04 07:01:00 train k0_smoke_s200.yaml --save 1",
        "2026-12-04 07:02:00 done k0_smoke_s200 rc 0",
        "2026-12-04 09:32:10 queue start: exp K, plan k0x.txt (sha256 0123456789abcdef), code commit "
        f"{COMMITS[1]}, data D",
        "2026-12-04 09:50:00 train k0g_g4_s200.yaml --save 1",
        "2026-12-04 10:12:00 done k0g_g4_s200 rc 0"]
LISTS = {"code_sha256_20261204_070057.txt": "a  x\n", "code_sha256_20261204_093209.txt": "b  y\n"}
STEPS = {"k0_smoke_s200": 306, "k0g_g4_s200": 7630}
MTIME = 1_796_000_000


def runs(base, cfgdir, events=None, qlog=QLOG, lists=LISTS):
    import runio
    rd = os.path.join(base, "runs", "K")
    os.makedirs(rd)
    ev = []
    for i, (n, st) in enumerate(STEPS.items()):
        os.makedirs(os.path.join(rd, n))
        fp = os.path.join(rd, n, f"final_{st:08d}.pt")
        with open(fp, "wb") as f:
            f.write(bytes(range(10 + i)))
        os.utime(fp, (MTIME + i, MTIME + i))
        cs = R.cfg_sha(runio.load_yaml(os.path.join(cfgdir, n + ".yaml")))
        ev += [{"time": f"2026-12-04T0{7 + 2 * i}:01:1{i}-0500", "event": "start", "run": n, "config_sha256": cs,
                "n_params": 5_010_133, "batch_tokens": 32768, "precision": "bf16", "schedule": {"total_steps": st}},
               {"time": f"2026-12-04T0{7 + 2 * i}:03:2{i}-0500", "event": "end", "run": n}]
    with open(os.path.join(base, "runs.jsonl"), "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in (events or ev))
    with open(os.path.join(rd, "queue_k.txt"), "w") as f:
        f.write("\n".join(qlog) + "\n")
    for n, t in lists.items():
        with open(os.path.join(rd, n), "w") as f:
            f.write(t)
    return rd, os.path.join(base, "runs.jsonl"), ev


def entries(fx, rd, rj, names=tuple(STEPS)):
    ev, ql = K.read_jsonl(rj), open(os.path.join(rd, "queue_k.txt")).read().splitlines()
    return [R.k0_entry(rd, fx["data"], n, ev, ql, "pc:~/planck/runs/K") for n in names]


def test_registry_queue_code(tmp_path):
    rd = str(tmp_path)
    for n, t in LISTS.items():
        (tmp_path / n).write_text(t)
    assert value(R.queue_code, QLOG, rd, "k0g_g4_s200") == (COMMITS[1], "code_sha256_20261204_093209.txt")
    two = QLOG + [QLOG[3].replace(COMMITS[1], "3" * 40).replace("09:32:10", "11:00:00"),
                  "2026-12-04 11:00:05 train k0g_g4_s200.yaml --save 1"]
    assert refused(R.queue_code, two, rd, "k0g_g4_s200").startswith("ValueError: k0g_g4_s200: trained under commits")
    (tmp_path / "code_sha256_20261204_093209.txt").unlink()
    (tmp_path / "code_sha256_20261204_093215.txt").write_text("c  z\n")
    assert refused(R.queue_code, QLOG, rd, "k0g_g4_s200") == (
        "ValueError: k0g_g4_s200: 0 code lists written in the 120 s before its queue start at 2026-12-04 09:32:10")
    assert refused(R.queue_code, QLOG[1:2], rd, "k0_smoke_s200") == (
        "ValueError: k0_smoke_s200: a train line before any queue start")


def test_registry_lines_by_hand(fx, tmp_path):
    import runio
    rd, rj, _ = runs(str(tmp_path), fx["conf"])
    sm, kg = entries(fx, rd, rj)
    assert (sm["id"], sm["role"], sm["status"], sm["seed"], kg["id"], kg["role"], kg["status"], kg["seed"]) == (
        "K/FH/k0_smoke_s200/final", "smoke", "diagnostic", 200, "K/FH/k0g_g4_s200/final", "lr_search", "success", 200)
    assert (sm["params_total"], sm["params_body"]) == (5_010_133, 3_437_269)
    assert sm["code"] == {"git_commit": COMMITS[0], "relation": "pre_run",
                          "digest_sha256": hashlib.sha256(b"a  x\n").hexdigest(),
                          "digest_source": "pc:~/planck/runs/K/code_sha256_20261204_070057.txt"}
    assert kg["code"]["git_commit"] == COMMITS[1]
    assert kg["code"]["digest_source"] == "pc:~/planck/runs/K/code_sha256_20261204_093209.txt"
    assert kg["config_sha256"] == R.cfg_sha(runio.load_yaml(os.path.join(fx["conf"], "k0g_g4_s200.yaml")))
    assert (sm["run"]["started"], sm["run"]["ended"], kg["run"]["started"]) == (
        "2026-12-04T07:01:10-05:00", "2026-12-04T07:03:20-05:00", "2026-12-04T09:01:11-05:00")
    assert sm["files"] == [{"path": "final_00000306.pt", "bytes": 10,
                            "sha256": hashlib.sha256(bytes(range(10))).hexdigest()}]
    assert kg["files"][0]["path"] == "final_00007630.pt" and kg["files"][0]["bytes"] == 11
    assert kg["created"] == datetime.datetime.fromtimestamp(MTIME + 1).astimezone().isoformat(timespec="seconds")
    assert kg["locations"] == ["pc:~/planck/runs/K/k0g_g4_s200"]
    d = fx["data"]
    pairs = [[f"data/k/{s}", K.sha256_file(os.path.join(d, s, "manifest.json"))]
             for s in ("FH/fact_bio", "FH/fact_qa")]
    pairs += [[f"data/shards/starter_v0_8k/{x}", K.sha256_file(os.path.join(fx["base"], "planck", R.LANG_MAN))]
              for x in LANG]
    pairs.insert(2, ["data/k/skill", K.sha256_file(os.path.join(d, "skill", "manifest.json"))])
    pairs.sort()
    assert kg["data"]["sha256"] == hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
    assert "(g_K 4, final)" in kg["result"] and kg["hparams"]["lr"] == 0.012
    got = R.registry_lines(rd, d, rj, os.path.join(K.ROOT, "models", "registry.jsonl"), names=tuple(STEPS))
    assert [e["id"] for e in got] == [sm["id"], kg["id"]]


def test_registry_refusals(fx, tmp_path):
    base = str(tmp_path)
    rd, rj, ev = runs(base, fx["conf"])
    reg = os.path.join(base, "registry.jsonl")
    with open(reg, "w") as f:
        f.write(json.dumps(entries(fx, rd, rj, ("k0_smoke_s200",))[0]) + "\n")
    assert "duplicate id K/FH/k0_smoke_s200/final" in refused(R.registry_lines, rd, fx["data"], rj, reg,
                                                              names=tuple(STEPS))
    one = lambda **kw: refused(entries, fx, rd, rj, ("k0g_g4_s200",), **kw)
    k = os.path.join(rd, "k0g_g4_s200")
    os.rename(os.path.join(k, "final_00007630.pt"), os.path.join(k, "final_00007629.pt"))
    assert one() == "ValueError: k0g_g4_s200: final checkpoints ['final_00007629.pt'], not one at step 7630"
    os.rename(os.path.join(k, "final_00007629.pt"), os.path.join(k, "final_00007630.pt"))
    for bad, msg in ((dict(config_sha256="0" * 64), "runs.jsonl's config_sha256 is not the checkout config's"),
                     (dict(n_params=5_010_157), "runs.jsonl's n_params is not the config's 5010133")):
        with open(rj, "w") as f:
            f.writelines(json.dumps({**e, **(bad if e["event"] == "start" and e["run"] == "k0g_g4_s200" else {})})
                         + "\n" for e in ev)
        assert one().startswith(f"ValueError: k0g_g4_s200: {msg}")
    with open(rj, "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in ev + [ev[-1]])
    assert one() == "ValueError: k0g_g4_s200: 1 start and 2 end events in runs.jsonl, not >= 1 and 1"
