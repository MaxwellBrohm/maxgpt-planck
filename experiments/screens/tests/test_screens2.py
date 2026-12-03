"""SCREENS2 generator and check (screens2.py, screens2_lib.py; experiments/SCREENS2.txt B1-B9). No model trained.
Every config is written into a scratch tree with the real directory names (screens_lib.EXPD patched), so nothing
here touches the committed configs.
  build      prereg.yaml per dir, base2_s101..105, 17 arms (18 with S021) x g {0.5, 1, 2} at seed 1, each passing check2;
             the selection plan in ORDER 1 (S009 and S018 first); every base2 is batch 1's BASE key for key.
  refusals   check2 refuses each one-way change: an extra key, a missing or wrong registered key, the width without
             the sharing (S009) and relu2 at SwiGLU's width (S010), LRs and g, the RC-12 GUARD, C1-b, the hook,
             seeds (106; BASE at seed 1), out_dir outside runs/SCREENS2, the wrong directory, S014's role ids, S017's
             split, the 2% rule (the 7-layer exception is S018's alone), an unknown setting.
  seeds      seed-major sets for any picks: base2, own-BASE settings in use, every arm at its pick and at g 1 where
             the pick is not 1; refused while any arm lacks a pick (no arm is left out).
  batch 1    screens_lib's registry, names and check are unchanged: a batch 2 name is not a SCREENS name.
  no cap     neither batch 2 module imports or names the hours / cap code.
"""
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import screens_lib as L  # noqa: E402
import screens2_lib as L2  # noqa: E402

P = L.params()
ARMS = [(s, a) for s in L2.ORDER2 for a in L2.SCREENS2[s]["arms"] if L2.has_code(s, a)]   # S021 when its code lands
N_ARMS = 17 + L2.has_code("S021", "path")      # S009-S018 12, S019 2, S020 3 (round 2, M1), S021 1


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    for d in ["screens"] + [s["dir"] for s in [*L2.SCREENS2.values(), *L.SCREENS.values()]]:
        (tmp_path / d / "configs").mkdir(parents=True, exist_ok=True)
    base = open(L.BASE_YAML).read().replace("extends: ../../E2_lr_transfer", f"extends: {L.E2D}")
    (tmp_path / "screens" / "configs" / "screens_base.yaml").write_text(base)
    import screens2
    monkeypatch.setattr(L, "EXPD", str(tmp_path))
    monkeypatch.setattr(screens2, "PLANS2", str(tmp_path / "plans2"))
    return tmp_path, screens2


def runs(tmp_path, name):
    return [ln.split()[1] for ln in open(tmp_path / "plans2" / f"{name}.txt") if ln.startswith("train ")]


def test_build_passes_check_and_orders_selection(scratch):
    tmp_path, s2 = scratch
    assert s2.main(["build"]) == 0
    want = [f"{sid.lower()}_{a}_g{g}_s1" for sid, a in ARMS for g in ("0.5", "1", "2")]
    assert runs(tmp_path, "screens2_select") == want and want[:9][0].startswith("s009") and want[3].startswith("s018")
    assert len(ARMS) == N_ARMS and [s for s, _ in ARMS][12:17] == ["S019", "S019", "S020", "S020", "S020"]
    paths = L2.all_configs2()
    assert len(paths) == 5 + 3 * N_ARMS and all(L2.check2(p, P) == [] for p in paths)
    for sid in [None, *L2.SCREENS2]:
        assert os.path.isfile(os.path.join(L2.config_dir2(sid), "prereg.yaml"))
    ref = L.flat(L.resolve(L.BASE_YAML))
    for s in L2.SEEDS:
        f = L.flat(L.resolve(L2.find2(f"base2_s{s}")[0]))
        assert {k for k in L.diff(f, ref)} == {"name", "out_dir", "seed"} | set(L.LRK) and f["seed"] == s
        assert f["out_dir"].endswith(f"runs/SCREENS2/base2_s{s}")
    f = L.flat(L.resolve(L2.find2("s014_role_g1_s1")[0]))
    assert f["model.role_segments"] == [2, 3, 4, 6] == L2.role_ids()
    f = L.flat(L.resolve(L2.find2("s017_span_g1_s1")[0]))
    assert (f["train.span_curriculum.short"], f["train.span_curriculum.until_step"]) == (1024, 3815)


def variant(tmp_path, src_name, edit):
    src = L2.find2(src_name)[0]
    d = os.path.dirname(src)
    txt = edit(open(src).read())
    p = os.path.join(d, re.search(r"^name: (\S+)$", txt, re.M)[1] + ".yaml")
    with open(p, "w") as f:
        f.write(txt)
    return " | ".join(L2.check2(p, P))


CASES = [
    ("s011_mult_g1_s1", lambda t: t + "train: {grad_clip: 0.5}\n", "differs from BASE in train.grad_clip"),
    ("s009_qkshare_g1_s1", lambda t: t.replace(", mlp_hidden: 552", ""), "must set model.mlp_hidden"),
    ("s009_qkshare_g1_s1", lambda t: t.replace("qk_share: 2, ", ""), "must set model.qk_share"),
    ("s010_relu2_g1_s1", lambda t: t.replace("mlp_hidden: 732", "mlp_hidden: 488"), "must set model.mlp_hidden"),
    ("s013_dwa_g1_s1", lambda t: t.replace("dwa: true", "dwa: true, qk_norm: false"), "differs from BASE in model.qk_norm"),
    ("s012_top_g2_s1", lambda t: t.replace("embed_lr: 0.006", "embed_lr: 0.003"), "optim.embed_lr = 0.003 but B3"),
    ("s015_meta_g1_s1", lambda t: t.replace("_g1_", "_g3_").replace("lr: 0.003", "lr: 0.009"), "g 3 is not a power"),
    ("base2_s101", lambda t: t + "eval: {rc12: {every: 0}}\n", "RC-12 GUARD"),
    ("s016_mos_g1_s1", lambda t: t + "eval: {rc12: {every: 153}}\n", "RC-12 GUARD"),
    ("s016_mos_g1_s1", lambda t: t + "train: {compile: default}\n", "C1-b"),
    ("base2_s102", lambda t: t + "eval: {induction: {every: 100}}\n", "C6"),
    ("s011_mult_g1_s1", lambda t: t.replace("_s1\n", "_s106\n").replace("seed: 1", "seed: 106"), "seed 106"),
    ("base2_s101", lambda t: t.replace("_s101", "_s1").replace("seed: 101", "seed: 1"), "BASE runs only at"),
    ("s011_mult_g1_s1", lambda t: t.replace("SCREENS2/", "SCREENS/"), "not a SCREENS2 run name"),
    ("s014_role_g1_s1", lambda t: t.replace("[2, 3, 4, 6]", "[2, 3, 4, 5]"), "role_segments"),
    ("s017_span_g1_s1", lambda t: t.replace("until_step: 3815", "until_step: 3000"), "until_step"),
    ("s011_mult_g1_s1", lambda t: t.replace("multipliers: true", "multipliers: true, n_layers: 7"), "outside 2%"),
    ("s011_mult_g1_s1", lambda t: t.replace("s011_mult", "s011_base"), "has no arm"),
    ("base2_s103", lambda t: t.replace("base2_s103", "base2x9_s103"), "base2<setting>"),
]


@pytest.mark.parametrize("src,edit,msg", CASES, ids=[f"{c[0]}:{c[2][:20]}" for c in CASES])
def test_check2_refuses(scratch, src, edit, msg):
    tmp_path, s2 = scratch
    s2.main(["build"])
    assert msg in variant(tmp_path, src, edit)


def test_s018_exception_and_wrong_directory(scratch):
    tmp_path, s2 = scratch
    s2.main(["build"])
    for n in ("s018_base7_g1_s1", "s018_smear7_g0.5_s1"):
        assert L2.check2(L2.find2(n)[0], P) == []                           # 4.58M: S018's registered exception
    src = L2.find2("s011_mult_g1_s1")[0]
    other = tmp_path / "S010_relu2" / "configs" / "s011_mult_g1_s1.yaml"
    other.write_text(open(src).read().replace("../../screens", "../../screens"))
    assert "not in experiments/S011_multipliers/configs" in " ".join(L2.check2(str(other), P))


def test_seed_sets_every_pick_seed_major(scratch):
    tmp_path, s2 = scratch
    picks = {k: 1.0 for k in ARMS}
    picks[("S013", "hc4")], picks[("S018", "smear7")] = 0.5, 2.0
    arg = [f"{s}.{a}={g}" for (s, a), g in picks.items()]
    assert s2.main(["seeds", "--pick", *arg]) == 0
    got = runs(tmp_path, "screens2_seeds")
    want = []
    for seed in L2.SEEDS:
        want += [f"base2_s{seed}", f"base2m8_s{seed}", f"base2v8_s{seed}"]   # own BASEs of the m8 and v8 arms (ENGINE2)
        for sid, a in ARMS:
            g = L.num(picks[(sid, a)])
            want.append(f"{sid.lower()}_{a}_g{g}_s{seed}")
            if g != "1":
                want.append(f"{sid.lower()}_{a}_g1_s{seed}")
    assert got == want and len(got) == 5 * (3 + N_ARMS + 2)
    assert all(L2.check2(p, P) == [] for p in L2.all_configs2())
    assert L2.pair_base("S018", "smear7", 103, picks) == "s018_base7_g1_s103"
    assert L2.pair_base("S011", "mult", 103, picks) == "base2_s103"


def test_seed_sets_refuse_missing_pick_and_use_own_base(scratch, monkeypatch):
    tmp_path, s2 = scratch
    picks = [f"{s}.{a}=1" for s, a in ARMS]
    with pytest.raises(SystemExit, match="every arm needs its pick"):
        s2.main(["seeds", "--pick", *picks[:-1]])
    monkeypatch.setitem(L2.ENGINE2, "S016.mos", "v8")
    assert s2.main(["seeds", "--pick", *picks]) == 0
    got = runs(tmp_path, "screens2_seeds")
    assert got[:3] == ["base2_s101", "base2m8_s101", "base2v8_s101"] and "s016_mos_g1_s101" in got
    f = L.flat(L.resolve(L2.find2("s016_mos_g1_s101")[0]))
    assert (f["train.micro_batch"], f["train.grad_accum"]) == (8, 2) and L2.pair_base("S016", "mos", 101, {}) == \
        "base2v8_s101"


def test_batch1_registry_unchanged(scratch):
    tmp_path, s2 = scratch
    s2.main(["build"])
    assert set(L.SCREENS) == {f"S00{i}" for i in range(1, 8)} and not L.NAME_RE.match("base2_s101")
    assert all("SCREENS2" not in p for p in L.all_configs()) and not L.find("s009_qkshare_g1_s1")
    for n in ("s009_qkshare_g1_s1", "s018_base7_g1_s1", "base2_s101"):      # batch 1's check refuses batch 2 runs
        assert L.check(L2.find2(n)[0], P) != []


def test_no_cap_code_in_batch2():
    for mod in ("screens2.py", "screens2_lib.py"):
        src = open(os.path.join(os.path.dirname(HERE), mod)).read()
        assert "screens_hours" not in src and "cap_check" not in src and "CAP" not in src.replace("NO CAP", "")


def test_registry_pins_the_notes():
    """Classes (B4, critique R2: S015 and S016 NEW INIT) and each arm's keys, as the notes register them."""
    cls = {s: v["cls"] for s, v in L2.SCREENS2.items()}
    assert cls == {"S009": "new init", "S010": "new init", "S011": "SIA", "S012": "SIA", "S013": "SIA", "S014": "SIA",
                   "S015": "new init", "S016": "new init", "S017": "SIA", "S018": "new init", "S019": "SIA",
                   "S020": "SIA", "S021": "new init"}          # S017 SIA since round 3, N6
    keys = {(s, a): L2.registered(s, a) for s in L2.SCREENS2 for a in L2.SCREENS2[s]["arms"]}
    assert keys == {
        ("S009", "qkshare"): {"model.qk_share": 2, "model.mlp_hidden": 552},
        ("S010", "relu2"): {"model.mlp_act": "relu2", "model.mlp_hidden": 732},
        ("S011", "mult"): {"model.multipliers": True}, ("S012", "top"): {"train.top": True},
        ("S013", "dwa"): {"model.dwa": True}, ("S013", "hc4"): {"model.hyper_connections": 4},
        ("S014", "role"): {"model.role_segments": [2, 3, 4, 6]}, ("S015", "meta"): {"model.meta_tokens": 128},
        ("S016", "mos"): {"model.mos": 2},
        ("S017", "span"): {"train.span_curriculum.short": 1024, "train.span_curriculum.until_step": 3815},
        ("S018", "base7"): {"model.n_layers": 7}, ("S018", "smear7"): {"model.n_layers": 7, "model.smear_key": True},
        ("S019", "ac"): {"model.canon": "AC", "model.canon_kernel": 4},
        ("S019", "acd"): {"model.canon": "ACD", "model.canon_kernel": 4},
        ("S020", "raw"): {"model.smear_key": True},
        ("S020", "post"): {"model.smear_key": True, "model.smear_site": "post_norm"},
        ("S020", "kv"): {"model.smear_key": True, "model.smear_value": True},
        ("S021", "path"): {"model.path_attn": True, "model.mlp_hidden": 465}}
    assert [s for s, v in L2.SCREENS2.items() if v.get("param_exception")] == ["S018"]
    assert L2.K == 5 and L2.SEEDS == [101, 102, 103, 104, 105]
    assert L2.ENGINE2 == {"S012.top": "v8", "S013.hc4": "v8", "S016.mos": "v8",    # the smokes' mem_fit (logged)
                          "S019.ac": "v8", "S019.acd": "v8",   # 2026-11-29: s019_acd over at micro 16 (both arms)
                          "S021.path": "m8"}                   # 2026-12-02: S021's 5070 smoke fit at m8 (logged)
    assert L2.ORDER2[:2] == ["S009", "S018"] and sorted(L2.ORDER2) == sorted(L2.SCREENS2)


def test_committed_select_plan_is_builds_output(scratch):
    """The committed plans2/screens2_select.txt (what the queue runs) is byte for byte what screens2.py build writes
    from the committed registry and settings (2026-12-03, second verify, finding 2: a swap of two train lines in the
    committed plan survived every test but the s021 lines)."""
    tmp_path, s2 = scratch
    committed = os.path.join(os.path.dirname(HERE), "plans2", "screens2_select.txt")
    assert s2.main(["build"]) == 0
    assert open(tmp_path / "plans2" / "screens2_select.txt", "rb").read() == open(committed, "rb").read()


def test_committed_configs_pass_check(capsys):
    """screens2.py check on the COMMITTED configs (no scratch tree; 2026-11-30, review nit 2: deleting S019's v8 train
    block from s019_acd_g1_s1.yaml survived every other test here, as batch 1's test_screens_base_diag check test
    does not let a batch 1 config drift). queue_screens2.sh runs the same check before every run; this is the test of it."""
    import screens2
    paths = L2.all_configs2()
    names = {os.path.basename(p)[:-5] for p in paths}
    assert len(paths) >= 56 and {f"base2_s{s}" for s in L2.SEEDS} <= names       # 56 at 2026-11-29 (SCREENS2.txt D)
    assert {f"s019_{a}_g{g}_s1" for a in ("ac", "acd") for g in ("0.5", "1", "2")} <= names
    assert screens2.main(["check"]) == 0
    out = capsys.readouterr().out
    assert "BAD " not in out and out.count("ok  ") == len(paths), out


def test_registry_errors_caught_against_tokenizer_and_base(scratch, monkeypatch):
    """A registry typo would pass the registered-key check (the config follows the registry), so S014's ids are
    checked against the tokenizer and S017's split against BASE's seq_len and steps."""
    tmp_path, s2 = scratch
    s2.main(["build"])
    monkeypatch.setitem(L2.SCREENS2["S014"]["arms"], "role", {"model.role_segments": [2, 3, 4, 5]})
    p = variant(tmp_path, "s014_role_g1_s1", lambda t: t.replace("[2, 3, 4, 6]", "[2, 3, 4, 5]"))
    assert "!= the tokenizer's [2, 3, 4, 6]" in p and "must set" not in p
    monkeypatch.setitem(L2.SCREENS2["S017"]["arms"], "span", {"train.span_curriculum.short": 1024,
                                                              "train.span_curriculum.until_step": 3000})
    p = variant(tmp_path, "s017_span_g1_s1", lambda t: t.replace("until_step: 3815", "until_step: 3000"))
    assert "not half of seq_len and half of the steps" in p and "must set" not in p


def test_engine_setting_is_per_arm(scratch, monkeypatch):
    """B4 (4): S013's hc4 at varlen micro 8 x 2 leaves its dwa arm at BASE's micro 16 and pairing."""
    tmp_path, s2 = scratch
    monkeypatch.setitem(L2.ENGINE2, "S013.hc4", "v8")
    assert s2.main(["seeds", "--pick", *[f"{s}.{a}=1" for s, a in ARMS]]) == 0
    hc = L.flat(L.resolve(L2.find2("s013_hc4_g1_s102")[0]))
    dwa = L.flat(L.resolve(L2.find2("s013_dwa_g1_s102")[0]))
    assert (hc["train.micro_batch"], hc["train.grad_accum"]) == (8, 2)
    assert (dwa["train.micro_batch"], dwa["train.grad_accum"]) == (16, 1)
    assert L2.pair_base("S013", "hc4", 102, {}) == "base2v8_s102" and L2.pair_base("S013", "dwa", 102, {}) == "base2_s102"
    assert "base2v8_s102" in runs(tmp_path, "screens2_seeds")

def test_prereg_names_each_source_once(scratch):
    """Verify finding D2 (2026-10-12): BASE's prereg.yaml named experiments/SCREENS2.txt twice ("B1 and ... (B1-B9)").
    Each arm's names its notes.txt and SCREENS2.txt once each; BASE's names SCREENS2.txt once."""
    tmp_path, s2 = scratch
    assert s2.main(["build"]) == 0
    for sid in [None, *L2.SCREENS2]:
        txt = open(os.path.join(L2.config_dir2(sid), "prereg.yaml")).read()
        assert txt.count("experiments/SCREENS2.txt") == 1 and "AT THE SAME COMMIT" in txt, (sid, txt[:400])
        if sid:
            assert txt.count(f"experiments/{L2.SCREENS2[sid]['dir']}/notes.txt") == 1
