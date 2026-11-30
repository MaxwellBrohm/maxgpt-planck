"""SCREENS batch 2's import rule (SCREENS2.txt ORDER 0: the CUDA flag-off parity run is default_parity.py, as E3 PART 3
CUDA PARITY, whose rule is that the new tree may not import a module the reference did not). Batch 2's four modules
(arch2, path, span, top) are imported only when a flag that needs them is on, so a flags-off run, and an import of any
module the reference tree also has, loads exactly the reference's modules.
  modules   import train, trainer, model, blocks, decode and attn_diag in a fresh process of each tree: the new tree
            adds no module (the reference: the pre-flag commit's harness, equal to 77ab43f's; skipped without git),
            and in this tree alone none of the four is imported (no git)
  run       train.main in one fresh process on the default config and on every batch 2 flag at its off value: none of
            the four is imported; then each flag that needs one, on: that module appears (the probe can see it)
  parity    default_parity.py itself on the CPU against the pre-flag harness: PASS (log, checkpoint, start, imports)
  refusals  every set value of train.top and train.span_curriculum still reaches its settings function's refusal
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import default_parity
from make_fake_data import make
from test_screen2_run import PREFLAG2
from test_screen_canon_run import git_tree
from testutil import write_run

HERE = os.path.dirname(os.path.abspath(__file__))
B2MODS = ("arch2", "path", "span", "top")
SHARED = ("train", "trainer", "model", "blocks", "decode", "attn_diag")
OFF = {   # every batch 2 flag at its off value (S009 qk_share 1 and S018's depth are batch 1 keys)
    "mlp_act": {"model": {"mlp_act": "swiglu"}}, "multipliers": {"model": {"multipliers": False}},
    "dwa": {"model": {"dwa": False}}, "hc": {"model": {"hyper_connections": 0}},
    "role_segments": {"model": {"role_segments": []}}, "meta_tokens": {"model": {"meta_tokens": 0}},
    "mos": {"model": {"mos": 0}}, "path_attn": {"model": {"path_attn": False}},
    "smear_value": {"model": {"smear_value": False}}, "top": {"train": {"top": False}},
    "span": {"train": {"span_curriculum": None}},
}
ON = [   # (name, overrides, the module it must bring in); run in this order, each module new when its run starts
    ("multipliers", {"model": {"multipliers": True}}, "arch2"),
    ("path_attn", {"model": {"path_attn": True}}, "path"),
    ("top", {"train": {"top": True}}, "top"),
    ("span", {"train": {"span_curriculum": {"short": 24, "until_step": 2}}}, "span"),
]
PROBE = """
import json, sys, torch
torch.set_num_threads(2)
out, off, on = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
mods = ("arch2", "path", "span", "top")
import train
rec = {"after_import": [m for m in mods if m in sys.modules], "off": {}, "on": {}}
for name, cfg in off:
    rc = train.main([cfg])
    rec["off"][name] = [rc, [m for m in mods if m in sys.modules]]
for name, cfg, want in on:
    before = want in sys.modules
    rc = train.main([cfg])
    rec["on"][name] = [rc, before, want in sys.modules]
json.dump(rec, open(out, "w"))
"""
IMPORTS = ("import json, sys; before = set(sys.modules); "
           + "; ".join(f"import {m}" for m in SHARED)
           + "; json.dump(sorted(set(sys.modules) - before), open(sys.argv[1], 'w'))")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("imp_data")
    make(str(d), docs=120, chats=100)
    return str(d)


@pytest.fixture(scope="module")
def preflag(tmp_path_factory):
    old = tmp_path_factory.mktemp("preflag_harness")
    if git_tree(PREFLAG2, str(old)) is None:
        pytest.skip(f"git or commit {PREFLAG2} unavailable")
    assert not any((old / f"{m}.py").exists() for m in B2MODS)
    return str(old)


def fresh(code_dir: str, args: list[str]) -> None:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, *args], cwd=code_dir, env=env, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-3000:]


def test_module_imports_match_the_reference(tmp_path, preflag):
    got = {}
    for tag, d in (("ref", preflag), ("new", HERE)):
        out = tmp_path / f"{tag}.json"
        fresh(d, ["-c", IMPORTS, str(out)])
        got[tag] = set(json.load(open(out)))
    assert set(SHARED) <= got["ref"] and set(SHARED) <= got["new"]
    assert sorted(got["new"] - got["ref"]) == []


def test_shared_modules_import_no_batch2_module(tmp_path):
    """The same imports in this tree alone (no git needed, so it runs in a mutation_check copy too)."""
    out = tmp_path / "new.json"
    fresh(HERE, ["-c", IMPORTS, str(out)])
    got = set(json.load(open(out)))
    assert set(SHARED) <= got and sorted(got & set(B2MODS)) == []


def test_flags_off_import_none_and_flags_on_do(tmp_path, data):
    steps = {"train": {"total_steps": 3, "ckpt_every": 0}}
    def cfg(name, over):
        o = {k: dict(v) for k, v in over.items()}
        o["train"] = {**o.get("train", {}), **steps["train"]}
        return write_run(str(tmp_path / name), data, **o)
    off = [["default", cfg("default", {})]] + [[n, cfg(f"off_{n}", o)] for n, o in OFF.items()]
    on = [[n, cfg(f"on_{n}", o), m] for n, o, m in ON]
    out = tmp_path / "probe.json"
    fresh(HERE, ["-c", PROBE, str(out), json.dumps(off), json.dumps(on)])
    rec = json.load(open(out))
    assert rec["after_import"] == []
    assert rec["off"] == {n: [0, []] for n, _ in off}
    assert rec["on"] == {n: [0, False, True] for n, _, _ in on}


def test_default_parity_cpu_against_the_preflag_harness(tmp_path, preflag, capsys):
    rc = default_parity.main(["--ref", preflag, "--new", HERE, "--steps", "4", "--work", str(tmp_path / "w")])
    out = capsys.readouterr().out
    assert "[default_parity] new_imports: identical" in out, out
    assert rc == 0 and out.rstrip().endswith("[default_parity] PASS"), out


@pytest.mark.parametrize("key,bad", [("top", v) for v in (1, 0, "true", None, "")]
                         + [("span_curriculum", v) for v in ({}, 0, [], "", False, {"short": 24})])
def test_every_set_value_still_reaches_its_refusal(tmp_path, data, key, bad):
    """The lazy gates skip only the off values (top absent or false, span_curriculum absent or None): every other
    value still goes through top_settings or span_settings and is refused there, as before the gates."""
    import train
    path = write_run(str(tmp_path / "r"), data, train={key: bad, "total_steps": 2})
    with pytest.raises(ValueError, match=key):
        train.main([path])
