"""FB-PROBE-CAP (REVIEW 17b B-6; K1 notes, K0-cap: "estimated on FB-PROBE plus 4,096 of the extra entities"): K0-cap's
extra entities [N_HIGH, N_CAP) in FB-PROBE's format, drawn without moving a byte of any other eval file."""
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

import evalsets as E
import gen
import kcommon as K
import pools as P
import world as Wd

CAP = "fb_probe_cap"
# gen.py evals --small at commit 53c9ff2, the ten files before FB-PROBE-CAP existed
BASE_SMALL = {
    "conflict": "4c4d5b612f65a86643c58b92360999d7aa6b56a5e7267722a366de55156ed0f4",
    "fb_probe": "1624b4c621800010ca5beef4d2225775217f6b3ebc7e1faa60164a6404b1043f",
    "k2_a": "c7bb06849a0b3927d1a568c2c5c40ff9f27e09a480409fdebf4e883ca130656f",
    "k2_b": "675faa4ff919d8e7c73883eb8f4a280faa3d5d552d2710a2781fdcd891b9f4a3",
    "k5": "6cfaa5bdeeb4f5c62830bbf657c794c189352be81974d6a24a3d9dd85cbeb3fb",
    "k_dev": "b9907e5eb0ed6c7ed1bedc4b0ff147f4d59ab9bcd101c2b989407f265bbc1023",
    "k_eval_id": "5b1077983daa34c66d8e739e09825f323c34eae8af35ab4c66a65f0d38709423",
    "k_eval_ood": "045c823d9cd1642895b52df3c3543dcc0d59cbf669418ce64bd73269bd6da1d7",
    "k_eval_s": "d41dc395228422de4b0a93c914aab1f22fd047196cc7c8e4d94f1015e43e4175",
    "k_probe": "67dfeb9c55f1ddb387be6f17fda65e9f7ec36a8fe8b5d02870159146846ec808",
}
CAP_SMALL = "04af3b3df815d418cd430e16cd1bd0aa78ca0080a0fa97c4dc80f7329b06ea83"       # K1 build spec WP1, fixed
CAP_FULL = (73728, "600ec0842d3eff40e59a37c7bf4cfd879e501f4782b4a598204bf659fe6f127e")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("kcap"))
    assert gen.main(["evals", d, "--small"]) == 0
    return d


@pytest.fixture(scope="module")
def world():
    return Wd.make_world(P.get())


def _read(root, name):
    return K.read_jsonl(os.path.join(root, "evals", f"{name}.jsonl"))


def _man(root):
    return json.load(open(os.path.join(root, "evals", "manifest.json")))


def _prompt(r):
    return r["ids"] if r["kind"] == "bio" else [t for u in r["turns"] for t in u["ids"]]


def _copy_rate(recs):
    bio = [r for r in recs if r["kind"] == "bio"]
    return sum(r["gold"] in r["ids"][3:-1][1::2] for r in bio) / len(bio), len(bio)


def _pick_rate(recs):
    """Rule (b): pick the first candidate found in the prompt, else wrong."""
    pick = nb = 0
    for r in recs:
        if r["kind"] == "bio":
            inp = [c for c in r["cands"] if c in _prompt(r)]
            pick += bool(inp) and inp[0] == r["gold"]
            nb += 1
    return pick / nb


def test_fb_probe_cap_entities(root, world):
    recs = _read(root, CAP)
    ents = sorted({r["ent"] for r in recs})
    assert all(K.N_HIGH <= e < K.N_CAP for e in ents), (ents[0], ents[-1])
    assert len(ents) == 64, len(ents)
    assert int(world.qa_train[ents].sum()) * 2 == len(ents), int(world.qa_train[ents].sum())
    bad = [r["id"] for r in recs if r["block"] != ("cap_qa" if world.qa_train[r["ent"]] else "cap_held")]
    assert not bad, bad[:5]
    high = set(map(tuple, world.names[:K.N_HIGH].tolist()))
    dup = sorted({(r["ent"], tuple(_prompt(r)[:3])) for r in recs if tuple(_prompt(r)[:3]) in high})
    assert not dup, dup[:5]
    for name in _man(root)["sets"]:
        if name != CAP:
            other = {r["ent"] for r in _read(root, name) if r.get("ent", -1) >= 0}
            assert not other & set(ents), (name, sorted(other & set(ents))[:5])


def test_fb_probe_cap_shortcuts(root):
    """WP1's direct rules, as rates: values are drawn with replacement, so another attribute's value can be the gold."""
    recs = _read(root, CAP)
    rate, nb = _copy_rate(recs)
    assert rate <= 0.01, rate
    base, nf = _copy_rate(_read(root, "fb_probe"))
    p = (rate * nb + base * nf) / (nb + nf)
    assert abs(rate - base) <= 3 * math.sqrt(max(p * (1 - p), 1e-12) * (1 / nb + 1 / nf)), (rate, base)
    pick = _pick_rate(recs)
    assert pick <= 0.01, pick
    keys = {}
    for r in recs:
        keys.setdefault((r["ent"], r["attr"]), set()).add((tuple(r["cands"]), r["gold"]))
    assert all(len(v) == 1 for v in keys.values())
    first = sum(c[0] == g for ((c, g),) in keys.values())
    p0, n = float(np.mean([1 / len(c) for ((c, _),) in keys.values()])), len(keys)
    assert n == 384 and abs(first / n - p0) <= 3 * math.sqrt(p0 * (1 - p0) / n), (first, n, p0)


def test_fb_probe_cap_format_is_fb_probes(root, world):
    recs, cs = _read(root, CAP), _man(root)["fact_cand_size"]
    by = {}
    for r in recs:
        by.setdefault(r["ent"], []).append(r)
    for e, rs in by.items():
        nm = [int(x) for x in world.names[e]]
        assert sorted((r["attr"], r["kind"]) for r in rs) == sorted(
            (j, k) for j in range(K.N_ATTR) for k in ("bio", "bio", "qa")), e
        for r in rs:
            j = r["attr"]
            assert r["set"] == "FB-PROBE-CAP" and r["gold"] == int(world.values[e, j]), r["id"]
            assert len(r["cands"]) == cs and r["cands"].count(r["gold"]) == 1, r["id"]
            if r["kind"] == "qa":
                assert r["id"] == f"FB-PROBE-CAP.qa.{e}.{j}", r["id"]
                assert r["turns"] == [{"role": "user", "ids": nm + [int(world.attrs[j]), K.Q]}], r["id"]
                continue
            ids = r["ids"]
            assert r["id"] in (f"FB-PROBE-CAP.bio.{e}.{j}.0", f"FB-PROBE-CAP.bio.{e}.{j}.1"), r["id"]
            assert ids[:3] == nm and ids[-1] == int(world.attrs[j]) and len(ids) in (4, 6, 8), r["id"]
            pairs = list(zip(ids[3:-1:2], ids[4:-1:2]))
            ax = [int(world.attrs.tolist().index(a)) for a, _ in pairs]
            assert j not in ax and len(set(ax)) == len(ax), r["id"]
            assert all(v == int(world.values[e, x]) for x, (_, v) in zip(ax, pairs)), r["id"]


def test_extra_entities_only_in_cap(world):
    plans = {a: Wd.plan(world, Wd.FactCfg(arm=a, slots=1_000_000, n_high=64, n_low=16, n_cap=128))
             for a in Wd.ARMS}
    cnt = np.bincount(plans["CAP"]["bio"][plans["CAP"]["bio"] >= 0], minlength=128)
    assert (cnt[64:128] == K.E_BIO).all(), cnt[64:128]
    qe = plans["CAP"]["qa_ent"][plans["CAP"]["qa_ent"] >= 0]
    assert world.qa_train[qe].all(), sorted(set(qe[~world.qa_train[qe]].tolist()))[:5]
    for a in ("F0", "FL", "FH"):
        assert not (plans[a]["bio"] >= 64).any() and not (plans[a]["qa_ent"] >= 64).any(), a


@pytest.mark.parametrize("short", ["qa_train", "qa_held"])
def test_cap_extra_refuses_small_block(short):
    qa = np.zeros(K.N_CAP, dtype=bool)
    qa[K.N_HIGH:K.N_HIGH + 2047] = True
    if short == "qa_held":
        qa[K.N_HIGH:] = ~qa[K.N_HIGH:]
    with pytest.raises(AssertionError, match="too few extra entities"):
        E.cap_extra(SimpleNamespace(qa_train=qa))


def test_eval_files_match_expected_sha256(root):
    sets = _man(root)["sets"]
    assert set(sets) == set(BASE_SMALL) | {CAP}, sorted(sets)
    got = {k: v["sha256"] for k, v in sets.items() if k != CAP}
    assert got == BASE_SMALL, {k: v for k, v in got.items() if BASE_SMALL.get(k) != v}
    assert (sets[CAP]["n"], sets[CAP]["sha256"]) == (1152, CAP_SMALL), sets[CAP]
    assert K.sha256_file(os.path.join(root, "evals", f"{CAP}.jsonl")) == CAP_SMALL


def test_fb_probe_cap_full_size(root, world, tmp_path):
    """The full-size file, which the small fixture's first n(2048) ids of each list never reach."""
    ex, cs = E.cap_extra(world), _man(root)["fact_cand_size"]
    assert (len(ex["ct"]), len(ex["ch"])) == (2048, 2048), (len(ex["ct"]), len(ex["ch"]))
    pl = P.get()
    recs = (E.bio_prompts(world, pl, ex["ct"], K.SEEDS["eval"], "FB-PROBE-CAP", csize=cs, block="cap_qa")
            + E.bio_prompts(world, pl, ex["ch"], K.SEEDS["eval"], "FB-PROBE-CAP", csize=cs, block="cap_held"))
    rate, pick = _copy_rate(recs)[0], _pick_rate(recs)
    assert rate <= 0.01 and pick <= 0.005, (rate, pick)
    p = str(tmp_path / f"{CAP}.jsonl")
    K.write_jsonl(p, recs)
    assert (len(recs), K.sha256_file(p)) == CAP_FULL, (len(recs), K.sha256_file(p))
