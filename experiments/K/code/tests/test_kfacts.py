"""K1 build WP4: kfacts.py's fact-side estimators on hand fixtures (numbers computed by hand in each test)."""
import json
import math
import os
import shutil

import numpy as np
import pytest

import gen
import kcommon as K
import kfacts as F
import world as Wd
from kfix import pools

LN2 = math.log(2)
BLOCKS = [("FB-PROBE", "low_qa", list(range(0, 4096, 2))), ("FB-PROBE", "low_held", list(range(1, 4096, 2))),
          ("FB-PROBE", "high", list(range(K.N_LOW, K.N_LOW + 4096))),
          ("FB-PROBE-CAP", "cap_qa", list(range(K.N_HIGH, K.N_HIGH + 2048))),
          ("FB-PROBE-CAP", "cap_held", list(range(K.N_HIGH + 2048, K.N_HIGH + 4096)))]
CE_BITS = {"low_qa": (1, 3), "low_held": (1, 3), "high": (6, 6), "cap_qa": (4, 4), "cap_held": (4, 4)}


def fb(blocks=BLOCKS, qa=True):
    """FB-PROBE-format items and rows: BIO order o of a low entity reads 1 or 3 bits (mean 2), mid 6, cap 4;
    ce_v one bit below ce_full."""
    items, rows = [], []
    for s, b, ents in blocks:
        for e in ents:
            for j in range(K.N_ATTR):
                base = {"set": s, "ent": e, "attr": j, "gold": 9}
                for o in range(2):
                    i = f"{s}.bio.{e}.{j}.{o}"
                    items.append({**base, "id": i, "block": b, "kind": "bio"})
                    ce = CE_BITS[b][o] * LN2
                    rows.append({**base, "id": i, "fam": "bio", "greedy": 9, "gen": True, "ce_full": ce,
                                 "ce_v": ce - LN2})
                if qa:
                    i = f"{s}.qa.{e}.{j}"
                    items.append({**base, "id": i, "block": b, "kind": "qa"})
                    rows.append({**base, "id": i, "fam": "qa", "greedy": 9, "gen": True, "ce_full": 0.0,
                                 "ce_v": 0.0})
    return items, rows


def raised(fn, *a) -> str:
    try:
        fn(*a)
    except Exception as e:                          # the refusal's text, so another error fails the test's assert
        return f"{type(e).__name__}: {e}"
    return "not refused"

@pytest.fixture(scope="module")
def bio():
    items, rows = fb()
    return [o for o in F.join(rows, items) if o["fam"] == "bio"]


def test_join_on_set_and_id():
    items = [{"set": "FB-PROBE", "id": "x", "ent": 7, "block": "low_qa"},
             {"set": "FB-PROBE", "id": "y", "ent": 3, "block": "low_qa"},
             {"set": "FB-PROBE", "id": "z", "ent": 7, "block": "low_qa"},
             {"set": "FB-PROBE-CAP", "id": "x", "ent": 70_000, "block": "cap_qa"}]
    rows = [{"set": it["set"], "id": it["id"], "v": n} for n, it in enumerate(items)]
    j = F.join(rows[::-1], items)
    assert [(o["set"], o["id"], o["block"], o["pos"], o["v"]) for o in j] == [
        ("FB-PROBE-CAP", "x", "cap_qa", 0, 3), ("FB-PROBE", "z", "low_qa", 0, 2), ("FB-PROBE", "y", "low_qa", 1, 1),
        ("FB-PROBE", "x", "low_qa", 0, 0)]
    with pytest.raises(ValueError, match="twice"):
        F.join(rows + rows[:1], items)
    with pytest.raises(ValueError, match="matches no item"):
        F.join(rows + [{"set": "K-DEV", "id": "x"}], items)
    with pytest.raises(ValueError, match=r"item \('FB-PROBE', 'z'\) has no row"):
        F.join(rows[:2] + rows[3:], items)
    with pytest.raises(ValueError, match="twice"):
        F.join(rows, items + items[:1])


def test_value_bits_by_hand(bio):
    import probes as PR
    v = F.value_bits(bio, ("low", "mid"))
    assert v["strata"]["low"]["bits"] == pytest.approx(15_500 * 6 * (11 - 2))
    assert v["strata"]["mid"]["bits"] == pytest.approx(46_500 * 6 * (11 - 6))
    assert v["total"] == pytest.approx(15_500 * 6 * 9 + 46_500 * 6 * 5)
    two = [o for o in bio if o["set"] == "FB-PROBE"]
    assert v["pooled"] == pytest.approx(PR.stored_bits(two, 62_000)) == pytest.approx(62_000 * 6 * (11 - 4))
    assert v["total"] != pytest.approx(v["pooled"])
    c = F.value_bits(bio, ("low", "mid", "cap"))
    assert c["total"] == pytest.approx(15_500 * 6 * 9 + 46_500 * 6 * 5 + 62_000 * 6 * 7)


def test_value_bits_latent_key(bio):
    v = F.value_bits(bio, ("low", "mid"), key="ce_v")
    assert v["total"] == pytest.approx(15_500 * 6 * (11 - 1) + 46_500 * 6 * (11 - 5))
    assert v["key"] == "ce_v"


def test_value_bits_orders_and_qa(bio):
    items, rows = fb(BLOCKS[:2])
    with pytest.raises(ValueError, match="a qa row passed to value_bits"):
        F.value_bits(F.join(rows, items), ("low",))
    drop = [o for o in bio if not (o["ent"] == 0 and o["attr"] == 3 and o["id"].endswith(".1"))]
    with pytest.raises(ValueError, match=r"\(ent 0, attr 3\) of low_qa has 1 rows, not 2 orders"):
        F.value_bits(drop, ("low",))


def test_value_bits_sample_refusals(bio):
    short = [o for o in bio if o["ent"] != 2]
    with pytest.raises(ValueError, match="block low_qa of stratum low holds 2047 entities"):
        F.value_bits(short, ("low",))
    held = [o for o in bio if o["block"] == "low_held"]
    with pytest.raises(ValueError, match="block low_qa of stratum low holds 0 entities"):
        F.value_bits(held, ("low",))
    out = [{**o, "ent": K.N_LOW + 5} if (o["ent"], o["block"]) == (0, "low_qa") else o for o in bio]
    with pytest.raises(ValueError, match="entity 15505 of block low_qa is outside stratum low"):
        F.value_bits(out, ("low",))
    nan = [{**o, "ce_full": float("nan")} if o["ent"] == K.N_LOW else o for o in bio]
    with pytest.raises(ValueError, match="not finite"):
        F.value_bits(nan, ("mid",))


def names(strata=("low", "mid", "cap"), ce=(LN2, 2 * LN2)):
    rows = []
    for s, b, ents in BLOCKS:
        if F.name_stratum({"set": s, "ent": ents[0]}) in strata:
            rows += [{"id": f"{s}.name.{e}", "set": s, "fam": "name", "ent": e, "ce_m": ce[0], "ce_l": ce[1]}
                     for e in ents]
    return rows


def raised(fn, *a, **kw) -> str:
    try:
        fn(*a, **kw)
    except Exception as e:                          # the refusal's text, so another error fails the test's assert
        return f"{type(e).__name__}: {e}"
    return "not refused"


def test_name_stratum_bounds():
    """Each stratum is half open: N_LOW is mid's first entity; FB-PROBE holds no entity at N_HIGH, FB-PROBE-CAP none
    below it."""
    st = lambda e, s="FB-PROBE": F.name_stratum({"ent": e, "set": s})                    # noqa: E731
    assert (st(K.N_LOW - 1), st(K.N_LOW), st(K.N_HIGH - 1), st(K.N_HIGH, "FB-PROBE-CAP")) == ("low", "mid", "mid",
                                                                                               "cap")
    assert raised(st, K.N_HIGH).endswith("is outside its sample's strata")
    assert raised(st, K.N_HIGH - 1, "FB-PROBE-CAP").endswith("is outside its sample's strata")
    assert raised(st, K.N_CAP, "FB-PROBE-CAP").endswith("is outside its sample's strata")


def test_name_bits_by_hand():
    nb = F.name_bits(names(), ("low", "mid", "cap"))
    for h, n in (("low", 15_500), ("mid", 46_500), ("cap", 62_000)):
        assert nb["strata"][h]["bits"] == pytest.approx(n * (math.log2(112 * 112) - 3))
    assert nb["total"] == pytest.approx(124_000 * (math.log2(112 ** 2) - 3))
    rows = names(("low",))
    with pytest.raises(ValueError, match="twice"):
        F.name_bits(rows + rows[:1], ("low",))
    with pytest.raises(ValueError, match="stratum low has 4095 name rows, not 4096"):
        F.name_bits(rows[1:], ("low",))
    with pytest.raises(ValueError, match="outside its sample's strata"):
        F.name_bits([{**rows[0], "ent": K.N_HIGH}], ("low",))


def test_accuracies_by_hand():
    w = Wd.World(None, None, None, np.array([True, False, True]))
    rows = [{"fam": "bio", "ent": 0, "greedy": 1, "gold": 1, "gen": True},
            {"fam": "bio", "ent": 1, "greedy": 2, "gold": 1, "gen": False},
            {"fam": "qa", "ent": 0, "greedy": 1, "gold": 1, "gen": False},
            {"fam": "qa", "ent": 2, "greedy": 4, "gold": 1, "gen": False},
            {"fam": "qa", "ent": 1, "greedy": 1, "gold": 1, "gen": True},
            {"fam": "conflict", "ent": 1, "greedy": 0, "gold": 1, "gen": False}]
    a = F.accuracies(rows, w)
    assert (a["bio_acc"], a["bio_gen"], a["n_bio"]) == (0.5, 0.5, 2)
    assert (a["qa_train_acc"], a["qa_train_gen"], a["n_qa_train"]) == (0.5, 0.0, 2)
    assert (a["qa_held_acc"], a["qa_held_gen"], a["n_qa_held"]) == (1.0, 1.0, 1)
    e = F.accuracies(rows[-1:], w)
    assert e == {f"{g}_{x}": None for g in ("bio", "qa_train", "qa_held") for x in ("acc", "gen")} | {
        "n_bio": 0, "n_qa_train": 0, "n_qa_held": 0}


def test_paired_diff_over_matched_keys():
    """R8: cap_qa's k-th entity pairs with low_qa's k-th (item order, not entity id). Here the difference is 1 bit
    on every key, so the paired SE is 0, while the blocks themselves spread (an independence SE would not be 0)."""
    blocks = [("FB-PROBE", "low_qa", [8, 2, 6, 4]), ("FB-PROBE-CAP", "cap_qa", [70_003, 70_001, 70_004, 70_002])]
    items, _ = fb(blocks, qa=False)
    rows = []
    for it in items:
        p = blocks[0][2].index(it["ent"]) if it["block"] == "low_qa" else blocks[1][2].index(it["ent"])
        rows.append({"set": it["set"], "id": it["id"], "fam": "bio", "ent": it["ent"], "attr": it["attr"],
                     "ce_full": (p + (it["block"] == "cap_qa")) * LN2})
    d = F.paired_diff(F.join(rows, items), [("low_qa", "cap_qa")])
    assert d["n"] == 4 * 6 and d["diff"] == pytest.approx(1.0) and d["se"] == pytest.approx(0.0, abs=1e-12)
    assert raised(F.paired_diff, F.join(rows, items), [("low_qa", "high")]) == (
        "ValueError: : blocks low_qa and high do not pair key for key")
    one = F.join(rows, items)[1:]
    assert raised(F.paired_diff, one, [("low_qa", "cap_qa")]) == (
        "ValueError: : key (0, 0) of low_qa or cap_qa has not 2 BIO rows")


def test_paired_se_by_hand():
    """R8's SE with matched differences that vary: cap_qa reads 0 bits over low_qa at even positions and 2 at odd ones
    (12 keys each): diff 1, SE = sd (ddof 1) / sqrt 24 = sqrt(24 / 23) / sqrt 24."""
    blocks = [("FB-PROBE", "low_qa", [8, 2, 6, 4]), ("FB-PROBE-CAP", "cap_qa", [70_003, 70_001, 70_004, 70_002])]
    items, _ = fb(blocks, qa=False)
    rows = []
    for it in items:
        cap = it["block"] == "cap_qa"
        p = (blocks[1][2] if cap else blocks[0][2]).index(it["ent"])
        rows.append({"set": it["set"], "id": it["id"], "fam": "bio", "ent": it["ent"], "attr": it["attr"],
                     "ce_full": (3 + (2 * (p % 2) if cap else 0)) * LN2})
    d = F.paired_diff(F.join(rows, items), [("low_qa", "cap_qa")])
    assert (d["n"], d["diff"]) == (24, pytest.approx(1.0))
    assert d["se"] == pytest.approx(math.sqrt(24 / 23) / math.sqrt(24)) and d["se"] != pytest.approx(1 / math.sqrt(24))


def test_histogram_bits_unequal_frequencies():
    """R9 on FH with unequal value frequencies: low all a (15,500 of FH's 62,000: 1/4), mid c on 15,500 (1/4) and b on
    31,000 (1/2). low costs 2 bits a value; mid the mean over its entities of -log2 p, (15,500 x 2 + 31,000 x 1) /
    46,500 = 4/3 bits, not -log2 of the mean p (1.263)."""
    v = np.empty((K.N_CAP, K.N_ATTR), dtype=np.int64)
    v[:K.N_LOW], v[K.N_LOW:K.N_LOW + 15_500], v[K.N_LOW + 15_500:K.N_HIGH], v[K.N_HIGH:] = 100, 300, 200, 400
    h = F.histogram_bits(Wd.World(None, v, None, None), "FH")
    assert h["strata"]["low"]["neglog2"] == pytest.approx(2.0) and h["strata"]["mid"]["neglog2"] == pytest.approx(4 / 3)
    assert h["strata"]["low"]["bits"] == pytest.approx(15_500 * 6 * 9)
    assert h["strata"]["mid"]["bits"] == pytest.approx(46_500 * 6 * (11 - 4 / 3))


def test_histogram_bits_by_hand():
    """R9 on FH: low all value a; mid a on 15,500 entities and b on 31,000; the extra block all c. Among FH's 62,000
    trained entities a and b each hold half, so every value costs 1 bit: low 15,500 x 6 x 10, mid 46,500 x 6 x 10.
    Over all N_CAP entities a would cost 2 bits; over the low stratum alone 0."""
    v = np.empty((K.N_CAP, K.N_ATTR), dtype=np.int64)
    v[:K.N_LOW + 15_500], v[K.N_LOW + 15_500:K.N_HIGH], v[K.N_HIGH:] = 100, 200, 300
    w = Wd.World(None, v, None, None)
    h = F.histogram_bits(w, "FH")
    assert set(h["strata"]) == {"low", "mid"}
    assert h["strata"]["low"]["bits"] == pytest.approx(15_500 * 6 * 10)
    assert h["strata"]["mid"]["bits"] == pytest.approx(46_500 * 6 * 10)
    assert h["total"] == pytest.approx(62_000 * 6 * 10)
    with pytest.raises(ValueError, match="F0 trains no entity"):
        F.histogram_bits(w, "F0")


def test_row_guard(tmp_path):
    ok = {"id": "a", "set": "FB-PROBE", "fam": "bio"}
    for bad in ({"id": "FB-PROBE.name.3", "set": "FB-PROBE", "fam": "name"}, {**ok, "qi": 0}):
        p = tmp_path / "k_eval.jsonl"
        p.write_text(json.dumps(ok) + "\n" + json.dumps(bad) + "\n")
        with pytest.raises(ValueError, match="row in a k_eval file"):
            list(F.read_rows(str(p)))
    p.write_text(json.dumps(ok) + "\n" + json.dumps({"id": "b", "set": "K-DEV", "fam": "R"}) + "\n")
    assert [o["id"] for o in F.read_rows(str(p), {"FB-PROBE"})] == ["a"]


def test_set_file():
    assert (F.set_file("OOD-DFAR"), F.set_file("OOD-VALH"), F.set_file("FB-PROBE-CAP")) == ("k_eval_ood", "k_eval_ood",
                                                                                         "fb_probe_cap")
    assert F.set_file("K-NONE") is None


def test_item_shas(tmp_path):
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "manifest.json").write_text(json.dumps({"sets": {
        "fb_probe": {"sha256": "a" * 64}, "k_eval_ood": {"sha256": "b" * 64}}}))
    rows = [{"set": "FB-PROBE", "item_sha256": "a" * 64}, {"set": "OOD-DFAR", "item_sha256": "b" * 64}]
    assert F.item_shas(rows, str(tmp_path)) == {"FB-PROBE": "a" * 64, "OOD-DFAR": "b" * 64}
    with pytest.raises(ValueError, match="carry 2 item_sha256 values"):
        F.item_shas(rows + [{"set": "FB-PROBE", "item_sha256": "c" * 64}], str(tmp_path))
    with pytest.raises(ValueError, match="not the manifest's"):
        F.item_shas([{"set": "OOD-DFAR", "item_sha256": "a" * 64}], str(tmp_path))
    assert raised(F.item_shas, [{"set": "K-DEV", "item_sha256": "a" * 64}], str(tmp_path)) == (
        "ValueError: : set K-DEV has no file in the evals manifest")


def test_rows_touched_on_a_tiny_root(tmp_path):
    import runio
    base = runio.load_yaml(os.path.join(K.ROOT, "experiments", "E2_lr_transfer", "configs", "base5m.yaml"))
    for d in ("t", "c"):
        (tmp_path / "data" / d).mkdir(parents=True)
    np.array([7, 8, 9, 1, 0, 7, 1], dtype=np.uint16).tofile(tmp_path / "data" / "t" / "t-00000.bin")
    np.array([8, 30, 1], dtype=np.uint16).tofile(tmp_path / "data" / "t" / "t-00001.bin")
    (tmp_path / "data" / "c" / "c-00000.jsonl").write_text(json.dumps(
        {"turns": [{"role": "user", "ids": [20, 21]}, {"role": "assistant", "ids": [22]}]}) + "\n\n")
    cfg = {"model": base["model"], "data": {**base["data"], "sources": [
        {"name": "t", "kind": "tokens", "eot_id": 1, "share": 0.5, "paths": [F.ROOT_PREFIX + "data/t/t-*.bin"]},
        {"name": "c", "kind": "chat", "share": 0.5, "paths": [F.ROOT_PREFIX + "data/c/c-*.jsonl"]}]}}
    r = F.rows_touched(cfg, str(tmp_path))
    assert (r["body"], r["total"]) == (3_437_269, 5_010_133)
    assert r["rows"] == len({1, 7, 8, 9, 30} | {3, 20, 21, 5, 4, 22}) == 11
    assert r["P_used"] == 3_437_269 + 11 * 192
    assert r["per_source"] == {"t": {"files": 2, "rows": 5}, "c": {"files": 1, "rows": 6}}
    with pytest.raises(ValueError, match="no files match"):
        F.rows_touched({**cfg, "data": {**cfg["data"], "sources": [{**cfg["data"]["sources"][0],
                                                                    "paths": [F.ROOT_PREFIX + "x/*.bin"]}]}},
                       str(tmp_path))
    with pytest.raises(ValueError, match="untied"):
        F.rows_touched({**cfg, "model": {**cfg["model"], "tie_embeddings": False}}, str(tmp_path))
    odd = {**cfg, "data": {**cfg["data"], "sources": [{**cfg["data"]["sources"][0], "kind": "text"}]}}
    assert raised(F.rows_touched, odd, str(tmp_path)) == "ValueError: source t: kind text without a reader"


def test_source_and_token_refusals(tmp_path):
    """A source path neither absolute nor under the root prefix; a token id equal to the vocabulary size, in a token
    file and in a rendered chat record; a chat record the template cannot render."""
    assert F._resolve("/a/b.bin", "/r") == "/a/b.bin" and F._resolve(F.ROOT_PREFIX + "x/y.bin", "/r") == "/r/x/y.bin"
    assert raised(F._resolve, "data/x.bin", "/r") == (f"ValueError: source path data/x.bin is neither absolute nor "
                                                      f"under {F.ROOT_PREFIX}")
    p = tmp_path / "t.bin"
    np.array([3, 10, 4], dtype=np.uint16).tofile(p)
    here = np.zeros(10, dtype=bool)
    assert raised(F._mark_tokens, str(p), here) == f"ValueError: {p}: token 10 outside the vocabulary (10)"
    np.array([3, 9, 4], dtype=np.uint16).tofile(p)
    F._mark_tokens(str(p), here)
    assert np.flatnonzero(here).tolist() == [3, 4, 9]

    class Tmpl:
        def __init__(self, ids=None):
            self.ids = ids

        def render(self, rec):
            if self.ids is None:
                raise AssertionError("a role without an id")
            return np.asarray(self.ids), None
    c = tmp_path / "c.jsonl"
    c.write_text('{"turns": []}\n')
    assert raised(F._mark_chat, str(c), Tmpl([2, 10]), np.zeros(10, dtype=bool)) == (
        f"ValueError: {c}: token 10 outside the vocabulary (10)")
    assert raised(F._mark_chat, str(c), Tmpl(), np.zeros(10, dtype=bool)) == (
        f"ValueError: {c}: a record the template cannot render without a tokenizer (a role without an id)")


SMALL = dict(slots=400_000, e_bio=20, e_qa=4, n_high=200, n_low=50, n_cap=400, shard_docs=4096)


@pytest.fixture(scope="module")
def fact_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("k")
    gen.write_fact(str(root / "FH"), Wd.FactCfg("FH", **SMALL))
    w = Wd.make_world(pools())
    return str(root), w, Wd.plan(w, Wd.FactCfg("FH", **SMALL))


def _run(tmp_path, bio_tokens, qa_tokens, start=True):
    d = tmp_path / "k1_fh_s201"
    d.mkdir(exist_ok=True)
    (d / "log.jsonl").write_text(json.dumps({"step": 10, "drawn_fact_bio": 16, "drawn_fact_qa": 10}) + "\n"
                                 + json.dumps({"step": 20, "drawn_fact_bio": bio_tokens,
                                               "drawn_fact_qa": qa_tokens}) + "\n")
    if start:
        (d / "k_start.jsonl").write_text('{"event": "k_start"}\n')
    return str(d)


def test_drawn_exposures_small_plan(tmp_path, fact_root):
    root, w, pl = fact_root
    lay = Wd.layout(Wd.FactCfg("FH", **SMALL))
    assert F.region_tokens(root, "FH") == {"fact_bio": lay["bio_region"] * 16, "fact_qa": lay["qa_region"] * 10}
    ents = list(range(SMALL["n_high"]))
    full = F.drawn_exposures(_run(tmp_path, lay["bio_region"] * 16, lay["qa_region"] * 10), root, "FH", ents, w)
    assert (full["min"], full["max"], full["deviations"]) == (20, 20, [])
    assert (full["qa_min"], full["qa_max"]) == (24, 24)
    p = int(np.flatnonzero(pl["bio"] == 5).max())
    short = F.drawn_exposures(_run(tmp_path, p * 16 + 15, lay["qa_region"] * 10), root, "FH", ents, w)
    late = sorted({int(e) for e in pl["bio"][p:] if 0 <= e < SMALL["n_high"]})
    assert 5 in short["deviations"] and short["deviations"] == late and short["min"] < 20 and short["max"] == 20
    e = int(np.flatnonzero(w.qa_train[:SMALL["n_high"]])[0])
    q = int(np.flatnonzero(pl["qa_ent"] == e).max())
    qs = F.drawn_exposures(_run(tmp_path, lay["bio_region"] * 16, q * 10 + 9), root, "FH", ents, w)
    want = sorted({int(x) for x in pl["qa_ent"][q:] if 0 <= x < SMALL["n_high"] and w.qa_train[x]})
    assert e in qs["deviations"] and qs["deviations"] == want and qs["min"] == 20 and qs["qa_min"] < 24
    with pytest.raises(ValueError, match="drawn past the written end"):
        F.drawn_exposures(_run(tmp_path, (len(pl["bio"]) + 1) * 16, 0), root, "FH", ents, w)
    n_fb = Wd.FactCfg("FH", **SMALL).n_fb
    assert raised(F.drawn_exposures, _run(tmp_path, 16, 10), root, "FH", [0, n_fb], w) == (
        f"ValueError: k1_fh_s201: probe entities outside FH's trained entities [0, {n_fb})")
    assert raised(F.drawn_exposures, _run(tmp_path, 16, 10), root, "FH", [], w).startswith(
        "ValueError: k1_fh_s201: probe entities outside")
    fl = os.path.join(root, "FL", "fact_bio")
    os.makedirs(fl)
    try:
        shutil.copy(os.path.join(root, "FH", "fact_bio", "manifest.json"), fl)
        assert raised(F.drawn_exposures, _run(tmp_path, 16, 10), root, "FL", ents, w) == (
            "ValueError: k1_fh_s201: the FL manifest describes arm FH")
    finally:
        shutil.rmtree(os.path.join(root, "FL"))
    (tmp_path / "x").mkdir()
    with pytest.raises(ValueError, match="no k_start.jsonl"):
        F.drawn_exposures(_run(tmp_path / "x", 16, 10, start=False), root, "FH", ents, w)
    man = os.path.join(root, "FH", "fact_bio", "manifest.json")
    keep = open(man).read()
    try:
        open(man, "w").write(json.dumps({**json.loads(keep), "plan_sha256": "0" * 64}))
        with pytest.raises(ValueError, match="is not the manifest's"):
            F.drawn_exposures(_run(tmp_path, 16, 10), root, "FH", ents, w)
    finally:
        open(man, "w").write(keep)


def test_region_end_step_and_past_region():
    log = [{"step": 10, "drawn_fact_bio": 100}, {"step": 20, "drawn_fact_bio": 160}, {"step": 30,
                                                                                       "drawn_fact_bio": 200}]
    assert F.region_end_step(log, 160, "fact_bio") == 20
    assert F.region_end_step(log, 161, "fact_bio") == 30
    with pytest.raises(ValueError, match="never reaches"):
        F.region_end_step(log, 201, "fact_bio")
    assert F.past_region([7344, 7497], 7485) == {7344: -141, 7497: 12, 7630: 145}
    assert F.past_region([7497, 7630], 7485) == {7497: 12, 7630: 145}


def test_region_end_step_names_the_run(tmp_path):
    d = tmp_path / "k1_fl_s203"
    d.mkdir()
    (d / "log.jsonl").write_text(json.dumps({"step": 10, "drawn_fact_bio": 100}) + "\n")
    assert F.region_end_step(str(d / "log.jsonl"), 100, "fact_bio") == 10
    assert raised(F.region_end_step, str(d / "log.jsonl"), 101, "fact_bio") == (
        "ValueError: k1_fl_s203: drawn_fact_bio never reaches the FB region's end (101 tokens)")


def _late(tmp_path, steps, name="r"):
    d = tmp_path / name
    d.mkdir()
    (d / "k_start.jsonl").write_text("{}\n")
    for s in steps:
        (d / f"k_eval_ckpt_{s:08d}.jsonl").write_text("{}\n")
        (d / f"k_eval_ckpt_{s:08d}.summary.json").write_text("{}\n")
    (d / "k_eval.jsonl").write_text("{}\n")
    return str(d)


def accepted(d):
    try:
        return F.late_steps(d)
    except ValueError as e:
        pytest.fail(f"late_steps refused a pair it must accept: {e}")


def test_late_steps(tmp_path):
    g = F.late_steps(_late(tmp_path, [7344, 7497], "g"))
    assert g == {"steps": [7344, 7497], "on_grid": True, "label": None, "final_label": None, "labels": []}
    for n, st in (("a", [7400, 7497]), ("b", [7497, 7550])):
        r = accepted(_late(tmp_path, st, n))
        assert (r["steps"], r["on_grid"], r["label"], r["final_label"]) == (st, False, F.OFF_GRID, None)
    with pytest.raises(ValueError, match="1 late checkpoints scored, not 2"):
        F.late_steps(_late(tmp_path, [7497], "c"))
    with pytest.raises(ValueError, match="3 late checkpoints scored, not 2"):
        F.late_steps(_late(tmp_path, [7344, 7497, 7550], "f"))
    with pytest.raises(ValueError, match="late step 7191 outside"):
        F.late_steps(_late(tmp_path, [7191, 7344], "d"))
    d = _late(tmp_path, [7344, 7497], "e")
    os.remove(os.path.join(d, "k_start.jsonl"))
    with pytest.raises(ValueError, match="no k_start.jsonl"):
        F.late_steps(d)


def test_late_step_at_the_final_is_labelled(tmp_path):
    """R7: a STOP seen at the last step leaves ckpt_00007630 with the final's weights; it is scored, labelled."""
    r = accepted(_late(tmp_path, [7497, 7630]))
    assert r["steps"] == [7497, 7630] and r["final_label"] == F.FINAL_WEIGHTS
    assert r["labels"] == [F.OFF_GRID, F.FINAL_WEIGHTS]


def test_tail_share():
    assert F.tail_share({"data": gen.data_block("CAP")}) == 1.0
    assert F.tail_share({"data": gen.data_block("FH")}) == pytest.approx(0.5, abs=1e-5)
    hand = {"data": {"sources": [{"name": n, "share": 0.5} for n in ("skill", "fact_bio", "fact_qa", "cccc")]}}
    assert F.tail_share(hand) == 0.5
