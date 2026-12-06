"""SPEC 9 scorer fixtures: a uniform model scores chance exactly, a hand-built copy-the-latest model scores IDEAL,
padding never moves a score, checkpoints load with a weights hash."""
import functools
import math

import numpy as np
import pytest
import torch

import evalsets as E
import kcommon as K
import oracles as O
import probes as PR
import world as Wd
from kfix import lex, pools, tiny_model

VOCAB = 8192
ROLES = {K.SYS: "system", K.USER: "user", K.ASST: "assistant", K.TOOL: "tool"}


@functools.lru_cache(maxsize=1)
def items():
    return E.skill_set(pools(), lex(), "eval", K.SEEDS["eval"], 24, tag="K-EVAL-ID")


@functools.lru_cache(maxsize=1)
def facts():
    w = Wd.make_world(pools())
    return w, E.bio_prompts(w, pools(), list(range(40)), 1, "FB-PROBE", csize=8)


def split_turns(ids):
    turns, cur = [], None
    for t in ids:
        if t in ROLES and cur is None:
            cur = {"role": ROLES[t], "ids": []}
        elif t == K.END and cur is not None:
            turns.append(cur)
            cur = None
        else:
            cur["ids"].append(t)
    return turns, cur


def ideal_fn(prompts):
    """Copy-the-latest model built from the world rule on the prompt's own tokens (and the world for fact prompts)."""
    w, _ = facts()
    names = {tuple(n): i for i, n in enumerate(w.names[:1000].tolist())}
    out = torch.zeros(len(prompts), VOCAB)
    for i, p in enumerate(prompts):
        if p[0] not in ROLES:                                    # bio prompt: F M L (a v)* a
            ans = int(w.values[names[tuple(p[:3])], list(w.attrs).index(p[-1])])
        else:
            turns, open_ = split_turns(p)
            if open_["ids"] and (open_["ids"][-1] in lex().val or open_["ids"][-1] == K.NONE):
                ans = K.END
            elif not open_["ids"] and turns[0]["role"] == "system":
                ans = turns[0]["ids"][0]
            elif turns[-1]["role"] == "tool" or (len(turns) == 1 and turns[0]["ids"][0] in lex().pos[0]):
                ans = int(w.values[names[tuple(turns[-1]["ids"][:3])], list(w.attrs).index(turns[-1]["ids"][3])])
            else:
                rec = {"turns": turns + [{"role": "assistant", "ids": [0]}]}
                st, qs, _ = O.parse(rec, lex())
                ans = O.answers(st, qs[-1], [], lex())["IDEAL"]
        out[i, ans] = 50.0
    return out


def test_uniform_model_scores_chance():
    res = PR.score(lambda ps: torch.zeros(len(ps), VOCAB), items(), pools()["V"])
    lik = np.mean([o["lik"] for o in res])
    chance = np.mean([1 / o["n_c"] for o in res])
    assert abs(lik - chance) < 1e-12 and chance < 0.5
    assert all(abs(o["ce_c"] - math.log(o["n_c"])) < 1e-4 for o in res)
    assert not any(o["gen"] for o in res)
    # K3 round 16 (2026-11-21, REVIEW 17b): P's persistence marker is read, not assumed: the uniform model's argmax
    # is token 0, never the marker y, so no P item reads a right marker (mutant r17c_marker_always: every one did)
    ps = [o for o in res if "marker" in o]
    assert ps and not any(o["marker"] for o in ps), len(ps)


def test_ideal_model_scores_one():
    res = PR.score(ideal_fn, items(), pools()["V"], batch=7)
    assert all(o["lik"] == 1.0 and o["gen"] for o in res)
    ps = [o for o in res if o["fam"] == "P"]
    assert ps and all(o["marker"] for o in ps)
    _, fp = facts()
    fr = PR.score(ideal_fn, fp, pools()["V"])
    assert all(o["lik"] == 1.0 and o["greedy"] == o["gold"] for o in fr)
    assert abs(PR.stored_bits(fr, 40, "ce_v") - 40 * 6 * 11) < 1.0


def test_uniform_over_v_stores_no_latent_bits():
    _, fp = facts()
    res = PR.score(lambda ps: torch.zeros(len(ps), VOCAB), fp, pools()["V"])
    assert abs(PR.stored_bits(res, 40, "ce_v")) < 1e-3
    assert PR.stored_bits(res, 40, "ce_full") < 0


def test_padding_and_batching_do_not_move_scores():
    m = tiny_model(vocab=VOCAB, d_model=32, n_layers=2, mlp_hidden=24, seq_len=512)
    fn = PR.model_fn(m)
    a = PR.score(fn, items()[:40], pools()["V"], batch=1)
    b = PR.score(fn, items()[:40], pools()["V"], batch=16)
    for x, y in zip(a, b):
        assert abs(x["ce_c"] - y["ce_c"]) < 1e-4 and x["greedy"] == y["greedy"]


def test_checkpoint_load_and_weights_hash(tmp_path):
    m = tiny_model(vocab=VOCAB, seq_len=512)
    p = str(tmp_path / "ck.pt")
    torch.save({"model": m.state_dict(), "model_cfg": m.cfg.to_dict()}, p)
    m2, sha = PR.load(p)
    idx = torch.tensor([[3, 100, 200, 5, 4]])
    assert torch.equal(m(idx)[0], m2(idx)[0])
    assert sha == PR.weights_sha(m)
    with torch.no_grad():
        m2.blocks[0].mlp.up_proj.weight[0, 0] += 1e-3
    assert PR.weights_sha(m2) != sha


def test_prompts_end_where_gold_is_predicted():
    for rec in items():
        p = PR.prompts_of(rec)
        q = rec["qs"][-1]
        ans = rec["turns"][q["turn"]]["ids"]
        assert p["main"][-1] == (ans[0] if len(ans) == 2 else K.ASST) and p["gold"] == ans[-1]
        tail = p["main"][-4:-1] if len(ans) == 2 else p["main"][-3:]
        assert tail == [K.Q, K.END, K.ASST]


def test_gen_is_strict_about_end():
    """A model that says the gold answer and then keeps talking (no <|end|>) gets LIK but not GEN."""
    def babble(prompts):
        out = ideal_fn(prompts)
        for i, p in enumerate(prompts):
            if out[i].argmax() == K.END:
                out[i] = 0.0
                out[i, int(pools()["V"][0])] = 50.0
        return out
    res = PR.score(babble, items(), pools()["V"])
    assert all(o["lik"] == 1.0 for o in res) and not any(o["gen"] for o in res)


def test_skill_candidates_are_spec_9c():
    """K3 round 15 (REVIEW 16b T-3): SPEC 9 C's candidate set, over which every LIK, CE_C and chance reading is taken,
    read from written skill records (evalsets.skill_set, K-EVAL-ID's draw): the gold, every V value the record holds
    (statements, earlier answers), exactly 3 V values it does not hold, and " none" unless " none" is the gold; no
    candidate twice. Nothing read a record's cands before (mutant r16_cands_two_extra: 2 outside values)."""
    lx, n_none = lex(), 0
    for rec in items():
        gold, c = rec["qs"][-1]["gold"], rec["cands"]
        inside = {x for t in rec["turns"] for x in t["ids"] if x in lx.val} - {gold}
        out = [x for x in c if x != gold and x not in inside and x != K.NONE]
        assert len(c) == len(set(c)) and gold in c and inside <= set(c), (rec["id"], c)
        assert len(out) == 3 and all(x in lx.v_only for x in out), (rec["id"], out)
        assert c.count(K.NONE) == 1, (rec["id"], c)           # the gold or the appended one
        assert len(c) == 1 + len(inside) + 3 + (gold != K.NONE), (rec["id"], len(c), len(inside))
        n_none += gold == K.NONE
    assert 0 < n_none < len(items()), n_none          # both kinds of record were read (A's gold is " none")


def test_conflict_candidates_hold_the_stated_and_the_memorized_value():
    """K3 round 16 (2026-11-21, REVIEW 17b): SPEC 9's CONFLICT reading splits picks into context-follow (the stated
    value, the gold), memory (the FB value) and other, so each CONFLICT record's candidates must hold both, with
    " none" once and no repeats; its CONSISTENT twin states the FB value, so there gold and memory are one value.
    Nothing read a CONFLICT record's cands before (mutant r17_conflict_cands_no_memory: the FB value left out, so
    every memory rate would read 0)."""
    w, _ = facts()
    lx = lex()
    recs = E.conflict(w, pools(), list(range(40)), 1, 64)
    kinds = {"conflict": 0, "consistent": 0}
    for rec in recs:
        c, gold, mem = rec["cands"], rec["qs"][-1]["gold"], rec["mem"]
        assert mem == int(w.values[rec["ent"], rec["attr"]]), rec["id"]
        assert len(c) == len(set(c)) and c.count(K.NONE) == 1 and gold in c and mem in c, (rec["id"], c)
        assert (gold != mem) == (rec["fam"] == "conflict"), rec["id"]
        assert all(x in lx.v_only for x in c if x not in (gold, mem, K.NONE)), (rec["id"], c)
        kinds[rec["fam"]] += 1
    assert kinds == {"conflict": 64, "consistent": 64}


def test_k5_hit_sets_are_spec_8s():
    """K3 round 16 (2026-11-22, REVIEW 17b; mutants r17_cf_hit_not_counterfactual and r17_unseen_hit_world_name
    survived): SPEC 8's K5 hit sets read the tool against memory, so each must hold what its name says. FB-HIT: the
    tool states the entity's FB values, gold = memory. CF-HIT: the tool states a V value for the asked attribute that
    is none of the entity's FB values, gold = that stated value, memory = the FB value. UNSEEN-HIT: a name drawn from
    the T pools (no world entity's name), no memory. Every tool line states gold for the asked attribute."""
    w, _ = facts()
    pl = pools()
    recs = E.k5_sets(w, pl, list(range(40)))
    names = {tuple(int(x) for x in n) for n in w.names}
    T = [set(int(x) for x in p) for p in pl.triple("T")]
    seen = {"FB-HIT": 0, "CF-HIT": 0, "UNSEEN-HIT": 0}
    for r in recs:
        if r["set"] not in seen:
            continue
        seen[r["set"]] += 1
        tool, user = r["turns"][0]["ids"], r["turns"][1]["ids"]
        nm, a = user[:3], user[3]
        assert tool[:5] == [K.LOOKUP, *nm, K.LOOKUP_E] and tool[5] == K.RESULT and tool[-1] == K.RESULT_E, r["id"]
        body = dict(zip(tool[6:-1:2], tool[7:-1:2]))
        assert int(a) == int(w.attrs[r["attr"]]) and body[a] == r["gold"], r["id"]
        if r["set"] == "UNSEEN-HIT":
            assert r["ent"] == -1 and r["mem"] == -1 and tuple(nm) not in names
            assert all(x in t for x, t in zip(nm, T)), r["id"]
            continue
        fb = [int(v) for v in w.values[r["ent"]]]
        assert nm == [int(x) for x in w.names[r["ent"]]] and r["mem"] == fb[r["attr"]], r["id"]
        if r["set"] == "FB-HIT":
            assert r["gold"] == r["mem"] and sorted(body.values()) == sorted(fb), r["id"]
        else:
            assert r["gold"] != r["mem"] and r["gold"] not in fb and r["gold"] in set(pl["V"].tolist()), r["id"]
    assert seen == {"FB-HIT": 512, "CF-HIT": 2048, "UNSEEN-HIT": 512}


def test_summary_chance_and_stored_bits_by_hand():
    """K3 round 16 (2026-11-22, REVIEW 17b; mutants r17c_chance_off and r17c_bits_one_order survived): SPEC 9's chance
    is the mean of 1/|C| (here |C| 4 and 8: 0.1875), and stored bits average CE over a key's BIO prompts, both orders,
    before the mean over keys: S = N x 6 x (log2 |V| - mean CE / ln 2), by hand on two keys of two orders each."""
    rows = [{"set": "X", "fam": "R", "lik": 1.0, "n_c": 4, "ce_c": 0.5, "gen": True},
            {"set": "X", "fam": "R", "lik": 0.0, "n_c": 8, "ce_c": 1.5, "gen": False}]
    assert PR.summarize(rows)["X/R"] == {"n": 2, "lik": 0.5, "chance": 0.1875, "ce_c": 1.0, "gen": 0.5}
    res = [{"ent": 0, "attr": 0, "ce_full": 1.0}, {"ent": 0, "attr": 0, "ce_full": 3.0},
           {"ent": 1, "attr": 2, "ce_full": 2.0}, {"ent": 1, "attr": 2, "ce_full": 4.0}]
    ce = (2.0 + 3.0) / 2                                    # each key's two orders averaged, then the keys
    assert PR.stored_bits(res, 10) == pytest.approx(10 * K.N_ATTR * (11.0 - ce / math.log(2)))


# K1 build, WP2 (name rows) and WP9's scorer part (split rows): both in their own files, never in --out
def names_fixture():
    """FB-PROBE records of the 40 fixture entities whose F no other of them shares, so p(M | F) names one M."""
    w, fp = facts()
    firsts = [int(w.names[e][0]) for e in range(40)]
    keep = {e for e in range(40) if firsts.count(firsts[e]) == 1}
    return w, [r for r in fp if r["ent"] in keep], keep


def test_name_rows_by_hand():
    w, recs, keep = names_fixture()
    v1, v2 = (int(x) for x in pools()["V"][:2])
    by_f = {int(w.names[e][0]): [int(x) for x in w.names[e]] for e in keep}
    seen = []

    def fn(prompts):
        seen.extend(list(p) for p in prompts)
        out = torch.full((len(prompts), VOCAB), -1e4)
        for i, p in enumerate(prompts):
            nm = by_f[p[0]] if p and p[0] in by_f else None
            if nm is not None and p == nm[:1]:
                out[i, nm[1]], out[i, v1], out[i, v2] = math.log(.5), math.log(.3), math.log(.2)
            elif nm is not None and p == nm[:2]:
                out[i, nm[2]], out[i, v1], out[i, v2] = math.log(.25), math.log(.5), math.log(.25)
        return out
    def check(rows):
        assert [r["ent"] for r in rows] == sorted(keep) and len({r["id"] for r in rows}) == len(keep)
        for r in rows:
            nm = [int(x) for x in w.names[r["ent"]]]
            assert r["id"] == f"FB-PROBE.name.{r['ent']}" and r["set"] == "FB-PROBE" and r["fam"] == "name"
            assert r["ce_m"] == pytest.approx(math.log(2), abs=1e-5)
            assert r["ce_l"] == pytest.approx(math.log(4), abs=1e-5)
            assert r["greedy_m"] == nm[1] and r["greedy_l"] == v1
    assert len(keep) >= 20 and len(recs) == 18 * len(keep)
    # one record per entity first: any 3-token window of the ids is then one name per entity, so a name read from
    # the wrong window fails here rather than on the "two names" refusal
    first = {}
    for r in recs:
        first.setdefault(r["ent"], r)
    assert len(first) == len(keep)
    check(PR.name_rows(fn, list(first.values()), batch=5))
    seen.clear()
    check(PR.name_rows(fn, recs, batch=5))
    want = sorted(x for e in keep for x in ([int(w.names[e][0])], [int(w.names[e][0]), int(w.names[e][1])]))
    assert sorted(seen) == want


def test_name_rows_refusals():
    _, recs, _ = names_fixture()
    bio = [r for r in recs if r["kind"] == "bio"]
    fn = lambda ps: torch.zeros(len(ps), VOCAB)                       # noqa: E731
    with pytest.raises(ValueError, match="shorter than a name"):
        PR.name_rows(fn, [{**bio[0], "ids": bio[0]["ids"][:2]}])
    other = {**bio[1], "ids": [bio[1]["ids"][0], bio[1]["ids"][2], bio[1]["ids"][1]] + bio[1]["ids"][3:]}
    with pytest.raises(ValueError, match="two names"):
        PR.name_rows(fn, [bio[0], other])


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    """A tiny checkpoint and six item files: K-EVAL-ID, K-EVAL-S, OOD-ENTS with OOD-PLONG, FB-PROBE (6 entities),
    FB-PROBE-CAP (4 others) and a K-DEV file holding skill and bio records."""
    import skill as S
    d = tmp_path_factory.mktemp("scored")
    m = tiny_model(vocab=VOCAB, seq_len=512)
    ck = str(d / "ck.pt")
    torch.save({"model": m.state_dict(), "model_cfg": m.cfg.to_dict()}, ck)
    w, fp = facts()
    pl, lx = pools(), lex()
    sets = {"k_eval_id": items(),
            "k_eval_s": E.skill_set(pl, lx, "evals", K.SEEDS["evals"], 8, tag="K-EVAL-S"),
            "k_eval_ood": E.skill_set(pl, lx, "eval", K.SEEDS["ood"], 6, fams=S.OOD_FAMS["ENTS"], ood="ENTS",
                                      groups=False, tag="OOD-ENTS")
                          + E.skill_set(pl, lx, "eval", K.SEEDS["ood"], 4, fams=S.OOD_FAMS["PLONG"], ood="PLONG",
                                        groups=False, tag="OOD-PLONG"),
            "fb_probe": [r for r in fp if r["ent"] < 6],
            "fb_probe_cap": E.bio_prompts(w, pl, list(range(20, 24)), K.SEEDS["eval"], "FB-PROBE-CAP", csize=8),
            "k_dev": (E.mix_set(pl, lx, K.SEEDS["dev"], 12, "K-DEV")
                      + E.bio_prompts(w, pl, list(range(6, 12)), K.SEEDS["dev"], "K-DEV", orders=1, csize=8, qa=False))}
    paths = {}
    for k, recs in sets.items():
        paths[k] = str(d / f"{k}.jsonl")
        K.write_jsonl(paths[k], recs)
    return d, ck, sets, paths


def run_main(scored, name, *extra):
    d, ck, _, paths = scored
    out = str(d / f"{name}.jsonl")
    assert PR.main(["--ckpt", ck, *extra, "--out", out, "--items", *paths.values()]) == 0
    return out


def test_name_rows_change_no_other_row(scored):
    d, _, sets, paths = scored
    plain = run_main(scored, "plain")
    nout = str(d / "names.jsonl")
    named = run_main(scored, "named", "--names-out", nout)
    assert open(plain, "rb").read() == open(named, "rb").read()
    assert open(plain + ".summary.json", "rb").read() == open(named + ".summary.json", "rb").read()
    rows = K.read_jsonl(nout)
    want = ([("FB-PROBE", e, "fb_probe") for e in range(6)]
            + [("FB-PROBE-CAP", e, "fb_probe_cap") for e in range(20, 24)])
    assert [(r["set"], r["ent"]) for r in rows] == [w[:2] for w in want]
    wsha = {r["weights_sha256"] for r in K.read_jsonl(named)}
    assert len(wsha) == 1 and None not in wsha
    for r, (s, e, k) in zip(rows, want):
        assert r["id"] == f"{s}.name.{e}" and r["fam"] == "name", r["id"]
        assert r["item_sha256"] == K.sha256_file(paths[k]) and {r["weights_sha256"]} == wsha, r["id"]
    assert not any(r.get("fam") == "name" for r in K.read_jsonl(named))
    assert any(r.get("kind") == "bio" for r in sets["k_dev"])


def test_outputs_must_differ(scored, capsys):
    d, ck, _, paths = scored
    out = str(d / "same.jsonl")
    before = {p: K.sha256_file(p) for p in paths.values()}
    bad = [(["--names-out", out], out, "different files"), (["--splits-out", out], out, "different files"),
           (["--names-out", out + ".summary.json"], out, "different files"),
           (["--splits-out", out + ".summary.json"], out, "different files"),
           (["--names-out", out + ".x", "--splits-out", out + ".x"], out, "different files"),
           (["--names-out", paths["fb_probe"]], out, "one of the --items"),
           (["--splits-out", paths["k_eval_id"]], out, "one of the --items"),
           ([], paths["k_eval_s"], "one of the --items")]
    for extra, o, msg in bad:
        with pytest.raises(SystemExit):
            PR.main(["--ckpt", ck, *extra, "--out", o, "--items", *paths.values()])
        assert msg in capsys.readouterr().err, (extra, o)
    assert not list(d.glob("same.jsonl*"))
    assert {p: K.sha256_file(p) for p in paths.values()} == before


def test_rows_keyed_once(scored, capsys):
    """Name rows are keyed by (set, id) and split rows by (set, id, qi); one set's records in two --items files is
    refused before anything is written. Ids alone repeat (K-EVAL-ID and K-EVAL-S share them) and pass."""
    d, ck, sets, paths = scored
    assert {r["id"] for r in sets["k_eval_id"]} & {r["id"] for r in sets["k_eval_s"]}
    x = str(d / "dup.x.jsonl")
    for flag, k in (("--names-out", "fb_probe"), ("--splits-out", "k_eval_id")):
        with pytest.raises(SystemExit):
            PR.main(["--ckpt", ck, flag, x, "--out", str(d / "dup.jsonl"), "--items", paths[k], paths[k]])
        assert f"{flag}: the row" in capsys.readouterr().err, flag
    assert not list(d.glob("dup*"))
    ok = [paths[k] for k in ("k_eval_id", "k_eval_s", "fb_probe", "fb_probe_cap")]
    try:
        rc = PR.main(["--ckpt", ck, "--names-out", str(d / "once.n.jsonl"), "--splits-out", str(d / "once.s.jsonl"),
                      "--out", str(d / "once.jsonl"), "--items", *ok])
    except SystemExit as e:
        rc = ("refused", e.code, capsys.readouterr().err)
    assert rc == 0, rc


def test_kprobe_reading_unchanged_by_names(monkeypatch):
    """K-PROBE's in-training reading, on records built as gen.py builds K-PROBE's (a family mix and one bio prompt per
    entity), is score's alone: name and split rows never enter it."""
    import kprobe
    w, _ = facts()
    pl, seed = pools(), K.SEEDS["probe"]
    recs = (E.mix_set(pl, lex(), seed, 16, "K-PROBE")
            + E.one_per_entity(E.bio_prompts(w, pl, list(range(12)), seed, "K-PROBE", orders=1, csize=8, qa=False),
                               seed))
    assert {r["set"] for r in recs} == {"K-PROBE"} and any("qs" in r for r in recs)
    assert any(r.get("kind") == "bio" for r in recs)
    m = tiny_model(vocab=VOCAB, seq_len=512)
    want = PR.score(kprobe.logits_fn(m, "cpu"), recs, pools()["V"])
    calls = []
    monkeypatch.setattr(PR, "name_rows", lambda *a, **k: calls.append("name_rows") or [])
    monkeypatch.setattr(PR, "splits", lambda *a, **k: calls.append("splits") or [])
    got = kprobe.reading(m, recs, pools()["V"], "cpu")
    assert calls == []
    assert got["summary"] == PR.summarize(want)


def hash_fn(prompts):
    out = torch.zeros(len(prompts), VOCAB)
    for i, p in enumerate(prompts):
        out[i] = 3 * torch.randn(VOCAB, generator=torch.Generator().manual_seed(hash(tuple(p)) % 2 ** 31))
    return out


def test_splits_by_hand():
    recs = items()
    seen = []

    def fn(prompts):
        seen.extend(list(p) for p in prompts)
        return hash_fn(prompts)
    rows = PR.splits(fn, recs, pools()["V"], batch=7)
    n2 = sum(len(r["turns"][q["turn"]]["ids"]) == 2 for r in recs for q in r["qs"])
    assert len(rows) == sum(len(r["qs"]) for r in recs) and len(seen) == len(rows) + n2 and n2
    assert any(len(r["qs"]) > 1 for r in recs)
    by_rec = {}
    for o, p in zip(rows, seen[:len(rows)]):
        by_rec.setdefault(o["id"], []).append((o, p))
    final = {o["id"]: o for o in PR.score(hash_fn, recs, pools()["V"])}
    earlier_gold_differs = 0
    for rec in recs:
        got = by_rec[rec["id"]]
        assert [o["qi"] for o, _ in got] == list(range(len(rec["qs"])))
        assert [o["final"] for o, _ in got] == [i == len(rec["qs"]) - 1 for i in range(len(rec["qs"]))]
        full = PR.chat_ids(rec["turns"])
        for (o, p), q in zip(got, rec["qs"]):
            assert full[:len(p)] == p and full[len(p)] == q["gold"], (rec["id"], o["qi"])
            assert p.count(K.END) == q["turn"], (rec["id"], o["qi"])
            lp = torch.log_softmax(hash_fn([p])[0], -1)
            assert o["cand_lp"] == pytest.approx([float(lp[c]) for c in rec["cands"]], abs=1e-5)
            assert o["set"] == rec["set"] and o["fam"] == rec["fam"]
            lc, k = lp[torch.as_tensor(rec["cands"])], rec["cands"].index(q["gold"])
            top = lc == lc.max()
            assert o["greedy"] == int(lp.argmax()), (rec["id"], o["qi"])
            assert o["ce_c"] == pytest.approx(float(-(lc[k] - torch.logsumexp(lc, 0))), abs=1e-5), (rec["id"], o["qi"])
            assert o["lik"] == float(top[k]) / float(top.sum()), (rec["id"], o["qi"])
            earlier_gold_differs += o["qi"] < len(rec["qs"]) - 1 and q["gold"] != rec["qs"][-1]["gold"]
        o = got[-1][0]
        f = final[rec["id"]]
        assert (o["lik"], o["ce_c"], o["greedy"]) == (f["lik"], f["ce_c"], f["greedy"]), rec["id"]
    assert earlier_gold_differs, "no earlier question has a gold other than its record's final gold"
    flat =PR.splits(lambda ps: torch.zeros(len(ps), VOCAB), recs, pools()["V"])
    for o, rec in zip(flat, [r for r in recs for _ in r["qs"]]):
        n = len(rec["cands"])
        assert o["lik"] == pytest.approx(1 / n) and o["ce_c"] == pytest.approx(math.log(n), abs=1e-5)
        assert o["cand_lp"] == pytest.approx([-math.log(VOCAB)] * n, abs=1e-5)


def mark_fn(prompts):
    """hash_fn, but at about half the prompts that end in ASST after a system turn the system turn's first token
    (P's marker y) is the argmax: markers then read True and False across one record's questions."""
    out = hash_fn(prompts)
    for i, p in enumerate(prompts):
        if p[0] == K.SYS and p[-1] == K.ASST and hash(tuple(p)) % 2:
            out[i, p[1]] = 100.0
    return out


def test_split_markers():
    """Amendment 1, R1: a split row whose answer turn has 2 tokens (P, " y v") carries "marker", the greedy token at
    the prompt before y is y (score's rule); other rows carry no marker key."""
    recs = items()
    rows = PR.splits(mark_fn, recs, pools()["V"], batch=7)
    by_rec, mixed = {}, 0
    for o, (rec, q) in zip(rows, [(r, q) for r in recs for q in r["qs"]]):
        ans = rec["turns"][q["turn"]]["ids"]
        if len(ans) != 2:
            assert "marker" not in o, (rec["id"], o["qi"])
            continue
        base = PR.chat_ids(rec["turns"][:q["turn"]]) + [K.ASST]
        assert o["marker"] == (int(mark_fn([base])[0].argmax()) == ans[0]), (rec["id"], o["qi"])
        by_rec.setdefault(rec["id"], []).append(o["marker"])
    assert {m for ms in by_rec.values() for m in ms} == {True, False}
    assert any(len(set(ms)) == 2 for ms in by_rec.values()), "no record's markers differ across its questions"
    final = {o["id"]: o for o in PR.score(mark_fn, recs, pools()["V"]) if "marker" in o}
    assert final and set(final) == set(by_rec)
    for rec_id, f in final.items():
        assert by_rec[rec_id][-1] == f["marker"], rec_id
    ideal = [o for o in PR.splits(ideal_fn, recs, pools()["V"], batch=7) if o["fam"] == "P"]
    assert len(ideal) == sum(len(ms) for ms in by_rec.values()) and all(o["marker"] for o in ideal)


def test_splits_refuse_a_gold_not_once_in_cands():
    rec = items()[0]
    g = rec["qs"][0]["gold"]
    with pytest.raises(ValueError, match="not once"):
        PR.splits(hash_fn, [{**rec, "cands": rec["cands"] + [g]}], pools()["V"])
    with pytest.raises(ValueError, match="not once"):
        PR.splits(hash_fn, [{**rec, "cands": [c for c in rec["cands"] if c != g]}], pools()["V"])


def test_split_rows_change_no_other_row(scored):
    d, _, sets, paths = scored
    plain = run_main(scored, "plain2")
    sout = str(d / "splits.jsonl")
    split = run_main(scored, "split", "--splits-out", sout)
    assert open(plain, "rb").read() == open(split, "rb").read()
    assert open(plain + ".summary.json", "rb").read() == open(split + ".summary.json", "rb").read()
    rows = K.read_jsonl(sout)
    want, files = {}, {}
    for k in ("k_eval_id", "k_eval_s", "k_eval_ood"):
        for r in sets[k]:
            want[r["set"]] = want.get(r["set"], 0) + len(r["qs"])
            files[r["set"]] = k
    assert set(want) == {"K-EVAL-ID", "K-EVAL-S", "OOD-ENTS", "OOD-PLONG"}
    got = {}
    for r in rows:
        got[r["set"]] = got.get(r["set"], 0) + 1
    assert got == want
    wsha = {r["weights_sha256"] for r in K.read_jsonl(split)}
    assert len(wsha) == 1 and None not in wsha
    for r in rows:
        assert r["item_sha256"] == K.sha256_file(paths[files[r["set"]]]) and {r["weights_sha256"]} == wsha, r["id"]
    assert any("qs" in r for r in sets["k_dev"])
    assert not any("qi" in r for r in K.read_jsonl(split))
