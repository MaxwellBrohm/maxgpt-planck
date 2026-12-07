"""K1 build WP9's readers (analyze_k: split_join, wrong_picks, frames, a_splits, p_by_distance, earlier; k1read
split_reports and split_lines) on hand items built from the real pools, every number counted by hand."""
import json

import pytest

import analyze_k as A
import k1read as R
import kcommon as K
import oracles as O
from kfix import lex, pools

ID, S = "K-EVAL-ID", "K-EVAL-S"
WS, ISHA = "w" * 64, {ID: "1" * 64, S: "2" * 64}


def toks():
    pl = pools()
    nm = [[int(pl[f"S{p}"][k]) for p in (1, 2, 3)] for k in range(3)]
    return nm, [int(x) for x in pl["A"][:3]], [int(x) for x in pl["V"][:6]], int(pl["MK"][0])


NM, AT, V, Y = toks()


def full(k, a, v):
    return NM[k] + [AT[a], V[v]]


def ask0(k, a):
    return NM[k] + [AT[a], K.Q]


def ask1(k, a):
    return [AT[a]] + NM[k] + [K.Q]


def item(s, i, fam, turns, cands, system=False):
    """turns: user id lists, each followed by an assistant turn (OK, or the answer given after a question)."""
    out = [{"role": "system", "ids": [Y]}] if system else []
    qs = []
    for u, ans in turns:
        out.append({"role": "user", "ids": u})
        out.append({"role": "assistant", "ids": ans})
        if u[-1] == K.Q:
            qs.append({"turn": len(out) - 1, "gold": ans[-1]})
    return {"id": i, "set": s, "fam": fam, "turns": out, "qs": qs, "cands": cands, "meta": {}}


OK = [K.OK]
RC = [V[4], V[1], V[2], V[3], V[5], K.NONE]          # gold V4; V1 V2 V3; V5 (not in the item); none


def r_item(s, i):
    """F0 a0 V1, F1 a0 V2, F0 a1 V3 | F0 a0 V4 | F0 a0 ? -> V4: V1 is the key's stale value, V2 another entity's of
    a0, V3 another attribute's, V5 stated nowhere."""
    return item(s, i, "R", [(full(0, 0, 1) + full(1, 0, 2) + full(0, 1, 3), OK), (full(0, 0, 4), OK),
                            (ask0(0, 0), [V[4]])], RC)


def e_item(s, i):
    """The same statements with an earlier question F0 a0 ? -> V1 before the update: V4 is stated only after it."""
    return item(s, i, "R", [(full(0, 0, 1) + full(1, 0, 2) + full(0, 1, 3), OK), (ask0(0, 0), [V[1]]),
                            (full(0, 0, 4), OK), (ask0(0, 0), [V[4]])], RC)


def x_item(s, i):
    """Crossed: a0 F0 M0 L0 ? reads O5_3 on (F0 M0 L0), whose latest statement is F0 a1 V3, not gold V1."""
    return item(s, i, "U", [(full(0, 0, 1), OK), (full(0, 1, 3), OK), (ask1(0, 0), [V[1]])],
                [V[1], V[3], V[5], K.NONE])


def a_items(s):
    """(A1H's context, A-CNTJOIN's cell) by hand: A1 (in, cell), A2 (out, else), A3 (in, else), A4 (out, cell)."""
    ac = [K.NONE, V[1], V[2], V[3], V[5]]
    return [item(s, "A.i1", "A", [(full(0, 0, 1) + full(1, 1, 2) + full(2, 1, 3), OK), (ask0(1, 0), [K.NONE])], ac),
            item(s, "A.i2", "A", [(full(0, 0, 1) + full(1, 0, 2) + full(1, 1, 3), OK), (ask0(1, 0), [V[2]])], ac),
            item(s, "A.i3", "A", [(full(0, 0, 1) + full(1, 1, 2) + full(2, 2, 3), OK), (ask0(1, 0), [K.NONE])], ac),
            item(s, "A.i4", "A", [(full(0, 0, 1) + full(1, 0, 2) + full(2, 1, 3) + full(2, 2, 5), OK),
                                  (ask0(2, 0), [K.NONE])], ac)]


def p_items(s):
    """P1 asks at answer turns 4, 6, 8; P2 at 4 and 8 (turn 0 is the system turn holding the marker y)."""
    pc = [V[1], V[2], V[3], V[5]]
    return [item(s, "P.i1", "P", [(full(0, 0, 1) + full(1, 0, 2), OK), (ask1(0, 0), [Y, V[1]]),
                                  (ask1(1, 0), [Y, V[2]]), (ask0(0, 0), [Y, V[1]])], pc, system=True),
            item(s, "P.i2", "P", [(full(0, 0, 1), OK), (ask1(0, 0), [Y, V[1]]), (full(0, 0, 3), OK),
                                  (ask0(0, 0), [Y, V[3]])], pc, system=True)]


def lp_at(n, *top):
    return [0.0 if j in top else -3.0 for j in range(n)]


def srow(rec, qi, lp, marker=None, **kw):
    gold = rec["qs"][qi]["gold"]
    g = rec["cands"].index(gold)
    top = [j for j, x in enumerate(lp) if x == max(lp)]
    o = {"id": rec["id"], "set": rec["set"], "fam": rec["fam"], "qi": qi, "final": qi == len(rec["qs"]) - 1,
         "lik": (g in top) / len(top), "ce_c": 0.5 if g in top else 2.0, "greedy": rec["cands"][top[0]],
         "cand_lp": lp, "item_sha256": ISHA[rec["set"]], "weights_sha256": WS}
    if marker is not None:
        o["marker"] = marker
    return {**o, **kw}


def krow(rec, lik, gen=None, greedy=None):
    gold = rec["qs"][-1]["gold"]
    return {"id": rec["id"], "set": rec["set"], "fam": rec["fam"], "gold": gold, "lik": lik,
            "ce_c": 0.25 if lik == 1 else 2.0, "gen": bool(lik == 1) if gen is None else gen,
            "greedy": gold if greedy is None else greedy, "n_c": len(rec["cands"]), "item_sha256": ISHA[rec["set"]],
            "weights_sha256": WS}


def world():
    """Items, split rows and score's rows. K-EVAL-ID: R.i0..i5 pick candidates 0..5 (right, stale, entity,
    attribute, other, none); R.i6 a tie of V1 and V2 (stale, tied); E.i0's earlier question picks V4 (other), its
    final V1 (stale); X.i0 crossed; A and P items. K-EVAL-S reuses the ids R.i1 and R.i2 with other picks."""
    items, sp, kr = [], [], []
    for j in range(6):
        r = r_item(ID, f"R.i{j}")
        items.append(r)
        sp.append(srow(r, 0, lp_at(6, j)))
        kr.append(krow(r, 1.0 if j == 0 else 0.0, greedy=r["cands"][j]))
    r = r_item(ID, "R.i6")
    items.append(r)
    sp.append(srow(r, 0, lp_at(6, 1, 2)))
    kr.append(krow(r, 0.0, greedy=V[2]))                # the split row's greedy is V1: the one final greedy differing
    e = e_item(ID, "E.i0")
    items.append(e)
    sp += [srow(e, 0, lp_at(6, 0)), srow(e, 1, lp_at(6, 1))]
    kr.append(krow(e, 0.0, greedy=V[1]))
    x = x_item(ID, "X.i0")
    items.append(x)
    sp.append(srow(x, 0, lp_at(4, 0)))
    kr.append(krow(x, 1.0, gen=False))
    for rec, lik in zip(a_items(ID), (1.0, 0.0, 0.0, 0.5)):
        items.append(rec)
        g = rec["cands"].index(rec["qs"][-1]["gold"])
        sp.append(srow(rec, 0, lp_at(5, g)))
        kr.append(krow(rec, lik, gen=lik == 1.0, greedy=rec["qs"][-1]["gold"]))
    p1, p2 = p_items(ID)
    items += [p1, p2]
    sp += [srow(p1, 0, lp_at(4, 0), True), srow(p1, 1, lp_at(4, 0), False), srow(p1, 2, lp_at(4, 0), True),
           srow(p2, 0, lp_at(4, 1), False), srow(p2, 1, lp_at(4, 2), True)]
    kr += [krow(p1, 1.0), krow(p2, 1.0)]
    for j, pick in ((1, 2), (2, 3)):
        r = r_item(S, f"R.i{j}")
        items.append(r)
        sp.append(srow(r, 0, lp_at(6, pick)))
        kr.append(krow(r, 0.0, greedy=r["cands"][pick]))
    return items, sp, kr


def counts(n, wrong, tied=0, **c):
    return {"n": n, "wrong": wrong, "tied": tied, **{k: c.get(k, 0) for k in A.WRONG}}


def test_split_join_by_hand():
    """R.i6's final split greedy is V1, score's V2; A.i2 and A.i3 hold gold at the top of their split rows while score
    reads lik 0 (A.i4's 0.5 is a tie, not wrong): 1 greedy and 2 wrongness differences, counted, refused nowhere."""
    items, sp, kr = world()
    assert A.split_join(sp, kr, items) == {"n_items": len(items), "n_split_rows": 21, "n_final_greedy_differs": 1,
                                           "n_final_wrong_differs": 2}


def test_wrong_pick_classes_by_hand():
    """A final question is wrong when score's lik is 0 (R4), an earlier one when gold is under its cand_lp's top. A.i2
    (gold V2) and A.i3 (gold none) are wrong by score with gold at the split top and the other four candidates tied
    under it: the picks are the first of them, none (A.i2) and V1, F0's a0 value asked of F1 (A.i3: entity)."""
    items, sp, kr = world()
    w = A.wrong_picks(sp, items, lex(), kr)
    assert w["final"][ID]["R"] == counts(8, 7, 1, stale=3, entity=1, attribute=1, other=1, none=1)
    assert w["earlier"][ID]["R"] == counts(1, 1, other=1)
    assert w["final"][S]["R"] == counts(2, 2, entity=1, attribute=1)
    assert w["final"][ID]["U"] == counts(1, 0) and w["final"][ID]["A"] == counts(4, 2, 2, none=1, entity=1)
    assert w["final"][ID]["P"] == counts(2, 0) and w["earlier"][ID]["P"] == counts(3, 2, entity=1, other=1)
    right = [{**o, "lik": 1.0} if (o["set"], o["id"]) == (ID, "R.i1") else o for o in kr]
    assert A.wrong_picks(sp, items, lex(), right)["final"][ID]["R"] == counts(8, 6, 1, stale=2, entity=1, attribute=1,
                                                                             other=1, none=1)


def test_pick_class_order():
    """A value stated as the key's stale value and as another attribute's reads stale; another entity's value of the
    asked attribute that is also an attribute's value of the key reads entity."""
    rec = item(ID, "R.o", "R", [(full(0, 0, 1) + full(0, 1, 1) + full(1, 0, 2) + full(0, 2, 2), OK),
                                (full(0, 0, 4), OK), (ask0(0, 0), [V[4]])], RC)
    st, qs, _ = O.parse(rec, lex())
    q = qs[-1]
    assert [A.pick_class(st[:q["n"]], q, v) for v in (V[1], V[2], V[3], V[5], K.NONE)] == [
        "stale", "entity", "other", "other", "none"]


def test_pick_class_through_an_alias():
    """A statement without a name: F2 defined as an alias, then the alias states a0 V1 and F2 a0 V4. Asked F2 a0, V1 is
    the key's stale value (its entity, not its name, is the asked key); F0's a0 value V2 reads entity."""
    al = int(pools()["AL"][0])
    rec = item(ID, "R.al", "R", [(full(0, 0, 2) + NM[2] + [K.EQ, al], OK), ([al, AT[0], V[1]], OK),
                                 (full(2, 0, 4), OK), (ask0(2, 0), [V[4]])], RC)
    st, qs, _ = O.parse(rec, lex())
    q = qs[-1]
    assert [s["name"] for s in st if s["val"] == V[1]] == [None]
    assert [A.pick_class(st[:q["n"]], q, v) for v in (V[1], V[2])] == ["stale", "entity"]


def test_a1h_context_with_an_unnamed_holder():
    """A1H's holders are named statements only (oracles.answers): F0 a0 V1, F1 a1 V2, F2 defined as an alias and the
    alias stating a0 V3, asked F1 a0: one named holder of a0 among 3 names, in A1H's context, where oracles.answers
    reads A1H none on the same item (O9|10 not none: the attribute and the name are not absent)."""
    ac = [K.NONE, V[1], V[2], V[3], V[5]]
    al = int(pools()["AL"][0])
    rec = item(ID, "A.al", "A", [(full(0, 0, 1) + full(1, 1, 2) + NM[2] + [K.EQ, al], OK), ([al, AT[0], V[3]], OK),
                                 (ask0(1, 0), [K.NONE])], ac)
    st, qs, _ = O.parse(rec, lex())
    q = qs[-1]
    ans = O.answers(st, q, O.prompt_of(rec, q["turn"]), lex())
    assert ans["A1H"] == K.NONE and ans["O9|10"] != K.NONE
    a = A.a_splits([krow(rec, 1.0)], [rec], lex())
    assert {k: x["n"] for k, x in a[ID]["A1H_context"].items()} == {"in": 1, "out": 0}


def test_frames_matched_vs_crossed():
    items, _, kr = world()
    f = A.frames(kr, items, lex())
    assert f[ID]["R"]["matched"] == {"n": 8, "lik": 0.125, "ce_c": pytest.approx((0.25 + 7 * 2.0) / 8), "gen": 0.125}
    assert f[ID]["R"]["crossed"]["n"] == 0
    assert f[ID]["U"]["crossed"] == {"n": 1, "lik": 1.0, "ce_c": 0.25, "gen": 0.0} and f[ID]["U"]["matched"]["n"] == 0
    assert f[ID]["P"]["matched"]["n"] == 2 and f[ID]["P"]["crossed"]["n"] == 0
    assert f[S]["R"]["matched"]["n"] == 2 and set(f) == {ID, S}


def test_frames_read_the_final_question():
    """F0 a0 V1 | a0 F0 M0 L0 ? -> V1 (O5_3 reads V1: matched) | F0 a1 V3 | a0 F0 M0 L0 ? -> V1 (O5_3 now reads V3):
    the item is crossed, by its final question."""
    rec = item(ID, "X.i1", "U", [(full(0, 0, 1), OK), (ask1(0, 0), [V[1]]), (full(0, 1, 3), OK), (ask1(0, 0), [V[1]])],
               [V[1], V[3], V[5], K.NONE])
    st, qs, _ = O.parse(rec, lex())
    assert [O.answers(st, q, O.prompt_of(rec, q["turn"]), lex())["O5_3"] for q in qs] == [V[1], V[3]]
    f = A.frames([krow(rec, 1.0, gen=False)], [rec], lex())
    assert f[ID]["U"]["crossed"]["n"] == 1 and f[ID]["U"]["matched"]["n"] == 0


def test_a_splits_by_hand():
    items, _, kr = world()
    a = A.a_splits(kr, items, lex())
    assert set(a) == {ID}
    c = a[ID]
    assert {k: (x["n"], x["lik"]) for k, x in c["A1H_context"].items()} == {"in": (2, 0.5), "out": (2, 0.25)}
    assert {k: (x["n"], x["lik"]) for k, x in c["A_CNTJOIN"].items()} == {"cell": (2, 0.75), "else": (2, 0.0)}
    assert c["A_CNTJOIN"]["cell"]["gen"] == 0.5


def test_p_by_distance_every_question():
    """R1: every P question's marker, by its answer turn; the final questions counted apart."""
    items, sp, _ = world()
    p = A.p_by_distance(sp, items)
    assert p == {ID: {"4": {"n": 2, "marker": 0.5, "n_final": 0}, "6": {"n": 1, "marker": 0.0, "n_final": 0},
                      "8": {"n": 2, "marker": 1.0, "n_final": 2}}}
    assert list(p[ID]) == ["4", "6", "8"]


def test_earlier_questions():
    items, sp, _ = world()
    e = A.earlier(sp)
    assert e == {ID: {"P": {"n": 3, "lik": pytest.approx(1 / 3), "ce_c": pytest.approx(1.5)},
                      "R": {"n": 1, "lik": 0.0, "ce_c": 2.0}}}


def test_a1h_context_at_its_boundary():
    """A1H's context needs 3 or more names: F0 a0 V1, F1 a1 V2 with F1 a0 ? names 2 (out); the same with F2 defined
    as an alias names 3 through the definition alone (in). One holder of a0 (F0) in both."""
    ac = [K.NONE, V[1], V[2], V[3], V[5]]
    al = int(pools()["AL"][0])
    two = item(ID, "A.t2", "A", [(full(0, 0, 1) + full(1, 1, 2), OK), (ask0(1, 0), [K.NONE])], ac)
    dfn = item(ID, "A.t3", "A", [(full(0, 0, 1) + full(1, 1, 2) + NM[2] + [K.EQ, al], OK), (ask0(1, 0), [K.NONE])],
               ac)
    a = A.a_splits([krow(two, 1.0), krow(dfn, 0.0)], [two, dfn], lex())
    assert {k: (x["n"], x["lik"]) for k, x in a[ID]["A1H_context"].items()} == {"in": (1, 0.0), "out": (1, 1.0)}


def raised(fn, *a) -> str:
    try:
        fn(*a)
    except Exception as e:                          # the refusal's text, so another error fails the test's assert
        return f"{type(e).__name__}: {e}"
    return "not refused"


def test_split_refusals():
    items, sp, kr = world()
    lx = lex()
    for f, args in ((A.split_join, (sp + sp[:1], kr, items)), (A.wrong_picks, (sp + sp[:1], items, lx, kr)),
                    (A.p_by_distance, (sp + sp[-1:], items)), (A.earlier, (sp + sp[:1],))):
        with pytest.raises(ValueError, match="split row .* twice"):
            f(*args)
    for f, args in ((A.split_join, (sp, kr + kr[:1], items)), (A.frames, (kr + kr[:1], items, lx)),
                    (A.a_splits, (kr + kr[-3:-2], items, lx))):
        with pytest.raises(ValueError, match="k_eval row .* twice"):
            f(*args)
    with pytest.raises(ValueError, match="item .* twice"):
        A.split_join(sp, kr, items + items[:1])
    with pytest.raises(ValueError, match="has no item"):
        A.split_join(sp + [{**sp[0], "id": "R.zz"}], kr, items)
    with pytest.raises(ValueError, match="has no item"):
        A.split_join(sp, kr + [{**kr[0], "id": "R.zz"}], items)
    with pytest.raises(ValueError, match="the item has 1 questions"):
        A.split_join(sp + [{**sp[0], "qi": 1}], kr, items)
    with pytest.raises(ValueError, match="final False on question 0 of 1"):
        A.split_join([{**sp[0], "final": False}] + sp[1:], kr, items)
    assert raised(A.split_join, sp[1:], kr, items).startswith("ValueError: 1 questions have no split row")
    with pytest.raises(ValueError, match="has no k_eval row"):
        A.split_join(sp, kr[1:], items)
    with pytest.raises(ValueError, match="gold"):
        A.split_join(sp, [{**kr[0], "gold": V[5]}] + kr[1:], items)
    with pytest.raises(ValueError, match="2 cand_lp for 6 candidates"):
        A.wrong_picks([{**sp[0], "cand_lp": [0.0, -1.0]}] + sp[1:], items, lx, kr)
    with pytest.raises(ValueError, match="2 cand_lp for 6 candidates"):
        A.split_join([{**sp[0], "cand_lp": [0.0, -1.0]}] + sp[1:], kr, items)
    assert raised(A.wrong_picks, sp, items, lx, kr[1:]) == (
        "ValueError: split row ('K-EVAL-ID', 'R.i0', 0): the item has no k_eval row")
    p = [o for o in sp if o["fam"] == "P"][0]
    with pytest.raises(ValueError, match="a marker on a 1-token answer"):
        A.p_by_distance([{**sp[0], "marker": True}], items)
    with pytest.raises(ValueError, match="no marker on a 2-token answer"):
        A.p_by_distance([{k: v for k, v in p.items() if k != "marker"}], items)
    bad = {**items[0], "qs": [{"turn": items[0]["qs"][0]["turn"], "gold": V[5]}]}
    with pytest.raises(ValueError, match="other questions than the record's qs"):
        A.frames(kr[:1], [bad], lx)


def split_file(tmp_path, sp):
    p = tmp_path / "k_splits.jsonl"
    p.write_text("".join(json.dumps(o) + "\n" for o in sp))
    return str(p)


def test_split_reports_and_lines(tmp_path):
    items, sp, kr = world()
    lx = lex()
    r = R.split_reports(split_file(tmp_path, sp), kr, items, lx, WS, ISHA, "k1_fh_s201")
    assert r == {"join": A.split_join(sp, kr, items), "wrong_picks": A.wrong_picks(sp, items, lx, kr),
                 "frames": A.frames(kr, items, lx), "a_splits": A.a_splits(kr, items, lx),
                 "p_by_distance": A.p_by_distance(sp, items), "earlier": A.earlier(sp)}
    for bad, msg in ((sp[:3] + [{**sp[3], "weights_sha256": "v" * 64}] + sp[4:], "final checkpoint's weights"),
                     ([], "final checkpoint's weights"),
                     ([{**o, "item_sha256": "3" * 64} if o["set"] == S else o for o in sp], "K-EVAL-S were scored")):
        with pytest.raises(ValueError, match=msg):
            R.split_reports(split_file(tmp_path, bad), kr, items, lx, WS, ISHA, "k1_fh_s201")
    L = R.split_lines(json.loads(json.dumps({"k1_fh_s201": r})))
    assert L[0] == (f"splits k1_fh_s201: {len(items)} items, 21 question rows; 1 final split rows differ from "
                    "k_eval.jsonl in greedy, 2 in wrongness (reported, refuses nothing: R4)")
    assert ("wrong picks k1_fh_s201 final K-EVAL-ID R: n 8 wrong 7 (stale 3, entity 1, attribute 1, none 1, other 1; "
            "tied 1)") in L
    assert ("P marker by answer turn k1_fh_s201 K-EVAL-ID: turn 4 0.5000 (n 2, final 0), turn 6 0.0000 (n 1, final 0), "
            "turn 8 1.0000 (n 2, final 2)") in L
    assert ("A splits k1_fh_s201 K-EVAL-ID: A1H_context in LIK 0.5000 (n 2), out LIK 0.2500 (n 2); A_CNTJOIN cell LIK "
            "0.7500 (n 2), else LIK 0.0000 (n 2)") in L
    assert "frames k1_fh_s201 K-EVAL-ID U: matched LIK None GEN None (n 0), crossed LIK 1.0000 GEN 0.0000 (n 1)" in L
    assert ("earlier questions k1_fh_s201 K-EVAL-ID: P LIK 0.3333 CE_C 1.5000 (n 3), R LIK 0.0000 CE_C 2.0000 (n 1)"
            in L)


def test_split_reports_name_the_run(tmp_path):
    """A reader's refusal inside split_reports names the run (nine runs share one K1 line)."""
    items, sp, kr = world()
    lx = lex()
    for path, k in ((split_file(tmp_path, sp), kr + kr[:1]), (split_file(tmp_path, sp + sp[:1]), kr)):
        msg = raised(R.split_reports, path, k, items, lx, WS, ISHA, "k1_fl_s202")
        assert msg.startswith("ValueError: k1_fl_s202: ") and "twice" in msg, msg
    bare = [{k: v for k, v in r.items() if k != "turns"} for r in items]
    assert raised(R.split_reports, split_file(tmp_path, sp), kr, bare, lx, WS, ISHA, "k1_fl_s202") == (
        "ValueError: k1_fl_s202: KeyError 'turns'")
