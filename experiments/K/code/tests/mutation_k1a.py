"""Mutants for the K1 build's lane A (WP1, 2026-12-04): FB-PROBE-CAP, K0-cap's extra-entity probe set
(evalsets.cap_extra and its lines in gen.write_evals), on mutation_k.py's runner (scratch copies of experiments/K/code,
the named test files only, KILLED = pytest exit 1, a target not occurring exactly once INVALID).
  python tests/mutation_k1a.py [--id NAME ...] [--list] [--baseline] [--why] [--log FILE]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mutation_k as MK  # noqa: E402

FC, GE = "test_fbcap.py", "test_gen.py"
AVAIL = ("    assert qt.sum() >= CAP_SAMPLE[0] and (~qt).sum() >= CAP_SAMPLE[1], "
         '"too few extra entities of one QA status"\n')
DRAW = ("    ct = r.permutation(ids[qt])[:CAP_SAMPLE[0]]\n"
        "    ch = r.permutation(ids[~qt])[:CAP_SAMPLE[1]]\n")
BODY = ("    ids = np.arange(K.N_HIGH, K.N_CAP)\n"
        "    qt = world.qa_train[K.N_HIGH:K.N_CAP]\n"
        + AVAIL + DRAW +
        '    out = {"ct": ct.tolist(), "ch": ch.tolist()}\n'
        '    for key, n in zip(("ct", "ch"), CAP_SAMPLE):\n'
        "        assert len(out[key]) == n and all(K.N_HIGH <= e < K.N_CAP for e in out[key]), key\n")
NPLAN = ('        return self.n_cap if self.arm == "CAP" else self.n_high\n\n'
         "    @property\n"
         "    def n_fb(self) -> int:\n"
         '        return {"F0": 0, "FL": self.n_low, "FH": self.n_high, "CAP": self.n_cap}[self.arm]\n')
M = [
    # the spec's WP1 list
    ("m1_cap_stream_1", "evalsets.py", '[K.W, K.SEEDS["eval"], 7]', '[K.W, K.SEEDS["eval"], 1]', [FC],
     "the extra entities drawn on allocate()'s sub-stream"),
    ("m1_cap_unstratified", "evalsets.py", "ids[qt]", "ids", [FC], "the QA-train half drawn from the whole block"),
    ("m1_cap_from_high", "evalsets.py", "ids = np.arange(K.N_HIGH, K.N_CAP)", "ids = np.arange(0, K.N_CAP - K.N_HIGH)",
     [FC], "the extra set drawn from FB_high's ids (the same length)"),
    ("m1_cap_one_order", "gen.py", 'block="cap_qa")', 'block="cap_qa", orders=1)', [FC],
     "one BIO order for the QA-train block"),
    ("m1_cap_blocks_swapped", "gen.py", 'block="cap_qa"', 'block="cap_held"', [FC],
     "the QA-train block labelled held"),
    ("m1_cap_csize", "gen.py", '"FB-PROBE-CAP", csize=cs,\n                                          block="cap_qa"',
     '"FB-PROBE-CAP", csize=8,\n                                          block="cap_qa"', [FC],
     "8 candidates, not FB-PROBE's size"),
    ("m1_cap_shared_alloc", "gen.py", "ex = E.cap_extra(w)", 'ex = {"ct": fb["lt"], "ch": fb["lh"]}', [FC],
     "FB-PROBE's FB_low entities reused"),
    ("m1_allocate_touched", "evalsets.py", '[K.W, K.SEEDS["eval"], 1]', '[K.W, K.SEEDS["eval"], 7]', [FC],
     "allocate()'s stream moved: every existing file moves"),
    ("m1_cap_order_swapped", "evalsets.py", DRAW, DRAW.split("\n")[1] + "\n" + DRAW.split("\n")[0] + "\n", [FC],
     "QA-held drawn before QA-train"),
    ("m1_cap_seed_probe", "gen.py", 'ex["ct"][:n(2048)], K.SEEDS["eval"]', 'ex["ct"][:n(2048)], K.SEEDS["probe"]',
     [FC], "the QA-train block's prompts on K-PROBE's draw seed"),
    ("m1_cap_assert_off", "evalsets.py",
     AVAIL, "", [FC], "no refusal when the extra block is short of one QA status"),
    # lane A's own: claims of T1, T2, T5 and T6 the list above leaves unbroken
    ("m1_cap_from_high_unguarded", "evalsets.py", BODY,
     BODY.replace("np.arange(K.N_HIGH, K.N_CAP)", "np.arange(0, K.N_CAP - K.N_HIGH)").replace(
         " and all(K.N_HIGH <= e < K.N_CAP for e in out[key])", ""), [FC],
     "m1_cap_from_high with cap_extra's range refusal off too: T2's own range and disjointness rule"),
    ("m1_t1_no_cap_set", "gen.py", '    sets["fb_probe_cap"] = (', "    _unused = (", [GE],
     "gen.py evals writes no FB-PROBE-CAP file"),
    ("m1_t5_gold_first", "evalsets.py", "    return [c[j] for j in r.permutation(size)]", "    return c", [FC],
     "gold always the first candidate"),
    ("m1_t5_copy", "evalsets.py", "(int(world.attrs[x]), int(world.values[e, x]))", "(int(world.attrs[x]), gold)",
     [FC], "every other pair in a BIO prompt states the gold value"),
    ("m1_t5_gold_in_prompt", "evalsets.py", '"ids": ids + [int(world.attrs[j])]})',
     '"ids": ids + [gold, int(world.attrs[j])]})', [FC], "the gold value written just before the asked attribute"),
    ("m1_t3_qa_no_attr", "evalsets.py", '"turns": [{"role": "user", "ids": nm + [int(world.attrs[j]), K.Q]}]',
     '"turns": [{"role": "user", "ids": nm + [K.Q]}]', [FC], "the QA prompt without the asked attribute"),
    ("m1_t3_pair_attr_shifted", "evalsets.py", "(int(world.attrs[x]), int(world.values[e, x]))",
     "(int(world.attrs[(x + 1) % K.N_ATTR]), int(world.values[e, x]))", [FC],
     "each other pair names the wrong attribute for its value"),
    ("m1_t6_cap_cut_at_high", "world.py", '"FH": self.n_high, "CAP": self.n_cap}',
     '"FH": self.n_high, "CAP": self.n_high}', [FC],
     "K0-cap's stream cut at FB_high: the extra entities never trained"),
    ("m1_t6_fh_takes_cap", "world.py", NPLAN,
     NPLAN.replace('if self.arm == "CAP"', 'if self.arm in ("CAP", "FH")').replace('"FH": self.n_high',
                                                                                   '"FH": self.n_cap'),
     [FC], "FH's plan and keep reach N_CAP: extra entities in a K1 arm's stream"),
    # close-out A-1 to A-4 (Amendment 1): the stage 1 verifiers' survivors and the claims they found unasserted
    ("k1c_cap_held_1024", "evalsets.py", "CAP_SAMPLE = (2048, 2048)", "CAP_SAMPLE = (2048, 1024)", [FC],
     "A-1: 1,024 QA-held extra entities at full size, the small file unchanged (T7's QA-held case also kills it)"),
    ("k1c_cap_held_past_32", "evalsets.py", "    ch = r.permutation(ids[~qt])[:CAP_SAMPLE[1]]\n",
     "    ch = r.permutation(ids[~qt])[:CAP_SAMPLE[1]]\n    ch[32:] = np.sort(ch[32:])\n", [FC],
     "A-1: the held list moves past the small file's 32 ids: only the full-size file changes"),
    ("k1c_held_refusal_off", "evalsets.py", "qt.sum() >= CAP_SAMPLE[0] and (~qt).sum() >= CAP_SAMPLE[1]",
     "qt.sum() >= CAP_SAMPLE[0]", [FC], "A-2: no availability refusal for a short QA-held side"),
    ("k1c_held_refusal_and_len_off", "evalsets.py", BODY,
     BODY.replace(" and (~qt).sum() >= CAP_SAMPLE[1]", "").replace("len(out[key]) == n and ", ""), [FC],
     "A-2: a short QA-held side returns fewer held ids with no refusal at all"),
    ("k1c_extra_names_high", "world.py", '    values = pools["V"][K.rng("fb_values")',
     '    names[K.N_HIGH:] = names[:K.N_CAP - K.N_HIGH]\n    values = pools["V"][K.rng("fb_values")', [FC],
     "A-3, shortcut rule (d): every extra entity carries an FB_high name"),
    ("k1c_cap_qa_takes_held", "world.py", "qents = np.flatnonzero(world.qa_train[:n])",
     "qents = np.flatnonzero(np.r_[world.qa_train[:c.n_high], ~world.qa_train[c.n_high:n]])", [FC],
     "A-4: K0-cap's QA plan holds the QA-held extra entities instead of the QA-train ones (same count)"),
]


def main(argv=None) -> int:
    MK.M = M
    return MK.main(argv)


if __name__ == "__main__":
    sys.exit(main())
