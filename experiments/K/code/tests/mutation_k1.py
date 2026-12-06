"""Mutants for the K1 build's stage 2 (WP4 onwards, 2026-12-06) on mutation_k.py's runner (scratch copies of
experiments/K/code, the named test files only, KILLED = pytest exit 1, a target not occurring exactly once INVALID).
WP4: kfacts.py, the spec's 13 (m4_*) and the rulings' (R4 join keys, R7 the final's step, R8 the paired SE, R9 the
histogram rule), plus each refusal's own.
  python tests/mutation_k1.py [--id NAME ...] [--list] [--baseline] [--why] [--log FILE]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mutation_k as MK  # noqa: E402

KF = "test_kfacts.py"
WINDOW = "    bad = [s for s in steps if not LATE_FLOOR < s <= FINAL_STEP]\n"
M = [
    # WP4, the spec's list
    ("m4_pooled", "kfacts.py", '    total = sum(out[h]["bits"] for h in strata)\n',
     "    total = n_all * K.N_ATTR * (vbits - pce)\n", [KF], "the stratum sum replaced by the pooled estimator"),
    ("m4_one_order", "kfacts.py", "[sum(per[k]) / 2 for k in keys]", "[per[k][0] for k in keys]", [KF],
     "the first BIO row only"),
    ("m4_qa_in_bits", "kfacts.py",
     '        if o.get("fam") == "qa":\n            raise ValueError(f"{run}: a qa row passed to value_bits '
     '({o[\'id\']})")\n', "", [KF], "qa rows kept in value_bits"),
    ("m4_log2_ln", "kfacts.py", 'x = (float(o["ce_m"]) + float(o["ce_l"])) / math.log(2)',
     'x = (float(o["ce_m"]) + float(o["ce_l"]))', [KF], "name CE left in nats"),
    ("m4_name_pool3", "kfacts.py", "math.log2(pool[0] * pool[1])", "math.log2(112 ** 3)", [KF],
     "the name term's pool 112 ** 3"),
    ("m4_pad_counted", "kfacts.py", "        h[pad] = False\n", "        pass\n", [KF], "PAD counted as a row"),
    ("m4_role_ids_off", "kfacts.py", "ids, _ = tmpl.render(json.loads(line))",
     'ids = np.array([x for t in json.loads(line)["turns"] for x in t["ids"]])', [KF],
     "chat records counted without role and end ids"),
    ("m4_drawn_off_by_one", "kfacts.py", "(slot < docs)", "(slot <= docs)", [KF],
     "the bio slot at the drawn index counted as drawn"),
    ("m4_plan_sha_ignored", "kfacts.py", '    if sha != man["plan_sha256"]:\n', "    if False:\n", [KF],
     "a plan whose sha256 is not the manifest's read"),
    ("m4_late_window_off", "kfacts.py", WINDOW, "    bad = []\n", [KF], "late steps outside (7191, 7630] accepted"),
    ("m4_late_offgrid_refused", "kfacts.py", WINDOW,
     "    bad = [s for s in steps if not LATE_FLOOR < s <= FINAL_STEP or s not in GRID]\n", [KF],
     "an off-grid late pair refused"),
    ("m4_latent_key", "kfacts.py", "        x = float(o[key])\n", '        x = float(o["ce_full"])\n', [KF],
     "key ignored: ce_full always read"),
    ("m4_row_guard_off", "kfacts.py", '    if o.get("fam") == "name" or "qi" in o:\n', "    if False:\n", [KF],
     "name and split rows read from a k_eval file"),
    # WP4, the rulings
    ("m4_late_final_refused", "kfacts.py", "LATE_FLOOR < s <= FINAL_STEP]", "LATE_FLOOR < s < FINAL_STEP]", [KF],
     "R7: a late checkpoint at the final's step refused"),
    ("m4_late_final_unlabelled", "kfacts.py", '"final_label": FINAL_WEIGHTS if FINAL_STEP in steps else None}',
     '"final_label": None}', [KF], "R7: a late checkpoint at the final's step not labelled"),
    ("m4_hist_all_cap", "kfacts.py", "    vals = world.values[:n]\n", "    vals = world.values\n", [KF],
     "R9: value frequencies over all N_CAP entities, not the arm's"),
    ("m4_hist_stratum", "kfacts.py", "        ref = vals\n", "        ref = world.values[lo:hi]\n", [KF],
     "R9: value frequencies over stratum h alone"),
    ("m4_paired_indep", "kfacts.py", '"se": float(d.std(ddof=1) / math.sqrt(len(d)))',
     '"se": float(math.sqrt((np.var(xa, ddof=1) + np.var(xb, ddof=1)) / len(d)))', [KF],
     "R8: the independence SE where the strata are paired"),
    ("m4_join_pos_global", "kfacts.py", 'p = n.setdefault(r.get("ent"), len(n))', "p = len(idx)", [KF],
     "R8: the pairing position counted over the whole file, not within the block"),
    ("m4_join_row_twice_ok", "kfacts.py",
     '        if key in seen:\n            raise ValueError(f"{run}: row {key} twice")\n', "", [KF],
     "R4: a row key twice accepted"),
    ("m4_join_item_twice_ok", "kfacts.py",
     '        if key in idx:\n            raise ValueError(f"item {key} twice")\n', "", [KF],
     "R4: an item key twice accepted"),
    ("m4_join_item_unmatched_ok", "kfacts.py", "    if len(seen) != len(idx):\n", "    if False:\n", [KF],
     "an item without a row accepted"),
    ("m4_name_twice_ok", "kfacts.py",
     '        if k in seen:\n            raise ValueError(f"{run}: name row {k} twice")\n', "", [KF],
     "R4: a name row key twice accepted"),
    # WP4, each refusal and function's own
    ("m4_log2_ln_value", "kfacts.py", "for k in keys])) / math.log(2)", "for k in keys]))", [KF],
     "value CE left in nats"),
    ("m4_bio_two_rows_unchecked", "kfacts.py", "        if len(v) != 2:\n", "        if False:\n", [KF],
     "a BIO key with one order read"),
    ("m4_sample_count_unchecked", "kfacts.py",
     "            if len(ents) != n // len(blocks) or nk != len(ents) * K.N_ATTR:\n", "            if False:\n", [KF],
     "a stratum short of its 2,048 + 2,048 entities read"),
    ("m4_stratum_range_unchecked", "kfacts.py", '        if not lo <= int(o["ent"]) < hi:\n', "        if False:\n",
     [KF], "a sample entity outside its stratum read"),
    ("m4_nonfinite_ok", "kfacts.py",
     '        if not math.isfinite(x):\n            raise ValueError(f"{run}: {key} of {o[\'id\']} is not finite '
     '({x})")\n', "", [KF], "a non-finite CE read"),
    ("m4_name_count_unchecked", "kfacts.py", "        if len(per[h]) != SAMPLE[h][2]:\n", "        if False:\n", [KF],
     "a stratum short of its 4,096 name rows read"),
    ("m4_acc_qa_swapped", "kfacts.py", 'g = "qa_train" if bool(world.qa_train[int(o["ent"])]) else "qa_held"',
     'g = "qa_held" if bool(world.qa_train[int(o["ent"])]) else "qa_train"', [KF], "QA_acc train and held swapped"),
    ("m4_item_sha_unchecked", "kfacts.py", '        if sha != man[f]["sha256"]:\n', "        if False:\n", [KF],
     "an item_sha256 that is not the manifest's accepted"),
    ("m4_item_two_shas_ok", "kfacts.py",
     '        if len(v) != 1:\n            raise ValueError(f"{run}: rows of {s} carry {len(v)} item_sha256 '
     'values")\n', "", [KF], "rows of one set on two item files accepted"),
    ("m4_k_start_unchecked", "kfacts.py", "    if not (os.path.isfile(p) and os.path.getsize(p) > 0):\n",
     "    if False:\n", [KF], "a run without k_start.jsonl read"),
    ("m4_drawn_past_end_ok", "kfacts.py", '    if docs > len(pl["bio"]) or qrec > len(pl["qa_ent"]):\n',
     "    if False:\n", [KF], "a draw past the written end read"),
    ("m4_drawn_qa_ignored", "kfacts.py", "(b < c.e_bio) | (qt & (q < c.e_qa * K.N_ATTR))", "(b < c.e_bio)", [KF],
     "QA exposures short of E_QA x 6 not a deviation"),
    ("m4_region_gt", "kfacts.py", ">= region_end_tokens:", "> region_end_tokens:", [KF],
     "the region's end read one log record late"),
    ("m4_past_region_no_final", "kfacts.py", "sorted(set(steps) | {FINAL_STEP})", "sorted(set(steps))", [KF],
     "the final's steps past the region left out"),
    ("m4_tail_unnormalized", "kfacts.py", 'if s["name"].startswith("fact_")) / tot', 'if s["name"].startswith("fact_"))',
     [KF], "the tail share not normalized by the mix's sum"),
]


def main(argv=None) -> int:
    MK.M = M
    return MK.main(argv)


if __name__ == "__main__":
    sys.exit(main())
