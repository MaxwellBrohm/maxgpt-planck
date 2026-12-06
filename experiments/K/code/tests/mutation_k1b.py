"""Mutants for the K1 build's lane B (2026-12-04): WP2's name rows and WP9's split rows in probes.py (each in its own
file, never in --out), on mutation_k.py's runner (scratch copies of experiments/K/code, the named test files only,
KILLED = pytest exit 1, a target not occurring exactly once INVALID).
  python tests/mutation_k1b.py [--id NAME ...] [--list] [--baseline] [--why] [--log FILE]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mutation_k as MK  # noqa: E402

PR = "test_probes.py"
NAMES = "            names += nr\n"
SPL = "            spl += sr\n"
KPR = "res = PR.score(logits_fn(model, device), recs, vpool, batch)"
SPLIT_SET = 'return s in SPLIT_SETS or s.startswith("OOD-")'
NR_UPD = "            for o in nr:\n                o.update(item_sha256=isha, weights_sha256=wsha)\n"
SR_UPD = "            for o in sr:\n                o.update(item_sha256=isha, weights_sha256=wsha)\n"
M = [
    # WP2: name rows
    ("m2_name_prefix_long", "probes.py", "(names[k][:1], names[k][:2])", "(names[k][:1], names[k][:3])", [PR],
     "L is scored given F M L"),
    ("m2_name_no_dedupe", "probes.py", "    keys = list(names)\n",
     '    keys = [(r.get("set", ""), int(r["ent"])) for r in recs if r.get("kind") == "bio"]\n', [PR],
     "one name row per record, not per entity"),
    ("m2_name_m_for_l", "probes.py", '"ce_l": float(-pl[last])', '"ce_l": float(-pl[m])', [PR],
     "ce_l read at M's id"),
    ("m2_names_flag_ignored", "probes.py", NAMES, "            names += []\n", [PR],
     "main never writes the name rows"),
    ("m2_names_in_eval", "probes.py", NAMES, NAMES + "            rows += nr\n", [PR],
     "name rows appended to the --out rows"),
    ("m2_name_prefix_eot", "probes.py", "(names[k][:1], ", "([K.EOT] + names[k][:1], ", [PR],
     "an EOT before F in M's prompt"),
    ("m2_names_kdev", "probes.py", '[r for r in recs if r.get("set") in NAME_SETS]', "recs", [PR],
     "K-DEV's bio records get name rows"),
    ("m2_name_renorm", "probes.py", '"ce_m": float(-pm[m])',
     '"ce_m": float(-(pm[m] - torch.logsumexp(pm[torch.as_tensor(sorted({v[1] for v in names.values()}))], 0)))',
     [PR], "ce_m renormalized over the M tokens, not the full vocabulary"),
    ("m2_greedy_swapped", "probes.py", '"greedy_m": int(pm.argmax()), "greedy_l": int(pl.argmax())',
     '"greedy_m": int(pl.argmax()), "greedy_l": int(pm.argmax())', [PR], "greedy_m and greedy_l exchanged"),
    ("m2_short_ok", "probes.py", '        if len(r["ids"]) < 3:\n', "        if False:\n", [PR],
     "a bio prompt shorter than a name passes"),
    ("m2_two_names_ok", "probes.py", "        if names.setdefault(key, nm) != nm:\n",
     "        if names.setdefault(key, nm) is None:\n", [PR], "an entity with two names passes"),
    ("m2_same_out_ok", "probes.py", "    if len(set(outs)) != len(outs):\n", "    if False:\n", [PR],
     "--names-out or --splits-out equal to --out passes"),
    # lane B fix round 1: the verifier's survivors and the wider output guard
    ("v1_cap_dropped", "probes.py", 'NAME_SETS = ("FB-PROBE", "FB-PROBE-CAP")', 'NAME_SETS = ("FB-PROBE",)', [PR],
     "FB-PROBE-CAP's entities get no name rows"),
    ("v2_id_set_fixed", "probes.py", '"id": f"{s}.name.{e}"', '"id": f"FB-PROBE.name.{e}"', [PR],
     "every name row's id says FB-PROBE"),
    ("v3_names_sha_off", "probes.py", NR_UPD, NR_UPD.replace("item_sha256=isha", "item_sha256=None"), [PR],
     "name rows carry no item_sha256"),
    ("v11_names_weights_off", "probes.py", NR_UPD, NR_UPD.replace("weights_sha256=wsha", "weights_sha256=None"),
     [PR], "name rows carry no weights_sha256"),
    ("v4_splits_sha_off", "probes.py", SR_UPD, SR_UPD.replace("item_sha256=isha", "item_sha256=None"), [PR],
     "split rows carry no item_sha256"),
    ("v12_splits_weights_off", "probes.py", SR_UPD, SR_UPD.replace("weights_sha256=wsha", "weights_sha256=None"),
     [PR], "split rows carry no weights_sha256"),
    ("v9_ood_one_set", "probes.py", SPLIT_SET, 'return s in SPLIT_SETS or s == "OOD-ENTS"', [PR],
     "only one OOD column gets split rows"),
    ("f6_summary_out_ok", "probes.py", 'a.out + ".summary.json", a.names_out', "a.names_out", [PR],
     "--names-out or --splits-out equal to --out's summary passes"),
    ("f6_items_out_ok", "probes.py", "    if set(outs) & {os.path.abspath(x) for x in a.items}:\n",
     "    if False:\n", [PR], "an output file that is an --items file passes"),
    # lane B fix round 2
    ("v13_names_vs_splits_same_ok", "probes.py", "    if len(set(outs)) != len(outs):\n",
     "    if any(outs.count(x) > 1 for x in outs[:2]):\n", [PR], "--names-out equal to --splits-out passes"),
    ("v14_names_twice_ok", "probes.py", '("--names-out", names, ', '("--names-out", [], ', [PR],
     "a name row's (set, id) twice passes"),
    ("v15_splits_twice_ok", "probes.py", '("--splits-out", spl, ', '("--splits-out", [], ', [PR],
     "a split row's (set, id, qi) twice passes"),
    ("v16_split_key_id_only", "probes.py", '("set", "id", "qi")', '("id", "qi")', [PR],
     "split rows keyed without the set, so ids shared across sets are refused"),
    ("v17_split_key_no_qi", "probes.py", '("set", "id", "qi")', '("set", "id")', [PR],
     "split rows keyed without qi, so a record's earlier questions are refused"),
    ("v18_twice_writes_first", "probes.py", "            if k in seen:\n",
     "            if k in seen:\n                K.write_jsonl(a.out, rows)\n", [PR],
     "a refused key leaves an output file behind"),
    ("m2_names_in_kprobe", "kprobe.py", KPR, KPR + " + PR.name_rows(logits_fn(model, device), recs, batch)[:0]",
     [PR], "K-PROBE's reading computes name rows"),
    # WP9's scorer part: split rows
    ("m9_earlier_in_kprobe", "kprobe.py", KPR,
     KPR + " + PR.splits(logits_fn(model, device), recs, vpool, batch)[:0]", [PR],
     "K-PROBE's reading computes the earlier questions' rows"),
    ("m9_splits_in_eval", "probes.py", SPL, SPL + "            rows += sr\n", [PR],
     "split rows appended to the --out rows"),
    ("m9_splits_flag_ignored", "probes.py", SPL, "            spl += []\n", [PR], "main never writes the split rows"),
    ("m9_final_flag_off", "probes.py", '"final": i == len(r["qs"]) - 1', '"final": True', [PR],
     "every question's row marked final"),
    ("m9_own_turn_off", "probes.py", '    q = rec["qs"][i]\n', '    q = rec["qs"][-1]\n', [PR],
     "every question's prompt ends at the final question's turn"),
    ("m9_tie_full", "probes.py", '"lik": float(top[k]) / float(top.sum())', '"lik": float(top[k])', [PR],
     "a tie over the candidates gives full credit"),
    ("m9_cand_lp_renorm", "probes.py", '"cand_lp": [float(x) for x in cl]',
     '"cand_lp": [float(x) for x in cl - torch.logsumexp(cl, 0)]', [PR],
     "cand_lp renormalized over the candidates, not the full vocabulary"),
    ("m9_splits_kdev", "probes.py", SPLIT_SET, "return True", [PR], "K-DEV's skill records get split rows"),
    ("m9_ood_dropped", "probes.py", SPLIT_SET, "return s in SPLIT_SETS", [PR], "K-EVAL-OOD gets no split rows"),
    ("m9_gold_twice_ok", "probes.py", "            if len(hit) != 1:\n", "            if len(hit) == 0:\n", [PR],
     "a gold twice among the candidates passes"),
    # close-out (Amendment 1): B-2 and B-3, the round 3 verifier's mutants as it wrote them
    ("r3_earlier_gold_final", "probes.py", 'return (base + [ans[0]] if len(ans) == 2 else base), int(q["gold"])',
     'return (base + [ans[0]] if len(ans) == 2 else base), int(rec["qs"][-1]["gold"])', [PR],
     "earlier questions' lik and ce_c read at the final question's gold"),
    ("r3_earlier_greedy", "probes.py", '"greedy": int(lp[row].argmax())',
     '"greedy": int(lp[row].argmax()) if i == len(r["qs"]) - 1 else 0', [PR], "earlier questions' greedy wrong"),
    ("r3_earlier_lik_final", "probes.py", '"lik": float(top[k]) / float(top.sum())',
     '"lik": (float(top[k]) / float(top.sum())) if i == len(r["qs"]) - 1 else 1.0', [PR],
     "earlier questions' lik always 1"),
    ("r3_names_skip_f", "probes.py", '[int(x) for x in r["ids"][:3]]', '[int(x) for x in r["ids"][1:4]]', [PR],
     "the name read one token late"),
    # close-out B-1 (ruling R1): P split rows carry the persistence marker
    ("b1_marker_always_true", "probes.py", 'out[n]["marker"] = int(g[k]) == jobs[n][2][-1]',
     'out[n]["marker"] = True', [PR], "every split row's marker reads True"),
    ("b1_marker_post_prompt", "probes.py", "g = fn([jobs[n][2][:-1] for n in ns]).argmax(-1)",
     "g = fn([jobs[n][2] for n in ns]).argmax(-1)", [PR], "the marker read at the prompt after y"),
    ("b1_marker_final_copied", "probes.py", "g = fn([jobs[n][2][:-1] for n in ns]).argmax(-1)",
     "g = fn([question_prompt(jobs[n][0], -1)[0][:-1] for n in ns]).argmax(-1)", [PR],
     "every question's marker is the final question's"),
    ("b1_marker_every_row", "probes.py", ']["ids"]) == 2]', ']["ids"]) >= 1]', [PR],
     "a marker pass for every question, 1-token answers included"),
    ("b1_marker_key_one_token", "probes.py", '"final": i == len(r["qs"]) - 1, "lik"',
     '"final": i == len(r["qs"]) - 1, "marker": False, "lik"', [PR], "rows of 1-token answers carry a marker key"),
]


def main(argv=None) -> int:
    MK.M = M
    return MK.main(argv)


if __name__ == "__main__":
    sys.exit(main())
