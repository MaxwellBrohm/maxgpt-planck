"""Mutants for the K1 build's lane D (2026-12-04): WP8, S-1's OOD printing (analyze_k.ood_beside, E32 (c)), on
mutation_k.py's runner (scratch copies of experiments/K/code, the named test files only, KILLED = pytest exit 1, a
target not occurring exactly once INVALID).
  python tests/mutation_k1d.py [--id NAME ...] [--list] [--baseline] [--why] [--log FILE]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mutation_k as MK  # noqa: E402

AN = "test_analyze_k.py"
M = [
    ("m8_marks_in", "analyze_k.py", "rule = max([o for o in barred if o not in C.MARKS],", "rule = max(barred,", [AN],
     "F's skill marks compete for the printed rule"),
    ("m8_min", "analyze_k.py", "rule = max([o for o in barred if o not in C.MARKS],",
     "rule = min([o for o in barred if o not in C.MARKS],", [AN], "the smallest barred rule printed"),
    ("m8_fam_any", "analyze_k.py", "barred = [o for o, (fs, _) in O.TH.items() if fam in fs and o in tab]",
     "barred = [o for o, (fs, _) in O.TH.items() if o in tab]", [AN], "rules barred on any family printed"),
    ("m8_sha_unchecked", "analyze_k.py", "    if not sha_ok or have != rows_sha:\n", "    if False:\n", [AN],
     "check.json of other OOD files read"),
    ("m8_mark_dropped", "analyze_k.py",
     "mark = max([o for o in barred if o in C.MARKS], key=lambda o: tab[o], default=None)", "mark = None", [AN],
     "the mark is never printed"),
    ("m8_mark_min", "analyze_k.py", "mark = max([o for o in barred if o in C.MARKS],",
     "mark = min([o for o in barred if o in C.MARKS],", [AN], "the smallest mark printed"),
    ("m8_lik_all", "analyze_k.py", '{"lik": f.get("lik"),',
     '{"lik": summary.get("sets", {}).get(sn, {}).get("all", {}).get("lik"),', [AN],
     "the column's LIK over every family printed for each family"),
    ("m8_rule_by_name", "analyze_k.py", "rule = max([o for o in barred if o not in C.MARKS], key=lambda o: tab[o],",
     "rule = max([o for o in barred if o not in C.MARKS], key=lambda o: o,", [AN],
     "the rule picked by name, its reading ignored"),
    ("m8_mark_takes_rules", "analyze_k.py", "mark = max([o for o in barred if o in C.MARKS],",
     'mark = max([o for o in barred if o in C.MARKS or fam == "F"],', [AN], "F's mark drawn from cheap rules too"),
    ("m8_rows_sha_none_ok", "analyze_k.py", "    if not sha_ok or have != rows_sha:\n", "    if have != rows_sha:\n",
     [AN], "a missing rows sha matches a check.json without one"),
    ("m8_no_table_ok", "analyze_k.py", "            if f.get(\"n\", 0) and fam not in oracles:\n",
     "            if False:\n", [AN], "rows read beside a missing table as no barred rule"),
    ("m8_count_unchecked", "analyze_k.py",
     "            if fam in oracles and oracles[fam].get(\"n\") != f.get(\"n\", 0):\n", "            if False:\n", [AN],
     "rows dropped or added on the same file printed as a table"),
    ("m8_count_lt", "analyze_k.py", "oracles[fam].get(\"n\") != f.get(\"n\", 0)",
     "oracles[fam].get(\"n\") < f.get(\"n\", 0)", [AN], "dropped rows printed, only added rows refused"),
    ("m8_count_gt", "analyze_k.py", "oracles[fam].get(\"n\") != f.get(\"n\", 0)",
     "oracles[fam].get(\"n\") > f.get(\"n\", 0)", [AN], "added rows printed, only dropped rows refused"),
    ("m8_tie_last", "analyze_k.py", "barred = [o for o, (fs, _) in O.TH.items() if",
     "barred = [o for o, (fs, _) in reversed(list(O.TH.items())) if", [AN], "a tie names the last rule in TH order"),
    ("m8_len_any", "analyze_k.py", "len(rows_sha) == 64", "len(rows_sha) > 0", [AN],
     "a rows sha of any length read"),
    ("m8_extra_col_ok", "analyze_k.py", "extra += [sn] if col not in Sk.OOD else",
     "extra += [] if col not in Sk.OOD else", [AN], "rows of an OOD column not in skill.OOD dropped silently"),
    ("m8_extra_fam_ok", "analyze_k.py", "if fam not in Sk.OOD_FAMS[col]]", "if False]", [AN],
     "rows of a family not in the column's OOD_FAMS dropped silently"),
    ("m8_reading_unchecked", "analyze_k.py", "            if bad:\n", "            if False:\n", [AN],
     "a reading that is not a number printed"),
    ("m8_bool_reading_ok", "analyze_k.py", "isinstance(tab[o], bool) or not", "not", [AN],
     "a true/false reading printed as a number"),
    # close-out (Amendment 1, D-1 to D-5), from the round 3 rule verifier's survivors
    ("d1_mark_tie_last", "analyze_k.py",
     "mark = max([o for o in barred if o in C.MARKS], key=lambda o: tab[o], default=None)",
     "mark = (sorted([o for o in barred if o in C.MARKS], key=lambda o: tab[o]) or [None])[-1]", [AN],
     "a mark tie names the last mark in TH order"),
    ("d2_mark_reading_unchecked", "analyze_k.py",
     "bad = [o for o in barred if isinstance(tab[o], bool) or not isinstance(tab[o], (int, float))]",
     "bad = [o for o in barred if o not in C.MARKS and (isinstance(tab[o], bool) or not isinstance(tab[o], "
     "(int, float)))]", [AN], "a mark reading that is not a number printed"),
    ("d2_mark_bool_ok", "analyze_k.py", "bad = [o for o in barred if isinstance",
     "bad = [o for o in barred if o not in C.MARKS and isinstance", [AN],
     "a true/false mark reading printed (the verifier's v13: and binds before or)"),
    ("d3_short_sha", "analyze_k.py", "len(rows_sha) == 64", "len(rows_sha) <= 64", [AN],
     "a rows sha shorter than 64 characters read"),
    ("d4_lik_zero", "analyze_k.py", '{"lik": f.get("lik"),', '{"lik": f.get("lik", 0.0),', [AN],
     "a family with no rows prints LIK 0.0"),
    ("d5_int_refused", "analyze_k.py", "isinstance(tab[o], (int, float))", "isinstance(tab[o], float)", [AN],
     "an int reading refused"),
    ("d5_none_sha_typeerror", "analyze_k.py", "sha_ok = isinstance(rows_sha, str) and ", "sha_ok = ", [AN],
     "a None rows sha raises TypeError, not the refusal"),
]


def main(argv=None) -> int:
    MK.M = M
    return MK.main(argv)


if __name__ == "__main__":
    sys.exit(main())
