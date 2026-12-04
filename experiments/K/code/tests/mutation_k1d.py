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
]


def main(argv=None) -> int:
    MK.M = M
    return MK.main(argv)


if __name__ == "__main__":
    sys.exit(main())
