"""Mutants for SCREENS2.txt CHANGES AFTER CRITIQUE (ROUND 9) (2026-12-04): round 9's one mutant that survived every
batch 2 test file (under round 9's name: B7's look-2 label on a look-2 INCONCLUSIVE, its LOW-2), this step's mutant of
the OWN BASE CHECK's bar at a base2m8 GAP (round 9's LOW-1) and the entry's pins. Read by mutation_screens2.py after
MUTANTS_SCREENS2I; each must make its test file fail."""
SX = "experiments/screens/"
Z = SX + "analyze2.py"
TI, TK, T21 = "test_analyze2_io.py", "test_screens2_kit3.py", "test_screens2_s021.py"
S2T = "experiments/SCREENS2.txt"
MUTANTS_SCREENS2J = [
    # LOW-2: the look-2 Holm label is a NOMINATE's only (not an INCONCLUSIVE's)
    ("r9_holm_note_not_tie_reject", Z, '                                               if r["verdict"] == "NOMINATE"}',
     '                                               if r["verdict"] not in ("TIE", "REJECT")}', TI),
    # LOW-1: a base2m8 seed that is a GAP leaves the OWN BASE CHECK's bar (not read at s005_base's value)
    ("c9_ob_gap_filled", Z,
     "    gate = A2.replay_gate({s: mine[s] for s in common}, {s: old[s] for s in common}, replay)",
     "    gate = A2.replay_gate({s: mine.get(s, old[s]) for s in old}, {s: old[s] for s in old}, replay)", T21),
    # the entry (CHANGES AFTER CRITIQUE (ROUND 9)) and what test_screens2_kit3.py's test_round9_entry pins
    ("c9e_header_count", S2T, "MEDIUM, 2 LOW, 0 NOT CONFIRMED. This step", "MEDIUM, 1 LOW, 0 NOT CONFIRMED. This step", TK),
    ("c9e_not_clean", S2T, "Its verdict, CLEAN: 0 HIGH", "Its verdict, NOT CLEAN: 0 HIGH", TK),
    ("c9e_low_graded_medium", S2T, "    LOW-2 r9_holm_note_not_tie_reject (B7's",
     "    MEDIUM-2 r9_holm_note_not_tie_reject (B7's", TK),
    ("c9e_nc8_not", S2T, "NOT CONFIRMED (8)'s tests CONFIRMED.", "NOT CONFIRMED (8)'s tests NOT CONFIRMED.", TK),
    ("c9e_low2_8_not", S2T, "    LOW-2 (8)'s test CONFIRMED:", "    LOW-2 (8)'s test NOT CONFIRMED:", TK),
    ("c9e_low3_8_not", S2T, "    LOW-3 (8)'s test CONFIRMED:", "    LOW-3 (8)'s test NOT CONFIRMED:", TK),
    ("c9e_low1_8_not", S2T, "LOW-1 (8)'s correction CONFIRMED as true", "LOW-1 (8)'s correction NOT CONFIRMED as true",
     TK),
    ("c9e_low4_8_not", S2T, "a disclosed limitation, CONFIRMED as disclosed",
     "a disclosed limitation, NOT CONFIRMED as disclosed", TK),
    ("c9e_anchor_not", S2T, "(its code unchanged since a55cc6a) CONFIRMED again",
     "(its code unchanged since a55cc6a) NOT CONFIRMED again", TK),
    ("c9e_entry8_not", S2T, "The round 8 entry CONFIRMED (round 9's checks)",
     "The round 8 entry NOT CONFIRMED (round 9's checks)", TK),
    ("c9e_p_ob_t", S2T, "the bar (t(CHAT) 5.657, a FLAG)", "the bar (t(CHAT) 5.6, a FLAG)", TK),
    ("c9e_low1_left", S2T, "CORRECTED HERE: the OWN BASE CHECK's bar is base2m8",
     "LEFT AS IT IS: the OWN BASE CHECK's bar is base2m8", TK),
    ("c9e_gap_case_renamed", S2T, "gains the case base2m8_gap", "gains the case base2m8_gp", TK),
    ("c9e_low2_unfixed", S2T, "FIXED BY A TEST: test_a_look2_nominate_is_labelled_while_holm_waits builds",
     "NOT CHANGED: test_a_look2_nominate_is_labelled_while_holm_waits builds", TK),
    ("c9e_gf_undisclosed", S2T, "disclosed, as it changes only that report", "as it changes only that report", TK),
    ("c9e_low5_adopted", S2T, "is NOT ADOPTED, so decision 5 stands.", "is ADOPTED, so decision 5 falls.", TK),
    ("c9e_figures", S2T, "against 0.7605 and 0.4396 at a prose cost", "against 0.7605 and 0.4369 at a prose cost", TK),
    ("c9e_mc_low_changed", S2T, "is KEPT, DISCLOSED: the registered", "is CHANGED: the registered", TK),
    ("c9e_not_overrulable", S2T, "Max may overrule each of them", "Max may not overrule each of them", TK),
    ("c9e_s2_count", S2T, "mutation_screens2.py 346 of 346 killed", "mutation_screens2.py 345 of 345 killed", TK),
    ("c9e_list_count", S2T, "its list is now 346 (319 before)", "its list is now 345 (319 before)", TK),
    ("c9e_j_count", S2T, "tests/mutants_screens2j.py: 27 mutants", "tests/mutants_screens2j.py: 26 mutants", TK),
    ("c9e_exec_changed", S2T, "(no file that the analyzer or the gate executes changed:",
     "(one file that the analyzer or the gate executes changed:", TK),
    ("c9e_openc_open", S2T, "  OPEN (c): CLOSED. Round 9 is an independent round",
     "  OPEN (c): STILL OPEN. Round 9 is an independent round", TK),
    ("c9e_line_long", S2T, "OPEN (c)'s state; mutants_screens2j.py c9e_*.",
     "OPEN (c)'s state; mutants_screens2j.py c9e_*. (A pin.)", TK),
]
