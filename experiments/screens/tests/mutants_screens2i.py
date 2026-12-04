"""Mutants for SCREENS2.txt CHANGES AFTER CRITIQUE (ROUND 8) (2026-12-04): round 8's three mutants that survived every
batch 2 test file and change what a test can see (under round 8's names): the OWN BASE CHECK's bar on the seeds where
base2 also scored (its NOT CONFIRMED finding), the look-2 Holm label on a REJECT (its LOW-2) and a replay accepted as
a replay anchor (its LOW-3); and the entry's pins. Read by mutation_screens2.py after MUTANTS_SCREENS2H; each must make
its test file fail."""
SX = "experiments/screens/"
Z = SX + "analyze2.py"
RG = SX + "screens2_reg.py"
TI, TK, TL, T21 = "test_analyze2_io.py", "test_screens2_kit3.py", "test_screens2_look2.py", "test_screens2_s021.py"
S2T = "experiments/SCREENS2.txt"
MUTANTS_SCREENS2I = [
    # NOT CONFIRMED (round 7's MEDIUM-1 test): the bar is base2m8 against s005_base; a diverged base2 seed stays in it
    ("r8_ob_gate_on_both", Z, "    common = [s for s in mine if s in old]",
     "    common = [s for s in both if s in old]", T21),
    # LOW-2: the look-2 Holm label is a NOMINATE's only
    ("r8_holm_note_reject_too", Z, '                                               if r["verdict"] == "NOMINATE"}',
     '                                               if r["verdict"] in ("NOMINATE", "REJECT")}', TI),
    # LOW-3: a replay is never a replay anchor
    ("r8_load_rp_anchor", RG, "v not in {f\"{k[:-len('_s101')]}_s{s}\" for s in range(101, 106)}",
     "v.split(\"_rp\")[0] not in {f\"{k[:-len('_s101')]}_s{s}\" for s in range(101, 106)}", TL),
    # the entry (CHANGES AFTER CRITIQUE (ROUND 8)) and what test_screens2_kit3.py's test_round8_entry pins
    ("c8e_header_count", S2T, "0 HIGH, 0 MEDIUM, 4 LOW, 1 NOT CONFIRMED. This step",
     "0 HIGH, 0 MEDIUM, 3 LOW, 1 NOT CONFIRMED. This step", TK),
    ("c8e_nc_graded_low", S2T, "    NOT CONFIRMED test_a_diverged", "    LOW-5 test_a_diverged", TK),
    ("c8e_code_not_confirmed", S2T, "MEDIUM-1 (7)'s code CONFIRMED, its test NOT CONFIRMED.",
     "MEDIUM-1 (7)'s code NOT CONFIRMED, its test NOT CONFIRMED.", TK),
    ("c8e_low2_not_confirmed", S2T, "    LOW-2 (7)'s test CONFIRMED (",
     "    LOW-2 (7)'s test NOT CONFIRMED (", TK),
    ("c8e_anchor_not_confirmed", S2T, "The REPLAY ANCHOR, end to end, CONFIRMED:",
     "The REPLAY ANCHOR, end to end, NOT CONFIRMED:", TK),
    ("c8e_equivalent_counted", S2T, "them too and is EQUIVALENT: base2's",
     "them too and is a SURVIVOR: base2's", TK),
    ("c8e_p10_t", S2T, "t(CHAT) 5.66, a FLAG", "t(CHAT) 5.6, a FLAG", TK),
    ("c8e_nc_unfixed", S2T, "FIXED BY TEST: test_a_diverged_base_seed_in_the_own_base_check now asserts",
     "NOT CHANGED: test_a_diverged_base_seed_in_the_own_base_check now asserts", TK),
    ("c8e_low1_left", S2T, "CORRECTED HERE: the bar is base2m8", "LEFT AS IT IS: the bar is base2m8", TK),
    ("c8e_low2_unfixed", S2T, "FIXED BY TEST: test_a_look2_nominate", "NOT CHANGED: test_a_look2_nominate", TK),
    ("c8e_low3_unfixed", S2T, "FIXED BY TEST: test_replay_anchors_in_the_record",
     "NOT CHANGED: test_replay_anchors_in_the_record", TK),
    ("c8e_low4_fixed", S2T, "ANSWERED, NOT CHANGED: a disclosed limitation; the",
     "FIXED: a disclosed limitation; the", TK),
    ("c8e_low5_adopted", S2T, "NOT ADOPTED; decision 5 stands.", "ADOPTED; decision 5 falls.", TK),
    ("c8e_mc_low_changed", S2T, "at SIA x1.5): KEPT and DISCLOSED.", "at SIA x1.5): CHANGED.", TK),
    ("c8e_not_overrulable", S2T, "Max may overrule any of these before",
     "Max may not overrule any of these before", TK),
    ("c8e_s2_count", S2T, "mutation_screens2.py 319 of 319 killed", "mutation_screens2.py 318 of 318 killed", TK),
    ("c8e_list_count", S2T, "its list is now 319 (294 before)", "its list is now 318 (294 before)", TK),
    ("c8e_i_count", S2T, "tests/mutants_screens2i.py: 25 mutants", "tests/mutants_screens2i.py: 24 mutants", TK),
    ("c8e_test_renamed", S2T, "      test_the_own_base_bar_keeps_a_seed_where_only_base2_diverged is p10's case",
     "      test_the_own_base_bar_keeps_a_seed_when_base2_diverged is p10's case", TK),
    ("c8e_no_exec_claim", S2T, "(no executed file changed:", "(one executed file changed:", TK),
    ("c8e_openc_closed", S2T, "  OPEN (c): STILL OPEN. Round 8 CONFIRMED",
     "  OPEN (c): CLOSED. Round 8 CONFIRMED", TK),
    ("c8e_line_long", S2T, "OPEN (c)'s state; mutants_screens2i.py c8e_*.",
     "OPEN (c)'s state; mutants_screens2i.py c8e_*. (A pin.)", TK),
]
