"""Mutants for SCREENS2.txt CHANGES AFTER CRITIQUE (ROUND 7) (2026-12-04): the MEDIUM-1 fix (a diverged base2 or base2m8
seed in the OWN BASE CHECK's report), round 7's two mutants of round 6's LOW-4 label that survived every batch 2 test
file (under round 7's names), LOW-3's diverged replay, and the entry's pins. Read by mutation_screens2.py after
MUTANTS_SCREENS2G; each must make its test file fail."""
SX = "experiments/screens/"
Z = SX + "analyze2.py"
TI, TK, T21 = "test_analyze2_io.py", "test_screens2_kit3.py", "test_screens2_s021.py"
S2T = "experiments/SCREENS2.txt"
BOTH = '    both = [s for s in mine if s in b2 and not mine[s].get("diverged") and not b2[s].get("diverged")]'
MUTANTS_SCREENS2H = [
    # MEDIUM-1: one diverged base2 or base2m8 seed crashed look 1
    ("c7_ownbase_diverged_kept", Z, BOTH, "    both = [s for s in mine if s in b2]", T21),
    ("c7_ownbase_base2_diverged_kept", Z, BOTH, '    both = [s for s in mine if s in b2 and not mine[s].get("diverged")]',
     T21),
    ("c7_ownbase_mine_diverged_kept", Z, BOTH, '    both = [s for s in mine if s in b2 and not b2[s].get("diverged")]',
     T21),
    # LOW-2: round 7's survivors of round 6's LOW-4 label, under round 7's names
    ("r7_holm_note_every_contrast", Z, '                                               if r["verdict"] == "NOMINATE"}',
     '                                               if r["verdict"] != "REJECT"}', TI),
    ("r7_holm_note_text", Z, '"holds under Holm only if every other contrast is rejected first (B7)")', '"holds (B7)")', TI),
    # LOW-3: a DIVERGED+GAP replay is a diverged replay (a FLAG), not a GAP replay (listed only)
    ("c7_divgap_replay_is_gap", Z, '    if os.path.exists(os.path.join(runs, name, "DIVERGED")):\n        return False\n',
     '    if os.path.exists(os.path.join(runs, name, "DIVERGED")):\n        return "_rp" in name\n', TI),
    # the entry (CHANGES AFTER CRITIQUE (ROUND 7)) and what test_screens2_kit3.py's test_round7_entry pins
    ("c7e_header_count", S2T, "0 HIGH, 1 MEDIUM, 4 LOW, 0 NOT CONFIRMED. This step",
     "0 HIGH, 1 MEDIUM, 3 LOW, 0 NOT CONFIRMED. This step", TK),
    ("c7e_anchor_not_confirmed", S2T, '    REPLAY ANCHOR in analyze2 (anchor(), "replay_anchors", replays_ok) CONFIRMED.',
     '    REPLAY ANCHOR in analyze2 (anchor(), "replay_anchors", replays_ok) NOT CONFIRMED.', TK),
    ("c7e_gate_not_confirmed", S2T, "    The queue's look-2 gate CONFIRMED:", "    The queue's look-2 gate NOT CONFIRMED:", TK),
    ("c7e_equivalent_counted", S2T, "survives every batch 2 file and is EQUIVALENT:",
     "survives every batch 2 file and is a SURVIVOR:", TK),
    ("c7e_medium_low", S2T, "    MEDIUM-1 One diverged base2", "    LOW-5 One diverged base2", TK),
    ("c7e_medium_open", S2T, "were seen. FIXED: the report", "were seen. NOT CHANGED: the report", TK),
    ("c7e_low1_fixed", S2T, "never misreads. ANSWERED, NOT", "never misreads. FIXED, NOT", TK),
    ("c7e_low2_unfixed", S2T, "files. FIXED: test_a_look2_nominate", "files. NOT CHANGED: test_a_look2_nominate", TK),
    ("c7e_low3_left", S2T, "CORRECTED HERE: that is the registered reading", "LEFT AS IT IS: that is the registered reading",
     TK),
    ("c7e_low4_fixed", S2T, "ANSWERED, NOT CHANGED: correct as coded", "FIXED: correct as coded", TK),
    ("c7e_low5_adopted", S2T, "NOT ADOPTED, decision 5 stands.", "ADOPTED, decision 5 falls.", TK),
    ("c7e_mc_low_changed", S2T, "at SIA x1.5): KEPT AND DISCLOSED.", "at SIA x1.5): CHANGED.", TK),
    ("c7e_not_overrulable", S2T, 'final model."; Max may overrule any of them before the',
     'final model."; Max may not overrule any of them before the', TK),
    ("c7e_s2_count", S2T, "mutation_screens2.py 294 of 294 killed", "mutation_screens2.py 293 of 293 killed", TK),
    ("c7e_list_count", S2T, "its list is now 294 (269 before)", "its list is now 293 (269 before)", TK),
    ("c7e_h_count", S2T, "tests/mutants_screens2h.py: 25 mutants", "tests/mutants_screens2h.py: 24 mutants", TK),
    ("c7e_test_renamed", S2T, "    test_a_diverged_base_seed_in_the_own_base_check (a diverged",
     "    test_a_diverged_base_in_the_own_base_check (a diverged", TK),
    ("c7e_openc_closed", S2T, "  OPEN (c): STILL OPEN. Round 7 CONFIRMED", "  OPEN (c): CLOSED. Round 7 CONFIRMED", TK),
    ("c7e_line_long", S2T, "OPEN (c)'s state; mutants_screens2h.py c7e_*.",
     "OPEN (c)'s state; mutants_screens2h.py c7e_*. (A pin.)", TK),
]
