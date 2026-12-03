"""Mutants for SCREENS2.txt CRITIQUE ROUND 5 (2026-12-03): the analyzer's GAP runs and replays (its findings 1 and 2),
Holm over the whole family (3), and the tests its NOT CONFIRMED verdicts asked for (N1's look-2 pooled outcome, N2's
Tier 0 at C7's single look, N5's analyzer replays) and two of its LOW test gaps (N3's df-9 bound, M1's reported row);
round 5's own surviving mutants are here under their names. Read by mutation_screens2.py after MUTANTS_SCREENS2D;
each must make its test file fail."""
SX = "experiments/screens/"
Z, A2, REG = SX + "analyze2.py", SX + "analyze2_lib.py", SX + "screens2_reg.py"
TA, TI, TK = "test_analyze2.py", "test_analyze2_io.py", "test_screens2_kit3.py"
S2T = "experiments/SCREENS2.txt"
NEED = '    need = ["base2_s101", a] + ([r] if r != "base2_s101" else [])'
MUTANTS_SCREENS2E = [
    # finding 1: a GAP run ends its seed (B9 as C9)
    ("r5_gap_never", Z, '    return os.path.exists(os.path.join(runs, name, "GAP"))', "    return False", TI),
    ("r5_look1_needs_all_five", Z, "    done = {c for c in vals if complete(runs, vals[c], A2.LOOK_SEEDS[1])}",
     "    done = {c for c, (av, rv, _, _) in vals.items() if set(av) == set(rv) == set(A2.LOOK_SEEDS[1])}", TI),
    ("r5_look2_gap_unread", Z, "        if bad or set(av) | set(gaps) != set(A2.LOOK_SEEDS[2]):",
     "        if bad or set(av) != set(A2.LOOK_SEEDS[2]):", TI),
    # finding 2: every replay read, a FLAG cleared only by a dated entry, a replay at each look-2 fingerprint
    ("r5_last_replay_only", Z, "        for _, name in reps:\n            if gap(runs, name):",
     "        for _, name in reps[-1:]:\n            if gap(runs, name):", TI),
    ("r5_resolved_ignored", Z, "                if name in resolved:", "                if False:", TI),
    ("r5_fp_coverage_skipped", Z, "        if read and lack:", "        if False:", TI),
    # finding 3: Holm over all 19, and the look-2 note only where a contrast does not hold
    ("r5_holm_partial_family", Z, '    if not out["unread"] and not short:', '    if not out["unread"]:', TI),
    ("r5_holm_note_always", A2, "            if not ok:     # the ledger label", "            if True:     # the ledger label", TA),
    # N1 (NOT CONFIRMED): the pooled outcome held at look 2 (round 5's r5_m3_look2_ignores_pool)
    ("r5_m3_look2_ignores_pool", Z, '        r_ = A2.read(av, rv, cls, noise, part3, u, 2, pooled if cls == "SIA" else None, k1)',
     "        r_ = A2.read(av, rv, cls, noise, part3, u, 2, None, k1)", TI),
    # N2 (NOT CONFIRMED): Tier 0 at C7's single look with the every-seed clause
    ("r5_n2_tier0_at_c1", A2, "    thr = t_ppf(0.975, df) * se\n    lab = (", '    thr = Q.bounds(df, k, 10)["c1"] * se\n    lab = (', TA),
    ("r5_n2_tier0_no_every_seed", A2, '("BETTER" if dbar > thr and all(x > 0 for x in d)', '("BETTER" if dbar > thr', TA),
    ("r5_n2_tier0_worse_no_every_seed", A2, '"WORSE" if -dbar > thr and all(x < 0 for x in d)', '"WORSE" if -dbar > thr', TA),
    # N5 (NOT CONFIRMED): the analyzer's own arm and reference replays
    ("r5_n5_arm_replay_skipped", Z, NEED, '    need = ["base2_s101"] + ([r] if r != "base2_s101" else [])', TI),
    ("r5_n5_ref_replay_skipped", Z, NEED, '    need = ["base2_s101", a]', TI),
    # LOW test gaps: N3's df-9 bound at look 2, M1's reported row
    ("r5_n3_bound_df4", A2, '        lim = ref_sd(c["class"], key, noise, part3, u)[0] * A.sd_bound(df)',
     '        lim = ref_sd(c["class"], key, noise, part3, u)[0] * A.sd_bound(min(df, 4))', TA),
    ("r5_m1_raw_dropped_from_reported", REG, '"S020 replication": ("S020.raw", "BASE", "SIA"),', "", TI),
    # the entry (CHANGES AFTER CRITIQUE (ROUND 5)) and what test_screens2_kit3.py's test_round5_entry pins
    ("r5e_entry_n2_confirmed", S2T, "    N2 NOT CONFIRMED: Tier 0's", "    N2 CONFIRMED: Tier 0's", TK),
    ("r5e_entry_n3_not", S2T, "    N3 CONFIRMED (the per-arm", "    N3 NOT CONFIRMED (the per-arm", TK),
    ("r5e_entry_grade", S2T, "FINDING 1 (medium) A GAP", "FINDING 1 (low) A GAP", TK),
    ("r5e_entry_header_count", S2T, "0 HIGH, 2 MEDIUM, 5 LOW, 3 NOT", "0 HIGH, 2 MEDIUM, 5 LOW, 2 NOT", TK),
    ("r5e_entry_s2_count", S2T, "mutation_screens2.py 197 of 197 killed", "mutation_screens2.py 196 of 196 killed", TK),
    ("r5e_entry_e_count", S2T, "tests/mutants_screens2e.py: 24 mutants", "tests/mutants_screens2e.py: 23 mutants", TK),
    ("r5e_entry_openc_closed", S2T, "  OPEN (c): STILL OPEN. Round 5", "  OPEN (c): CLOSED. Round 5", TK),
    ("r5e_entry_test_renamed", S2T, "    test_every_replay_is_read,", "    test_last_replay_is_read,", TK),
]
