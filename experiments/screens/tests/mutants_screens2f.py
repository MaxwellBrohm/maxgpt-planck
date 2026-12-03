"""Mutants for SCREENS2.txt THE RULE'S MONTE CARLO AND THE STILL OWED LISTS (2026-12-03): the rule's Monte Carlo
(screens2_rulesim.py, against analyze2 by its crosscheck, its JSON and the entry), the entry's numbers, and the three
mutants the STILL OWED lists named that no list held (a closed pool reopened, a look-2 re-read at look 1's boundary,
an underscore inside an arm name). Read by mutation_screens2.py after MUTANTS_SCREENS2E; each must make its test file
fail."""
SX = "experiments/screens/"
SIM, Z, A2, LIB2 = SX + "screens2_rulesim.py", SX + "analyze2.py", SX + "analyze2_lib.py", SX + "screens2_lib.py"
TR, S2T = "test_screens2_rulesim.py", "experiments/SCREENS2.txt"
MUTANTS_SCREENS2F = [
    # the simulator reads as analyze2 reads (the crosscheck)
    ("rs_pool_held_look1_only", SIM, 'VP[:, :k, r].mean(1), blk["cls"][c], x, pool, look)',
     'VP[:, :k, r].mean(1), blk["cls"][c], x, pool if look == 1 else None, look)', TR),
    ("rs_prose_pool_ignored", SIM, '    pf = {key: (pool[key][0] if pool and cls == "SIA" else no) for key in KEYS}',
     '    pf = {key: (pool[key][0] if pool and cls == "SIA" and key == "CHAT" else no) for key in KEYS}', TR),
    ("rs_own_bound_df4", SIM, "sdb(k - 1)), sd)", "sdb(4)), sd)", TR),
    ("rs_look2_every_seed", SIM, "    need = k if look == 1 else Q.sign_min(k)\n    d, bm =", "    need = k\n    d, bm =", TR),
    ("rs_unstable_pooled", SIM, "    pool = [c for c in SIA if not (unstable and c == UNSTABLE[0])]", "    pool = list(SIA)", TR),
    ("rs_newinit_cand_dropped", SIM, '        cands = [(x["init"][src], DF_I[src], np.ones_like(why))]',
     "        cands = []", TR),
    ("rs_sources_not_mirrored", SIM, '    out["cccc_only"] = pw & (out["SRC"] != WORSE)', '    out["cccc_only"] = pw & False', TR),
    # the JSON is this code's, and the figures are the entry's
    ("rs_seed", SIM, "SEED, REPS, CHUNK = 20261203, 1_000_000, 25_000", "SEED, REPS, CHUNK = 20261204, 1_000_000, 25_000", TR),
    ("rs_figure_paired_se_no_sqrt", SIM, "dse = [math.sqrt(max((a + b) / n - ((a - b) / n) ** 2, 0) / n)",
     "dse = [(max((a + b) / n - ((a - b) / n) ** 2, 0) / n)", TR),
    ("rs_entry_false_better", S2T, "false BETTER 0.0029 (0.0030, SE", "false BETTER 0.0031 (0.0030, SE", TR),
    ("rs_entry_pool_drawn", S2T, "0.0843, 0.3003, 0.5702, 0.7892", "0.0843, 0.3003, 0.5702, 0.7890", TR),
    ("rs_entry_bound", S2T, "(1.2266 at df_eff 26.18,", "(1.2372 at df_eff 26.18,", TR),
    ("rs_entry_no_high", S2T, "most 0.0060). No HIGH.", "most 0.0060).", TR),
    ("rs_entry_openc_closed", S2T, "  OPEN (c): STILL OPEN. The owed Monte Carlo", "  OPEN (c): CLOSED. The owed Monte Carlo", TR),
    ("rs_entry_decision6", S2T, "    6  An UNSTABLE contrast (a diverged arm seed) keeps extending",
     "    6  An UNSTABLE contrast (a diverged arm seed) stops extending", TR),
    # the STILL OWED lists' named mutants that no list held
    ("rs_closed_pool_reopened", Z, "    if pool_record is not None:",
     "    if pool_record is not None and not all(c in done for c in R.SIA_POOL):", "test_analyze2_io.py"),
    ("rs_look2_reread_at_look1", A2, "        r = contrast2(arm, ref, cls, noise, part3, u, look, sd, k1)",
     "        r = contrast2(arm, ref, cls, noise, part3, u, 1, sd, k1)", "test_analyze2.py"),
    ("rs_name2_underscore_arm", LIB2, "(?P<arm>[a-z][a-z0-9]*)", "(?P<arm>[a-z][a-z0-9_]*)", "test_screens2.py"),
]
