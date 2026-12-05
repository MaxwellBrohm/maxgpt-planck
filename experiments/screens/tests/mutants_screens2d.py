"""Mutants for SCREENS2.txt KIT RESULTS, SETTINGS AND HOURS (2026-12-02): the entry's numbers, the committed copies of
the 5070 kit run, the record, the logged ENGINE2 edit, the selection plan and S021's configs, HOURS' method, and the
smoke after the logged edit. Read by mutation_screens2.py with MUTANTS_SCREENS2, 2B and 2C; each must make its test
file fail."""
SX = "experiments/screens/"
S2T, OUT = "experiments/SCREENS2.txt", SX + "s2cuda_out/20261201_020648/"
LIB2, GEN2, REC = SX + "screens2_lib.py", SX + "screens2.py", SX + "tests/s2kit_record.py"
T, T2, T21 = "test_screens2_kit3.py", "test_screens2.py", "test_screens2_s021.py"
ENG = '"S019.ac": "v8", "S019.acd": "v8",\n                           "S021.path": "m8"}'
MUTANTS_SCREENS2D = [
    # the entry
    ("k3_entry_toks_typo", S2T, "s019_acd_g1_s1   v8   136,084", "s019_acd_g1_s1   v8   136,048", T),
    ("k3_entry_registered_typo", S2T, "REGISTERED                                 56.1",
     "REGISTERED                                 56.2", T),
    ("k3_entry_factor_typo", S2T, "s021_path x5.88 of base2m8", "s021_path x5.83 of base2m8", T),
    ("k3_entry_s017_two_stage_typo", S2T, "0.325 h per run", "0.352 h per run", T),
    ("k3_entry_log_sha_typo", S2T, "sha256 is a2675482e75f0a92", "sha256 is a2675482e75f0a93", T),
    ("k3_entry_switch_typo", S2T, "past its switch at 3,815 (switch_reached",
     "past its switch at 3,825 (switch_reached", T),   # retargeted 2026-12-05: FREEZE also says "switch at 3,815"
    ("k3_entry_engine2_m4", S2T, 'LOGGED ENGINE2 EDIT (screens2_lib.py): "S021.path": "m8"',
     'LOGGED ENGINE2 EDIT (screens2_lib.py): "S021.path": "m4"', T),
    ("k3_entry_c_bits_typo", S2T, "46 passed and 2 skipped", "45 passed and 2 skipped", T),
    ("k3_entry_more_registered_typo", S2T, "0.2 h more registered", "0.3 h more registered", T),
    ("k3_entry_per_run_typo", S2T, "s020_kv 0.327 (0.326)", "s020_kv 0.326 (0.326)", T),
    ("k3_entry_check_count_typo", S2T, "59 of 59 ok", "58 of 58 ok", T),
    # the committed copies and the record
    ("k3_json_peak_edited", OUT + "D_s019_acd_g1_s1.json", '"peak_reserved_gib": 6.07', '"peak_reserved_gib": 6.08', T),
    ("k3_log_line_dropped", OUT + "s2cuda_log_lines.txt",
     "2026-12-01 02:07:29 RESULT C2 rc 0 (want 0) 35 passed in 7.15s\n", "", T),
    ("k3_record_warn_count", REC, "WARN_AT, WARN_N = 3, 5461", "WARN_AT, WARN_N = 3, 5460", T),
    ("k3_record_wrong_sha", REC, '"D_s020_kv_g1_s1.json": "71c48c6e', '"D_s020_kv_g1_s1.json": "71c48c6f', T),
    # ENGINE2, the plan and S021's configs
    ("k3_engine2_s021_m4", LIB2, ENG, ENG.replace('"m8"}', '"m4"}'), T),
    ("k3_engine2_s020_v8", LIB2, ENG, ENG.replace('"m8"}', '"m8", "S020.raw": "v8", "S020.post": "v8", "S020.kv": "v8"}'), T),
    ("k3_engine2_s021_unlogged", LIB2, ENG, '"S019.ac": "v8", "S019.acd": "v8"}', T2),
    ("k3_engine2_s021_m4_gate", LIB2, ENG, ENG.replace('"m8"}', '"m4"}'), T21),
    ("k3_plan_s021_dropped", SX + "plans2/screens2_select.txt", "train s021_path_g2_s1\n", "", T),
    ("k3_config_s021_micro4", "experiments/S021_path_attn/configs/s021_path_g1_s1.yaml",
     "train: {doc_attn: mask, micro_batch: 8, grad_accum: 2}", "train: {doc_attn: mask, micro_batch: 4, grad_accum: 4}", T),
    # HOURS' method
    ("k3_hours_seed_sets_no_bases", REC, '5 * (a + h(BASES["base2"]) + h(BASES["base2v8"]))', "5 * a", T),
    ("k3_hours_rate", REC, "H0, B0 = 0.31, 251838", "H0, B0 = 0.32, 251838", T),
    ("k3_hours_look2_dropped", REC, 'ind=5 * x, look2=d["seed_sets"])', "ind=5 * x, look2=0.0)", T),
    # the smoke after the logged edit
    ("k3_smoke_note_always", GEN2, 'note = ": B3 g-check" if logged else f": eager smoke at {setting} (never read)"',
     'note = f": eager smoke at {setting} (never read)"', T21),
    ("k3_smoke_contradiction_ok", GEN2, "    if logged is not None and logged != setting:", "    if False:", T21),
    # 2026-12-03, an independent verify of the entry: finding 2's three survivors (its w_ mutants) and finding 4's line
    ("k3_entry_setting_s021_m4", S2T, "    S021 m8: its notes' ENGINE", "    S021 m4: its notes' ENGINE", T),
    ("k3_entry_setting_s020_v8", S2T, "    S020 v16 (BASE's varlen", "    S020 v8 (BASE's varlen", T),
    ("k3_entry_setting_s019_v4", S2T, "    S019 v8, both arms", "    S019 v4, both arms", T),
    ("k3_entry_log_lines_23", S2T, "the log's 24 lines other", "the log's 23 lines other", T),
    ("k3e_fallback_always", S2T, "applies only to a kit built from a commit before the",
     "applies to a kit built from any commit, before or after the", T),
    ("k3e_no_flag", S2T, 'and then "setting none", a FLAG', 'and then "setting m4", a FLAG', T),
    ("k3e_move_undated", S2T, "    its own dated entry and ENGINE2 edit first", "    nothing first", T),
    ("k3e_kit_header_m4_gone", SX + "pc2/s2cuda.sh", "if the arm's mem_fit is not ok at m8, the same at m4",
     "m8 only", T),
    # 2026-12-03, the second verify, finding 2: the committed plan is build's output byte for byte
    ("k3v2_plan_train_swap", SX + "plans2/screens2_select.txt",
     "train s009_qkshare_g1_s1\ntrain s009_qkshare_g2_s1\n",
     "train s009_qkshare_g2_s1\ntrain s009_qkshare_g1_s1\n", T2),
    # its entry (SECOND VERIFY: THE GUARD'S MUTANTS AND THE COMMITTED PLAN) and what it pins
    ("k3v2_entry_seq_count", S2T, "22 of 22 killed, none INVALID", "20 of 20 killed, none INVALID", T),
    ("k3v2_entry_s2_count", S2T, "mutation_screens2.py 173 of 173 killed",
     "mutation_screens2.py 172 of 172 killed", T),
    ("k3v2_seq_anchor_twice", SX + "tests/mutants_screens2_seq.py",
     '("g_equal_without_thr", Q, _GT + _BWE, _GT + _BWE', '("g_equal_without_thr", Q, _BWE, _BWE', T),
    ("k3v2_seq_twin_dropped", SX + "tests/mutants_screens2_seq.py",
     '    ("g_inf_not_positive", Q, _GT + _BWE, _GT + _BWE.replace(_WO, _WO_FINITE), T),\n', "", T),
    ("k3v2_engine2_comment_old_name", LIB2, "(SCREENS2 KIT RESULTS, SETTINGS AND HOURS): S021's",
     "(SCREENS2 KIT RESULTS (2026-12-01 RUN)): S021's", T),
]
