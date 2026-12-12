"""Mutants for SCREENS2.txt LOOK 2 RESULT (2026-12-11): o_x_*, each pin of test_screens2_kit3.py's test_look2_result
on the entry (the launch facts, the copies, the queue, the waits, the resumed run, the hours table, the replays, the
readings, statements of which SD and df a reading used, the verdicts in the rule's words, the 19 final verdicts, the
Holm lines and what follows them, the notes' answers, what follows, what the entry does not do, the text before it);
o_r_*, its recorded facts (s2look2_record.py); o_l_*, the table code and the fixture (s2look2_lib.py); o_c_*, the
first correction's pins; o_d_*, the second correction's: the nine statements rebuilt from analyze2's output (on the
record) and note 2's exact count words (on the test); o_e_*, the third correction's: its header, the two sentences
it quotes, the docstring's phrases it states (on the record) and the docstring's narrowed phrases (on the test);
o_b_*, one character in each block of the entry, which its sha256 pin holds; o_f_*, the closing note's
(2026-12-12): o_f_doc_*, the first and last phrases of test_look2_result's docstring (on the test), and the eight on
the record that test_look2_closing_note must fail on; o_g_*, the six on the record that
test_look2_close_read_entry must fail on; o_h_*, the six on the record that test_b6_pass_entry must fail on;
o_i_*, the seven on the record that test_b6_ran_entry must fail on; o_j_*, the eight on the record that
test_reg2_entry must fail on, and o_j_pin_*, the five on the test that test_registry_pin_rows must fail on (the pin of
REGISTRY LINES OF BATCH 2, 2026-12-12).
Read by mutation_screens2.py after
MUTANTS_SCREENS2N; each must make its test fail. Run against that test alone (the spec's -k)."""
S2T = "experiments/SCREENS2.txt"
X = "test_screens2_kit3.py::test_look2_result"
X2 = "test_screens2_kit3.py::test_look2_closing_note"
X3 = "test_screens2_kit3.py::test_look2_close_read_entry"
X4 = "test_screens2_kit3.py::test_b6_pass_entry"
X5 = "test_screens2_kit3.py::test_b6_ran_entry"
X6 = "test_screens2_kit3.py::test_reg2_entry"
X7 = "test_screens2_kit3.py::test_registry_pin_rows"
REC = "experiments/screens/tests/s2look2_record.py"
LIB = "experiments/screens/tests/s2look2_lib.py"
KT = "experiments/screens/tests/test_screens2_kit3.py"
MUTANTS_SCREENS2O = [
    # o_x_*: LOOK 2 RESULT (2026-12-11), the entry
    ('o_x_header_time', S2T, '04:56 EST, Claude; ORDER 3', '04:36 EST, Claude; ORDER 3', X),
    ('o_x_n_sha', S2T,
     "    6f5480a8f99e59712ee4df4ca972b043ad2395f2, LOOK 1 RESULT's commit",
     "    6f5480a8f99e59712ee4df4ca972b043ad2395f3, LOOK 1 RESULT's commit", X),
    ('o_x_push_time', S2T, 'at 13:27:20 EST was a fast-forward', 'at 13:27:30 EST was a fast-forward', X),
    ('o_x_paths', S2T, '306 paths, 247 ADDED, 58 MODIFIED', '306 paths, 248 ADDED, 57 MODIFIED', X),
    ('o_x_bundle_sha', S2T, 'b1648bb77c075a98b066ae7286dd93080fe5295c666c094a7e44fd85b8aed9ea',
     'b1648bb77c075a98b066ae7286dd93080fe5295c666c094a7e44fd85b8aed9eb', X),
    ('o_x_new_files', S2T, '436 new (the 36', '437 new (the 36', X),
    ('o_x_code_list', S2T, '091077c1f7219dea04c4263ac5438965070b5932032be265724595df48084bc0)',
     '091077c1f7219dea04c4263ac5438965070b5932032be265724595df48084bc1)', X),
    ('o_x_wall', S2T, '15.206 h of wall clock from the queue start. The log',
     '15.205 h of wall clock from the queue start. The log', X),
    ('o_x_waits', S2T, 'five waited 1,543 s', 'five waited 1,534 s', X),
    ('o_x_status_time', S2T, '"done and scored" (01:36:27)', '"done and scored" (01:36:28)', X),
    ('o_x_cut_step', S2T, '(step 7,240)', '(step 7,230)', X),
    ('o_x_resume_steps', S2T, 'steps 7191->7630', 'steps 7192->7630', X),
    ('o_x_hours_row', S2T, 's019_ac_g1_s110*         0.384', 's019_ac_g1_s110*         0.383', X),
    ('o_x_total', S2T, 'Total 13.136 GPU hours', 'Total 13.135 GPU hours', X),
    ('o_x_replay', S2T, 'CHAT t +2.237 PROSE t +0.051: inside', 'CHAT t +2.273 PROSE t +0.051: inside', X),
    ('o_x_reading', S2T, 'PROSE WORSE dbar +0.00814 thr 0.00370', 'PROSE WORSE dbar +0.00841 thr 0.00370', X),
    ('o_x_verdict_d3', S2T, 'k 10: INCONCLUSIVE (final)', 'k 10: GUARD-FAIL (final)', X),
    ('o_x_prose_limit', S2T, 'S019 E1 (0.1517% against 0.2710%)', 'S019 E1 (0.1517% against 0.2882%)', X),
    ('o_x_prose_ni_df', S2T, 'and of S010 and S019 E1 at the new-init 0.2102% at df 4,',
     'and of S010 and S019 E1 at the new-init 0.2102% at df 9,', X),
    ('o_x_reread', S2T, 'one verdict was different before the re-read: S018 D3 GUARD-FAIL;',
     'one verdict was different before the re-read: S018 D3 TIE;', X),
    ('o_x_decision5', S2T, '(0.3455% and 0.3741% at df 9) is the one used',
     '(0.2102% and 0.2102% at df 4) is the one used', X),
    ('o_x_equal_sum', S2T, '0.00977 < 0.01151', '0.00978 < 0.01151', X),
    ('o_x_final_look', S2T, 'S018 D3  INCONCLUSIVE look 2 (k 10)', 'S018 D3  INCONCLUSIVE look 1 (k 5) ', X),
    ('o_x_by_verdict', S2T, '7 TIE (S009, S010, S011', '7 TIE (S010, S009, S011', X),
    ('o_x_holm_row', S2T, 'S020 V1  NOMINATE     look 1 p 0.0033919 threshold 0.00333: does not hold',
     'S020 V1  NOMINATE     look 1 p 0.0033919 threshold 0.00333: holds', X),
    ('o_x_holm_names', S2T, 'Four NOMINATEs do not hold under Holm, S020 V1, S015, S021 H1 and S013 dwa',
     'Four NOMINATEs do not hold under Holm, S020 V1, S021 H1, S015 and S013 dwa', X),
    ('o_x_floor', S2T, 'their stagewise p, 0.115 to 0.171', 'their stagewise p, 0.114 to 0.171', X),
    ('o_x_note2', S2T, 'Note 2 (a later merge could add', 'Note 2 (a newer merge could add', X),
    ('o_x_track_k_rows', S2T, '(17 rows)', '(18 rows)', X),
    ('o_x_quote_s010', S2T, 'the 30M half runs', 'the 30M half is run', X),
    ('o_x_quote_tier0', S2T, 'NOMINATE-MARGIN, as C8" (TIER 0', 'NOMINATE-MARGIN" (TIER 0', X),
    ('o_x_not_done', S2T, 'it makes no comparison the record does not register',
     'it makes a comparison the record does not register', X),   # the line's width kept
    ('o_x_prefix', S2T, "THE PARENT'S FIRST STATEMENT OF (b) WAS WRONG.",
     "THE PARENT'S FIRST STATEMENT OF (b) WAS FALSE.", X),
    # o_r_*: the recorded facts
    ('o_r_value', REC, '1.127118079438865, 1.3660760562672953', '1.128118079438865, 1.3660760562672953', X),
    ('o_r_wait', REC, "('12-10 23:51:54', '12-11 00:17:37'", "('12-10 23:52:54', '12-11 00:17:37'", X),
    ('o_r_tps', REC, "'s019_ac_g1_s110': 202201.5,", "'s019_ac_g1_s110': 212201.5,", X),
    ('o_r_status', REC, "'s019_ac_g1_s110': ('2026-12-11T01:36:27', 'done and scored')",
     "'s019_ac_g1_s110': ('2026-12-11T01:36:28', 'done and scored')", X),
    ('o_r_driver', REC, "'driver': '610.88',", "'driver': '610.89',", X),
    ('o_r_mark', REC, "MARK = '2026-12-11 04:39:54 MARK", "MARK = '2026-12-11 04:39:55 MARK", X),
    ('o_r_crash', REC, '01:09:30 queue pid', '01:09:31 queue pid', X),
    ('o_r_event', REC, 'counted as its one crash; resum', 'counted as its two crash; resum', X),
    # o_l_*: the table code and the fixture
    ('o_l_hours_end', LIB, 'lock = sum((LL.ts(h[4]) - LL.ts(h[1]))', 'lock = sum((LL.ts(h[3]) - LL.ts(h[1]))', X),
    ('o_l_fixture_fp', LIB, 'f.write(json.dumps(REC4.FINGERPRINT) + "\\n")',
     'f.write(json.dumps({**REC4.FINGERPRINT, "driver": n}) + "\\n")', X),
    ('o_l_finals_look', LIB, 'out[c] = (l2["contrasts"][c]["verdict"], 2)', 'out[c] = (l1["contrasts"][c]["verdict"], 2)',
     X),
    ('o_l_holm_threshold', LIB, 'thr = 0.05 / (len(order) - i)', 'thr = 0.05 / (len(order) - i + 1)', X),
    ('o_l_replay_once', LIB, '            if n["replay"] in seen:\n                continue\n', '', X),
    # o_c_*: LOOK 2 RESULT's CORRECTION BEFORE THE PUSH (2026-12-11): the statements of what a reading used that the
    # independent check found unpinned (its ten anchors first), the others the pin now builds, and the block itself
    ('o_c_e1_largest', S2T, 'and its own 0.7265%, POOLED SIA CHECK', 'and its own 0.7266%, POOLED SIA CHECK', X),
    ('o_c_e1_pooled', S2T, 'the new-init 0.2865%, the pooled 0.4170% and its own',
     'the new-init 0.2865%, the pooled 0.4171% and its own', X),
    ('o_c_pool_outcome', S2T, '(F(CHAT) failed, F(PROSE) passed)', '(F(CHAT) failed, F(PROSE) failed)', X),
    ('o_c_c2_k', S2T, '(c2 2.5670 at df 9, k1 5, k2 10)', '(c2 2.5537 at df 9, k1 5, k2 10)', X),
    ('o_c_c2_list', S2T, '(3.1912 at df 4, 2.6912 at df 7,', '(3.1913 at df 4, 2.6912 at df 7,', X),
    ('o_c_t_list', S2T, '(2.7764 at df 4, 2.2622 at df 9)', '(2.7764 at df 4, 2.2622 at df 7)', X),
    ('o_c_s009_prose', S2T, 'with F(PROSE) EQUAL. S010 TIE', 'with F(PROSE) BETTER. S010 TIE', X),
    ('o_c_delta_ref', S2T, '1% of base2', '2% of base2', X),
    ('o_c_e1_ext', S2T, 'the one SIA family contrast that extended', 'the first SIA family contrast that extended', X),
    ('o_c_bound', S2T, 'the ten d_s (df 9, bound 1.371): it fails', 'the ten d_s (df 9, bound 1.372): it fails', X),
    ('o_c_e1_class', S2T, 'the largest of the class reference 0.3277%', 'the largest of the class reference 0.3278%', X),
    ('o_c_bound_x', S2T, 'class SD x 1.371.', 'class SD x 1.372.', X),
    ('o_c_floor', S2T, 'No re-read SD was below its class reference (the FLOOR)',
     'No re-read SD was above its class reference (the FLOOR)', X),
    ('o_c_s010_ni', S2T, 'class SD, 0.2102% at df 4)', 'class SD, 0.2102% at df 5)', X),
    ('o_c_e1_cls_prose', S2T, 'larger of its class 0.1976% at df 7 and the', 'larger of its class 0.1976% at df 8 and the',
     X),
    ('o_c_k1k2', S2T, '      k1 5 and k2 10. One F(PROSE)', '      k1 5 and k2 9. One F(PROSE)', X),
    ('o_c_pairs', S2T, 's019_ac_g1_s106 to s019_ac_g1_s110 for S019 E1', 's019_ac_g1_s106 to s019_ac_g1_s109 for S019 E1',
     X),
    ('o_c_holm_df', S2T, 'at the df in use, 9 for the four', 'at the df in use, 7 for the four', X),
    ('o_c_d5', S2T, '    S010 and S019 E1 as (3) says', '    S009 and S019 E1 as (3) says', X),
    ('o_c_replay_bar', S2T, "= 4.303. E3's sigma_rep was measured on BASE; its use for the",
     "= 4.304. E3's sigma_rep was measured on BASE; its use for the", X),
    ('o_c_sign', S2T, 'at least 9 of the 10 d_s < 0', 'at least 8 of the 10 d_s < 0', X),
    ('o_c_eq_pct', S2T, "EQUAL |dbar| + thr < 1% of\n    the reference's mean, else UNRESOLVED",
     "EQUAL |dbar| + thr < 2% of\n    the reference's mean, else UNRESOLVED", X),
    ('o_c_d3_label', S2T, 'S018 D3 INCONCLUSIVE, "not resolved at 5M, k 10": F(CHAT)',
     'S018 D3 INCONCLUSIVE, "not resolved at 5M": F(CHAT)', X),
    ('o_c_e1_ref', S2T, "1% of s019_ac's mean", "1% of s019_acd's mean", X),
    ('o_c_e1_prose', S2T, 'with F(PROSE) BETTER. Each is final', 'with F(PROSE) EQUAL. Each is final', X),
    ('o_c_carries', S2T, 'It carries "noise check failed (pooled', 'It carries "noise check passed (pooled', X),
    ('o_c_underpowered', S2T, 'each carries the label "underpowered"', 'each carries the label "approximate"', X),
    ('o_c_block_time', S2T, 'PUSH (2026-12-11 13:03 EST, Claude). The independent',
     'PUSH (2026-12-11 04:53 EST, Claude). The independent', X),
    ('o_c_block_sha', S2T, '    entry, 35eaaad513ad3634b458c0aa236b67cba1ee7c6f, found',
     '    entry, 35eaaad513ad3634b458c0aa236b67cba1ee7c6e, found', X),
    ('o_c_block_ten', S2T, 'and ten edits to such sentences above left it green.',
     'and nine edits to such sentences above left it green.', X),
    ('o_c_block_true', S2T, 'so no line above changes; the', 'so one line above changes; the', X),
    ('o_c_block_nochange', S2T, 'No number,\n    verdict, p, Holm line,', 'No number,\n    verdict, Holm line,', X),
    ('o_c_note1', S2T, 'calls df 9\n    APPROXIMATE (BOUNDARIES)', 'calls df 7\n    APPROXIMATE (BOUNDARIES)', X),
    ('o_c_note2_family', S2T, "B7's family after the lock is 38, with", "B7's family after the lock is 39, with", X),
    ('o_c_note2_count', S2T, 'so the\n    fifteen that do not hold', 'so the\n    fourteen that do not hold', X),
    ('o_c_note3', S2T, '(NOT DONE BY THIS ENTRY), and what is true', '(NOT DONE BY THIS ENTRY), and what is right', X),
    ('o_c_note4', S2T, 'gives as about 13.11 h.', 'gives as about 13.12 h.', X),
    # o_d_*: the second correction (2026-12-11): the second check's nine edits, each rebuilt from analyze2's output
    ('o_d_ckpt', S2T, 'seed s, 101 to 110 (bpb, final checkpoint', 'seed s, 101 to 110 (bpb, first checkpoint', X),
    ('o_d_ten_seeds', S2T, 'mean over\n    the ten seeds; thr', 'mean over\n    the five seeds; thr', X),
    ('o_d_thr_k', S2T, 'thr = c x SD x mean / sqrt(10)', 'thr = c x SD x mean / sqrt(5)', X),
    ('o_d_rep_sqrt2', S2T, 't = D / (sqrt(2) SD_rep), SD_rep', 't = D / (sqrt(3) SD_rep), SD_rep', X),
    ('o_d_rep_sd', S2T, "SD_rep = E3's sigma_rep_rel x the", "SD_rep = E3's sigma_seed_rel x the", X),
    ('o_d_anchor', S2T, 'REPLAY ANCHOR (its s101: no GAP', 'REPLAY ANCHOR (its s102: no GAP', X),
    ('o_d_holm_sd', S2T, "(at the SD and df in use, LOOK 1 RESULT's readings)",
     "(at the class SD and df, LOOK 1 RESULT's readings)", X),
    ('o_d_holm_rank', S2T, 'step-down at 0.05 / (20 - rank); raw verdicts decide',
     'step-down at 0.05 / (21 - rank); raw verdicts decide', X),
    ('o_d_pool_held', S2T, "The pooled SIA outcome is look 1's, held at look 2.",
     "The pooled SIA outcome is look 2's, held at look 2.", X),
    # o_d_n*: note 2's count words, each a count one lower (the old ['fifteen'][n - 15] form let these pass)
    ('o_d_n15', KT, "{ {15: 'fifteen'}[len(hm) - len(hold)]}", "{ {15: 'fifteen'}[len(hm) - len(hold) - 1]}", X),
    ('o_d_n4nom', KT, "{ {4: 'four'}[len(nom_not)]}", "{ {4: 'four'}[len(nom_not) - 1]}", X),
    ('o_d_n4hold', KT, "{ {4: 'four'}[len(hold)]}", "{ {4: 'four'}[len(hold) - 1]}", X),
    # o_b_*: one character in each block of the entry (its sha256 pin)
    ('o_b_look2', S2T, 'Tokens-per-second differences are machine state;',
     'Tokens-per-second differences are machine stats;', X),
    ('o_b_corr1', S2T, 'scratch check, not a mutant)', 'scratch check, not a mutent)', X),
    ('o_b_corr2', S2T, "the step-down's divisor. Each is true", "the step-down's divisur. Each is true", X),
    ('o_b_corr3', S2T, 'this block is the correction. The test', 'this block is the corection. The test', X),
    # o_e_*: the third correction (2026-12-11): its header, the sentences it quotes and states, the docstring's phrases
    ('o_e_header', S2T, '(00e3ec38eac0650bc07dcbf5d8d7fb331e6c7be5), found no false',
     '(00e3ec38eac0650bc07dcbf5d8d7fb331e6c7be4), found no false', X),
    ('o_e_q_checked', S2T, 'two independent recomputations on 2026-12-11". The',
     'three independent recomputations on 2026-12-11". The', X),
    ('o_e_q_claims', S2T, 'held byte for byte, and claims no more". At that',
     'held byte for byte, and claims no less". At that', X),
    ('o_e_first_stmts', S2T, 'asserted "the first correction\'s statements", while',
     'asserted "the first correction\'s lines", while', X),
    ('o_e_notes', S2T, 'to notes 1 to 4, and holds its', 'to notes 1 to 3, and holds its', X),
    ('o_e_names', S2T, 'o_x_verdict_d3,\n    o_x_final_look,', 'o_x_final_look,\n    o_x_verdict_d3,', X),
    ('o_e_doc_corr1', KT, "expected hours; of the first correction, its header, the docstring it quotes, its\n    "
     "what-is-true and new-mutants sentences and its answers to notes 1 to 4 (its other lines by its pin only); the\n",
     "expected hours; the first correction's statements; the\n", X),
    ('o_e_doc_groups', KT, " (o_x_reading, o_x_verdict_d3), the 19", ", the 19", X),
    # o_f_doc_*: the docstring's first and last phrases (CLOSING NOTE BEFORE THE PUSH, 2026-12-12), on the test
    ('o_f_doc_count', KT, '"""LOOK 2 RESULT (2026-12-11) and its three corrections.',
     '"""LOOK 2 RESULT (2026-12-11) and its two corrections.', X),
    ('o_f_doc_second', KT, 'its header and the\n    sentence it quotes; of the third',
     'its header and the\n    sentences it quotes; of the third', X),
    ('o_f_doc_third', KT, 'the two sentences it quotes (o_e_*)."""', 'the one sentence it quotes (o_e_*)."""', X),
    # o_f_*: the closing note's own test (test_look2_closing_note): the file before it, its header, its commit, the
    # two clauses it quotes, the mutants it names, one character elsewhere in it (its sha256 pin)
    ('o_f_prefix', S2T, 'wider than what holds them. The first is', 'wider than what holds them. The first was', X2),
    ('o_f_header', S2T, 'after a fourth independent check, of the commit that wrote LOOK 2',
     'after a fifth independent check, of the commit that wrote LOOK 2', X2),
    ('o_f_commit', S2T, 'THE FOURTH CHECK, of 5702a9cf98f43c8a175ef91fc0fc8bc0a3715b89, ran',
     'THE FOURTH CHECK, of 5702a9cf98f43c8a175ef91fc0fc8bc0a3715b88, ran', X2),
    ('o_f_q_both', S2T, 'not rebuilt by both". The second', 'not rebuilt by each". The second', X2),
    ('o_f_q_phrases', S2T, 'each failed alone)". At 5702a9c', 'each killed alone)". At 5702a9c', X2),
    ('o_f_names', S2T, "list O's o_f_doc_count, o_f_doc_second and", "list O's o_f_doc_second, o_f_doc_count and", X2),
    ('o_f_note', S2T, 'next entry and stops nothing.', 'next entry and stops nothin.', X2),
    ('o_f_lastnl', S2T, 'under THE CLOSING RULE.\n', 'under THE CLOSING RULE.', X2),
    # o_g_*: the read entry's own test (test_look2_close_read_entry): the file before it, its header, its commit, the
    # count it quotes, one character elsewhere in it (its sha256 pin) and its last newline. A last-newline mutant fails
    # on the last-newline assertion only while its entry is the file's last:
    # once an entry follows, it fails on the entry's line-width assertion or its pin (o_g_lastnl since the B6 entry,
    # o_h_lastnl since the next one)
    ('o_g_prefix', S2T, 'Max can overrule it). In', 'Max can overrule it); In', X3),
    ('o_g_header', S2T, 'the one independent read of the commit', 'the one independent check of the commit', X3),
    ('o_g_commit', S2T, 'THE READ, of 3bb1414a70b8e7a2a37871d9699f3a35a415eec1, ran',
     'THE READ, of 3bb1414a70b8e7a2a37871d9699f3a35a415eec2, ran', X3),
    ('o_g_quote', S2T, 'with list O: 889 + seq 22, 0 bad" among', 'with list O: 888 + seq 22, 0 bad" among', X3),
    ('o_g_entry', S2T, 'none stopping anything', 'none stoping anything', X3),
    ('o_g_lastnl', S2T, 'is pushed before that read.\n', 'is pushed before that read.', X3),
    # o_h_*: the B6 entry's own test (test_b6_pass_entry): the file before it, its header, a blob id, the run
    # list's sha256, one character elsewhere in it and its last newline
    ('o_h_prefix', S2T, "(2) THE COUNT. The note's RUNS paragraph", "(2) THE COUNT; The note's RUNS paragraph", X4),
    ('o_h_header', S2T, 'registers the one command of B6', 'registers the two commands of B6', X4),
    ('o_h_blob', S2T, 'harness/runio.py                        5e1c4795c0e00a05ce8c0ac352b14cbfff952f62',
     'harness/runio.py                        5e1c4795c0e00a05ce8c0ac352b14cbfff952f63', X4),
    ('o_h_listsha', S2T, '98409e580d1eaa4bef41b1d7f90afe1e', '98409e580d1eaa4bef41b1d7f90afe1f', X4),
    ('o_h_entry', S2T, 'about 60 min for 190', 'about 61 min for 190', X4),
    ('o_h_lastnl', S2T, "session's, on the PC, by the commands above.\n", "session's, on the PC, by the commands above.", X4),
    # o_i_*: B6 C6 PASS AND DEVIATION 2, AS THEY RAN (test_b6_ran_entry): the file before it, its header, the push, the
    # o_h_* names, the c6 count, the comment it quotes, one character elsewhere in it (no last-newline mutant: an
    # entry follows it)
    ('o_i_prefix', S2T, 'AND WHAT THE TWO ENTRIES ABOVE LEFT FOR IT.', 'AND WHAT THE TWO ENTRIES ABOVE LEFT FOR US.', X5),
    ('o_i_header', S2T, "the parent session's record of\nits own runs on the PC;",
     "the parent session's record of\nits own run on the PC;", X5),
    ('o_i_push', S2T, 'from bdec8300642a3fa24e441340e2a514e39da96134 to',
     'from bdec8300642a3fa24e441340e2a514e39da96135 to', X5),
    ('o_i_names', S2T, '(o_h_prefix, o_h_header, o_h_blob', '(o_h_header, o_h_prefix, o_h_blob', X5),
    ('o_i_count', S2T, 'path2 14: 805 c6\n    files written', 'path2 14: 806 c6\n    files written', X5),
    ('o_i_comment', S2T, '"once an entry follows, it fails on the entry\'s line-width',
     '"once an entry follows, it fails on its entry\'s line-width', X5),
    ('o_i_entry', S2T, 'Copying is not reading', 'Copying is not readng', X5),
    # o_j_*: REGISTRY LINES OF BATCH 2 (test_reg2_entry): the file before it, its header, the plans' counts, the roles'
    # counts, the lines' pin, THE PATHS, one character elsewhere in it and its last newline
    ('o_j_prefix', S2T, 'Two launches, one run.', 'Two launches, one run;', X6),
    ('o_j_header', S2T, 'Claude, for the parent session; B9', 'Claude, the parent session; B9', X6),
    ('o_j_plans', S2T, 'screens2_seeds\n    155, screens2_look2 36.', 'screens2_seeds\n    156, screens2_look2 36.', X6),
    ('o_j_roles', S2T, 'Roles: lr_search 64, scored 135', 'Roles: lr_search 64, scored 134', X6),
    ('o_j_pinsha', S2T, 'cc564546ff1d799cbfa9f0dd09', 'cc564546ff1d799cbfa9f0dd08', X6),
    ('o_j_paths', S2T, 'reach main: models/registry.jsonl (255', 'reach main: models/registry.json (255', X6),
    ('o_j_entry', S2T, 'is not scored) and copy no value', 'is not scored) and copies no value', X6),
    ('o_j_lastnl', S2T, '    2, a number or a verdict.\n', '    2, a number or a verdict.', X6),
    # o_j_pin_*: the pin (test_registry_pin_rows): the two rows allowed, no other models/ path, no A or D row, never
    # without the entry
    ('o_j_pin_rows', KT, 'return not rest and status', 'return False and not rest and status', X7),
    ('o_j_pin_other', KT, 'and path in REGISTRY_FILES and registry_listed()',
     'and path.startswith("models/") and registry_listed()', X7),
    ('o_j_pin_add', KT, 'and status == "M" and path in REGISTRY_FILES', 'and status in ("M", "A") and path in REGISTRY_FILES', X7),
    ('o_j_pin_del', KT, 'and status == "M" and path in REGISTRY_FILES', 'and status in ("M", "D") and path in REGISTRY_FILES', X7),
    ('o_j_pin_entry', KT, 'path in REGISTRY_FILES and registry_listed()', 'path in REGISTRY_FILES and True', X7),
]
