"""Mutants for SCREENS2.txt LOOK 2 RESULT (2026-12-11): o_x_*, each pin of test_screens2_kit3.py's test_look2_result
on the entry (the launch facts, the copies, the queue, the waits, the resumed run, the hours table, the replays, the
readings, every per-contrast statement of which SD and df a reading used, the verdicts in the rule's words, the 19
final verdicts, the Holm lines and what follows them, the notes' answers, what follows, what the entry does not do,
the text before it); o_r_*, its recorded facts (s2look2_record.py); o_l_*, the table code and the fixture
(s2look2_lib.py). Read by mutation_screens2.py after MUTANTS_SCREENS2N; each must make its test fail. Run against
that test alone (the spec's -k)."""
S2T = "experiments/SCREENS2.txt"
X = "test_screens2_kit3.py::test_look2_result"
REC = "experiments/screens/tests/s2look2_record.py"
LIB = "experiments/screens/tests/s2look2_lib.py"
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
]
