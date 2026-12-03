"""Mutants for SCREENS.txt ROBUSTNESS CLOSED (2026-12-02): the closed plan, plans/CURRENT, the acceptance
(robust_closed_lib.rclosed_state), the entry, and models/registry.jsonl's 33 robustness_k5 lines with the copy of the
PC's final_sha256.txt. Read by mutation_screens.py (name, file, old, new, test file); each must make the named test
file fail.
"""
SX = "experiments/screens/"
PL, CUR, LIB = SX + "plans/robustness_closed.txt", SX + "plans/CURRENT", SX + "tests/robust_closed_lib.py"
SXT, RG, FIN = "experiments/SCREENS.txt", "models/registry.jsonl", SX + "robust_out/final_sha256.txt"
RC, RT = "test_screens_robust_closed.py", "test_registry_robust.py"
MUTANTS_RCLOSED = [
    ("rc_plan_trains", PL, "stop\n", "train base_s103\nstop\n", RC),
    ("rc_plan_marks_instead_of_stop", PL, "stop\n", "mark SCREENS ROBUSTNESS CLOSED\n", RC),
    ("rc_plan_waits_on_replay", PL, "wait_mark SCREENS SCREENS ROBUSTNESS K5 DONE",
     "wait_mark SCREENS SCREENS BASE REPLAY DONE", RC),
    ("rc_current_back_to_robust", CUR, "# Seed plans come from screens.py seeds.\nrobustness_closed\n",
     "# Seed plans come from screens.py seeds.\nrobustness_k5\n", RC),
    ("rc_acceptance_any_body", LIB, '    assert lines[1:] == ["wait_mark SCREENS " + END[len("mark "):], "stop"], lines\n',
     "", RC),
    ("rc_acceptance_no_robust_state", LIB, '    assert rb, "the robustness stage closes', '    assert True or rb, '
     '"the robustness stage closes', RC),
    ("rc_acceptance_no_entry", LIB, "    assert RECORD in section(txt),", "    assert True or RECORD in section(txt),", RC),
    ("rc_acceptance_reading_unordered", LIB, "    assert -1 < at[0] < at[1] < txt.index",
     "    assert True or -1 < at[0] < at[1] < txt.index", RC),
    ("rc_record_line_edited", SXT, "  CLOSED: plans/CURRENT = robustness_closed (stop), after",
     "  CLOSED: plans/CURRENT = robustness_closed (stops), after", RC),
    ("rc_mark_time_typo", SXT, 'and "plan finished: robustness_k5.txt" (2026-10-12 17:32:46) and robust_waiter.log',
     'and "plan finished: robustness_k5.txt" (2026-10-12 17:32:64) and robust_waiter.log', RC),
    ("rc_reading_commit_typo", SXT, "(ROBUSTNESS READING, THE READ, c64f227)", "(ROBUSTNESS READING, THE READ, c64f228)",
     RC),
    ("rgr_copy_edited", FIN, "d023ff36ea74fa591aa796bdb2c17a41ff86210381194a8f348faa93727937f2",
     "d023ff36ea74fa591aa796bdb2c17a41ff86210381194a8f348faa93727937f3", RT),
    ("rgr_sha_not_the_pcs", RG, '"sha256": "d023ff36ea74fa591aa796bdb2c17a41ff86210381194a8f348faa93727937f2"',
     '"sha256": "d023ff36ea74fa591aa796bdb2c17a41ff86210381194a8f348faa93727937f3"', RT),
    ("rgr_bytes_guessed", RG, '"bytes": null, "sha256": "0253331ec9639d9b', '"bytes": 46643211, "sha256": "0253331ec9639d9b',
     RT),
    ("rgr_wrong_commit", RG, "configs/s005_forget_g1_s104.yaml at 198d0cd)", "configs/s005_forget_g1_s104.yaml at 77ab43f)",
     RT),
    ("rgr_ended_after_the_mark", RG, '"ended": "2026-10-12T17:30:48-04:00"', '"ended": "2026-10-12T17:33:48-04:00"', RT),
    ("rgr_out_of_plan_order", RG, '"started": "2026-10-12T05:04:11-04:00"', '"started": "2026-10-12T04:30:11-04:00"', RT),
]
