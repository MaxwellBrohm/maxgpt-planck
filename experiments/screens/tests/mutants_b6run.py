"""Mutants for test_diag_runner2_run.py (B6-PREP, 2026-12-11): diag_runner2.run() and main() on a fixture runs root
(the GAP refusal and the pass going on, resume, exit codes and their precedence, --only, --plans, --budget-s, the
code and pin sha256s in every written JSON). Each must make its one named test fail, run against that test alone
(the spec's -k). Read in the form mutation_screens.py takes: (name, file, old, new, tests); not yet named by
mutation_screens2.py (a later dated entry adds it)."""
D = "experiments/screens/diag_runner2.py"
DR = "experiments/screens/diag_runner.py"
T = "test_diag_runner2_run.py::"
GAP = T + "test_gap_is_refused_and_the_pass_goes_on"
RES = T + "test_resume_skips_done_jobs_and_rewrites_nothing"
EX = T + "test_exit_codes_and_their_precedence"
OP = T + "test_only_and_plans"
BU = T + "test_budget_stop_and_the_next_call"
B0 = T + "test_budget_below_start_up_never_progresses"
JS = T + "test_every_json_carries_the_code_and_pin_sha256s"
MUTANTS_B6RUN = [
    # the GAP refusal, and a refusal does not stop the pass
    ("b6r_gap_not_refused", D,
     "bad = [s for s in DR.STOPS if s in names]",
     "bad = [s for s in DR.STOPS if s in names and s != \"GAP\"]", GAP),
    ("b6r_gap_dropped_from_stops", DR,
     'STOPS = ("DIVERGED", "GAP", "rc12_eval.jsonl")',
     'STOPS = ("DIVERGED", "rc12_eval.jsonl")', GAP),
    ("b6r_refusal_stops_the_pass", D,
     "status = DR.worst(status, 2)\n            continue",
     "return DR.worst(status, 2)", GAP),
    ("b6r_check_ck_not_called", D,
     "            check_ck(ck, r)\n",
     "            ck.get(\"step\")\n", GAP),
    # resume
    ("b6r_done_jobs_redone", D,
     "todo = [(j, o) for j, o in todo if not os.path.exists(o)]",
     "todo = [(j, o) for j, o in todo]", RES),
    ("b6r_done_run_loaded", D,
     "        if not todo:\n            continue\n",
     "        if not todo:\n            pass\n", RES),
    # exit codes
    ("b6r_refusal_exit_1", D,
     "status = DR.worst(status, 2)",
     "status = DR.worst(status, 1)", EX),
    ("b6r_failed_job_exit_0", D,
     "status = DR.worst(status, 1)",
     "status = DR.worst(status, 0)", EX),
    ("b6r_failed_job_writes", D,
     "status = DR.worst(status, 1)\n                continue",
     "status = DR.worst(status, 1)\n                res = {\"failed\": str(e)}", EX),
    ("b6r_tokenizer_pin_off", D,
     "if DR.sha256(DL.TOK_FILE) != DL.TOK_SHA:",
     "if False:", EX),
    ("b6r_evalset_pin_off", D,
     "if man.get(\"evalset_sha256\") != DL.EVALSET_SHA:",
     "if not man:", EX),
    ("b6r_missing_args_exit_0", D,
     "print(\"run needs --runs-root and --evalset\")\n            return 2",
     "print(\"run needs --runs-root and --evalset\")\n            return 0", EX),
    # --only and --plans
    ("b6r_only_ignored", D,
     "if a.only and r not in a.only:",
     "if a.only and r not in a.only and r.startswith(\"x\"):", OP),
    ("b6r_plans_first_only", D,
     "a.plans = a.plans.split(\",\") if a.plans",
     "a.plans = a.plans.split(\",\")[:1] if a.plans", OP),
    ("b6r_plans_default_both", D,
     "else [\"screens2_seeds\"]",
     "else [\"screens2_seeds\", \"screens2_look2\"]", OP),
    # --budget-s
    ("b6r_budget_ignored", D,
     "if time.time() - t0 > a.budget_s:",
     "if time.time() - t0 > a.budget_s * 1e9:", BU),
    ("b6r_budget_exit_0", D,
     "return DR.worst(status, 3)",
     "return DR.worst(status, 0)", BU),
    ("b6r_budget_zero_runs", D,
     "if time.time() - t0 > a.budget_s:",
     "if time.time() - t0 > a.budget_s and a.budget_s > 0:", B0),
    # what every JSON carries
    ("b6r_code_sha_part", D,
     "for p in CODE}",
     "for p in CODE[:9]}", JS),
    ("b6r_code_list_short", D,
     "\"harness/config.py\", \"harness/path.py\"]",
     "\"harness/config.py\"]", JS),
    ("b6r_ck_sha_wrong", D,
     "\"checkpoint_sha256\": ck_sha,",
     "\"checkpoint_sha256\": code[CODE[0]],", JS),
    ("b6r_device_cpu", D,
     "\"device\": a.device,",
     "\"device\": \"cpu\",", JS),
]
