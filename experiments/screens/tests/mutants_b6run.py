"""Mutants for test_diag_runner2_run.py (B6-PREP, 2026-12-11; fix pass 2026-12-12): diag_runner2.run() and main()
on a fixture runs root (each refusal of final_ckpt and check_ck with the pass going on, resume, exit codes and their
precedence, a job raising another exception type, --only, --plans, --device, --budget-s, the code and pin sha256s in
every written JSON, the registered pass's totals). Each must make its one named test fail, run against that test
alone (the spec's -k; a parametrized case is named by its id). The c_* names are the B6-PREP check's own mutants,
kept under their names. Read in the form mutation_screens.py takes: (name, file, old, new, tests); not yet named by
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
TOT = T + "test_the_registered_pass_totals"


def case(cid):
    return GAP + " and " + cid


BUDGET = ("        if time.time() - t0 > a.budget_s:\n"
          "            print(f\"budget: {time.time() - t0:.0f} s spent: stopping before {r}\", flush=True)\n"
          "            return DR.worst(status, 3)\n")
SKIP = "        if not todo:\n            continue\n"
MUTANTS_B6RUN = [
    # the GAP refusal, and a refusal does not stop the pass
    ("b6r_gap_not_refused", D,
     "bad = [s for s in DR.STOPS if s in names]",
     "bad = [s for s in DR.STOPS if s in names and s != \"GAP\"]", case("markgap")),
    ("b6r_gap_dropped_from_stops", DR,
     'STOPS = ("DIVERGED", "GAP", "rc12_eval.jsonl")',
     'STOPS = ("DIVERGED", "rc12_eval.jsonl")', case("markgap")),
    ("c_only_drops_last", D,
     "if a.only and r not in a.only:",
     "if a.only and r not in a.only[:-1]:", case("markgap")),
    ("b6r_stops_no_diverged", DR,
     'STOPS = ("DIVERGED", "GAP", "rc12_eval.jsonl")',
     'STOPS = ("GAP", "rc12_eval.jsonl")', case("markdiverged")),
    ("b6r_stops_no_rc12", DR,
     'STOPS = ("DIVERGED", "GAP", "rc12_eval.jsonl")',
     'STOPS = ("DIVERGED", "GAP")', case("markrc12")),
    ("c_stops_gap_only", D,
     "bad = [s for s in DR.STOPS if s in names]",
     'bad = [s for s in ("GAP",) if s in names]', case("markdiverged")),
    ("b6r_no_final_accepted", D,
     'and n.endswith(".pt"))',
     'and n.endswith(".pt")) or [f"final_{STEP:08d}.pt"]', case("nofinal")),
    ("b6r_two_finals_accepted", D,
     'and n.endswith(".pt"))',
     'and n.endswith(".pt"))[-1:]', case("twofinals")),
    ("c_final_any", D,
     'if fin != [f"final_{STEP:08d}.pt"]:',
     "if not fin:", case("wrongname")),
    ("c_no_step_check", D,
     'if ck.get("step") != STEP or (got',
     "if (got", case("markgap")),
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
    ("c_resume_by_dir", D,
     "todo = [(j, o) for j, o in todo if not os.path.exists(o)]",
     "todo = [(j, o) for j, o in todo if not os.path.isdir(os.path.dirname(o))]", RES),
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
    ("c_except_runtime_only", D,
     "except Exception as e:      # one failed",
     "except RuntimeError as e:      # one failed", EX),
    ("c_fail_breaks_run", D,
     "status = DR.worst(status, 1)\n                continue",
     "status = DR.worst(status, 1)\n                break", EX),
    ("c_fail_resets_status", D,
     "status = DR.worst(status, 1)",
     "status = 1", EX),
    ("c_worst_3_over_1", DR,
     "rank = {0: 0, 3: 1, 1: 2, 2: 3}",
     "rank = {0: 0, 3: 2, 1: 1, 2: 3}", BU),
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
    ("b6r_only_unknown_refused", D,
     "    for r in plan_runs(a.plans):\n        if a.only",
     "    if a.only and set(a.only) - set(plan_runs(a.plans)):\n"
     "        raise DR.Refused(\"--only: a run in no plan\")\n"
     "    for r in plan_runs(a.plans):\n        if a.only", OP),
    # --budget-s
    ("b6r_budget_ignored", D,
     "if time.time() - t0 > a.budget_s:",
     "if time.time() - t0 > a.budget_s * 1e9:", BU),
    ("b6r_budget_exit_0", D,
     "return DR.worst(status, 3)",
     "return DR.worst(status, 0)", BU),
    ("c_budget_drops_status", D,
     "return DR.worst(status, 3)",
     "return 3", BU),
    ("b6r_budget_zero_runs", D,
     "if time.time() - t0 > a.budget_s:",
     "if time.time() - t0 > a.budget_s and a.budget_s > 0:", B0),
    ("c_budget_before_todo2", D, SKIP + BUDGET, BUDGET + SKIP, B0),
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
    ("c_ckpt_full_path", D,
     "\"checkpoint\": os.path.basename(ckp),",
     "\"checkpoint\": ckp,", JS),
    ("c_evalset_wrong", D,
     "compute(j, model, cfg, ck[\"model\"], a.device, a.evalset, cache)",
     "compute(j, model, cfg, ck[\"model\"], a.device, a.runs_root, cache)", JS),
    ("c_device_load_cuda", D,
     "bpb.load_model(ckp, a.device)",
     "bpb.load_model(ckp, \"cuda\")", JS),
    ("c_path2_no_base", D,
     'if c.path_attn or (s021 and run.startswith(f"base2{s021}_s")):',
     "if c.path_attn:", JS),
    # the registered pass's totals
    ("b6r_runlist_no_replays", D,
     "if ln.startswith(\"train \") and",
     "if ln.startswith(\"train \") and \"_rp1\" not in ln and", TOT),
    ("c_dyn2_no_hc", D,
     'if c.mlp_act == "relu2" or c.hyper_connections or c.mos:',
     'if c.mlp_act == "relu2" or c.mos:', TOT),
    ("b6r_path2_arm_g2_only", D,
     "if c.path_attn or (s021",
     "if (c.path_attn and \"_g2_\" in run) or (s021", TOT),
]
