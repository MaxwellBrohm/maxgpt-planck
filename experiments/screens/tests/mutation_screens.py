"""Mutation check for the SCREENS tests, on scratch copies only (the repo is never edited).

  ~/.venvs/planck/bin/python experiments/screens/tests/mutation_screens.py [--scratch DIR] [--only NAME,...]

Copies harness/, the E2 and E3 files the screens read, experiments/screens and experiments/S00?_* into a fresh
scratch tree per mutant, applies ONE edit (the old text must occur exactly once), runs the named test file(s)
there, and wants them to FAIL. The unmutated copy must pass the same files first. Exit 0 = every mutant killed.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SX = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SX))
CF, RF, SF = "test_screens_configs.py", "test_screens_refusals.py", "test_screens_smoke.py"
LIB, GEN, FPY = "experiments/screens/screens_lib.py", "experiments/screens/screens.py", "experiments/screens/flag_parity.py"
PF = "test_flag_parity.py"
AF, ALIB, AN = "test_analyze.py", "experiments/screens/analyze_lib.py", "experiments/screens/analyze.py"
ANALYZER_MUTANTS = [   # C7 / C4 / ORDER / C3 / the run-directory RC-12 refusal (analyze_lib.py, analyze.py)
    ("every_seed_clause_dropped_better", ALIB, "better = -dbar > thr and all(x < 0 for x in d)", "better = -dbar > thr", AF),
    ("every_seed_clause_dropped_worse", ALIB, "worse = dbar > thr and all(x > 0 for x in d)", "worse = dbar > thr", AF),
    ("sign_flipped", ALIB, "else arm[s][key] - base[s][key] for s in used]", "else base[s][key] - arm[s][key] for s in used]", AF),
    ("delta_ignored", ALIB, "equal = abs(dbar) + thr < delta", "equal = not better and not worse", AF),
    ("diverged_pair_dropped", ALIB, 'used = [s for s in seeds if not base[s].get("diverged")]',
     'used = [s for s in seeds if not base[s].get("diverged") and not arm[s].get("diverged")]', AF),
    ("u_left_at_1", ALIB, '"SIA": u * n["SD_d_rel"]', '"SIA": n["SD_d_rel"]', AF),
    ("new_init_without_sqrt2", ALIB, 'math.sqrt(2) * n["sigma_seed_rel"]', 'n["sigma_seed_rel"]', AF),
    ("cccc_only_ignored", ALIB, '("NOMINATE" if not worse_p or cccc_only else "GUARD-FAIL")',
     '("NOMINATE" if not worse_p else "GUARD-FAIL")', AF),
    ("cccc_only_unblocks_tie", ALIB, '("TIE" if not worse_p else "GUARD-FAIL")', '("TIE" if not worse_p or cccc_only else "GUARD-FAIL")', AF),
    ("holm_no_step_down", ALIB, "ok = ok and p <= alpha / (len(items) - i)", "ok = p <= alpha / (len(items) - i)", AF),
    ("cut_order_swapped", ALIB, 'INF, ["S006", "S003", "S007", "S002"]', 'INF, ["S003", "S006", "S007", "S002"]', AF),
    ("cut_current_set_not_kept", ALIB, "total -= remaining[sid] - (current or {}).get(sid, 0.0)", "total -= remaining[sid]", AF),
    ("toy_p022_ignored", ALIB, 'order = (["S004"] if toy_favours_p022 else []) + CUT_ORDER', "order = CUT_ORDER", AF),
    ("same_init_check_blind", ALIB, 'out[key] = {"sd_rel": sd, "limit_rel": lim, "df": df, "ok": sd <= lim}',
     'out[key] = {"sd_rel": sd, "limit_rel": lim, "df": df, "ok": True}', AF),
    ("pooled_sia_blind", ALIB, '"arms": len(rs), "ok": sd <= lim}', '"arms": len(rs), "ok": True}', AF),
    ("reread_not_underpowered", ALIB, 'r["labels"] + [why, "underpowered"]', 'r["labels"] + [why]', AF),
    ("same_init_fallback_never_applied", AN, 'if not all(x["ok"] for x in chk.values()):', "if False:", AF),
    ("pooled_fallback_never_applied", AN, 'if not all(x["ok"] for x in pooled.values()):', "if False:", AF),
    ("rc12_guard_removed", AN, "    if bad:\n        raise Refused", "    if False:\n        raise Refused", AF),
    ("rc12_final_unchecked", AN, '    if os.path.isfile(os.path.join(d, "rc12_eval.jsonl")):\n        raise',
     "    if False:\n        raise", AF),
    ("c3_extension_cap_ignored", AN, 'res["extend_with"] = want if res["extensions_used"] < e2pick.MAX_EXT else []',
     'res["extend_with"] = want', AF),
    ("onset_abs_uses_own_final", ALIB, "    L = base_final / 2\n", "    L = final / 2\n", AF),
    # verification 2026-10-04: each of these four passed the 22 tests above (fixtures at BASE 1.0, one Holm contrast,
    # no S005 run); test_analyze.py's last three tests kill them
    ("sd_ref_not_scaled_by_base_mean", ALIB, 'return rel * base_mean, int(n["df"])', 'return rel, int(n["df"])', AF),
    ("noise_residuals_in_bpb", ALIB, 'return [(x - m) / c["readings"][key]["base_mean"] for x in d]',
     "return [(x - m) for x in d]", AF),
    ("holm_p_one_sided", ALIB, "else 2 * (1 - t_cdf(abs(dbar) / se, df))", "else (1 - t_cdf(abs(dbar) / se, df))", AF),
    ("s005_paired_with_shared_base", AN,
     'bname = (lambda x: f"{sid.lower()}_base_s{x}") if L.engine(sid) else (lambda x: f"base_s{x}")',
     'bname = (lambda x: f"base_s{x}")', AF),
]
MUTANTS = [   # name, file, old, new, tests (file or file::-k expr)
    ("c2_extra_key_passes", LIB, "sorted(diff(f, ref) - allowed):", "sorted(diff(f, ref) - allowed - set(f)):", RF),
    ("c2_registered_value_unchecked", LIB, 'if f.get(k, "<absent>") != v:', "if False:", RF),
    ("rc12_guard_removed", LIB, 'if "rc12" in (cfg.get("eval") or {}):', "if False:", RF),
    ("rc12_guard_arms_only", LIB, 'if "rc12" in (cfg.get("eval") or {}):',
     'if "rc12" in (cfg.get("eval") or {}) and "base" not in cfg.get("name", ""):', RF),
    ("c1b_base_compiled", "experiments/screens/configs/screens_base.yaml", "compile: false}", "compile: default}", CF),
    ("c1b_check_dropped", LIB, 'f.get("train.ce_chunk_rows")) != (COMPILE, None, 0):', 'f.get("train.ce_chunk_rows")) == 42:', RF),
    ("c1b_reverted_to_compiled", LIB, "COMPILE = False", 'COMPILE = "default"', CF),
    ("c6_hook_unchecked", LIB, 'if not hk or any(f.get(k, "<absent>") != v for k, v in hk.items()):', "if False:", RF),
    ("c6_hook_absent_from_base", "experiments/screens/configs/screens_base.yaml", "    every: 153\n", "    every: 0\n", CF),
    ("lr_embed_unscaled", LIB, '"optim.embed_lr": g * r * eta', '"optim.embed_lr": r * eta', CF),
    ("g_any_value", LIB, "if g not in G_ALLOWED:", "if False:", RF),
    ("k_floor_dropped", LIB, "k[cls] = min(5, max(2, need))", "k[cls] = min(5, need)", CF + "::parameters"),
    ("param_rule_removed", LIB, "if abs(n - BASE_PARAMS) > 0.02 * BASE_PARAMS:", "if False:", RF),
    ("cfg_for_first_match", "experiments/screens/qlib_screens.sh", '[ "$n" = 1 ] || return 1', '[ "$n" -ge 1 ] || return 1', CF + "::queue"),
    ("s003_extra_allowed", LIB, '"engine_fixed", "schedule.init_from"}', '"engine_fixed", "schedule.init_from", "optim.weight_decay"}', RF),
    ("s003_init_from_unchecked", LIB, "if init != want_i:", "if False:", RF),
    ("s003_branch_point_unchecked", LIB, "if init != want_i:",
     'if (init or "").rsplit("/", 1)[0] != (want_i or "").rsplit("/", 1)[0]:', RF),
    ("ind_file_unpinned", "experiments/screens/make_ind.py", "SEED, N, L = 20261003, 64, 128", "SEED, N, L = 20261004, 64, 128",
     CF + "::ind_file"),
    ("own_dir_unchecked", LIB, "    if os.path.basename(os.path.dirname(os.path.dirname(path))) != home:",
     "    if False:", RF),
    ("seeds_reversed", GEN, "s = 101 + i", "s = 102 - i", RF),
    ("ind_runs_dropped", GEN, 'if sid in ("S006", "S007") and g != 1.0:', "if False:", RF),
    ("stage2_priority_swapped", LIB, '2: ["S005", "S004", "S007", "S006"]', '2: ["S004", "S005", "S007", "S006"]', RF),
    ("s005_engine_not_in_reference", LIB, "    ref.update(engine(sid))\n", "", CF),
    ("harness_draws_when_qknorm_off", "harness/blocks.py", "        self.qk_norm = cfg.qk_norm\n",
     "        self.qk_norm = cfg.qk_norm\n        if not cfg.qk_norm:\n            torch.randn(1)\n", SF + "::isolation"),
    ("harness_refuses_mtp_1", "harness/mtp.py", "or mtp not in (0, 1):", "or mtp not in (0,):", CF + "::resolves"),
    ("flag_parity_drops_model_flags", FPY, "cfg=s.cfg.replace(**model)", "cfg=s.cfg", PF),
    ("flag_parity_drops_train_keys", FPY, 'over["train"] = {**over.get("train", {}), **train}',
     'over["train"] = dict(over.get("train", {}))', PF),
    ("flag_parity_grab_blind", FPY, "if any(w in m.lower() for w in LIMIT_WORDS):", "if False:", PF),
    ("flag_parity_arm_ignored", FPY, "return {**L.engine(sid), **arms[arm]}",
     "return {**L.engine(sid), **next(iter(arms.values()))}", PF),
    ("flag_parity_base_carries_arm", FPY, "        return L.engine(sid)\n",
     "        return {**L.engine(sid), **next(iter(arms.values()))}\n", PF),
    ("flag_parity_multi_arm_guess", FPY, 'assert len(arms) == 1, f"{sid} has arms', 'assert True, f"{sid} has arms', PF),
    ("flag_parity_model_flags_unchecked", FPY, 'return (got["model_flags"] == model', "return (True", PF),
    ("flag_parity_doc_attn_unchecked", FPY, 'got.get("doc_attn", "mask") == train["doc_attn"])', "True)", PF),
    ("flag_parity_mtp_unchecked", FPY, '(got.get("mtp") or {}).get("heads") == train["mtp"])', "True)", PF),
    ("flag_parity_mode_unchecked", FPY, 'and ("compile" in got) == (not r["arm"].startswith("eager")))', "and True)", PF),
    ("flag_parity_pass_ignores_flag", FPY, "rc == 0 and carried}", "rc == 0}", PF),
    ("flag_parity_pass_ignores_limit", FPY, 'bool(res["pass"]) and not msgs and', 'bool(res["pass"]) and', PF),
    ("smoke_scratch_unchecked", "experiments/screens/gate_smoke.py", "if not p.startswith(root):", "if False:", PF),
    ("smoke_reuses_out_dir", "experiments/screens/gate_smoke.py", "if os.path.isdir(out) and os.listdir(out):",
     "if False:", PF),
] + ANALYZER_MUTANTS
NF, S3B, S3C = ("test_screens_stage1_next.py", "experiments/screens/plans/stage1_s003B.txt",
                "experiments/S003_adamw/configs/s003_adamw_e3_")
MUTANTS += [   # STAGE 1 SELECTION A RESULT (2026-10-05): the stage B configs and plan written from the recorded picks
    ("s003B_plan_drops_r8", S3B, "train s003_adamw_e3_r8_b250M\n", "", NF),
    ("s003B_plan_runs_past_its_mark", S3B, "mark SCREENS S003 STAGE B DONE\n",
     "mark SCREENS S003 STAGE B DONE\ntrain base_s101\n", NF),
    ("s003B_plan_no_wait", S3B, "wait_mark SCREENS SCREENS STAGE 1 SELECTION A DONE\n", "", NF),
    ("s003B_config_wrong_r", S3C + "r4_b62M.yaml", "embed_lr: 0.012, scalar_lr: 0.012", "embed_lr: 0.006, scalar_lr: 0.006", NF),
    ("s003B_branch_off_another_trunk", S3C + "r2_b125M.yaml", "s003_adamw_e3_r2_trunk/", "s003_adamw_e3_r1_trunk/", NF),
    ("current_plan_out_of_sequence", "experiments/screens/plans/CURRENT", "# Seed plans come from screens.py seeds.\n",
     "# Seed plans come from screens.py seeds.\nstage3_select\n# ", CF + "::registered_order"),
    # (until STAGE 2 LAUNCH CHECK, 2026-10-06, this mutant named stage2_select, which ORDER now reaches; then
    # stage2_seeds, which the stage 2 autopilot's commit reaches; ORDER has no plan after stage2_seeds)
]
HRS, HF, RO = "experiments/screens/screens_hours.py", "test_screens_hours.py", "test_s005_row_order.py"
MUTANTS += [   # STAGE 2 READINESS (2026-10-05): the hours count each run once, smoke factors, S003 measured arms
    ("hours_measured_double_counted", HRS, "        if key not in seen:   ", "        if True:   ", HF),
    ("hours_cap_ignores_measured", HRS, 'cap = AL.cap_cut(t["queued"], mr + mo, cap=c)', 'cap = AL.cap_cut(t["queued"], cap=c)', HF),
    ("hours_other_not_counted", HRS, 'cap = AL.cap_cut(t["queued"], mr + mo, cap=c)', 'cap = AL.cap_cut(t["queued"], mr, cap=c)', HF),
    ("hours_assumed_factors", HRS, 'return SMOKE["BASE"] / SMOKE[(sid, arm)] if (sid, arm) in SMOKE else 1.0',
     'return {"S004": 1.1, "S005": 1.1, "S006": 1.3}.get(sid, 1.0)', HF),
    ("hours_smoke_value_not_logged", HRS, '("S005", "forget"): 85_113', '("S005", "forget"): 85_131', HF),
    ("hours_own_base_unfactored", HRS, '(sid, "base", x): (sid, full(sid, "base"))', '(sid, "base", x): (sid, full(None, None))', HF),
    ("hours_s003_plus15", HRS, '("S003", tag_h[t]) for pt in pts', '("S003", run_h(8776) / 4) for pt in pts', HF),
    ("hours_stage_c_kept_at_rb1", HRS, 'pts += [] if r_b == 1 else [("C", g) for g in STAGE_C_G]',
     'pts += [("C", g) for g in STAGE_C_G]', HF),
    ("hours_extension_takes_a_slot", HRS, '(sid, m["arm"], "g", g) if g in (0.5, 1.0, 2.0) else None)',
     '(sid, m["arm"], "g", min(max(g, 0.5), 2.0)))', HF),
    ("hours_lock_from_wait", HRS, 'if msg.startswith("gpu.lock held"):', 'if msg.startswith("waiting for gpu.lock"):', HF),
    # S005's micro 8 x accum 2 row-order test (S005 notes ENGINE): harness mutants on the scratch copy only
    ("loader_window_rng_by_micro", "harness/data.py", "default_rng([self.seed, self._w, 11])",
     "default_rng([self.seed, self._w, 11, self.B])", RO),
    ("loader_micro_rows_reversed", "harness/data.py", "collate_rows([self._next_unit() for _ in range(self.B)])",
     "collate_rows([self._next_unit() for _ in range(self.B)][::-1])", RO),
    ("trainer_micro_batches_reversed", "harness/trainer.py", "[self.loader.next_batch() for _ in range(self.grad_accum)]",
     "[self.loader.next_batch() for _ in range(self.grad_accum)][::-1]", RO + "::trainer"),
    ("trainer_loss_per_micro_batch", "harness/trainer.py", "(obj / max(1, n_sup)).backward()",
     '(obj / max(1, int((b["tgt"] != -100).sum()))).backward()', RO + "::trainer"),
    ("s005_config_micro_4x4", "experiments/S005_forget_gate/configs/s005_forget_g2_s1.yaml",
     "micro_batch: 8, grad_accum: 2", "micro_batch: 4, grad_accum: 4", RO + "::16_rows"),
]
CF2, S3Cp, S3Cc = ("test_screens_s003_stage_c.py", "experiments/screens/plans/stage1_s003C.txt",
                   "experiments/S003_adamw/configs/s003_adamw_e")
MUTANTS += [   # S003 STAGE B RESULT (2026-10-05): stage C's configs and plan from r_B 2, the entry, the measured hours
    ("s003C_plan_drops_g2_b250M", S3Cp, "train s003_adamw_e6_r2_b250M\n", "", CF2),
    ("s003C_plan_runs_past_its_mark", S3Cp, "mark SCREENS S003 STAGE C DONE\n",
     "mark SCREENS S003 STAGE C DONE\ntrain base_s101\n", CF2),
    ("s003C_plan_waits_on_the_wrong_mark", S3Cp, "wait_mark SCREENS SCREENS S003 STAGE B DONE\n",
     "wait_mark SCREENS SCREENS STAGE 1 SELECTION A DONE\n", CF2),
    ("s003C_config_r1", S3Cc + "6_r2_b62M.yaml", "embed_lr: 0.012, scalar_lr: 0.012", "embed_lr: 0.006, scalar_lr: 0.006", CF2),
    ("s003C_config_g_not_applied", S3Cc + "1.5_r2_trunk.yaml", "lr: 0.0015, embed_lr", "lr: 0.003, embed_lr", CF2),
    ("s003C_branch_off_stage_b_trunk", S3Cc + "1.5_r2_b125M.yaml", "s003_adamw_e1.5_r2_trunk/", "s003_adamw_e3_r2_trunk/", CF2),
    ("s003_stage_c_read_at_r1", AN, 'out["C"] = e2pick.stage(runs, "C", a["pick"], b["pick"])',
     'out["C"] = e2pick.stage(runs, "C", a["pick"], 1.0)', CF2),
    ("s003B_entry_value_typo", "experiments/SCREENS.txt", "2     1.16436 / 1.39911", "2     1.16463 / 1.39911", CF2),
    ("hours_stage_b_run_missing", "experiments/screens/measured_hours.tsv",
     "run\ts003_adamw_e3_r8_b250M\t0.08528\t2026-10-05 12:56:41\t2026-10-05 13:01:48\tqueue_screens.txt\n", "", CF2),
    ("hours_stage_b_end_time_typo", "experiments/screens/measured_hours.tsv", "2026-10-05 12:37:24", "2026-10-05 12:39:24", CF2),
]
S2S, CFT = "test_screens_stage2_seed_state.py", "experiments/screens/tests/test_screens_configs.py"
MUTANTS += [   # the stage2_seeds state the stage 2 autopilot commits: what the pinning tests accept (stage2_seed_configs)
    ("s2seeds_check_not_required", CFT, "assert len(find(r)) == 1 and check(find(r)[0]) == [], r",
     "assert len(find(r)) == 1, r", S2S),
    ("s2seeds_any_run_accepted", CFT, "assert set(runs) - new <= OWN_BASES and len(runs)", "assert len(runs)", S2S),
    ("s2seeds_no_wait_line_needed", CFT, 'assert lines[1] == seeds2_wait() and ', "assert ", S2S),
    ("s2seeds_two_picks_for_any_arm", CFT, 'len(by_g) == 2 and 1.0 in by_g and sid in ("s006", "s007"))',
     "len(by_g) == 2)", S2S),
    ("s2seeds_one_seed_enough", CFT, "assert all(v == {101, 102} for v in by_g.values()) and", "assert", S2S),
]
from mutants_s003c import MUTANTS_S003C  # noqa: E402  (S003 STAGE C RESULT: seed configs and plan, entry, hours)
MUTANTS += MUTANTS_S003C
from mutants_s2launch import MUTANTS_S2LAUNCH  # noqa: E402  (STAGE 1 SEEDS DONE / STAGE 2 LAUNCH CHECK)
MUTANTS += MUTANTS_S2LAUNCH
from mutants_s1v import MUTANTS_S1V  # noqa: E402  (STAGE 1 VERDICTS)
from mutants_fix import MUTANTS_FIX  # noqa: E402  (the 2026-10-06 corrections of STAGE 1 VERDICTS and the launch entry)
MUTANTS += MUTANTS_S1V + MUTANTS_FIX
from mutants_s2select import MUTANTS_S2SELECT  # noqa: E402  (STAGE 2 SELECTION RESULT: S006's extension, hours, cap)
MUTANTS += MUTANTS_S2SELECT
from mutants_s2seeds import MUTANTS_S2SEEDS  # noqa: E402  (S006 EXTENSION RESULT / STAGE 2 SEEDS LAUNCH CHECK)
MUTANTS += MUTANTS_S2SEEDS
from mutants_s006r import MUTANTS_S006R  # noqa: E402  (AMENDMENT S006-REINSTATE: the waiter, the reinstated state)
MUTANTS += MUTANTS_S006R
from mutants_basediag import MUTANTS_BASEDIAG  # noqa: E402  (AMENDMENT BASE-DIAG: the chain waiter, the BASE runs)
MUTANTS += MUTANTS_BASEDIAG
from mutants_replay import MUTANTS_REPLAY  # noqa: E402  (AMENDMENT BASE-REPLAY: the run-name rule, the replays)
MUTANTS += MUTANTS_REPLAY
from mutants_sat import MUTANTS_SAT  # noqa: E402  (2026-10-10: CAP-FLAG, ONSET RULE CODE, DEVIATION 1, S006 trigger)
MUTANTS += MUTANTS_SAT
from mutants_c6diag import MUTANTS_C6DIAG  # noqa: E402  (AMENDMENT C6-DIAG: diagnostics runner and queue, E3 Part 4d)
MUTANTS += MUTANTS_C6DIAG
from mutants_integ import MUTANTS_INTEG  # noqa: E402  (INTEGRATION 2026-10-10: replay_waiter.sh, the entries' numbers)
MUTANTS += MUTANTS_INTEG
from mutants_vfix import MUTANTS_VFIX  # noqa: E402  (CORRECTIONS AFTER THE W1 VERIFY: onset diag lines, 20M budget)
MUTANTS += MUTANTS_VFIX
from mutants_cap31 import MUTANTS_CAP31  # noqa: E402  (AMENDMENT CAP-31: the 31 h cap, Max's answer, the hours)
MUTANTS += MUTANTS_CAP31
from mutants_regreplay import MUTANTS_REGREPLAY  # noqa: E402  (models/registry.jsonl: stage2_replay's 3 runs)
MUTANTS += MUTANTS_REGREPLAY
from mutants_s2rules import MUTANTS_S2RULES  # noqa: E402  (stage 2 verdict step: C6-DIAG reading rule, BASE-REPLAY)
MUTANTS += MUTANTS_S2RULES
from mutants_s2v import MUTANTS_S2V  # noqa: E402  (STAGE 2 VERDICTS: outputs, copies, writer, prose)
MUTANTS += MUTANTS_S2V
from mutants_closed import MUTANTS_CLOSED  # noqa: E402  (BATCH 1 CLOSED: plans/CURRENT off stage2_replay for E3 Part 3)
MUTANTS += MUTANTS_CLOSED
from mutants_capremoved import MUTANTS_CAPREMOVED  # noqa: E402  (AMENDMENT CAP-REMOVED: no cap, hours only)
MUTANTS += MUTANTS_CAPREMOVED
from mutants_robust import MUTANTS_ROBUST  # noqa: E402  (AMENDMENT SEEDS-103-105: robustness configs, plan, C6, waiter)
MUTANTS += MUTANTS_ROBUST
from mutants_rbverify import MUTANTS_RBVERIFY  # noqa: E402  (SEEDS-103-105 after its check: NEW-INIT SD, locks)
MUTANTS += MUTANTS_RBVERIFY
from mutants_rbread import MUTANTS_RBREAD  # noqa: E402  (SEEDS-103-105's reading code, NEW-INIT-SD ANSWER)
MUTANTS += MUTANTS_RBREAD
from mutants_rclosed import MUTANTS_RCLOSED  # noqa: E402  (ROBUSTNESS CLOSED: CURRENT off robustness_k5, 33 lines)
MUTANTS += MUTANTS_RCLOSED

def copy_tree(dst: str) -> None:
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    shutil.copytree(os.path.join(ROOT, "harness"), os.path.join(dst, "harness"), ignore=ign)
    for rel in ["experiments/E2_lr_transfer/configs", "experiments/E3_seed_noise/configs", "experiments/screens",
                "experiments/E3_seed_noise/out"] + \
            [os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "experiments", "S00?_*"))]:
        shutil.copytree(os.path.join(ROOT, rel), os.path.join(dst, rel), ignore=ign)
    shutil.copytree(os.path.join(ROOT, "data_prep"), os.path.join(dst, "data_prep"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests", "stats"))
    for rel in ("experiments/E2_lr_transfer/results.json", "experiments/E2_lr_transfer/preflight.py",
                "experiments/E2_lr_transfer/e2plan.py", "experiments/E2_lr_transfer/e2pick.py",
                "experiments/E2_lr_transfer/queue_lib.sh", "experiments/E2_lr_transfer/bpb_lines.py", "models/registry.jsonl",
                "experiments/E3_seed_noise/results.json", "experiments/E3_seed_noise/e3analyze.py",
                "experiments/E3_seed_noise/e3analyze_4d.py", "tokenizer/spec.py",
                "experiments/E3_seed_noise/results_part4d.json", "experiments/E3_seed_noise/notes.txt",
                "experiments/E3_seed_noise/results_part3.json", "PLAN.md",
                "experiments/SCREENS.txt",
                "tokenizer/v0/tok_v0_8k.json", "tokenizer/v0/tok_v0_manifest.json", "corpus/oodh.py", "corpus/sample_plan.py"):
        os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), os.path.join(dst, rel))


def run_tests(dst: str, spec: str) -> int:
    f, _, k = spec.partition("::")
    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
           os.path.join(dst, "experiments", "screens", "tests", f)] + (["-k", k] if k else [])
    return subprocess.run(cmd, cwd=dst, capture_output=True, text=True, timeout=900).returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    work = a.scratch or tempfile.mkdtemp(prefix="screens_mut_")
    todo = [m for m in MUTANTS if not a.only or m[0] in a.only.split(",")]
    clean = os.path.join(work, "clean")
    shutil.rmtree(clean, ignore_errors=True)
    copy_tree(clean)
    for spec in sorted({m[4] for m in todo}):
        rc = run_tests(clean, spec)
        print(f"unmutated {spec}: {'pass' if rc == 0 else 'FAIL rc %d' % rc}", flush=True)
        if rc != 0:
            return 2
    survived = []
    for name, rel, old, new, spec in todo:
        dst = os.path.join(work, name)
        shutil.rmtree(dst, ignore_errors=True)
        copy_tree(dst)
        p = os.path.join(dst, rel)
        txt = open(p).read()
        if txt.count(old) != 1:
            print(f"INVALID {name}: the old text occurs {txt.count(old)} times in {rel}")
            survived.append(name)
            continue
        open(p, "w").write(txt.replace(old, new))
        rc = run_tests(dst, spec)
        print(f"{'killed  ' if rc != 0 else 'SURVIVED'} {name} ({spec}, rc {rc})", flush=True)
        if rc == 0:
            survived.append(name)
        shutil.rmtree(dst, ignore_errors=True)
    print(f"{len(todo) - len(survived)} of {len(todo)} killed" + (f"; survived: {survived}" if survived else ""))
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
