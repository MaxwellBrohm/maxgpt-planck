"""Mutants for SCREENS.txt AMENDMENT SEEDS-103-105's reading code with AMENDMENT NEW-INIT-SD ANSWER (2026-11-29):
robust_read_lib.py, robust_read.py and the answer entry, each read by test_robust_read.py. Read by mutation_screens.py
(name, file, old, new, test file); each must make the named tests fail.
"""
SX = "experiments/screens/"
LB, IO, TX = SX + "robust_read_lib.py", SX + "robust_read.py", "experiments/SCREENS.txt"
T = "test_robust_read.py"
MUTANTS_RBREAD = [
    # robust_read_lib.py: the SDs and the answer
    ("rr_init_without_sqrt2", LB, 'rule1[m][NI]["ref_rel"] / math.sqrt(2)', 'rule1[m][NI]["ref_rel"]', T),
    ("rr_init_at_df7", LB, '"df": int(rule1[m][NI]["df"])', '"df": int(part1[m]["df"])', T),
    ("rr_new_init_labels_at_sigma_seed", LB, "p3n if cls == \"new init\" else p1, u)", "p1, u)", T),
    ("rr_no_sigma_seed_beside", LB, 'if cls == "new init" and c["readings"]:', "if False:", T),
    ("rr_reread_at_sigma_seed", LB, 'r = AL.contrast(arm, base, "new init", p3n, u)', 'r = AL.contrast(arm, base, "new init", p1, u)', T),
    ("rr_underpowered_always", LB, '(["underpowered"] if any(larger.values()) else [])', '["underpowered"]', T),
    ("rr_underpowered_chat_only", LB, "for k in DECIDED}", 'for k in ("CHAT",)}', T),
    ("rr_s001_read_as_sia", LB, '"S001.nogate": ("new init",', '"S001.nogate": ("SIA",', T),
    # the seeds and the runs
    ("rr_seed_filter_ignored", LB,     # both filters: the BASE filter alone already limits the contrast to the seeds
     "a = {s: arm[s] for s in seeds if arm.get(s) is not None}\n        b = {s: base[s] for s in seeds if base.get(s) is not None}",
     "a = {s: v for s, v in arm.items() if v is not None}\n        b = {s: v for s, v in base.items() if v is not None}", T),
    ("rr_k3_seeds_wrong", LB, "(101, 102, 103, 104, 105), (103, 104, 105)", "(101, 102, 103, 104, 105), (101, 102, 103)", T),
    ("rr_missing_not_labelled", LB, "        if miss:\n", "        if False:\n", T),
    ("rr_s003_other_lr", LB, '"s003_adamw_e3_r2_s{}"', '"s003_adamw_e3_r1_s{}"', T),
    ("rr_s006_verdict_from_g1", LB, '"s006_mtp_g2_s{}"', '"s006_mtp_g1_s{}"', T),
    ("rr_s005_shared_base", LB, '"s005_forget_g1_s{}", "s005_base_s{}"', '"s005_forget_g1_s{}", "base_s{}"', T),
    ("rr_shared_includes_s005", LB, 'tuple(k for k, v in CONTRASTS.items() if v[2] == "base_s{}")', "tuple(CONTRASTS)", T),
    # C4's checks, the re-reads and Holm
    ("rr_same_init_never_rereads", LB, 'if not all(x["ok"] for x in chk.values()):', "if False:", T),
    ("rr_pooled_never_rereads", LB, 'if not all(x["ok"] for x in pooled.values()):', "if False:", T),
    ("rr_pooled_labelled_same_init", LB, "u, FAILED_POOLED)", "u, FAILED_SAME)", T),
    ("rr_holm_at_k3", LB, 'for k, c in res.items() if c["readings"]} if holm else {}',
     'for k, c in res.items() if c["readings"]}', T),
    ("rr_holm_on_prose", LB, 'ps = {k: c["readings"]["CHAT"]["p_two_sided"]', 'ps = {k: c["readings"]["PROSE"]["p_two_sided"]', T),
    # AGREE / DISAGREE
    ("rr_nominate_not_confirmed_lost", LB, '    if k2 == "NOMINATE":\n', "    if False:\n", T),
    ("rr_nominated_only_lost", LB, '    if kx == "NOMINATE":\n', "    if False:\n", T),
    ("rr_label_always_agrees", LB, "    if k2 == k5:\n", "    if True:\n", T),
    # robust_read.py
    ("rr_k3_reads_five_seeds", IO, '"k3": RL.read_set(vals, RL.SEEDS3,', '"k3": RL.read_set(vals, RL.SEEDS5,', T),
    ("rr_onset_at_two_seeds", IO, 'p = {"seeds": {c: list(RL.SEEDS5) for c', 'p = {"seeds": {c: list(RL.SEEDS5[:2]) for c', T),
    ("rr_trigger_fires_at_k5", IO, '{"k5_earlier": early, "fires": False,', '{"k5_earlier": early, "fires": early,', T),
    ("rr_trigger_never_flagged", IO, 'early = on["contrasts"].get("S006.mtp", {}).get("label") == "EARLIER"', "early = False", T),
    ("rr_c6_one_record", IO, "rec_new if n in ROBUST_C6 else rec_old", "rec_old", T),
    ("rr_c6_two_seeds", IO, "    seeds = list(RL.SEEDS5)\n    cr =", "    seeds = list(RL.SEEDS5[:2])\n    cr =", T),
    ("rr_s005_flag_not_k5", IO, 'chat = k5["contrasts"]["S005.forget"].get("readings", {}).get("CHAT", {}).get("label")',
     'chat = "BETTER"', T),
    ("rr_sink_positive_is_negative", IO, "per[s] and per[s][i] > 0]", "per[s] and per[s][i] < 0]", T),
    ("rr_replay_on_s005", IO, 'B.relabel(c, dmap) if k in RL.SHARED else "not applicable"', "B.relabel(c, dmap)", T),
    ("rr_replay_sign", IO, 'dmap = {k: r["D"]["value"] if', 'dmap = {k: -r["D"]["value"] if', T),
    ("rr_rc12_guard_removed", IO, "    A.rc12_guard(runs)\n    k2,", "    k2,", T),
    ("rr_pin_unchecked", IO, "if want is not None and got != want:", "if False:", T),
    ("rr_unpinned_accepted", IO, "    if want is None:\n        raise", "    if False:\n        raise", T),
    ("rr_k3_disagree_not_flagged", IO, 'for x in ("at_k5", "at_k3") if', 'for x in ("at_k5",) if', T),
    ("rr_c6_k2_from_k5", IO, 'la, lb = a.get("label") or a["reading"],', 'la, lb = b.get("label") or b["reading"],', T),
    ("rr_onset_k5_from_k2", IO, 'onset_label(onsets["contrasts"][k])', 'onset_label(k2["onsets"]["contrasts"][k])', T),
    ("rr_record_missing_ok", IO, "    if miss or extra:\n", "    if extra:\n", T),
    ("rr_record_any_file", IO, "if not m or m.group(3) != FINAL:", "if not m:", T),
    ("rr_record_twice_ok", IO, "        if m.group(2) in ck:\n", "        if False:\n", T),
    ("rr_record_reads_worktree", IO, 'hashlib.sha256(git(repo, "show", f"{full}:{q}"))',
     "hashlib.sha256(open(os.path.join(repo, q), \"rb\").read())", T),
    # the answer entry
    ("rr_ans_words", TX, '"The E3 Part 3 one (Recommended)"', '"The E3 Part 1 one (Recommended)"', T),
    ("rr_ans_time", TX, "19:34:53 UTC", "19:34:35 UTC", T),
    ("rr_ans_thr", TX, "sqrt(5) = 0.356% / 0.261%", "sqrt(5) = 0.356% / 0.262%", T),
    ("rr_ans_digits", TX, "so 0.35576% and", "so 0.35577% and", T),
    ("rr_ans_sha", TX, "17b1614d0e0f2633..., rule1", "17b1614d0e0f2634..., rule1", T),
    ("rr_ans_scope", TX, "S001's reference SD, and the SD a failed C4\n    check re-reads at", "S001's reference SD", T),
]
