"""Mutants for batch 2's tools added 2026-10-19 (the SEQUENTIAL RULE in analyze2_lib and screens2_seq, the pooled check,
analyze2's I/O, the B6 readings, the registry's contrasts and look-2 gating, the queue, waiter, sampler, fingerprint, Q2,
the boot draft and diag_runner2). Read by mutation_screens2.py with MUTANTS_SCREENS2; each must make its test file fail.
"""
SX = "experiments/screens/"
SEQ, A2, POOL, Z, B6 = SX + "screens2_seq.py", SX + "analyze2_lib.py", SX + "analyze2_pool.py", SX + "analyze2.py", SX + "analyze2_b6.py"
REG, LIB2, GEN2, TXT = SX + "screens2_reg.py", SX + "screens2_lib.py", SX + "screens2.py", SX + "screens2_text.py"
QU, WT, SM, FP, Q2 = SX + "queue_screens2.sh", SX + "screens2_waiter.sh", SX + "gpu_sampler2.py", SX + "fingerprint2.py", SX + "s017_q2.py"
D2, DR2 = SX + "diag2_lib.py", SX + "diag_runner2.py"
TA, TP, TI, T6, TL = "test_analyze2.py", "test_analyze2_pool.py", "test_analyze2_io.py", "test_analyze2_b6.py", "test_screens2_look2.py"
TQ, TS, TD = "test_queue_screens2.py", "test_s017_q2_sampler.py", "test_diag_runner2.py"
MUTANTS_SCREENS2B = [
    # the PROSE guard (round 2, M2) and the looks
    ("g_guard_raised", SEQ, "    thr, delta = t_ppf(1 - ALPHA, df) * se, A.DELTA * base_mean\n    better = -dbar > thr and sum(x < 0",
     "    thr, delta = 1.2 * t_ppf(1 - ALPHA, df) * se, A.DELTA * base_mean\n    better = -dbar > thr and sum(x < 0", TA),
    ("g_guard_look2_all_ten", SEQ, "    need = k if look == 1 else sign_min(k)", "    need = k", TA),
    # B4 (3) and the FLOOR (round 3, N1, N3)
    ("a_floor_new_init_only", A2, "            cands = [cls_sd, ref_sd(\"new init\", key, noise, part3, u)]",
     "            cands = [ref_sd(\"new init\", key, noise, part3, u)]", TA),
    ("a_threshold_floor_off", A2, "    return (max(rel, floor / c), df)", "    return (rel, df)", TA),
    ("a_pool_naive_df", A2, 'cands.append((pool_failed[key]["sd_rel"], int(pool_failed[key]["df_eff"])))',
     'cands.append((pool_failed[key]["sd_rel"], 48))', TA),
    ("a_look1_failure_carried", A2, "        r = A.residuals(c, key)\n        if len(r) < 2:\n            continue\n        df = len(r) - 1",
     "        r = A.residuals(c, key)[:5]\n        if len(r) < 2:\n            continue\n        df = len(r) - 1", TA),
    ("a_extends_always", A2, '    c["extends"] = look == 1 and Q.extends(c["verdict"])', '    c["extends"] = look == 1', TA),
    ("a_look2_extends", A2, '    c["extends"] = look == 1 and Q.extends(c["verdict"])', '    c["extends"] = Q.extends(c["verdict"])', TA),
    ("a_k1_extends", A2, '            return {**c, "extends": False, "final": False, "labels": c["labels"] + [FLAG_K1]}',
     '            return {**c, "extends": True, "final": False, "labels": c["labels"]}', TA),
    ("a_holm_no_note", A2, "        if (looks or {}).get(n) == 2:", "        if False:", TA),
    ("a_tier0_k10", A2, "    seeds = [s for s in Q.SEEDS1 if s in arm", "    seeds = [s for s in Q.SEEDS1 + Q.SEEDS2 if s in arm", TA),
    ("a_combined_any", A2, '    if not bpb.get("final"):', "    if False:", TA),
    ("a_pool_any_class", A2, 'if cls == "SIA" and not v["ok"]}', 'if not v["ok"]}', TA),
    ("a_s021_runs", A2, '"S021 H1": {"test": "P-020\'s toy reading for PaTH (T001\'s toy)", "*": NOTRUN}',
     '"S021 H1": {"test": "P-020\'s toy reading for PaTH (T001\'s toy)", "*": RUNS}', TA),
    ("a_v1_tie_unlisted", A2, '"NOMINATE": RUNS,\n                "TIE": S020_TIE},\n    "S020 V2"', '"NOMINATE": RUNS},\n    "S020 V2"', TA),
    # the pooled check (round 3, N1)
    ("p_chi2_bound", POOL, '        lim = bound["bound"] * u * noise[A.METRICS[key]]["SD_d_rel"]',
     '        lim = A.sd_bound(df) * u * noise[A.METRICS[key]]["SD_d_rel"]', TP),
    ("p_look2_seeds", POOL, "        seeds = [s for s in c[\"seeds\"] if 101 <= s <= 105]", "        seeds = list(c[\"seeds\"])", TP),
    ("p_df_eff_naive", POOL, "    return sum(len(c[\"pairs\"]) - 1 for c in struct), float(np.trace(a) ** 2 / np.trace(a @ a))",
     "    return sum(len(c[\"pairs\"]) - 1 for c in struct), float(sum(len(c[\"pairs\"]) - 1 for c in struct))", TP),
    ("p_quantile_90", POOL, "np.quantile(v, 0.95)", "np.quantile(v, 0.90)", TP),
    ("p_diverged_kept", POOL, '    if any(len(A.residuals(read[n], "CHAT")) < 2 for n in names):',
     '    if False and any(len(A.residuals(read[n], "CHAT")) < 2 for n in names):', TP),
    # analyze2.py's I/O
    ("z_pool_interim", Z, "    elif all(c in done for c in R.SIA_POOL):", "    elif any(c in done for c in R.SIA_POOL):", TI),
    ("z_sia_before_pool", Z, '        if cls == "SIA" and c in R.CONTRASTS and pooled is None:', "        if False:", TI),
    ("z_reported_pooled", Z, "u, 1, pooled if c in R.CONTRASTS else None)", "u, 1, pooled)", TI),
    ("z_replay_gate_off", Z, '    if gate["flag"]:\n        out["flag"]', '    if False:\n        out["flag"]', TI),
    ("z_look2_replays_skipped", Z, "        if not ok:\n            out[\"unread\"][c]", "        if False:\n            out[\"unread\"][c]", TI),
    ("z_fingerprint_ignored", Z, "FP.key(FP.load(os.path.join(runs, x))) == FP.key(FP.load(os.path.join(runs, a)))), None)",
     "True), None)", TI),
    ("z_entry_filled", Z, '"entry": ""}', '"entry": "auto"}', TI),
    # B6 readings
    ("b_sigma_always_base2", B6, '        sig = sig_b if ref == "BASE" else AL.onset_sigma(', '        sig = sig_b if True else AL.onset_sigma(', T6),
    ("b_c6_pool_skipped", B6, '    fam = [c for c in R.SIA_POOL if c in res and res[c]["reading"] == "rule"]', "    fam = []", T6),
    ("b_c6_own_check_off", B6, '        chk["ok"] = own <= chk["limit"]', '        chk["ok"] = True', T6),
    # the registry and look-2 gating
    ("r_d2_ref_base", REG, '"S018 D2": ("S018.smear7", "S018.base7", "SIA")', '"S018 D2": ("S018.smear7", "BASE", "SIA")', TL),
    ("r_s017_new_init", REG, '"S017": ("S017.span", "BASE", "SIA")', '"S017": ("S017.span", "BASE", "new init")', TL),
    ("r_seed106_free", REG, "    return seed in SEEDS_L2 and bool(look2) and name in look2_runs(look2)", "    return seed in SEEDS_L2", TL),
    ("r_replay_any", REG, 'return seed == int(m["seed"]) and bool(look2) and m["run"] in replay_targets(look2)',
     'return seed == int(m["seed"])', TL),      # re-anchored 2026-12-03 (critique round 6: the REPLAY ANCHOR)
    ("r_rerun_arms", REG, '        return seed in SEEDS_L2 and bool(look2) and m["run"] in references(look2, seed)',
     '        return seed in SEEDS_L2 and bool(look2) and m["run"] in look2_runs(look2)', TL),
    ("r_arms_first", REG, "        for r in [p[1] for p in pairs] + [p[0] for p in pairs]:",
     "        for r in [p[0] for p in pairs] + [p[1] for p in pairs]:", TL),
    ("r_no_base2_replay", REG, '    out = ["base2_s101"] if look2.get("extends") else []', "    out = []", TL),
    ("l_one_setting_off", LIB2, '        if sid == gsid and len({ENGINE2.get(f"{gsid}.{a}") for a in arms}) != 1:', "        if False:", TL),
    ("l_has_code_always", LIB2, '    return all(k.split(".", 1)[1] in known for k in SCREENS2[sid]["arms"][arm] if k.startswith("model."))',
     "    return True", "test_screens2_s021.py"),   # 2026-11-21: TL could no longer kill it once path_attn existed
    ("g_wait_form", GEN2, '    lines += [f"wait_mark SCREENS2 {wait}"] if wait else []', '    lines += [f"wait_mark {wait}"] if wait else []', TL),
    ("g_replays_after", GEN2, '    runs += [run_config(r, p, ": look 2 (SEQUENTIAL RULE)") for r in R.look2_runs(lk)]',
     '    runs = [run_config(r, p, ": look 2 (SEQUENTIAL RULE)") for r in R.look2_runs(lk)] + runs', TL),
    ("t_old_family", TXT, "Holm over batch 2's 19 contrasts", "Holm over batch 2's 13 contrasts", TL),
    # the queue, its watcher, the sampler, the fingerprint and Q2
    ("q_no_fingerprint", QU, '    fingerprint "$out" 2>> "$out/fingerprint.err"; rc=$?', "    rc=0", TQ),
    ("q_gate_off", QU, '    why=$($PY "$SX/fingerprint2.py" gate "$OUT" "$name") || {', '    why=ok || {', TQ),
    ("q_no_sampler", QU, '        sampler_start "$out" "$cfg"\n', "        :\n", TQ),
    ("q_check_skipped", QU, '    ( cd "$SX" && $PY screens2.py check "$name" )', "    ( true )", TQ),
    ("q_batch1_log", QU, 'exec >> "$OUT/queue_screens2.txt" 2>&1', 'exec >> "$OUT/queue_screens.txt" 2>&1', TQ),
    ("w_again_any_end", WT, '            if printf \'%s\\n\' "$prev" | grep -aqE "^$TS gpu.lock not free after 2 h$"; then echo "AGAIN [$last]"',
     '            if true; then echo "AGAIN [$last]"', TQ),
    ("s_nothing_own", SM, '        p["own"] = any(m and m in p["cmd"] for m in mine)', '        p["own"] = False', TS),
    ("fp_gate_any_fingerprint", FP, "key(load(os.path.join(root, x))) == key(fp)]", "True]", TS),
    ("fp_resume_overwrites", FP, "        if key(old) != key(fp):", "        if False:", TS),
    ("q2_switch_late", Q2, "UNTIL = 3815", "UNTIL = 4015", TS),
    ("q2_marks_ignored", Q2, '"marked": bool(oth["arm"] or oth["base"])}', '"marked": False}', TS),
    # diag_runner2 and diag2_lib
    ("d_flag_check_off", DR2, '    if ck.get("step") != STEP or (got or {}).get("d_model") != D or got != want:',
     '    if ck.get("step") != STEP or (got or {}).get("d_model") != D:', TD),
    ("d_d_halves_swapped", D2, 'zip("gu", w.chunk(2, dim=0))', 'zip("ug", w.chunk(2, dim=0))', TD),
    ("boot_draft_drift", SX + "boot2/45_screens2.sh", "NAME=screens2\n", "NAME=screens\n", "test_boot2.py"),
    ("d_no_dyn2", DR2, '    if c.mlp_act == "relu2" or c.hyper_connections or c.mos:', "    if False:", TD),
]
