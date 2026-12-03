"""Mutants for batch 2's S021 tools added 2026-11-21 (the engine setting gate, the smoke configs, the own-BASE check and
the C6 path2 job). Read by mutation_screens2.py with MUTANTS_SCREENS2 and MUTANTS_SCREENS2B; each must make its test
file fail."""
SX = "experiments/screens/"
LIB2, GEN2, Z, D2, DR2 = (SX + f for f in ("screens2_lib.py", "screens2.py", "analyze2.py", "diag2_lib.py",
                                          "diag_runner2.py"))
T = "test_screens2_s021.py"
KIT, TK = SX + "pc2/make_s2cuda_kit.sh", "test_s2cuda_kit.py"   # 2026-11-22, the PC kit builder
MUTANTS_SCREENS2C = [
    ("l_setting_first_off", LIB2, '    if f"{sid}.{arm}" in SETTING_FIRST and ENGINE2.get(f"{sid}.{arm}") not in SETTING_FIRST[f"{sid}.{arm}"]:\n'
     "        return False\n", "", T),
    ("l_check2_setting_off", LIB2, '    if sid and f"{sid}.{arm}" in SETTING_FIRST and ENGINE2.get(f"{sid}.{arm}") not in SETTING_FIRST[f"{sid}.{arm}"]:',
     "    if False:", T),
    ("g_smoke_in_checkout", GEN2, '    return not os.path.exists(os.path.join(root or L.ROOT, ".git"))', "    return True", T),
    ("g_smoke_any_setting", GEN2, "    if key not in L2.SETTING_FIRST or setting not in L2.SETTING_FIRST[key]:", "    if False:", T),
    ("z_own_base_ignored", Z, '            if ob["flag"]:', "            if False:", T),
    ("z_own_base_any_setting", Z, "    if setting != st:", "    if False:", T),
    ("z_own_base_holds_all", Z, "                done.discard(c)\n", "                done.clear()\n", T),
    ("d_no_path2_job", DR2, '    if c.path_attn or (s021 and run.startswith(f"base2{s021}_s")):', "    if c.path_attn:", T),
    ("d_path2_beta_all_tokens", D2, 'beta = mod.path.w_beta(a["x"], a.get("smear"))[1][real]',
     'beta = mod.path.w_beta(a["x"], a.get("smear"))[1].flatten(0, 1)', T),
    ("d_path2_distance_reversed", D2, "lag = (torch.arange(T, device=p.device)[:, None] - torch.arange(T, device=p.device)[None, :]).clamp_min(0)",
     "lag = (torch.arange(T, device=p.device)[None, :] - torch.arange(T, device=p.device)[:, None]).clamp_min(0)", T),
    # the CUDA kit builder (2026-11-22: its dry run found the zsh modifier bug; each must make test_s2cuda_kit.py fail)
    ("k_zsh_modifier", KIT, 'G show "${FULL}:harness/config.py"', 'G show "$FULL:harness/config.py"', TK),
    ("k_driver_from_worktree", KIT, 'G show "${FULL}:experiments/screens/pc2/s2cuda.sh" > "$OUT/s2cuda.sh"',
     'cp "$REPO/experiments/screens/pc2/s2cuda.sh" "$OUT/"', TK),
    ("k_no_path_check", KIT, 'G cat-file -e "${FULL}:harness/path.py" && G show "${FULL}:harness/model.py" | grep -q "path.draw" ||',
     "true ||", TK),
    ("k_ref_is_new", KIT, 'REF=$(G rev-parse "77ab43f^{commit}")', 'REF=$FULL', TK),
    # s2cuda.sh's control flow (2026-11-22; tests/test_s2cuda_dry.py runs the real script against fakes of the PC)
    ("c_e_rundir_kept", SX + "pc2/s2cuda.sh", '    rm -rf "$ROOTD/runs/SCREENS2/s021_path_g1_s1"', "    :", "test_s2cuda_dry.py"),
    ("c_e_ok_not_restored", SX + "pc2/s2cuda.sh", "    ok=$okb ", "    : ", "test_s2cuda_dry.py"),
    ("c_e_none_passes", SX + "pc2/s2cuda.sh", '[ "$s021" = none ] && ok=0', ":", "test_s2cuda_dry.py"),
    ("c_b_wants_0", SX + "pc2/s2cuda.sh", "[ $rc = 1 ] && grep -qx", "[ $rc = 0 ] && grep -qx", "test_s2cuda_dry.py"),
    ("c_stop_ignored", SX + "pc2/s2cuda.sh", 'say "s2cuda start; kit $(basename "$KIT"); work $(basename "$W")"\n'
     '[ -e "$P/STOP" ] && die "~/planck/STOP present"\n', 'say "s2cuda start; kit $(basename "$KIT"); work $(basename "$W")"\n',
     "test_s2cuda_dry.py"),
    # 2026-11-22 port review: step B wants the FAIL line (note 4), the busy-GPU guard is bounded (note 5)
    ("c_b_rc_only", SX + "pc2/s2cuda.sh", "[ $rc = 1 ] && grep -qx '\\[default_parity\\] FAIL' \"$W/results/B.txt\" || ok=0",
     "[ $rc = 1 ] || ok=0", "test_s2cuda_dry.py"),
    ("c_gpu_busy_unbounded", SX + "pc2/s2cuda.sh", '        [ $busy -ge 30 ] && die "GPU hot or busy at 30 checks under the lock"\n',
     "", "test_s2cuda_dry.py"),
    # smoke2.py's verdict (2026-11-22, port review finding 1: a 300-step smoke at log_every 10 could never pass)
    ("s_falling_40", SX + "smoke2.py", "MIN_LOG_RECORDS = 20\n", "MIN_LOG_RECORDS = 40\n", "test_smoke2.py"),
    ("s_falling_any_count", SX + "smoke2.py", "    if n < MIN_LOG_RECORDS:\n        return False\n", "", "test_smoke2.py"),
    ("s_falling_halves", SX + "smoke2.py", "    k = n // 3\n", "    k = n // 2\n", "test_smoke2.py"),
    ("s_falling_ends", SX + "smoke2.py", "return st.fmean(losses[:k]) > st.fmean(losses[-k:])", "return losses[0] > losses[-1]",
     "test_smoke2.py"),
    ("s_pass_not_falling", SX + "smoke2.py", 'finite and falling and fit == "ok" and reached', 'finite and fit == "ok" and reached',
     "test_smoke2.py"),
    ("s_pass_any_fit", SX + "smoke2.py", 'finite and falling and fit == "ok" and reached', "finite and falling and reached",
     "test_smoke2.py"),
    ("s_pass_no_selftest", SX + "smoke2.py", '"pass": rc == 0 and selftest is not None and', '"pass": rc == 0 and',
     "test_smoke2.py"),
    ("s_error_record_ok", SX + "smoke2.py", ' and not any("error" in r for r in log)\n', "\n", "test_smoke2.py"),
    ("s_switch_ignored", SX + "smoke2.py", 'reached = switch_step is None or (bool(recs) and recs[-1]["step"] > switch_step)',
     "reached = True", "test_smoke2.py"),
    # 2026-11-29, batch 2 kit fixes D: S019's two arms at v8 (ENGINE2), the 11-23 smoke's s019_acd over at micro 16
    # (retargeted 2026-12-02: the logged "S021.path": "m8" now follows S019's two entries on the next line)
    ("l_s019_engine_dropped", LIB2, ', "S019.ac": "v8", "S019.acd": "v8",\n', ",\n", "test_screens2.py"),
    ("l_s019_acd_alone", LIB2, ', "S019.ac": "v8", "S019.acd": "v8",\n', ', "S019.acd": "v8",\n', "test_screens2.py"),
    # 2026-11-30 review nit 2: a committed config drifting from check2 (S019's v8 train block deleted)
    ("y_s019_acd_engine_deleted", "experiments/S019_canon_acd/configs/s019_acd_g1_s1.yaml",
     "train: {micro_batch: 8, grad_accum: 2}\n", "", "test_screens2.py"),
    # 2026-11-30 review nit 1: step C runs the bitwise PaTH test on the 5070 and reads its kind of failure
    ("c_c_bits_dropped", SX + "pc2/s2cuda.sh",
     'timeout 1800 "$PY" -m pytest -q -p no:cacheprovider -rs test_screen2_path_speed.py > "$W/results/C_bits.txt" 2>&1\n',
     ': > "$W/results/C_bits.txt"\n', "test_s2cuda_dry.py"),
    ("c_c_bits_rc_ignored", SX + "pc2/s2cuda.sh", "[ $rc = 0 ] || ok=0\n[ \"$nsk\" = 0 ] || ok=0\n",
     "[ \"$nsk\" = 0 ] || ok=0\n", "test_s2cuda_dry.py"),
    ("c_c_bits_skips_ok", SX + "pc2/s2cuda.sh", '[ "$nsk" = 0 ] || ok=0\n', "", "test_s2cuda_dry.py"),
    ("c_c_bits_kinds_swapped", SX + "pc2/s2cuda.sh", "nch=$(grep -c '^E .*AssertionError: BITS CHANGED'",
     "nch=$(grep -c '^E .*AssertionError: BITS NONDETERMINISTIC'", "test_s2cuda_dry.py"),
]
