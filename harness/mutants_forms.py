"""SCREENS batch 2 mutants for S019 (Canon site D, model.canon "ACD"), S020 (model.smear_site, model.smear_value) and
S017's init isolation (experiments/S019_canon_acd, S020_smear_forms, S017_seqlen_curr notes.txt "Mutants"). Imported
at the end of mutants_batch2.py, which mutants.py imports (mutation_check.py --group b2_canond | b2_smear2 | b2_span).
Each is killed by the test files named in its tests list."""
from mutants import mut

FORMS = ["test_screen2_forms.py", "test_s3_leak.py", "test_model_mask.py", "test_decode.py"]
FRUN = ["test_screen2_forms_run.py"]
AD = ["test_attn_diag.py"]
# ---------------- S019 Canon site D ----------------
D_CALL = "conv(torch.cat([self.gate_proj(x), self.up_proj(x)], dim=-1), skip).chunk(2, dim=-1)"
mut("d_reads_next", "b2_canond", "blocks.py", D_CALL,
    "conv(torch.cat([self.gate_proj(x), self.up_proj(x)], dim=-1).roll(-1, 1), skip).chunk(2, dim=-1)",
    "site D reads t + 1 (a non-causal conv)", tests=FORMS)
mut("d_ignores_doc_starts", "b2_canond", "blocks.py", D_CALL,
    "conv(torch.cat([self.gate_proj(x), self.up_proj(x)], dim=-1), None).chunk(2, dim=-1)",
    "site D's taps reach across packed document starts", tests=FORMS)
mut("d_only_with_doc", "b2_canond", "blocks.py", "return self.mlp(h) if self.canon_d is None else",
    "return self.mlp(h) if self.canon_d is None or canon_skip is None else",
    "site D skipped on the doc=None path (the one bpb.py scores)", tests=FORMS)
mut("d_after_silu", "b2_canond", "blocks.py",
    "g, u = " + D_CALL + "\n        return self.down_proj(F.silu(g) * u)",
    "g, u = conv(torch.cat([F.silu(self.gate_proj(x)), self.up_proj(x)], dim=-1), skip).chunk(2, dim=-1)\n"
    "        return self.down_proj(g * u)", "site D on silu(gate), after the activation", tests=FORMS)
mut("d_chunks_swapped", "b2_canond", "blocks.py", "g, u = " + D_CALL, "u, g = " + D_CALL,
    "the conv's first half read as up and its second as gate", tests=FORMS)
mut("d_drawn_from_rng", "b2_canond", "blocks.py",
    "self.canon_d = CanonConv(2 * cfg.mlp_hidden, cfg.canon_kernel) if cfg.canon_d() else None",
    "self.canon_d = (torch.randn(1), CanonConv(2 * cfg.mlp_hidden, cfg.canon_kernel))[1] if cfg.canon_d() else None",
    "site D's build draws from the RNG (every later draw shifts: no longer SIA)", tests=FORMS)
mut("d_built_for_ac", "b2_canond", "config.py", 'return "D" in self.canon and self.mlp_hidden > 0',
    'return "C" in self.canon and self.mlp_hidden > 0', "site D built for canon AC (S004's arm changes)",
    tests=FORMS + FRUN)
mut("d_in_matrix", "b2_canond", "optim.py", 'elif ".canon_" in name:',
    'elif ".canon_d." in name:\n            out["matrix"].append((name, p))\n        elif ".canon_" in name:',
    "site D's kernel lands in NorMuon's matrix group", tests=FORMS)
mut("d_budget_omitted", "b2_canond", "budget.py", "n += cfg.canon_d() * 2 * cfg.mlp_hidden * cfg.canon_kernel",
    "n += 0", "count_analytic omits site D", tests=FORMS)
mut("d_decode_shares_c_cache", "b2_canond", "decode.py", '(i, "D"))', '(i, "C"))',
    "decode keeps one cache for sites C and D", tests=FORMS)
mut("d_one_branch", "b2_canond", "blocks.py", "self.canon_d = CanonConv(2 * cfg.mlp_hidden,",
    "self.canon_d = CanonConv(cfg.mlp_hidden,", "site D on one branch only (shape error or a wrong count)",
    tests=FORMS)
# ---------------- S020 smear forms ----------------
mut("post_before_norm", "b2_smear2", "blocks.py",
    'self.smear_key = cfg.smear_key and cfg.smear_site == "raw"\n'
    '        self.smear_post = cfg.smear_key and cfg.smear_site == "post_norm"',
    "self.smear_key = cfg.smear_key\n        self.smear_post = False",
    "post_norm smears the raw key (S007's form under the new flag)", tests=FORMS + AD)
POST = ("        if self.smear_post:                   # S020: the smear on the normalised key, before RoPE (every path)\n"
        "            k = self.smear(k, smear)\n")
PATHB = ("        if self.path is not None:             # S021: no RoPE; PaTH's logits on the mask and doc=None paths\n"
         "            w, beta = self.path.w_beta(x, smear)\n"
         "            out = path_attn_lib.attend(q, k, v, w, beta, mask, self.n_rep)\n"
         "            return self._out(out, x, B, T), v_local\n")   # 2026-11-21: S021's branch sits between MID and ROPE
ROPE = "        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)\n"
mut("post_dropped", "b2_smear2", "blocks.py", POST, "",
    "post_norm's smear dropped (the arm is BASE plus an unused alpha)", tests=FORMS)
MID = ("        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)\n        v_local = v\n"
       "        if self.has_vr and v1 is not None:\n            a1, a2 = self.vr_alpha[0], self.vr_alpha[1]\n"
       "            v = self.vr_scale * (a1 * v + a2 * v1) * torch.rsqrt(a1 * a1 + a2 * a2)\n")
mut("post_after_rope", "b2_smear2", "blocks.py", POST + MID + PATHB + ROPE,
    MID + PATHB + ROPE + "        if self.smear_post:\n            k = self.smear(k.transpose(1, 2), smear).transpose(1, 2)\n",
    "the post-norm smear after RoPE, not before it", tests=FORMS)
mut("post_only_with_doc", "b2_smear2", "blocks.py",
    "        if self.smear_post:                   # S020",
    "        if self.smear_post and smear is not None:  # S020", "no post-norm smear on the doc=None path", tests=FORMS)
mut("v_reads_next", "b2_smear2", "blocks.py", "            v = self.smear(v, smear, self.smear_beta)",
    "            v = v + self.smear_beta.view(-1, 1) * F.pad(v[:, 1:], (0, 0, 0, 0, 0, 1))",
    "the value smear reads v_(t+1)", tests=FORMS)
mut("v_crosses_doc_start", "b2_smear2", "blocks.py", "            v = self.smear(v, smear, self.smear_beta)",
    "            v = self.smear(v, None, self.smear_beta)", "the value smear crosses document starts", tests=FORMS)
mut("v_only_with_doc", "b2_smear2", "blocks.py", "        if self.smear_value:                  # S020",
    "        if self.smear_value and smear is not None:  # S020", "no value smear on the doc=None path", tests=FORMS)
mut("v_beta_drawn", "b2_smear2", "blocks.py", "self.smear_beta = nn.Parameter(torch.zeros(cfg.n_kv_heads))",
    "self.smear_beta = nn.Parameter(torch.randn(cfg.n_kv_heads) * 0.0)", "beta drawn from the RNG", tests=FORMS)
mut("v_beta_always", "b2_smear2", "blocks.py", "        if cfg.smear_value:\n            self.smear_beta",
    "        if cfg.smear_key:\n            self.smear_beta", "beta built (unused) on every smear arm", tests=FORMS)
mut("v_local_unsmeared", "b2_smear2", "blocks.py", "        v_local = v\n        if self.has_vr",
    "        v_local = v if not self.smear_value else self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)"
    ".transpose(1, 2)\n        if self.has_vr", "v_local (the value residual's source) left unsmeared", tests=FORMS)
mut("v_decode_caches_smeared", "b2_smear2", "decode.py",
    "self.vraw[i] = full[:, -1:]\n            v = att.smear(full, None, att.smear_beta)[:, -v.size(1):]",
    "sm = att.smear(full, None, att.smear_beta)\n            self.vraw[i] = sm[:, -1:]\n            v = sm[:, -v.size(1):]",
    "decode caches the smeared value, not the raw one", tests=FORMS)
mut("post_decode_skipped", "b2_smear2", "decode.py", "        if att.smear_post:", "        if False:",
    "decode leaves out the post-norm smear", tests=FORMS)
mut("site_in_to_dict", "b2_smear2", "config.py", '("smear_site", "raw"),', '("smear_site", "post_norm"),',
    "smear_site left in to_dict at its default", tests=FORMS + FRUN)
mut("value_in_to_dict", "b2_smear2", "config.py", '("smear_value", False), ("path_attn"',
    '("smear_value", None), ("path_attn"',
    "smear_value left in to_dict at its default", tests=FORMS + FRUN)
mut("v_budget_omitted", "b2_smear2", "budget.py", "            n += cfg.n_kv_heads                 # S020",
    "            n += 0                 # S020", "count_analytic omits beta", tests=FORMS)
mut("diag_skips_post", "b2_smear2", "attn_diag.py", "    if attn.smear_post:", "    if False:",
    "attn_diag reads unsmeared normalised keys on the post-norm arm", tests=AD)
mut("diag_skips_value", "b2_smear2", "attn_diag.py", "    if attn.smear_value:", "    if False:",
    "attn_diag reads unsmeared values on the KV arm", tests=AD)
mut("v_key_alpha", "b2_smear2", "blocks.py", "            v = self.smear(v, smear, self.smear_beta)",
    "            v = self.smear(v, smear)", "the value smear uses the keys' alpha, not its own beta (the port's verify, "
    "2026-11-22)", tests=FORMS)
# ---------------- S017 init isolation (round 3, N6) ----------------
mut("span_draws_rng", "b2_span", "span.py", "    doc = b[\"doc\"]\n", "    doc = b[\"doc\"]\n    torch.rand(1)\n",
    "a torch RNG draw in the split path (S017 would not be SIA)", tests=["test_screen2_span_init.py"])
import mutants_path  # noqa: E402,F401  (S021 PaTH, 2026-11-21)
