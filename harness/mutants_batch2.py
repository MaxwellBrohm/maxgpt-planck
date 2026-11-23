"""SCREENS batch 2 mutants (arch2.py, top.py, span.py and their wiring; experiments/SCREENS2.txt and each S0xx
notes.txt "Mutants"). Imported at the end of mutants.py, which it appends to (mutation_check.py --group b2_<flag>).
Each is killed by the test files named in its tests list."""
from mutants import mut

MOD = ["test_screen2_model.py", "test_screen2_semantics.py", "test_screen2_semantics2.py"]
RUN = ["test_screen2_run.py"]
LEAK = ["test_s3_leak.py", "test_s3_docattn.py", "test_decode.py"]
TOP = ["test_screen2_top.py"]
SPAN = ["test_screen2_span.py"]
# ---------------- S010 ReLU-squared MLP ----------------
mut("relu2_no_square", "b2_relu2", "arch2.py", "return self.down_proj(F.relu(self.up_proj(x)).square())",
    "return self.down_proj(F.relu(self.up_proj(x)))", "relu without the square", tests=MOD)
mut("relu2_square_no_relu", "b2_relu2", "arch2.py", "return self.down_proj(F.relu(self.up_proj(x)).square())",
    "return self.down_proj(self.up_proj(x).square())", "square without the relu (x^2)", tests=MOD)
mut("relu2_gate_kept", "b2_relu2", "blocks.py",
    'Mlp = arch2.ReluSquaredMLP if cfg.mlp_act == "relu2" else SwiGLU', "Mlp = SwiGLU",
    "relu2 builds the gated SwiGLU", tests=MOD)
mut("relu2_down_not_scaled", "b2_relu2", "arch2.py",
    "        self.down_proj = lin(hidden, d, bias=False)\n\n    def forward(self, x):\n"
    "        return self.down_proj(F.relu(self.up_proj(x)).square())",
    "        self.down_out = lin(hidden, d, bias=False)\n\n    def forward(self, x):\n"
    "        return self.down_out(F.relu(self.up_proj(x)).square())",
    "the down matrix is not named down_proj, so its init std is not depth-scaled", tests=MOD)
mut("relu2_in_to_dict", "b2_relu2", "config.py", '(("mlp_act", "swiglu"), ("multipliers", False)',
    '(("mlp_act", "relu2"), ("multipliers", False)', "mlp_act left in to_dict at the default", tests=MOD + RUN)
mut("relu2_budget_3_matrices", "b2_relu2", "budget.py",
    'n += d + (2 if cfg.mlp_act == "relu2" else 3) * d * cfg.mlp_hidden', "n += d + 3 * d * cfg.mlp_hidden",
    "count_analytic counts 3 matrices for relu2", tests=MOD)
# ---------------- S011 multipliers ----------------
mut("mult_r_on_columns", "b2_mult", "arch2.py",
    "y = F.linear(x * self.mult_c.to(x.dtype), self.weight)\n        return y * self.mult_r.to(y.dtype)",
    "y = F.linear(x * self.mult_r[:x.size(-1)].to(x.dtype), self.weight)\n        return y * self.mult_c[:y.size(-1)].to(y.dtype)",
    "r applied to columns and c to rows", tests=MOD)
mut("mult_on_gate_proj", "b2_mult", "blocks.py", "self.attn_gate_proj = nn.Linear(d, cfg.n_heads, bias=False)",
    "self.attn_gate_proj = arch2.linear_cls(cfg)(d, cfg.n_heads, bias=False)", "the gate projection given multipliers",
    tests=MOD)
mut("mult_no_own_group", "b2_mult", "optim.py", "    if mult:\n        ids = {id(p) for p in mult}",
    "    if False:\n        ids = {id(p) for p in mult}", "no decay group: the multipliers decay as other scalars (0)",
    tests=MOD)
mut("mult_in_both_groups", "b2_mult", "optim.py",
    'groups[2]["params"] = [p for p in groups[2]["params"] if id(p) not in ids]', "pass",
    "the multipliers left in 'scalar' too", tests=MOD)
mut("mult_decay_cautious", "b2_mult", "optim.py", '"use_muon": False, "cautious": False})',
    '"use_muon": False, "cautious": True})', "cautious decay on the multipliers (the paper's is plain)", tests=MOD)
mut("mult_decay_value", "b2_mult", "optim.py", "MULT_WD = 2e-3", "MULT_WD = 2e-2", "decay 2e-2 not 2e-3",
    tests=MOD)
mut("mult_init_not_ones", "b2_mult", "arch2.py", "self.mult_r = nn.Parameter(torch.ones(out_features))",
    "self.mult_r = nn.Parameter(torch.full((out_features,), 1.5))", "r starts at 1.5", tests=MOD)
mut("mult_init_draws_rng", "b2_mult", "arch2.py", "self.mult_c = nn.Parameter(torch.ones(in_features))",
    "self.mult_c = nn.Parameter(torch.randn(in_features) * 0.0 + 1.0)", "c drawn from the RNG (shifts every draw)",
    tests=MOD)
mut("mult_count_no_mlp", "b2_mult", "budget.py", 'n += (2 if cfg.mlp_act == "relu2" else 3) * (h + d)', "pass",
    "count misses the MLP vectors", tests=MOD)
mut("mult_count_shared_twice", "b2_mult", "budget.py", "        if owner == u:\n", "        if True:\n",
    "a shared W_q/W_k's vectors counted per follower", tests=MOD)
# ---------------- S013 DWA ----------------
mut("dwa_excludes_embedding", "b2_dwa", "arch2.py", "acc = alpha[0].to(xs[0].dtype) * xs[0]",
    "acc = 0.0 * xs[0]", "DWA leaves out X_0 (the embedding)", tests=MOD)
mut("dwa_init_uniform", "b2_dwa", "model.py",
    "nn.Parameter(F.one_hot(torch.tensor(i + 1), i + 2).float())",
    "nn.Parameter(torch.full((i + 2,), 1.0 / (i + 2)))", "DWA starts uniform, not as the identity", tests=MOD)
mut("dwa_not_mixed", "b2_dwa", "arch2.py",
    "            xs.append(x)\n            x = dwa_mix(model.dwa_alpha[i], xs)", "            xs.append(x)",
    "the blocks read X_i, never the average", tests=MOD)
mut("dwa_decode_unmixed", "b2_dwa", "decode.py", "                x = arch2.dwa_mix(m.dwa_alpha[i], xs)\n",
    "                pass\n", "decode skips the average", tests=["test_decode.py"])
# ---------------- S013 hyper-connections ----------------
mut("hc_am_e0", "b2_hc", "arch2.py", "index_fill_(0, torch.tensor([k % n]), 1.0)",
    "index_fill_(0, torch.tensor([0]), 1.0)", "A_m = e_0 for every sublayer", tests=MOD)
mut("hc_ar_zero", "b2_hc", "arch2.py", "self.hc_ar = nn.Parameter(torch.eye(n))",
    "self.hc_ar = nn.Parameter(torch.zeros(n, n))", "A_r starts at zero", tests=MOD)
mut("hc_dynamic_drawn", "b2_hc", "arch2.py", "self.hc_wr = nn.Parameter(torch.zeros(d, n))",
    "self.hc_wr = nn.Parameter(torch.randn(d, n) * 0.0)", "W_r drawn from the RNG", tests=MOD)
mut("hc_output_one_stream", "b2_hc", "arch2.py", "    return H.mean(-2) if n else x",
    "    return H[..., 0, :] if n else x", "the output reads one stream, not the rows' mean", tests=MOD)
mut("hc_output_sum", "b2_hc", "arch2.py", "    return H.mean(-2) if n else x",
    "    return H.sum(-2) if n else x", "the row sum: RMSNorm's eps acts at 1/n^2, the arm leaves BASE at init",
    tests=MOD)
mut("hc_tanh_dropped", "b2_hc", "arch2.py", "ar = self.hc_sa * torch.tanh(Hn @ self.hc_wr.to(Hn.dtype)) + self.hc_ar",
    "ar = self.hc_sa * (Hn @ self.hc_wr.to(Hn.dtype)) + self.hc_ar", "tanh dropped from A_r(H)", tests=MOD)
mut("hc_in_matrix", "b2_hc", "optim.py", 'any(t in name for t in (".hc_", ".mult_"))',
    'any(t in name for t in (".mult_",))', "W_r (2-D) lands in NorMuon", tests=MOD)
mut("hc_value_residual_dropped", "b2_hc", "arch2.py",
    "        if i == 0 and cfg.value_residual:\n            v1 = v_loc\n    return H.mean",
    "        if False:\n            v1 = v_loc\n    return H.mean", "the value residual never reaches layers > 0",
    tests=MOD)
# ---------------- S014 role segments ----------------
mut("role_crosses_doc", "b2_role", "arch2.py",
    "first = torch.where(docattn.doc_starts(doc), ar, torch.zeros_like(ar)).cummax(dim=1).values",
    "first = torch.zeros_like(ar)", "a segment carried across a document start", tests=MOD + LEAK)
mut("role_end_none", "b2_role", "arch2.py",
    "last = torch.where(r > 0, ar, torch.full_like(ar, -1)).cummax(dim=1).values",
    "last = torch.where((r > 0) | (idx == 5), ar, torch.full_like(ar, -1)).cummax(dim=1).values",
    "<|end|> gets segment none", tests=MOD)
mut("role_future", "b2_role", "arch2.py",
    "last = torch.where(r > 0, ar, torch.full_like(ar, -1)).cummax(dim=1).values",
    "last = torch.where(r > 0, ar, torch.full_like(ar, -1)).cummax(dim=1).values.roll(-1, 1)",
    "the segment read one token ahead (a future leak)", tests=MOD + LEAK)
mut("role_off_by_one", "b2_role", "arch2.py", "r = torch.where(idx == tid, torch.full_like(idx, k + 1), r)",
    "r = torch.where(idx == tid, torch.full_like(idx, k + 2) % 5, r)", "role ids shifted by one row", tests=MOD)
mut("role_table_drawn", "b2_role", "model.py", "self.role_seg = nn.Parameter(torch.zeros(4, d))",
    "self.role_seg = nn.Parameter(torch.randn(4, d) * 0.0)", "the table drawn from the RNG", tests=MOD)
mut("role_none_trainable", "b2_role", "model.py",
    'self.role_seg = nn.Parameter(torch.zeros(4, d))\n            self.register_buffer("role_none", torch.zeros(1, d), '
    "persistent=False)",
    "self.role_seg = nn.Parameter(torch.zeros(4, d))\n            self.role_none = nn.Parameter(torch.zeros(1, d))",
    "the none row is a trainable parameter (a global bias on prose)", tests=MOD)
mut("role_in_matrix", "b2_role", "optim.py", 'BATCH2_EMBED = ("role_seg", "meta_tok", "top.")',
    'BATCH2_EMBED = ("meta_tok", "top.")', "the role table (2-D) lands in NorMuon", tests=MOD)
mut("role_decode_no_carry", "b2_role", "decode.py", "            self.seg = int(seg[0, -1])\n", "",
    "decode forgets the current segment between calls", tests=["test_decode.py", "test_screen2_semantics2.py"])
# ---------------- S015 meta tokens ----------------
mut("meta_positions_not_offset", "b2_meta", "model.py",
    "                pos = pos + M                       # S015", "                pos = pos + 0                       # S015",
    "document positions start at 0, not after the meta tokens", tests=MOD)
mut("meta_keys_layer0_everywhere", "b2_meta", "arch2.py", "meta=None if metas is None else metas[i]",
    "meta=None if metas is None else metas[0]", "every layer reads layer 0's meta keys", tests=MOD)
mut("meta_input_dependent", "b2_meta", "arch2.py", "    metas = meta_kv(model, x.dtype) if cfg.meta_tokens else None",
    "    metas = [(k + x.mean(), v) for k, v in meta_kv(model, x.dtype)] if cfg.meta_tokens else None",
    "the meta keys depend on the input", tests=MOD)
mut("meta_drawn_before_base", "b2_meta", "model.py",
    "self.meta_tok = nn.Parameter(torch.empty(cfg.meta_tokens, d))",
    "self.meta_tok = nn.Parameter(torch.randn(cfg.meta_tokens, d) * 0.02)", "the table drawn before the BASE draws",
    tests=MOD)
mut("meta_varlen_drops_meta", "b2_meta", "docattn.py", "src = torch.where(o < M, n_tok + o, cu[d] + o - M)",
    "src = torch.where(o < M, cu[d], cu[d] + o - M)", "the varlen path reads no meta keys", tests=LEAK)
mut("meta_decode_no_meta", "b2_meta", "decode.py", "                self.k[i], self.v[i] = k, v\n", "                pass\n",
    "decode starts the cache without the meta keys", tests=["test_decode.py"])
mut("meta_decode_prefill_top_left", "b2_meta", "decode.py",
    "allowed = torch.cat([torch.ones(T, M, dtype=torch.bool, device=x.device),",
    "allowed = torch.cat([torch.ones(T, M, dtype=torch.bool, device=x.device).tril(),",
    "the prefill mask is top-left aligned (early tokens miss meta keys)", tests=["test_decode.py"])
# ---------------- S016 mixture of softmaxes ----------------
mut("mos_prior_no_grad", "b2_mos", "arch2.py", "lp = F.log_softmax(F.linear(z, prior_w.to(z.dtype)).float(), dim=-1)",
    "lp = F.log_softmax(F.linear(z, prior_w.detach().to(z.dtype)).float(), dim=-1)", "the prior gets no gradient",
    tests=MOD)
mut("mos_tanh_dropped", "b2_mos", "arch2.py", "h = torch.tanh(F.linear(z, w.to(z.dtype)))",
    "h = F.linear(z, w.to(z.dtype))", "tanh dropped", tests=MOD)
mut("mos_mixes_logits", "b2_mos", "arch2.py", "out = comp if out is None else torch.logaddexp(out, comp)",
    "out = comp if out is None else 0.5 * (out + comp)", "mixing log-probabilities, not probabilities", tests=MOD)
mut("mos_drawn_before_base", "b2_mos", "model.py",
    "self.mos_w = nn.ParameterList([nn.Parameter(torch.empty(d, d)) for _ in range(cfg.mos)])",
    "self.mos_w = nn.ParameterList([nn.Parameter(torch.randn(d, d)) for _ in range(cfg.mos)])",
    "W_k drawn before the BASE draws", tests=MOD)
mut("mos_components_equal", "b2_mos", "model.py", "                nn.init.normal_(w, mean=0.0, std=std)\n",
    "                nn.init.zeros_(w)\n", "W_k = identity with no noise (the components start equal)", tests=MOD)
mut("mos_head_one_component", "b2_mos", "model.py",
    "logits = self.mos_out(z) if self.cfg.mos else self.lm_head(z)", "logits = self.lm_head(z)",
    "the logits read the plain head (one softmax), so bpb never sees the mixture", tests=MOD)
# ---------------- S012 TOP ----------------
mut("top_score_d", "b2_top", "top.py", "decay = torch.exp(-torch.arange(J, device=s.device, dtype=torch.float32))",
    "decay = torch.exp(torch.arange(J, device=s.device, dtype=torch.float32) - J)", "score d instead of W - d",
    tests=TOP)
mut("top_cross_doc", "b2_top", "top.py", "& (runj == run[..., None]) &", "&",
    "occurrences in other documents counted", tests=TOP)
mut("top_unsup_occurrences", "b2_top", "top.py", "ok = tsel[..., None] & supj &", "ok = tsel[..., None] &",
    "occurrences at unsupervised positions counted", tests=TOP)
mut("top_unsup_targets", "b2_top", "top.py", "    tsel = sup  ", "    tsel = torch.ones_like(sup)  ",
    "unsupervised positions get TOP targets", tests=TOP)
mut("top_not_first", "b2_top", "top.py", " & (prevj < ar[None, :, None])", "",
    "every occurrence counted, not only the first (the last one's distance wins)", tests=TOP)
mut("top_head_shared", "b2_top", "top.py", "self.weight = nn.Parameter(emb_weight.detach().clone())",
    "self.weight = emb_weight", "the head tied to the embedding (shared tensor), not copied", tests=TOP)
mut("top_head_drawn", "b2_top", "top.py", "self.weight = nn.Parameter(emb_weight.detach().clone())",
    "self.weight = nn.Parameter(torch.randn_like(emb_weight) * 0.02)", "the head drawn from the RNG", tests=TOP)
mut("top_mean_per_micro", "b2_top", "top.py", "    return per.sum()\n",
    "    return per.sum() / max(1, int(sup.sum()))\n", "TOP divided by its own count per micro-batch", tests=TOP)
mut("top_weight_scheduled", "b2_top", "trainer.py",
    'if aux is not None and not getattr(self.mtp, "scheduled", True):', "if False:",
    "TOP's weight follows the LR schedule", tests=TOP + RUN)
mut("top_head_in_model", "b2_top", "train.py", "        head = TOPHead(model.tok_emb.weight, mcfg.seq_len).to(device)\n",
    "        head = TOPHead(model.tok_emb.weight, mcfg.seq_len).to(device)\n        model.top_head = head\n",
    "the head registered in the model (its weights in the state bpb.py loads)", tests=RUN)
mut("top_ckpt_key", "b2_top", "trainer.py", '                p["top"] = p.pop("mtp")\n', "                pass\n",
    "checkpoints keep the head under 'mtp'", tests=RUN)
mut("top_in_matrix", "b2_top", "optim.py", 'BATCH2_EMBED = ("role_seg", "meta_tok", "top.")',
    'BATCH2_EMBED = ("role_seg", "meta_tok")', "the head lands in NorMuon, not 'embed'", tests=TOP)
mut("top_band_short", "b2_top", "top.py", "BAND = 128\nKEY_SHIFT", "BAND = 8\nKEY_SHIFT", "the band cuts real distances", tests=TOP)
# ---------------- S017 span curriculum ----------------
mut("span_kept_after", "b2_span", "trainer.py", "if self.span is not None and self.step < self.span[1]:",
    "if self.span is not None:", "the split kept after until_step", tests=SPAN)
mut("span_off_by_one", "b2_span", "trainer.py", "if self.span is not None and self.step < self.span[1]:",
    "if self.span is not None and self.step <= self.span[1]:", "one step too many", tests=SPAN)
mut("span_never", "b2_span", "trainer.py", "            batches = [split_batch(b, self.span[0]) for b in batches]\n",
    "            pass\n", "the split never applied", tests=SPAN + RUN)
mut("span_by_doc_position", "b2_span", "span.py",
    "col = torch.arange(doc.size(1), device=doc.device)[None, :] >= short", "col = positions_from_doc(doc) >= short",
    "split by position in the document, not the row column", tests=SPAN)
mut("span_targets_masked", "b2_span", "span.py", 'return {**b, "doc": doc2,',
    'return {**b, "tgt": b["tgt"].masked_fill(col.roll(-1, 1) & ~col, -100), "doc": doc2,',
    "the target before the split masked", tests=SPAN)
mut("span_pos_kept", "b2_span", "span.py", '"pos": positions_from_doc(doc2).to(', '"pos": b["pos"].to(',
    "positions not restarted at the split", tests=SPAN)
mut("span_with_aux_allowed", "b2_span", "train.py", "    if span is not None and head is not None:\n",
    "    if False:\n", "span with TOP or MTP accepted (two changes in one arm)", tests=SPAN)
mut("bpb_mos_plain_head", "b2_mos", "model.py",
    "logits = self.mos_out(z) if self.cfg.mos else self.lm_head(z)",
    "logits = self.mos_out(z) if (self.cfg.mos and targets is not None) else self.lm_head(z)",
    "the scoring path (no targets: bpb.py, the IND hook, decoding) reads the plain head", tests=MOD)
# ---------------- S015 in attn_diag.py: SINK and META (verify finding D1, 2026-10-12) ----------------
DIAG = ["test_screen2_diag.py", "test_attn_diag.py"]
mut("diag_sink_reads_meta", "b2_diag", "attn_diag.py", "            p = p[..., M:]\n", "            pass\n",
    "SINK reads meta key 0, not the document's first key", tests=DIAG)
mut("diag_meta_all_queries", "b2_diag", "attn_diag.py",
    "            qm = real & (torch.arange(T, device=x.device)[None, :] >= SINK_FROM)\n", "            qm = real\n",
    "META sums every real query, not those at SINK_FROM and later", tests=DIAG)
mut("diag_meta_not_carried", "b2_diag", "attn_diag.py", '"gate_n", "gate_all", "meta_sum"):', '"gate_n", "gate_all"):',
    "META's running sum is not carried across batches", tests=DIAG)
mut("diag_meta_pass_read", "b2_diag", "attn_diag.py",
    '        if isinstance(self._args.get("meta"), list):     # S015 meta pass: no document query here\n'
    "            return\n", "", "the meta pass's calls are read as document calls", tests=DIAG)
# ---------------- the pre-flag guarantee (test_screen2_run.py: off == the pre-flag commit; needs GIT_DIR in a copy) ----
mut("b2_offpath_count_drift", "b2_preflag", "budget.py", "        n += _batch2_block(cfg, u, d, hq, hkv)\n",
    "        n += _batch2_block(cfg, u, d, hq, hkv) + 1\n", "count_analytic drifts with every flag off",
    tests=["test_screen2_model.py"])
mut("b2_offpath_tokens_drift", "b2_preflag", "trainer.py", "        self.tokens += n_real\n",
    "        self.tokens += n_real + 1\n", "every run's token count drifts, flag off included (off == absent cannot see it)",
    tests=["test_screen2_run.py"])
mut("b2_offpath_init_drift", "b2_preflag", "model.py",
    "        cos, sin = precompute_rope(cfg.head_dim, cfg.seq_len + cfg.meta_tokens, cfg.rope_theta)",
    "        torch.rand(1)\n        cos, sin = precompute_rope(cfg.head_dim, cfg.seq_len + cfg.meta_tokens, cfg.rope_theta)",
    "an extra RNG draw at build on every arm: every BASE draw shifts, flag off included", tests=["test_screen2_run.py"])
import mutants_forms  # noqa: E402,F401  (S019 site D, S020 smear forms, S017 init isolation)
