"""SCREENS batch 2 mutants for S021 PaTH attention (experiments/S021_path_attn/notes.txt HARNESS CODE NEEDED, "Mutants",
plus the wiring's own; written 2026-11-21). Imported at the end of mutants_forms.py (mutation_check.py --group b2_path).
Each is killed by the test files named in its tests list."""
from mutants import mut

PT = ["test_screen2_path.py", "test_screen2_path_model.py"]
GEN = ["test_s3_leak.py", "test_model_mask.py", "test_decode.py"]
AD = ["test_attn_diag.py"]
RUN = ["test_screen2_path_run.py"]
DOCATTN = ["test_s3_docattn.py"]
G = "b2_path"
# ---------------- the registered list (notes "Mutants") ----------------
mut("path_own_key_transformed", G, "path.py",
    "WK = (W @ K.transpose(-1, -2)).masked_fill(~slow, 0.0)", "WK = (W @ K.transpose(-1, -2)).masked_fill(~low, 0.0)",
    "the product reaches s = j (each key moved by its own H)", tests=PT)
mut("path_order_reversed", G, "path.py",
    "    L = (bt[..., :, None] * (W @ W.transpose(-1, -2))).masked_fill(~slow, 0.0)\n"
    "    Tm = torch.linalg.solve_triangular(eye + L, torch.diag_embed(bt), upper=False)",
    "    L = (bt[..., :, None] * (W @ W.transpose(-1, -2))).masked_fill(~slow.transpose(0, 1), 0.0)\n"
    "    Tm = torch.linalg.solve_triangular(eye + L, torch.diag_embed(bt), upper=True)",
    "the UT form of the reversed product (H_(j+1) next to q) inside each chunk", tests=PT)
mut("path_rope_still_applied", G, "blocks.py",
    "            out = path_attn_lib.attend(q, k, v, w, beta, mask, self.n_rep)",
    "            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)\n"
    "            out = path_attn_lib.attend(q, k, v, w, beta, mask, self.n_rep)",
    "RoPE applied to q and k before PaTH", tests=PT)
mut("path_conv_crosses_doc", G, "blocks.py", "w, beta = self.path.w_beta(x, smear)", "w, beta = self.path.w_beta(x, None)",
    "the conv reads across packed document starts", tests=PT + GEN)
mut("path_model_no_starts", G, "model.py", "if (self.cfg.smear_key or self.cfg.path_attn) and doc is not None:",
    "if self.cfg.smear_key and doc is not None:", "the model never builds the document starts for PaTH's conv",
    tests=PT + GEN)
mut("path_conv_centred", G, "path.py", "    out = u * taps[:, 0]\n",
    "    out = F.pad(u[:, 1:], (0, 0, 0, 1)) * taps[:, 0]\n", "the conv's tap 0 reads t + 1 (a centred kernel)",
    tests=PT + GEN)
mut("path_w_not_normalised", G, "path.py", "w = F.normalize(F.silu(c).view(B, T, self.n_kv, self.hd), dim=-1)",
    "w = F.silu(c).view(B, T, self.n_kv, self.hd)", "w not L2-normalised per KV head", tests=PT)
mut("path_beta_no_factor_2", G, "path.py", "beta = 2.0 * torch.sigmoid(", "beta = 1.0 * torch.sigmoid(",
    "beta = sigmoid, in (0, 1): no negative eigenvalue", tests=PT)
mut("path_products_bf16", G, "path.py",
    "    with torch.autocast(q.device.type, enabled=False):\n        r = math.sqrt(hd)",
    "    if True:\n        r = math.sqrt(hd)",   # retargeted 2026-11-29 (the scale moved onto q)
    "the logits and the Householder products run under the caller's bf16 autocast", tests=PT)
mut("path_drawn_before_base", G, "model.py", "        std = self.cfg.init_std\n        for m in self.modules():",
    "        std = self.cfg.init_std\n        if self.cfg.path_attn and self.blocks[0].attn.path.path_wd.device.type != \"meta\":\n"
    "            for b in self.blocks:\n                b.attn.path.draw(std)\n        for m in self.modules():",
    "PaTH's tensors drawn before BASE's (every BASE draw shifts)", tests=PT)
mut("path_conv_in_matrix", G, "optim.py", 'elif ".path_conv" in name:', 'elif ".path_conv_none" in name:',
    "PaTH's conv taps land in NorMuon's matrix group", tests=PT)
mut("path_only_with_doc", G, "blocks.py", "        if self.path is not None:             # S021",
    "        if self.path is not None and mask is not None:  # S021",
    "PaTH skipped on the doc=None path (bpb.py would score the arm with RoPE)", tests=PT + GEN)
mut("path_scan_off_by_one", G, "path.py",
    "(cur @ W[:, :, :n - off].transpose(-1, -2)) @ TW[:, :, :n - off])",
    "(cur @ W[:, :, 1:n - off + 1].transpose(-1, -2)) @ TW[:, :, 1:n - off + 1])",   # retargeted 2026-11-29
    "the scan moves each query block across the wrong key chunk (one chunk late)", tests=PT)
mut("path_decode_new_key_own_h", G, "path.py",
    "        cache = householder(cache, w[:, :, t:t + 1], beta[:, :, t:t + 1])\n"
    "        cache = torch.cat([cache, k[:, :, t:t + 1]], dim=2)\n",
    "        cache = torch.cat([cache, k[:, :, t:t + 1]], dim=2)\n"
    "        cache = householder(cache, w[:, :, t:t + 1], beta[:, :, t:t + 1])\n",
    "the decoding step moves the new key by its own H", tests=PT + ["test_decode.py"])
mut("path_varlen_accepted_startup", G, "docattn.py",
    '    if impl == "varlen" and getattr(getattr(model, "cfg", None), "path_attn", False):',
    "    if False:", "set_doc_attn accepts varlen for PaTH (train.py's startup check)", tests=PT)
mut("path_varlen_accepted_forward", G, "model.py",
    'if self.cfg.path_attn and self.doc_attn != "mask":', "if False:",
    "the model runs PaTH with doc_attn varlen", tests=PT + DOCATTN)
# ---------------- the wiring's own ----------------
mut("path_query_start_excludes_own", G, "path.py", "QW = (Q @ W.transpose(-1, -2)).masked_fill(~low, 0.0)",
    "QW = (Q @ W.transpose(-1, -2)).masked_fill(~slow, 0.0)", "the product stops before s = i (H_i not applied)",
    tests=PT)
mut("path_no_scale", G, "path.py", "logits_chunked(q.float() / r, ", "logits_chunked(q.float(), ",
    "logits not scaled by 1/sqrt(head_dim) (head_dim 64 and 16: the scale on q; retargeted 2026-11-29)", tests=PT)
mut("path_no_scale_other", G, "path.py", "k.float(), wt, bt, chunk or CHUNK) / r\n", "k.float(), wt, bt, chunk or CHUNK)\n",
    "logits not scaled where sqrt(head_dim) is not a power of two (2026-11-29)", tests=["test_screen2_path_speed.py"])
mut("path_never_drawn", G, "model.py", "                b.attn.path.draw(std)\n", "                pass\n",
    "PaTH's tensors left as torch.empty", tests=PT)
mut("path_gqa_heads_mixed", G, "path.py", "qg = q.view(B, H, Hq // H, T, d)", "qg = q.view(B, Hq // H, H, T, d).transpose(1, 2)",
    "the decoding step pairs query heads with the wrong KV head", tests=PT + ["test_decode.py"])
mut("path_decode_conv_cache_short", G, "decode.py", 'self.hist[(i, "P")] = full[:, -(path_attn_lib.KERNEL - 1):]',
    'self.hist[(i, "P")] = full[:, -1:]', "decode keeps one conv input, not KERNEL - 1", tests=["test_decode.py"])
mut("path_decode_rope", G, "decode.py", "        if att.path is not None:                     # S021: no RoPE\n"
    "            return self._path(att, x, q, k, v, i), v_local\n"
    "        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)\n",
    "        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)\n"
    "        if att.path is not None:                     # S021: no RoPE\n"
    "            return self._path(att, x, q, k, v, i), v_local\n", "decode applies RoPE on the PaTH arm",
    tests=["test_decode.py"])
mut("path_diag_not_rebuilt", G, "attn_diag.py", "    if attn.path is not None:                  # S021: PaTH in place of RoPE",
    "    if False:", "attn_diag rebuilds RoPE attention on the PaTH arm", tests=AD)
mut("path_budget_omitted", G, "budget.py", "            n += 32 * d + hkv * 32 + hkv * 3 + cfg.n_kv_heads * (d + 1)",
    "            n += 0", "count_analytic omits PaTH's tensors", tests=PT)
mut("path_in_to_dict", G, "config.py", '("path_attn", False)):', '("path_attn", None)):',
    "path_attn left in to_dict at its default (off != absent)", tests=PT + RUN)
mut("path_canon_accepted", G, "config.py", "            assert not (self.canon or self.qk_share != 1 or self.kv_tie), \\",
    "            assert not (self.qk_share != 1 or self.kv_tie), \\", "path_attn accepted with Canon", tests=PT)
# ---------------- the port's verify (2026-11-22): each first run as a verifier mutant and killed, except
# path_recompute_off, which survived every test until test_recompute_keeps_no_t_by_t_tensor_for_backward ----------------
LK = ["test_s3_leak.py", "test_model_mask.py"]
mut("path_recompute_off", G, "path.py", "if torch.is_grad_enabled() and RECOMPUTE:", "if False:",
    "attend keeps its T x T tensors for backward (no checkpoint; S021's ENGINE assumes one layer's at a time)", tests=PT)
mut("path_w_norm_whole_kv", G, "path.py", "w = F.normalize(F.silu(c).view(B, T, self.n_kv, self.hd), dim=-1)",
    "w = F.normalize(F.silu(c), dim=-1).view(B, T, self.n_kv, self.hd)", "w normalised over every KV head at once",
    tests=PT)
mut("path_qk_share_accepted", G, "config.py", "assert not (self.canon or self.qk_share != 1 or self.kv_tie), \\",
    "assert not (self.canon or self.kv_tie), \\", "path_attn accepted with qk_share", tests=PT)
mut("path_kv_tie_accepted", G, "config.py", "assert not (self.canon or self.qk_share != 1 or self.kv_tie), \\",
    "assert not (self.canon or self.qk_share != 1), \\", "path_attn accepted with kv_tie", tests=PT)
mut("path_decode_no_scale", G, "decode.py", "p = torch.softmax(s / math.sqrt(att.head_dim), dim=-1)",
    "p = torch.softmax(s, dim=-1)", "decode drops 1/sqrt(head_dim)", tests=["test_decode.py"])
mut("path_conv_stops_early", G, "path.py", "s = s.masked_fill((pos < j)[..., None], 0.0)",
    "s = s.masked_fill((pos <= j)[..., None], 0.0)", "the conv zeroes one tap too many inside a document",
    tests=PT + LK)
mut("path_bv_not_drawn", G, "path.py", "for p in (self.path_wd, self.path_wu, self.path_conv, self.path_bv):",
    "for p in (self.path_wd, self.path_wu, self.path_conv):", "v left as torch.empty", tests=PT)
mut("path_beta_no_bias", G, "path.py", "F.linear(a.float(), self.path_bv.float(), self.path_bb.float())",
    "F.linear(a.float(), self.path_bv.float())", "beta ignores b (b gets no gradient)", tests=PT)
mut("path_bb_drawn", G, "path.py", "        self.path_bb.zero_()", "        nn.init.normal_(self.path_bb, mean=0.0, std=std)",
    "b drawn instead of zero", tests=PT)
mut("path_diag_beta_unrepeated", G, "attn_diag.py", "beta.transpose(1, 2).repeat_interleave(r, dim=1)",
    "beta.transpose(1, 2)", "attn_diag's rebuild pairs beta with the wrong query heads under GQA", tests=AD)
mut("path_mask_ignored", G, "path.py", '            s = s.masked_fill(~allowed, float("-inf"))', "            pass",
    "PaTH's softmax ignores the same-document mask", tests=PT + LK)
mut("path_local_reads_next", G, "path.py", "low = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()",
    "low = torch.ones(C, C, dtype=torch.bool, device=q.device).tril(1)", "a query reads the next key inside its chunk",
    tests=PT + LK)
mut("path_householder_sign", G, "path.py", "return x - beta[..., None] * (w * x).sum(-1, keepdim=True) * w",
    "return x + beta[..., None] * (w * x).sum(-1, keepdim=True) * w", "H = I + beta w w^T in the decode step",
    tests=PT + ["test_decode.py"])
mut("path_bv_in_scalar", G, "optim.py", 'elif ".path_conv" in name:', 'elif ".path_conv" in name or ".path_bv" in name:',
    "v sent to the scalar group (the notes: matrix, NorMuon)", tests=PT)
mut("path_budget_no_bias", G, "budget.py", "cfg.n_kv_heads * (d + 1)", "cfg.n_kv_heads * d",
    "count_analytic omits b", tests=PT)

# ---------------- batch 2 kit fixes (2026-11-29), problem C: the bf16 rule's CPU twin is live ----------------
mut("path_probs_fp8_under_autocast", G, "path.py", "        return torch.matmul(p.to(v.dtype), ",
    "        p = p if v.dtype == torch.float32 else p.to(torch.float8_e4m3fn)\n        return torch.matmul(p.to(v.dtype), ",
    "PaTH's probabilities stored at fp8 when the values are bf16 (a precision loss only under autocast)",
    tests=["test_screen2_cuda.py"])

# ---------------- batch 2 kit fixes (2026-11-29), problem E: the faster chunked form, bitwise against the 11-21 one ----
SPD = ["test_screen2_path_speed.py"]
mut("path_diag_grad_upper", G, "path.py", "return tuple(torch.diagonal(g, -o, 2, 4)", "return tuple(torch.diagonal(g, o, 2, 4)",
    "Diagonals' backward reads the mirrored (upper) diagonal of the gradient", tests=SPD)
mut("path_scan_stops_early", G, "path.py", "        if off < n - 1:      # across", "        if off < n - 2:      # across",
    "the scan stops moving queries one key chunk early", tests=SPD)
mut("path_scan_keeps_done_block", G, "path.py", "@ TW[:, :, :n - off])[:, :, 1:]", "@ TW[:, :, :n - off])[:, :, :-1]",
    "the scan drops the wrong query block (keeps the one that is done)", tests=SPD)
mut("path_scale_on_q_always", G, "path.py", "if r == 2.0 ** round(math.log2(r)):", "if True:",
    "the scale moved onto q at every head_dim (not exact where sqrt(head_dim) is not a power of two)", tests=SPD)
mut("path_diag_index_put", G, "path.py", "    return Diagonals.apply(*diags).view(B, H, n * C, n * C)[:, :, :T, :T]",
    "    out = torch.full((B, H, n, C, n, C), float(\"-inf\"), dtype=q.dtype, device=q.device)\n"
    "    idx = torch.arange(n, device=q.device)\n"
    "    for o, dg in enumerate(diags):\n"
    "        out[:, :, idx[o:], :, idx[:n - o], :] = dg.permute(2, 0, 1, 3, 4)\n"
    "    return out.view(B, H, n * C, n * C)[:, :, :T, :T]",
    "the diagonals written by advanced indexing again (the same values; backward clones the whole tensor per write)",
    tests=SPD)

import mutants_imports  # noqa: E402,F401  (the batch 2 import rule, 2026-11-29)
