"""PlanckLM: the decoder-only model every Planck arm is built from.

Structure and init follow Max's MaxGPT-Ultra model/model.py (MaxGPTUltra class, Max's AI
Model/maxgpt-ultra). Planck adds a layer schedule: unique blocks (prelude, core, coda) and
an effective forward order in which the core may loop (config.schedule()). Shared blocks
are the same module objects, so parameters() and the parameter count see them once.
SCREENS batch 2 (arch2.py, each default off): S014 role segments added to the embedding, S015 meta tokens (the
meta pass and RoPE positions offset by meta_tokens), S013 DWA and hyper-connections (arch2.forward_blocks2), S016
mixture-of-softmaxes logits (normalised log-probabilities, so the loss, bpb.py and decoding read them unchanged).
S021 PaTH attention (path.py, config path_attn): no RoPE; each block's PaTH tensors are drawn last in reset_parameters
(after every other draw, block by block); its conv reads the document starts (docattn.doc_starts); mask engine only.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import docattn
from blocks import Block, OnUse, RMSNorm, norm_scale_for, precompute_rope
from config import PlanckConfig

arch2 = OnUse("arch2")   # imported only when a batch 2 flag reads it


class PlanckLM(nn.Module):
    def __init__(self, cfg: PlanckConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        vr = cfg.vr_blocks()
        blocks: list[Block] = []
        for u in range(cfg.n_unique):
            owner = cfg.qk_owner(u)
            shared = None
            if owner != u:  # Planck (P-110): reuse the group owner's W_q and W_k modules
                a = blocks[owner].attn
                shared = (a.q_proj, a.k_proj)
            blocks.append(Block(cfg, has_vr=(u in vr), shared_qk=shared, u=u))
        self.blocks = nn.ModuleList(blocks)
        self.sched = cfg.schedule()
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._init_batch2(cfg)
        cos, sin = precompute_rope(cfg.head_dim, cfg.seq_len + cfg.meta_tokens, cfg.rope_theta)   # S015: + M
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.doc_attn = "mask"   # packed-row attention kernel, docattn.set_doc_attn (not in cfg)
        self.reset_parameters()

    def _init_batch2(self, cfg: PlanckConfig) -> None:
        """SCREENS batch 2 model-level parameters, each only when its flag is on. Constants draw nothing; S015's
        table and S016's W_k are drawn in reset_parameters after every BASE draw."""
        d = cfg.d_model
        if cfg.role_segments:   # S014: rows system, user, assistant, tool; "none" is a fixed zero buffer row
            self.role_seg = nn.Parameter(torch.zeros(4, d))
            self.register_buffer("role_none", torch.zeros(1, d), persistent=False)
        if cfg.meta_tokens:     # S015
            self.meta_tok = nn.Parameter(torch.empty(cfg.meta_tokens, d))
        if cfg.mos:             # S016: prior W_pi zero (an even prior)
            self.mos_prior = nn.Parameter(torch.zeros(cfg.mos, d))
            self.mos_w = nn.ParameterList([nn.Parameter(torch.empty(d, d)) for _ in range(cfg.mos)])
        if cfg.dwa:             # S013: DWA i averages X_0..X_(i+1); alpha = e_last (the identity) at init
            self.dwa_alpha = nn.ParameterList([nn.Parameter(F.one_hot(torch.tensor(i + 1), i + 2).float())
                                               for i in range(cfg.depth)])

    def role_table(self) -> torch.Tensor:
        """S014: (5, d) segment table, row 0 ("none") the fixed zero buffer."""
        return torch.cat([self.role_none, self.role_seg], dim=0)

    def mos_out(self, z: torch.Tensor) -> torch.Tensor:
        """S016: fp32 log-probabilities of the mixture (arch2.mos_logprobs) over the tied head."""
        return arch2.mos_logprobs(z, self.mos_prior, list(self.mos_w), self.lm_head.weight)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """From Ultra: normal(0, init_std) for linears and the embedding, output projections
        scaled by 1/sqrt(2 * depth), attention gate zero. Planck uses EFFECTIVE depth here,
        since that is how many residual additions the stream receives."""
        std = self.cfg.init_std
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)) and m.weight.device.type != "meta":
                nn.init.normal_(m.weight, mean=0.0, std=std)
        for name, p in self.named_parameters():
            if p.device.type == "meta":
                continue
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=std / math.sqrt(2 * self.cfg.depth))
            elif name.endswith("attn_gate_proj.weight"):
                nn.init.zeros_(p)
        if self.cfg.meta_tokens and self.meta_tok.device.type != "meta":   # S015: after every BASE draw
            nn.init.normal_(self.meta_tok, mean=0.0, std=std)
        if self.cfg.mos and self.mos_w[0].device.type != "meta":           # S016: W_k = I + N(0, init_std), last
            for w in self.mos_w:
                nn.init.normal_(w, mean=0.0, std=std)
                w.add_(torch.eye(w.size(0), device=w.device))
        if self.cfg.path_attn and self.blocks[0].attn.path.path_wd.device.type != "meta":   # S021: last of all
            for b in self.blocks:
                b.attn.path.draw(std)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                doc: torch.Tensor | None = None, pos: torch.Tensor | None = None,
                reduction: str = "mean", return_hidden: bool = False, ce_chunk: int = 0):
        """idx, targets: (B, T) int64. targets uses -100 for positions without loss
        (assistant-only masking is applied by the data side).
        Planck (packing): doc (B, T) gives each token a document id; attention is then causal
        AND same-document, and RoPE positions restart at every document (pos, derived from
        doc when not given). doc=None is plain causal attention over the whole row.
        reduction "mean" (default) or "sum" (the trainer divides by the supervised-token
        count of the whole step, so micro-batches of different fill weigh correctly).
        Returns (logits, loss); return_hidden (S006, train.mtp): (logits, loss, z), z the final
        hidden state after the final norm, which the trainer's t+2 aux head (mtp.py) reads.
        ce_chunk > 0 (train.ce_chunk_rows, default 0 = off): with targets, lm_head and the loss run
        ce_chunk rows at a time (chunked_ce.py, imported only then) and logits come back as None."""
        B, T = idx.shape
        assert T <= self.cfg.seq_len, f"T={T} exceeds seq_len {self.cfg.seq_len}"
        if self.cfg.forget_gate and self.doc_attn != "mask":   # S005: never run varlen without the bias
            raise RuntimeError(f"forget_gate needs doc_attn mask, got {self.doc_attn!r} (varlen takes no bias)")
        if self.cfg.path_attn and self.doc_attn != "mask":     # S021: never run varlen (it would be RoPE and flash)
            raise RuntimeError(f"path_attn needs doc_attn mask, got {self.doc_attn!r} (PaTH's logits need the mask)")
        x = self.tok_emb(idx)
        if self.cfg.role_segments:                  # S014: the segment of each token, from idx and doc alone
            x = x + self.role_table()[arch2.role_segment_ids(idx, doc, self.cfg.role_segments)].to(x.dtype)
        M = self.cfg.meta_tokens
        if M and doc is None and pos is None:       # S015: the row is one document after the meta tokens
            pos = torch.arange(T, device=idx.device)[None]
        mask = None
        if doc is None and pos is None:
            cos = self.rope_cos[:T].to(x.dtype)[None, None]
            sin = self.rope_sin[:T].to(x.dtype)[None, None]
        else:
            if pos is None:
                pos = positions_from_doc(doc)
            if M:
                pos = pos + M                       # S015: document positions start after the meta tokens
            cos = self.rope_cos[pos].to(x.dtype)[:, None]          # (B, 1, T, hd)
            sin = self.rope_sin[pos].to(x.dtype)[:, None]
            if doc is not None and self.doc_attn == "varlen":
                mask = docattn.VarlenDocs(doc)     # no mask: one flash sequence per document
            elif doc is not None:
                mask = document_causal_mask(doc)
        canon_skip = None   # S004: Canon taps stop at document starts (doc=None: row start only)
        if self.cfg.canon and doc is not None:
            canon_skip = canon_skip_masks(doc, self.cfg.canon_kernel)
        fg = None           # S005: one (allowed, seg) pair for every layer; doc=None: plain causal
        if self.cfg.forget_gate:
            if mask is None:
                mask_fg = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()[None, None]
            else:
                mask_fg = mask
            fg = forget_segments(mask_fg)
        smear = None        # S007: keys smear up to document starts, from doc (doc=None: the row start only)
        if (self.cfg.smear_key or self.cfg.path_attn) and doc is not None:   # S021: PaTH's conv stops there too
            smear = docattn.doc_starts(doc)
        v1 = None
        loop2 = self.cfg.dwa or self.cfg.hyper_connections or M     # S013, S015: arch2's block loop instead
        if loop2:
            x = arch2.forward_blocks2(self, x, cos, sin, mask, canon_skip, fg, smear)
        for i, u in enumerate([] if loop2 else self.sched):
            x, v_loc = self.blocks[u](x, cos, sin, v1, norm_scale_for(self.cfg, i), mask,
                                      canon_skip=canon_skip, fg=fg, smear=smear)
            if i == 0 and self.cfg.value_residual:
                v1 = v_loc
        z = self.norm(x)
        if ce_chunk and self.cfg.mos:
            raise ValueError("train.ce_chunk_rows is refused with model.mos (the chunked loss reads lm_head only)")
        if ce_chunk and targets is not None:        # train.ce_chunk_rows: no full logits
            return self._chunked_out(z, targets, ce_chunk, reduction, return_hidden)
        logits = self.mos_out(z) if self.cfg.mos else self.lm_head(z)   # S016: log p of the mixture
        loss = None
        if targets is not None:
            flat = logits.view(-1, logits.size(-1)).float()
            tgt = targets.reshape(-1)
            # The guard is a data-dependent branch (a host sync, and a graph break under
            # torch.compile). With reduction "sum" it is not needed: the sum over zero
            # supervised tokens is exactly 0 with zero gradients (test_compile.py), so the
            # compiled path skips it. Eager (is_compiling() False) runs the reference unchanged.
            if (reduction == "sum" and torch.compiler.is_compiling()) or (tgt != -100).any():
                loss = F.cross_entropy(flat, tgt, ignore_index=-100, reduction=reduction)
            else:
                loss = flat.sum() * 0.0
        if return_hidden:
            return logits, loss, z
        return logits, loss

    def _chunked_out(self, z, targets, chunk: int, reduction: str, return_hidden: bool):
        """train.ce_chunk_rows: the loss without the full logits (chunked_ce.py)."""
        from chunked_ce import chunked_lm_loss      # only a run that sets ce_chunk_rows imports it
        loss = chunked_lm_loss(z, self.lm_head.weight, targets, int(chunk), reduction)
        return (None, loss, z) if return_hidden else (None, loss)


def positions_from_doc(doc: torch.Tensor) -> torch.Tensor:
    """(B, T) document ids -> position of each token inside its document (0 at a doc start).
    A document is a maximal run of equal ids, so ids only need to differ between neighbours."""
    B, T = doc.shape
    ar = torch.arange(T, device=doc.device).expand(B, T)
    start = torch.ones_like(doc, dtype=torch.bool)
    start[:, 1:] = doc[:, 1:] != doc[:, :-1]
    first = torch.where(start, ar, torch.zeros_like(ar))
    return ar - torch.cummax(first, dim=1).values


def canon_skip_masks(doc: torch.Tensor, kernel: int) -> list[torch.Tensor]:
    """S004: (B, T) document ids -> kernel - 1 bool (B, T, 1) masks; [j - 1] is True where
    Canon tap j would read before the token's document start (in-document position < j).
    Built from doc (runs of equal ids, the mask's and varlen's rule), never from a given pos."""
    p = positions_from_doc(doc).unsqueeze(-1)
    return [p < j for j in range(1, kernel)]


def forget_segments(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """S005: allowed bool (B|1, 1, T, T) -> (allowed, seg), seg = allowed as fp32 (B|1, T, T): row t is 1 on
    t's own document up to t, so seg @ log f is the in-document cumulative sum (blocks.Attention.forget_bias).
    Built once per forward, so every layer's matmul saves the same tensor for backward."""
    return allowed, allowed[:, 0].to(torch.float32)


def document_causal_mask(doc: torch.Tensor) -> torch.Tensor:
    """(B, T) document ids -> bool (B, 1, T, T): query t may attend key s iff s <= t and
    both are in the same document. The diagonal is always True, so no row is empty.
    Documents are maximal runs of equal ids (relabelled here), so a reused id further
    along the row still starts a new document."""
    T = doc.size(1)
    start = torch.ones_like(doc, dtype=torch.bool)
    start[:, 1:] = doc[:, 1:] != doc[:, :-1]
    run = torch.cumsum(start.long(), dim=1)
    causal = torch.ones(T, T, dtype=torch.bool, device=doc.device).tril()
    same = run[:, :, None] == run[:, None, :]
    return (same & causal)[:, None]


# torch.compile modes compile_mode accepts (pc/bench_micro.py arms). train.py accepts only "default"
# (train.TRAIN_COMPILE_MODES: parity passed on the old tree and on the 2026-09-26 defaults); the old
# tree's parity run of max-autotune-no-cudagraphs failed one 20M check, so it is a bench arm only
# (notes.txt SPEED V3). The CUDA-graph modes (reduce-overhead, max-autotune) are refused: never tested
# with grad accumulation.
COMPILE_MODES = ("default", "max-autotune-no-cudagraphs")


def compile_mode(value) -> str | None:
    """Config value of train.compile -> None (eager, the default) or a torch.compile mode.
    false / null / "off" / "none" / "eager" = eager; true = "default"."""
    if value is None or value is False or str(value).lower() in ("off", "none", "false", "eager"):
        return None
    if value is True:
        return "default"
    if value not in COMPILE_MODES:
        raise ValueError(f"train.compile must be false or one of {COMPILE_MODES}, got {value!r}")
    return value


def ce_chunk_rows(value) -> int:
    """Config value of train.ce_chunk_rows -> 0 (off, the default: the reference loss path) or the
    rows per lm_head + loss chunk (chunked_ce.py)."""
    if value is None or value is False:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"train.ce_chunk_rows must be an integer >= 0, got {value!r}")
    return value


def compile_forward(model: nn.Module, mode: str | None, backend: str = "inductor",
                    dynamic: bool | None = None):
    """The callable the trainer runs forward through: the model itself when mode is None,
    else torch.compile(model). The compiled wrapper shares the model's parameters, so the
    optimizer, grad clipping, state_dict (no _orig_mod. prefix) and checkpoints stay on the
    plain module. backend "aot_eager" (no code generation) is for CPU tests."""
    if mode is None:
        return model
    if backend == "inductor":
        return torch.compile(model, mode=mode, dynamic=dynamic)
    return torch.compile(model, backend=backend, dynamic=dynamic)


def build_model(cfg: PlanckConfig, device: str = "cpu") -> PlanckLM:
    """Build on a device. 'meta' allocates nothing (exact shapes, no values), which is
    how large sizes are counted without spending RAM."""
    with torch.device(device):
        return PlanckLM(cfg)
