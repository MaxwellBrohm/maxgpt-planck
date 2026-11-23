"""SCREENS batch 2 architecture pieces (experiments/SCREENS2.txt; each S0xx/notes.txt). Every piece is built only
when its config flag is on (config.py, default off), so a flag-off model is the pre-flag model module for module.

  S010 ReluSquaredMLP     down(relu(up x)^2), no gate (model.mlp_act "relu2")
  S011 MultLinear         an nn.Linear with learnable row and column multipliers, W_bar = r[:, None] W c[None, :],
                          applied as r * (W (c * x)); r and c ones at init, bare Parameters (no RNG draw)
  S013 dwa_mix            DenseFormer depth-weighted average Y_i = sum_j alpha_ij X_j (alpha_ii = 1 at init)
       HyperConn          one dynamic hyper-connection (Zhu et al. 2409.19606, DHC) around one sublayer
  S014 role_segment_ids   segment of each token: the role of the latest role token at or before it in its document
  S015 meta_attend        document queries attend the layer's meta keys plus their own causal keys
  S016 mos_logprobs       log of a mixture of softmaxes over the tied head with tanh contexts
The model-level loop that uses DWA, HC and the meta pass is forward_blocks2 (PlanckLM.forward calls it only
when one of those flags is on; the flag-off loop in model.py is unchanged).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import docattn


class MultLinear(nn.Linear):
    """S011 (P-173): y = W_bar x with W_bar = r[:, None] * W * c[None, :] (Velikanov et al. 2601.04890)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        assert not bias, "Planck's linears have no bias"
        super().__init__(in_features, out_features, bias=False)
        self.mult_r = nn.Parameter(torch.ones(out_features))
        self.mult_c = nn.Parameter(torch.ones(in_features))

    def forward(self, x):
        y = F.linear(x * self.mult_c.to(x.dtype), self.weight)
        return y * self.mult_r.to(y.dtype)


def linear_cls(cfg):
    """The block matrices' class: MultLinear under S011, else nn.Linear."""
    return MultLinear if cfg.multipliers else nn.Linear


class ReluSquaredMLP(nn.Module):
    """S010 (P-172): down(relu(up(x))^2), no gate, no bias."""

    def __init__(self, d: int, hidden: int, lin=nn.Linear):
        super().__init__()
        self.up_proj = lin(d, hidden, bias=False)
        self.down_proj = lin(hidden, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.relu(self.up_proj(x)).square())


# ------------------------------------------------------------------ S013 hyper-connections
def _rms(x, eps: float = 1e-5):
    """Parameter-free RMS norm over the last axis, fp32 inside."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


class HyperConn(nn.Module):
    """One dynamic hyper-connection with n streams around sublayer k (DHC, Zhu et al. 2409.19606):
        h_in = A_m(H)^T H;  H <- B(H)^T out + A_r(H)^T H;  H_bar = rms(H)
        B(H) = s_beta tanh(H_bar W_beta)^T + B;  A_m(H) = s_alpha tanh(H_bar W_m) + A_m;
        A_r(H) = s_alpha tanh(H_bar W_r) + A_r
    Init (the paper's Pre-Norm-equivalent init): W zero, s_alpha = s_beta = 0.01, B ones, A_m = e_(k mod n),
    A_r identity. Constants only (no RNG draw). Parameters d(n + 2) + n(n + 2) + 2."""

    def __init__(self, d: int, n: int, k: int):
        super().__init__()
        self.hc_wb = nn.Parameter(torch.zeros(d))
        self.hc_wm = nn.Parameter(torch.zeros(d))
        self.hc_wr = nn.Parameter(torch.zeros(d, n))
        self.hc_sa = nn.Parameter(torch.full((), 0.01))
        self.hc_sb = nn.Parameter(torch.full((), 0.01))
        self.hc_b = nn.Parameter(torch.ones(n))
        self.hc_am = nn.Parameter(torch.zeros(n).index_fill_(0, torch.tensor([k % n]), 1.0))
        self.hc_ar = nn.Parameter(torch.eye(n))

    def width(self, H):
        """H (B, T, n, d) -> (h_in (B, T, d), H_bar)."""
        Hn = _rms(H)
        am = self.hc_sa * torch.tanh(Hn @ self.hc_wm.to(Hn.dtype)) + self.hc_am            # (B, T, n)
        return (am.unsqueeze(-1).to(H.dtype) * H).sum(-2), Hn

    def depth(self, H, Hn, out):
        """H (B, T, n, d), out (B, T, d) -> the new H."""
        b = self.hc_sb * torch.tanh(Hn @ self.hc_wb.to(Hn.dtype)) + self.hc_b              # (B, T, n)
        ar = self.hc_sa * torch.tanh(Hn @ self.hc_wr.to(Hn.dtype)) + self.hc_ar            # (B, T, n_j, n_i)
        mixed = torch.einsum("btji,btjd->btid", ar.to(H.dtype), H)
        return b.unsqueeze(-1).to(H.dtype) * out.unsqueeze(-2) + mixed


# ------------------------------------------------------------------ S014 role segments
def role_segment_ids(idx, doc, role_ids) -> torch.Tensor:
    """(B, T) token ids -> (B, T) segments 0..4: 0 "none", k + 1 for role_ids[k] ([system, user, assistant,
    tool]): the role of the latest role token at or before t inside t's document (runs of equal doc ids; doc
    None: the row), 0 if there is none. <|end|> and content tokens keep their turn's role."""
    B, T = idx.shape
    r = torch.zeros_like(idx)
    for k, tid in enumerate(role_ids):
        r = torch.where(idx == tid, torch.full_like(idx, k + 1), r)
    ar = torch.arange(T, device=idx.device).expand(B, T)
    last = torch.where(r > 0, ar, torch.full_like(ar, -1)).cummax(dim=1).values
    if doc is None:
        first = torch.zeros_like(ar)
    else:
        first = torch.where(docattn.doc_starts(doc), ar, torch.zeros_like(ar)).cummax(dim=1).values
    got = r.gather(1, last.clamp(min=0))
    return torch.where(last >= first, got, torch.zeros_like(got))


# ------------------------------------------------------------------ S015 meta tokens
def meta_attend(q, k, v, meta_kv, mask, n_rep: int):
    """Queries (B, H, T, hd) attend this layer's meta keys (1, Hkv, M, hd), all of them, plus their own keys under
    mask (None: plain causal; a bool (B, 1, T, T) document mask; a docattn.VarlenDocs)."""
    km, vm = meta_kv
    if mask is not None and not isinstance(mask, torch.Tensor):
        return mask.attend_meta(q, k, v, km, vm)
    B, _, T, _ = q.shape
    M = km.size(2)
    K = torch.cat([km.expand(B, -1, -1, -1).to(k.dtype), k], dim=2)
    V = torch.cat([vm.expand(B, -1, -1, -1).to(v.dtype), v], dim=2)
    if mask is None:
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()[None, None]
    allowed = torch.cat([torch.ones(*mask.shape[:-1], M, dtype=torch.bool, device=q.device), mask], dim=-1)
    from blocks import repeat_kv
    return F.scaled_dot_product_attention(q, repeat_kv(K, n_rep), repeat_kv(V, n_rep), attn_mask=allowed)


def meta_kv(model, dtype) -> list:
    """S015: the meta pass. The M meta tokens run through the blocks as one causal sequence (positions 0..M-1) and
    each effective layer's post-RoPE keys and mixed values are kept: the same for every document and every input."""
    cfg, M = model.cfg, model.cfg.meta_tokens
    from blocks import norm_scale_for
    x = model.meta_tok[None].to(dtype)
    cos = model.rope_cos[:M].to(dtype)[None, None]
    sin = model.rope_sin[:M].to(dtype)[None, None]
    cap: list = []
    v1 = None
    for i, u in enumerate(model.sched):
        x, v_loc = model.blocks[u](x, cos, sin, v1, norm_scale_for(cfg, i), None, meta=cap)
        if i == 0 and cfg.value_residual:
            v1 = v_loc
    return cap


def forward_blocks2(model, x, cos, sin, mask, canon_skip, fg, smear):
    """The block loop with S013's DWA or hyper-connections, or S015's meta keys. Returns the final residual."""
    from blocks import norm_scale_for
    cfg = model.cfg
    metas = meta_kv(model, x.dtype) if cfg.meta_tokens else None
    n = cfg.hyper_connections
    xs = [x] if cfg.dwa else None
    H = x.unsqueeze(-2).expand(*x.shape[:-1], n, x.size(-1)) if n else None
    v1 = None
    for i, u in enumerate(model.sched):
        blk, kw = model.blocks[u], dict(canon_skip=canon_skip, fg=fg, smear=smear)
        if n:
            H, v_loc = blk.forward_hc(H, cos, sin, v1, norm_scale_for(cfg, i), mask, **kw)
        else:
            x, v_loc = blk(x, cos, sin, v1, norm_scale_for(cfg, i), mask, meta=None if metas is None else metas[i],
                           **kw)
        if xs is not None:
            xs.append(x)
            x = dwa_mix(model.dwa_alpha[i], xs)
        if i == 0 and cfg.value_residual:
            v1 = v_loc
    return H.mean(-2) if n else x       # the paper's row sum / n: the final RMSNorm keeps BASE's eps scale


def dwa_mix(alpha, xs: list):
    """S013 DWA: sum_j alpha[j] * xs[j], in order (alpha = e_last at init gives xs[-1] exactly)."""
    acc = alpha[0].to(xs[0].dtype) * xs[0]
    for j in range(1, len(xs)):
        acc = acc + alpha[j].to(xs[j].dtype) * xs[j]
    return acc


# ------------------------------------------------------------------ S016 mixture of softmaxes
def mos_logprobs(z, prior_w, ws, emb):
    """log p, p = sum_k pi_k softmax(tanh(W_k z) E^T), pi = softmax(W_pi z); fp32 (B, T, V), normalised."""
    lp = F.log_softmax(F.linear(z, prior_w.to(z.dtype)).float(), dim=-1)
    out = None
    for k, w in enumerate(ws):
        h = torch.tanh(F.linear(z, w.to(z.dtype)))
        comp = F.log_softmax(F.linear(h, emb.to(h.dtype)).float(), dim=-1) + lp[..., k:k + 1]
        out = comp if out is None else torch.logaddexp(out, comp)
    return out
