"""KV-cached incremental decoding for PlanckLM, as an adapter (model.py and blocks.py are unchanged).

It runs the model's OWN modules (embedding, norms, projections, gates, MLPs, head) in the order of
PlanckLM.forward with doc=None (one plain causal sequence), keeping post-RoPE keys and post-mix values per
EFFECTIVE layer (a looped block runs at several depths and sees different inputs at each, so it gets one cache
per application). Value residual: the mix is per position, so caching the mixed values is exact; v1 is effective
layer 0's own values of the new positions. Only two shapes are supported: prefill from an empty cache (plain
causal SDPA) and then one token at a time (the single query attends every cached key).

S004 Canon convs (cfg.canon): each (effective layer, site) keeps its last K - 1 conv INPUTS (the normed, scaled
h), and the conv runs on those plus the new positions (exact: a tap never reaches further back than K - 1).
S005 forget gate (cfg.forget_gate): each effective layer keeps the running in-document sums c of log f (fp32, one
per cached key; the cache is one document), and the new queries get c_i - c_j as their logit bias.
S007 smeared keys (cfg.smear_key): each effective layer keeps its last RAW key (after k_proj, before the smear),
and the block's own Attention.smear runs on it plus the new positions (the cache holds the smeared keys).
S020: with smear_site post_norm the kept key is the last QK-normed key (the smear's input there); with
smear_value each effective layer also keeps its last raw value (after v_proj) for Attention.smear with beta.
S019 Canon site D (canon "ACD"): each effective layer keeps the last K - 1 inputs of its D conv (cat(gate, up)).
SCREENS batch 2 (arch2.py): S014 carries the current role segment across calls; S015 starts every effective
layer's cache with its meta keys and values (the meta pass) and offsets positions by meta_tokens; S013 runs DWA or
hyper-connections per position (_loop2); S016 returns the mixture's log-probabilities (PlanckLM.mos_out).
S021 PaTH (cfg.path_attn): the released decoding step, no RoPE. Each effective layer keeps the last KERNEL - 1 inputs of
its PaTH conv, and its key cache holds fp32 keys already moved by every H up to the last token: each new token's H
updates every cached key, then its own key joins untransformed (path.recurrent_step); values as the plain cache.
test_decode.py checks prefill + steps against the full forward at every position on every testutil.ARMS arm
(scrambled weights). Any change to Attention.forward, Block.forward or PlanckLM.forward must keep that test green.
Used by rc12/planck_responder.py (cache=True, the default there).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from blocks import OnUse, apply_rope, norm_scale_for, repeat_kv

arch2, path_attn_lib = OnUse("arch2"), OnUse("path")   # imported only when a batch 2 flag reads them


class KVDecoder:
    def __init__(self, model):
        self.m, self.cfg = model, model.cfg
        self.k: list = [None] * len(model.sched)
        self.v: list = [None] * len(model.sched)
        self.n = 0                                   # tokens already in the cache
        self.hist: dict = {}                         # S004: (layer, site) -> last K - 1 Canon inputs
        self.c: list = [None] * len(model.sched)     # S005: per effective layer, fp32 (B, H, n) sums of log f
        self.kraw: list = [None] * len(model.sched)  # S007: per effective layer, the last raw key (B, 1, Hkv, hd)
        self.vraw: list = [None] * len(model.sched)  # S020: per effective layer, the last raw value
        self.seg = 0                                 # S014: the current role segment
        self.meta_n = model.cfg.meta_tokens          # S015: meta keys at the front of every cache

    def _canon(self, conv, h, key):
        """The block's own CanonConv on the cached last K - 1 inputs plus the new positions."""
        if conv is None:
            return h
        prev = self.hist.get(key)
        full = h if prev is None else torch.cat([prev, h], dim=1)
        self.hist[key] = full[:, -(conv.weight.size(1) - 1):]
        return conv(full)[:, -h.size(1):]

    def _attn(self, att, x, cos, sin, v1, i):
        B, T, _ = x.shape
        q = att.q_proj(x).view(B, T, att.n_heads, att.head_dim)
        k_raw = att.k_proj(x).view(B, T, att.n_kv_heads, att.head_dim)
        v = k_raw if att.kv_tie else att.v_proj(x).view(B, T, att.n_kv_heads, att.head_dim)
        if att.smear_value:                          # S020: the last raw value plus the new positions
            prev = self.vraw[i]
            full = v if prev is None else torch.cat([prev, v], dim=1)
            self.vraw[i] = full[:, -1:]
            v = att.smear(full, None, att.smear_beta)[:, -v.size(1):]
        k = k_raw
        if att.smear_key:
            k = self._smear(att, k_raw, i)
        if att.qk_norm:
            q, k = att.q_norm(q), att.k_norm(k)
        if att.smear_post:                           # S020: the smear's input is the normalised key
            k = self._smear(att, k, i)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        v_local = v
        if att.has_vr and v1 is not None:
            a1, a2 = att.vr_alpha[0], att.vr_alpha[1]
            v = att.vr_scale * (a1 * v + a2 * v1) * torch.rsqrt(a1 * a1 + a2 * a2)
        if att.path is not None:                     # S021: no RoPE
            return self._path(att, x, q, k, v, i), v_local
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.k[i] is not None:
            k, v = torch.cat([self.k[i], k], dim=2), torch.cat([self.v[i], v], dim=2)
        self.k[i], self.v[i] = k, v
        k_, v_ = repeat_kv(k, att.n_rep), repeat_kv(v, att.n_rep)
        if att.forget_gate:
            out = F.scaled_dot_product_attention(q, k_, v_, attn_mask=self._forget_bias(att, x, i).to(q.dtype))
        elif self.n == 0 and self.meta_n:    # S015 prefill: every meta key, then causal over the new tokens
            M = self.meta_n
            allowed = torch.cat([torch.ones(T, M, dtype=torch.bool, device=x.device),
                                 torch.ones(T, T, dtype=torch.bool, device=x.device).tril()], dim=1)
            out = F.scaled_dot_product_attention(q, k_, v_, attn_mask=allowed)
        elif self.n == 0:
            out = F.scaled_dot_product_attention(q, k_, v_, is_causal=True)
        else:
            assert T == 1, "after the prefill, decode one token at a time"
            out = F.scaled_dot_product_attention(q, k_, v_)
        if att.attn_gate:
            gate = 2.0 * torch.sigmoid(att.attn_gate_proj(x))
            out = out * gate.transpose(1, 2).unsqueeze(-1).to(out.dtype)
        out = out.transpose(1, 2).reshape(B, T, att.n_heads * att.head_dim)
        return att.o_proj(out), v_local

    def _path(self, att, x, q, k, v, i):
        """S021: the conv on its cached last KERNEL - 1 inputs plus the new positions (one document), then the
        recurrent step on the cached keys; softmax in fp32; the module's own gate and o_proj."""
        P, (B, T, _) = att.path, x.shape
        with torch.autocast(x.device.type, enabled=False):
            u = P.proj(x)
            prev = self.hist.get((i, "P"))
            full = u if prev is None else torch.cat([prev, u], dim=1)
            self.hist[(i, "P")] = full[:, -(path_attn_lib.KERNEL - 1):]
            w, beta = P.finish(path_attn_lib.conv_doc(full, P.path_conv.float(), None)[:, -T:], x)
            s, self.k[i] = path_attn_lib.recurrent_step(q.float(), k.float(), w.transpose(1, 2),
                                                        beta.transpose(1, 2), self.k[i])
            p = torch.softmax(s / math.sqrt(att.head_dim), dim=-1)
        self.v[i] = v if self.v[i] is None else torch.cat([self.v[i], v], dim=2)
        return att._out(torch.matmul(p.to(v.dtype), repeat_kv(self.v[i], att.n_rep)), x, B, T)

    def _mlp(self, blk, h, i):
        """The block's MLP on h; S019: site D's conv on the cached last K - 1 cat(gate, up) plus the new positions."""
        if blk.canon_d is None:
            return blk.mlp(h)
        gu = self._canon(blk.canon_d, torch.cat([blk.mlp.gate_proj(h), blk.mlp.up_proj(h)], dim=-1), (i, "D"))
        g, u = gu.chunk(2, dim=-1)
        return blk.mlp.down_proj(F.silu(g) * u)

    def _smear(self, att, k_raw, i):
        """S007: the block's own smear on the cached last raw key plus the new positions (one document)."""
        prev = self.kraw[i]
        full = k_raw if prev is None else torch.cat([prev, k_raw], dim=1)
        self.kraw[i] = full[:, -1:]
        return att.smear(full)[:, -k_raw.size(1):]

    def _forget_bias(self, att, x, i):
        """S005: fp32 (B, H, T, n + T) bias for the new queries; c extends the cached sums (autocast off)."""
        with torch.autocast(x.device.type, enabled=False):
            c = torch.cumsum(att.forget_logf(x), dim=-1)                       # (B, H, T)
            if self.c[i] is not None:
                c = c + self.c[i][..., -1:]
                c_all = torch.cat([self.c[i], c], dim=-1)
            else:
                c_all = c
            self.c[i] = c_all
            bias = c.unsqueeze(-1) - c_all.unsqueeze(-2)
            if self.n == 0:
                T = x.size(1)
                bias = bias.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=x.device).tril(), float("-inf"))
            else:
                assert x.size(1) == 1, "after the prefill, decode one token at a time"
            return bias

    @torch.no_grad()
    def forward(self, ids: list[int], device) -> torch.Tensor:
        """feed ids (the whole prompt first, then one token per call); -> logits (T, V) of the fed positions."""
        m, cfg, P, T = self.m, self.cfg, self.n, len(ids)
        assert T >= 1 and P + T <= cfg.seq_len, f"{P}+{T} tokens exceed seq_len {cfg.seq_len}"
        idt = torch.tensor([ids], dtype=torch.long, device=device)
        x = m.tok_emb(idt)
        if cfg.role_segments:                        # S014: segments of the new tokens, carried from the cache
            seg = arch2.role_segment_ids(idt, None, cfg.role_segments)
            seg = torch.where(seg == 0, torch.full_like(seg, self.seg), seg)
            self.seg = int(seg[0, -1])
            x = x + m.role_table()[seg].to(x.dtype)
        M = self.meta_n
        if M and self.n == 0:                        # S015: each cache starts with its layer's meta keys and values
            for i, (k, v) in enumerate(arch2.meta_kv(m, x.dtype)):
                self.k[i], self.v[i] = k, v
        cos = m.rope_cos[M + P:M + P + T].to(x.dtype)[None, None]
        sin = m.rope_sin[M + P:M + P + T].to(x.dtype)[None, None]
        v1 = None
        if cfg.dwa or cfg.hyper_connections:         # S013
            x = self._loop2(x, cos, sin)
        for i, u in enumerate([] if cfg.dwa or cfg.hyper_connections else m.sched):
            blk, scale = m.blocks[u], norm_scale_for(cfg, i)
            h = blk.attn_norm(x)
            if scale != 1.0:
                h = h * scale
            h = self._canon(blk.canon_a, h, (i, "A"))
            a, v_local = self._attn(blk.attn, h, cos, sin, v1, i)
            x = x + a
            if blk.has_mlp:
                h = blk.mlp_norm(x)
                if scale != 1.0:
                    h = h * scale
                h = self._canon(blk.canon_c, h, (i, "C"))
                x = x + self._mlp(blk, h, i)
            if i == 0 and cfg.value_residual:
                v1 = v_local
        self.n = P + T
        z = m.norm(x)
        return (m.mos_out(z) if cfg.mos else m.lm_head(z))[0]

    def _loop2(self, x, cos, sin):
        """S013: the effective layers with DWA (xs) or hyper-connections (H streams), position by position."""
        m, cfg = self.m, self.cfg
        n = cfg.hyper_connections
        xs = [x] if cfg.dwa else None
        H = x.unsqueeze(-2).expand(*x.shape[:-1], n, x.size(-1)) if n else None
        v1 = None
        for i, u in enumerate(m.sched):
            blk, scale = m.blocks[u], norm_scale_for(cfg, i)
            h_in, Hn = blk.hc_attn.width(H) if n else (x, None)
            h = blk.attn_norm(h_in)
            h = h * scale if scale != 1.0 else h
            a, v_local = self._attn(blk.attn, self._canon(blk.canon_a, h, (i, "A")), cos, sin, v1, i)
            if n:
                H = blk.hc_attn.depth(H, Hn, a)
            else:
                x = x + a
            if blk.has_mlp:
                h_in, Hn = blk.hc_mlp.width(H) if n else (x, None)
                h = blk.mlp_norm(h_in)
                h = h * scale if scale != 1.0 else h
                out = self._mlp(blk, self._canon(blk.canon_c, h, (i, "C")), i)
                if n:
                    H = blk.hc_mlp.depth(H, Hn, out)
                else:
                    x = x + out
            if xs is not None:
                xs.append(x)
                x = arch2.dwa_mix(m.dwa_alpha[i], xs)
            if i == 0 and cfg.value_residual:
                v1 = v_local
        return H.mean(-2) if n else x
