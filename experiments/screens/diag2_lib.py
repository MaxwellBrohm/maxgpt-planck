"""Batch 2's per-module readings for the C6 runner (diag_runner2.py; experiments/SCREENS2.txt B6 and each S0xx notes'
DIAGNOSTICS; reported, no rule). Batch 1's diag_lib.py is reused unchanged for IND, HD and the attention reading.

  modules2(sd)   CPU, from the checkpoint's state dict: S004's and S019's Canon kernels per layer and site (A, C, and D
                 split into Dg and Du: mean |w|, per tap, max) with C6-DIAG's NEAR ITS INIT per site (S004's 0.01);
                 S007's, S018's and S020's alpha and S020's beta per layer and KV head, NEAR ITS INIT at S007's 0.05,
                 and the heads far from the rest (|value| above 4 x the median |value| of the arm); S011's r and c per
                 matrix kind and layer (mean, p10, p90) and each W_bar's Frobenius norm; S013's DWA weights and HC's
                 static A_m, A_r, B, s_alpha, s_beta; S014's segment row norms and the user-assistant cosine.
  dyn2(model, rows)  on attn_diag's 200 CHAT windows (doc=None, real tokens only): S010's dead hidden units per layer
                 (relu output zero at every real token), S016's mean prior entropy and share of positions with
                 pi_max > 0.9, S013 hc4's mean |dynamic term| per sublayer (A_m, A_r, B) and the spread of the stream
                 norms (their SD over their mean, averaged over tokens). {} when the arm has none of these.
  path2(model, rows)  S021's DIAGNOSTICS (2026-11-21) on the same windows: per effective layer and head the mean
                 attended distance sum_j p_ij (i - j) over SINK's queries (real, position >= 64; attn_diag.rebuild's
                 probabilities, so every arm can be read: S021's arm and its own BASE); with PaTH, per effective layer
                 and KV head the mean beta and the share of real tokens with beta > 1 (a negative eigenvalue).
"""
from __future__ import annotations

import re
from contextlib import contextmanager

import torch
import torch.nn.functional as F

NEAR_CANON, NEAR_SMEAR, FAR = 0.01, 0.05, 4.0
CANON = re.compile(r"^blocks\.(\d+)\.canon_([acd])\.weight$")
SMEAR = re.compile(r"^blocks\.(\d+)\.attn\.smear_(alpha|beta)$")
MULT = re.compile(r"^blocks\.(\d+)\.(attn|mlp)\.(\w+_proj)\.mult_([rc])$")


def _canon(sd: dict) -> list:
    out = []
    for k in sorted(sd, key=lambda k: (int(CANON.match(k)[1]), k) if CANON.match(k) else (0, k)):
        m = CANON.match(k)
        if not m:
            continue
        w = sd[k].detach().float().abs()
        parts = [("D" + b, half) for b, half in zip("gu", w.chunk(2, dim=0))] if m[2] == "d" else [(m[2].upper(), w)]
        for site, x in parts:
            mean = float(x.mean())
            out.append({"layer": int(m[1]), "site": site, "mean_abs": mean, "mean_abs_by_tap": x.mean(dim=0).tolist(),
                        "max_abs": float(x.max()), "near_its_init": mean < NEAR_CANON})
    return out


def _smear(sd: dict) -> dict:
    rows = {}
    for k in sd:
        m = SMEAR.match(k)
        if m:
            rows.setdefault(m[2], []).append((int(m[1]), sd[k].detach().float()))
    out = {}
    for kind, v in rows.items():
        allv = torch.cat([x for _, x in v]).abs()
        med = float(allv.median())
        out[kind] = [{"layer": layer, "value": x.tolist(), "near_its_init": float(x.abs().mean()) < NEAR_SMEAR,
                      "far_heads": [i for i, a in enumerate(x.abs().tolist()) if med > 0 and a > FAR * med]}
                     for layer, x in sorted(v)]
    return out


def _mult(sd: dict) -> list:
    out = []
    for k in sorted(sd):
        m = MULT.match(k)
        if not m:
            continue
        x = sd[k].detach().float()
        row = {"layer": int(m[1]), "matrix": m[3], "vector": m[4], "mean": float(x.mean()),
               "p10": float(torch.quantile(x, 0.1)), "p90": float(torch.quantile(x, 0.9))}
        if m[4] == "r":
            w = sd[k[:-len("mult_r")] + "weight"].detach().float()
            c = sd[k[:-len("mult_r")] + "mult_c"].detach().float()
            row["w_norm"], row["w_bar_norm"] = float(w.norm()), float((x[:, None] * w * c[None, :]).norm())
        out.append(row)
    return out


def modules2(sd: dict) -> dict:
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    out: dict = {}
    if (c := _canon(sd)):
        out["canon"] = c
    if (s := _smear(sd)):
        out["smear"] = s
    if (m := _mult(sd)):
        out["multipliers"] = m
    dwa = sorted((int(k.split(".")[1]), v) for k, v in sd.items() if k.startswith("dwa_alpha."))
    if dwa:
        out["dwa_alpha"] = [v.detach().float().tolist() for _, v in dwa]
    hc = {k: v.detach().float().tolist() for k, v in sd.items() if re.search(r"\.hc_(am|ar|b|sa|sb)$", k)}
    if hc:
        out["hc_static"] = hc
    if "role_seg" in sd:
        r = sd["role_seg"].detach().float()
        out["role_rows"] = {"norms": r.norm(dim=1).tolist(), "cos_user_assistant": float(F.cosine_similarity(r[1], r[2], dim=0))}
    return out


@contextmanager
def _patched(obj, name, wrap):
    real = getattr(obj, name)
    setattr(obj, name, wrap(real))
    try:
        yield
    finally:
        setattr(obj, name, real)


@torch.no_grad()
def dyn2(model, rows: list[list[int]], device: str, pad_id: int = 0, batch_tokens: int = 8192) -> dict:
    import arch2
    cfg, acc = model.cfg, {"dead": {}, "prior": [], "hc": {}}
    hooks, lens = [], {}

    def real():
        return lens["mask"]

    if cfg.mlp_act == "relu2":
        for i, b in enumerate(model.blocks):
            def h(mod, inp, out, i=i):
                alive = ((F.relu(out) > 0) & real()[..., None]).any(dim=(0, 1))
                acc["dead"][i] = alive if i not in acc["dead"] else acc["dead"][i] | alive
            hooks.append(b.mlp.up_proj.register_forward_hook(h))
    if cfg.mos:
        def hp(mod, inp, z):
            pi = torch.softmax(F.linear(z, model.mos_prior.to(z.dtype)).float(), dim=-1)[real()]
            acc["prior"].append(torch.stack([-(pi * pi.clamp_min(1e-30).log()).sum(-1), (pi.max(-1).values > 0.9).float()], 1))
        hooks.append(model.norm.register_forward_hook(hp))
    ctx = []
    if cfg.hyper_connections:
        def ww(real_width, key):
            def f(self, H):
                Hn = arch2._rms(H)
                am = (self.hc_sa * torch.tanh(Hn @ self.hc_wm.to(Hn.dtype))).abs()[real()]
                ar = (self.hc_sa * torch.tanh(Hn @ self.hc_wr.to(Hn.dtype))).abs()[real()]
                bb = (self.hc_sb * torch.tanh(Hn @ self.hc_wb.to(Hn.dtype))).abs()[real()]
                nrm = H.float().norm(dim=-1)[real()]
                acc["hc"].setdefault(key(self), []).append([float(am.mean()), float(ar.mean()), float(bb.mean()),
                                                            float((nrm.std(-1) / nrm.mean(-1)).mean())])
                return real_width(self, H)
            return f
        ctx.append(_patched(arch2.HyperConn, "width", lambda r: ww(r, lambda s: id(s))))
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
    at = 0
    try:
        for c in ctx:
            c.__enter__()
        while at < len(order):
            T = len(rows[order[at]])
            sel = order[at:at + max(1, batch_tokens // T)]
            at += len(sel)
            idx = torch.full((len(sel), T), pad_id, dtype=torch.long)
            for r_, i in enumerate(sel):
                idx[r_, :len(rows[i])] = torch.tensor(rows[i], dtype=torch.long)
            lens["mask"] = (torch.arange(T)[None, :] < torch.tensor([len(rows[i]) for i in sel])[:, None]).to(device)
            model(idx.to(device))
    finally:
        for c in ctx:
            c.__exit__(None, None, None)
        for h in hooks:
            h.remove()
    out: dict = {}
    if acc["dead"]:
        out["dead_units_share"] = [float((~acc["dead"][i]).float().mean()) for i in sorted(acc["dead"])]
    if acc["prior"]:
        p = torch.cat(acc["prior"])
        out["mos_prior"] = {"mean_entropy": float(p[:, 0].mean()), "share_pi_max_gt_0.9": float(p[:, 1].mean())}
    if acc["hc"]:
        out["hc_dynamic"] = [dict(zip(("mean_abs_dyn_am", "mean_abs_dyn_ar", "mean_abs_dyn_b", "stream_norm_spread"),
                                      [sum(x[j] for x in v) / len(v) for j in range(4)])) for v in acc["hc"].values()]
    return out


@torch.no_grad()
def path2(model, rows: list[list[int]], device: str, pad_id: int = 0, batch_tokens: int = 8192) -> dict:
    import attn_diag as AD
    from blocks import Attention
    acc: dict = {"dist": {}, "nq": {}, "beta": {}, "gt1": {}, "nt": {}}
    st = {"call": 0, "args": None, "lens": None}

    def pre(mod, args, kwargs):
        st["args"] = {**dict(zip(AD.ARGS, args)), **kwargs}

    def post(mod, args, kwargs, out):
        i, a = st["call"], st["args"]
        st["call"] += 1
        T = a["x"].size(1)
        real = torch.arange(T, device=a["x"].device)[None, :] < st["lens"][:, None]
        q = real & (torch.arange(T, device=a["x"].device)[None, :] >= AD.SINK_FROM)
        _, p, _ = AD.rebuild(mod, a)
        lag = (torch.arange(T, device=p.device)[:, None] - torch.arange(T, device=p.device)[None, :]).clamp_min(0)
        d = ((p * lag).sum(-1) * q[:, None, :]).sum(dim=(0, 2)).double().cpu()
        acc["dist"][i] = d if i not in acc["dist"] else acc["dist"][i] + d
        acc["nq"][i] = acc["nq"].get(i, 0) + int(q.sum())
        if mod.path is not None:
            beta = mod.path.w_beta(a["x"], a.get("smear"))[1][real]                      # (n_real, Hkv)
            for k, v in (("beta", beta.sum(0)), ("gt1", (beta > 1).float().sum(0))):
                acc[k][i] = v.double().cpu() if i not in acc[k] else acc[k][i] + v.double().cpu()
            acc["nt"][i] = acc["nt"].get(i, 0) + beta.size(0)

    hooks = []
    for m in model.modules():
        if isinstance(m, Attention):
            hooks += [m.register_forward_pre_hook(pre, with_kwargs=True), m.register_forward_hook(post, with_kwargs=True)]
    order, at = sorted(range(len(rows)), key=lambda i: -len(rows[i])), 0
    try:
        while at < len(order):
            T = len(rows[order[at]])
            sel = order[at:at + max(1, batch_tokens // T)]
            at += len(sel)
            idx = torch.full((len(sel), T), pad_id, dtype=torch.long)
            for r_, i in enumerate(sel):
                idx[r_, :len(rows[i])] = torch.tensor(rows[i], dtype=torch.long)
            st["lens"], st["call"] = torch.tensor([len(rows[i]) for i in sel]).to(device), 0
            model(idx.to(device))
    finally:
        for h in hooks:
            h.remove()
    L = sorted(acc["dist"])
    out = {"attended_distance": [(acc["dist"][i] / max(1, acc["nq"][i])).tolist() for i in L],
           "distance_queries": [acc["nq"][i] for i in L]}
    if acc["nt"]:
        out["beta_mean"] = [(acc["beta"][i] / acc["nt"][i]).tolist() for i in L]
        out["beta_gt1_share"] = [(acc["gt1"][i] / acc["nt"][i]).tolist() for i in L]
    return out
