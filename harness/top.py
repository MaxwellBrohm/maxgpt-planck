"""S012: TOP, a token-order-prediction auxiliary loss with a training-only head (train.top;
experiments/S012_top_aux/notes.txt; Zuhri et al. 2508.19228, Algorithm 1 and its ListNet loss).

  z_t       the model's final hidden state after its final norm (PlanckLM.forward(..., return_hidden=True)), the
            state the next-token head reads
  head      U_TOP (V, d), a bare Parameter COPIED from the tied embedding at build: nothing drawn from the torch RNG,
            every BASE parameter keeps its draw, and TOP's scores start at the next-token logits. Not a module of
            the model (S006's rule): the model's state_dict, model_cfg and n_params stay BASE's; checkpoints keep the
            head under "top"; its parameters are reported as training-only (budget.count_top); optimizer group
            "embed" (the tied head it copies; optim.split_params routes "top.*" there).
  targets   only positions t whose next-token target is supervised (tgt[t] != -100) get a TOP target. An
            OCCURRENCE of token v is a target position t' >= t in t's document (runs of equal doc ids; doc None: the
            row) with tgt[t'] = v and tgt[t'] supervised, at distance d = t' - t + 1 (d 1 is the next-token target).
            The paper's score of v is W - d for its first occurrence with d <= W, else -inf; W = seq_len.
  loss      ListNet per targeted t: -sum_v softmax(y_t)_v log_softmax(U z_t)_v = logsumexp(U z_t) - sum_v p_v (U z_t)_v,
            p_v = exp(-(d_v - 1)) / Z_t (the scores' softmax). Summed over targeted t; the trainer adds it to the
            next-token sum with weight 1 at every step and divides both by the step's n_sup.
  BAND      exp(-(d - 1)) for d > 104 is below fp32's smallest subnormal, so in fp32 those weights are exactly 0; the
            loss sums distances up to min(W, BAND), BAND = 128, which equals the full-W sum in fp32 (a test checks
            it against the full window and against a brute-force fp64 reference).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import docattn

BAND = 128
KEY_SHIFT = 1 << 20      # > any vocabulary size the harness builds (8,192 to 65,536)


def runs_of(doc: torch.Tensor | None, shape) -> torch.Tensor:
    """(B, T) run index of each position's document (maximal runs of equal ids); doc None: zeros (one document)."""
    if doc is None:
        return torch.zeros(shape, dtype=torch.long)
    return torch.cumsum(docattn.doc_starts(doc).long(), dim=1)


def prev_occurrence(tgt: torch.Tensor, run: torch.Tensor) -> torch.Tensor:
    """(B, T): for each supervised target position t', the previous supervised position with the same token in the
    same document run, else -1 (unsupervised positions: -1)."""
    B, T = tgt.shape
    ar = torch.arange(T).expand(B, T)
    sup = tgt != -100
    key = torch.where(sup, run * KEY_SHIFT + tgt.clamp(min=0), -(ar + 1))     # unsupervised: unique keys
    sk, order = torch.sort(key, dim=1, stable=True)                           # equal keys stay in position order
    prev_sorted = torch.where(sk[:, 1:] == sk[:, :-1], order[:, :-1], torch.full_like(order[:, :-1], -1))
    prev_sorted = torch.cat([torch.full_like(order[:, :1], -1), prev_sorted], dim=1)
    return torch.empty_like(order).scatter_(1, order, prev_sorted)


def top_targets(idx: torch.Tensor, tgt: torch.Tensor, doc: torch.Tensor | None) -> torch.Tensor:
    """Loader tensors (CPU) -> (3, B, T) int64: next-token targets, document runs, previous occurrences."""
    run = runs_of(doc, tgt.shape)
    return torch.stack([tgt, run, prev_occurrence(tgt, run)])


def top_loss_sum(s: torch.Tensor, t3: torch.Tensor, W: int, band: int = BAND) -> torch.Tensor:
    """s (B, T, V) TOP logits, t3 from top_targets -> the summed ListNet loss over targeted positions (fp32)."""
    tgt, run, prev = t3[0], t3[1], t3[2]
    B, T, _ = s.shape
    J = min(W, band, T)
    s = s.float()
    lse = torch.logsumexp(s, dim=-1)                                          # (B, T)
    sup = tgt != -100
    tsel = sup                                                                # the targeted positions t
    unf = lambda x, fill: F.pad(x, (0, J), value=fill).unfold(1, J, 1)[:, :T]   # noqa: E731  x[t + j] -> (B, T, J)
    tj, supj, runj, prevj = unf(tgt.clamp(min=0), 0), unf(sup, False), unf(run, -1), unf(prev, T)
    ar = torch.arange(T, device=s.device)
    ok = tsel[..., None] & supj & (runj == run[..., None]) & (prevj < ar[None, :, None])
    decay = torch.exp(-torch.arange(J, device=s.device, dtype=torch.float32))   # exp(-(d - 1)), d = j + 1
    w = ok.float() * decay
    g = s.gather(-1, tj)                                                      # s_t[tgt[t + j]]
    num, Z = (w * g).sum(-1), w.sum(-1)
    per = torch.where(tsel, lse - num / Z.clamp_min(1e-30), torch.zeros_like(lse))
    return per.sum()


class TOPHead(nn.Module):
    """The training-only TOP head (see the module docstring). tag/scheduled tell the trainer how to run it."""
    tag, scheduled = "top", False

    def __init__(self, emb_weight: torch.Tensor, window: int):
        super().__init__()
        self.weight = nn.Parameter(emb_weight.detach().clone())   # a copy, not the shared tensor; no RNG draw
        self.window = int(window)

    def targets(self, idx, tgt, doc) -> torch.Tensor:
        return top_targets(idx, tgt, doc)

    @staticmethod
    def n_targets(t3: torch.Tensor) -> int:
        return int((t3[0] != -100).sum())

    def loss_sum(self, z: torch.Tensor, lm_head: nn.Module, t3: torch.Tensor, n: int) -> torch.Tensor:
        """Summed TOP loss of one micro-batch (lm_head unused: the head is U_TOP)."""
        s = F.linear(z, self.weight)
        if n:
            return top_loss_sum(s, t3, self.window)
        return s.float().sum() * 0.0


def top_settings(tc: dict) -> bool:
    """train.top: false (off, the default) or true. W is fixed at the model's seq_len (the notes)."""
    v = tc.get("top", False)
    if not isinstance(v, bool):
        raise ValueError(f"train.top must be true or false, got {v!r}")
    return v
