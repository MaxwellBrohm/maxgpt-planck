"""S017: a sequence-length curriculum by attention span (train.span_curriculum; experiments/S017_seqlen_curr/notes.txt).

  train.span_curriculum: {short: S, until_step: U}   (absent = off, the default)
For steps 0..U-1 the trainer splits every packed row at column S before the forward: tokens at columns >= S get a
new document id, so attention (mask or varlen) and RoPE positions (restarting there) treat the two halves as
separate documents, as two S-token rows would. From step U the rows are the loader's. The loader, the rows, the
token order, the targets and the loss mask are never changed (the same token stream as BASE), and the model and
its init are BASE's. Pack mode only (bucket rows carry no document ids).
"""
from __future__ import annotations

import torch

from model import positions_from_doc


def span_settings(tc: dict, seq_len: int, total_steps: int, mode: str) -> tuple[int, int] | None:
    """train keys -> (short, until_step) or None (off). short in [2, seq_len), until_step in [1, total_steps]."""
    v = tc.get("span_curriculum")
    if v is None:
        return None
    if not isinstance(v, dict) or set(v) != {"short", "until_step"}:
        raise ValueError(f"train.span_curriculum must be {{short, until_step}}, got {v!r}")
    s, u = v["short"], v["until_step"]
    for k, x in (("short", s), ("until_step", u)):
        if isinstance(x, bool) or not isinstance(x, int):
            raise ValueError(f"train.span_curriculum.{k} must be an integer, got {x!r}")
    if not 2 <= s < seq_len:
        raise ValueError(f"train.span_curriculum.short must be in [2, seq_len {seq_len}), got {s}")
    if not 1 <= u <= total_steps:
        raise ValueError(f"train.span_curriculum.until_step must be in [1, {total_steps}], got {u}")
    if mode != "pack":
        raise ValueError("train.span_curriculum needs data.mode pack (document ids)")
    return int(s), int(u)


def split_batch(b: dict, short: int) -> dict:
    """A loader batch with every row split at column short: new doc ids from that column on, positions recomputed
    from them. idx and tgt are the same tensors (never changed)."""
    doc = b["doc"]
    col = torch.arange(doc.size(1), device=doc.device)[None, :] >= short
    doc2 = doc * 2 + col.to(doc.dtype)
    return {**b, "doc": doc2, "pos": positions_from_doc(doc2).to(b["pos"].dtype if b.get("pos") is not None
                                                                   else torch.long)}
