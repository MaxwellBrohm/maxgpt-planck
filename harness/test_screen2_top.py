"""S012 TOP (train.top; top.py), model and step level. CPU, tiny models.
  targets    top_loss_sum equals a brute-force fp64 reference written from the paper (scores W - d of each token's
             first occurrence, ListNet against log_softmax of U z) on random packed rows with masked targets, for
             small W (window edge) and W = T; first occurrence, distance, other documents and -100 positions (as t
             and as occurrences) handled as the notes say; a rendered chat whose token recurs first in a user turn.
  band       BAND (128) equals the full window on rows longer than it.
  init       the head is a copy of the tied embedding (equal values, its own storage), draws nothing; group 'embed'.
  step       Trainer, grad_accum 2, unequal supervised counts, eager and lazy_metrics: loss, top_loss, top_n, top_w
             (1 in warmup: no schedule factor) and every gradient against (sum NTP + sum TOP) / n_sup by hand.
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

import schedule as S
from model import build_model
from optim import make_optimizer
from test_s3_docattn import ROWS
from test_s3_leak import T
from test_s3_loss_mask import ListLoader
from testutil import scramble, tiny
from top import BAND, TOPHead, top_loss_sum, top_targets
from trainer import Trainer

G = lambda s: torch.Generator().manual_seed(s)  # noqa: E731


def runs(doc):
    out = [0]
    for t in range(1, len(doc)):
        out.append(out[-1] + (doc[t] != doc[t - 1]))
    return out


def brute(s, tgt, doc, W):
    """fp64: sum over supervised t of -sum_v softmax(y_t)_v log_softmax(s_t)_v, plain loops."""
    s = s.double()
    total = torch.zeros((), dtype=torch.float64)
    for b in range(s.size(0)):
        tg, r = tgt[b].tolist(), runs(doc[b].tolist()) if doc is not None else [0] * s.size(1)
        for t in range(s.size(1)):
            if tg[t] == -100:
                continue
            first = {}
            for tp in range(t, min(t + W, s.size(1))):
                if r[tp] == r[t] and tg[tp] != -100 and tg[tp] not in first:
                    first[tg[tp]] = tp - t + 1
            vs = list(first)
            y = torch.tensor([W - first[v] for v in vs], dtype=torch.float64)
            p = torch.softmax(y, 0)
            total = total - (p * F.log_softmax(s[b, t], -1)[vs]).sum()
    return total


def batch(seed, doc_rows=ROWS, sup=0.6, V=11):
    g = G(seed)
    doc = torch.tensor(doc_rows)
    tgt = torch.randint(0, V, doc.shape, generator=g)        # a small V: tokens recur, so first occurrence matters
    tgt[torch.rand(doc.shape, generator=g) > sup] = -100
    return tgt, doc


@pytest.mark.parametrize("W", [1, 3, 7, T])
@pytest.mark.parametrize("packed", [False, True])
def test_loss_equals_bruteforce(W, packed):
    tgt, doc = batch(W + 10 * packed)
    doc = doc if packed else None
    s = torch.randn(tgt.shape[0], T, 11, generator=G(3))
    got = top_loss_sum(s, top_targets(None, tgt, doc), W)
    want = brute(s, tgt, doc, W)
    assert abs(float(got) - float(want)) <= 1e-5 * abs(float(want))


def test_band_equals_full_window():
    T2 = 300
    g = G(4)
    tgt = torch.randint(0, 150, (2, T2), generator=g)          # many distinct tokens: distances past BAND occur
    tgt[torch.rand(2, T2, generator=g) > 0.7] = -100
    s = torch.randn(2, T2, 150, generator=g)
    t3 = top_targets(None, tgt, None)
    full = top_loss_sum(s, t3, T2, band=T2)
    banded = top_loss_sum(s, t3, T2)
    assert BAND == 128 and torch.isclose(banded, full, rtol=1e-6, atol=0)
    assert abs(float(banded) - float(brute(s, tgt, None, T2))) <= 1e-5 * float(full)


def test_occurrence_in_unsupervised_turn_does_not_count():
    # targets of one chat document: t 0, 1 assistant (supervised), 2-4 a user turn (-100), 5, 6 assistant
    tgt = torch.tensor([[7, 8, 9, 3, 9, 3, 2]])
    sup = torch.tensor([[True, True, False, False, False, True, True]])
    tgt = torch.where(sup, tgt, torch.full_like(tgt, -100))
    s = torch.zeros(1, 7, 11)
    s[0, 0, 3] = 5.0                                           # token 3: in the user turn at d 4, supervised at d 6
    W = 7
    got = top_loss_sum(s, top_targets(None, tgt, None), W)
    assert abs(float(got) - float(brute(s, tgt, None, W))) < 1e-5
    # by hand at t 0: tokens 7 (d 1), 8 (d 2), 3 (d 6), 2 (d 7); token 9 never occurs supervised
    y = torch.tensor([W - 1, W - 2, W - 6, W - 7], dtype=torch.float64)
    ls = F.log_softmax(s[0, 0].double(), -1)[[7, 8, 3, 2]]
    t0 = -(torch.softmax(y, 0) * ls).sum()
    s1 = top_loss_sum(s, top_targets(None, tgt, None), W)
    rest = brute(s[:, 1:], tgt[:, 1:], None, W)
    assert abs(float(s1) - float(t0 + rest)) < 1e-5


def test_head_is_a_copy_and_draws_nothing():
    torch.manual_seed(0)
    m = build_model(tiny())
    state = torch.get_rng_state()
    head = TOPHead(m.tok_emb.weight, m.cfg.seq_len)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(head.weight, m.tok_emb.weight) and head.weight.data_ptr() != m.tok_emb.weight.data_ptr()
    assert head.window == 64 and "weight" not in dict(m.named_parameters()).get("top", {})
    opt = make_optimizer(m, {"lr": 1e-2, "embed_lr": 5e-3}, extra=head)
    g = {x["name"]: [id(p) for p in x["params"]] for x in opt.param_groups}
    assert id(head.weight) in g["embed"] and id(head.weight) not in g["matrix"]
    assert all(id(p) not in g["embed"] for n, p in m.named_parameters() if not n.startswith("tok_emb"))


def chat_batches(sups=(0.9, 0.3), seed=6):
    g, out = G(seed), []
    for p in sups:
        idx = torch.randint(0, 13, (len(ROWS), T), generator=g)
        tgt = torch.full_like(idx, -100)
        for b, r in enumerate(ROWS):
            for t in range(T - 1):
                if r[t] == r[t + 1] and torch.rand(1, generator=g) < p:
                    tgt[b, t] = idx[b, t + 1]
        out.append({"idx": idx, "tgt": tgt, "doc": torch.tensor(ROWS), "pos": None})
    return out


@pytest.mark.parametrize("lazy", [False, True])
def test_step_against_hand_reference(tmp_path, lazy):
    torch.manual_seed(1)
    m = scramble(build_model(tiny()), 1).train()
    head = TOPHead(m.tok_emb.weight, m.cfg.seq_len)
    rm, rh = copy.deepcopy(m), copy.deepcopy(head)
    batches = chat_batches()
    opt = make_optimizer(m, {"lr": 3e-3}, extra=head)
    grads, step = [], opt.step
    params = [*m.parameters(), *head.parameters()]
    opt.step = lambda: (grads.append([p.grad.clone() for p in params]), step())
    tr = Trainer(model=m, optimizer=opt, loader=ListLoader(batches), sched=S.full(10, warmup_steps=4), device="cpu",
                 amp=None, cfg={}, out_dir=str(tmp_path), grad_accum=2, grad_clip=1e9, log_every=1, ckpt_every=0,
                 keep_last=1, stable_points=set(), meta={}, lazy_metrics=lazy, mtp=head, mtp_weight=1.0)
    out = tr.read_metrics(tr.train_step())
    n_sup = sum(int((b["tgt"] != -100).sum()) for b in batches)
    total, ntp, top = 0.0, 0.0, 0.0
    for b in batches:
        logits, _, z = rm(b["idx"], doc=b["doc"], return_hidden=True)
        l1 = F.cross_entropy(logits.reshape(-1, 97), b["tgt"].reshape(-1), ignore_index=-100, reduction="sum")
        l2 = brute(z @ rh.weight.T, b["tgt"], b["doc"], m.cfg.seq_len).float()
        s2 = top_loss_sum(z @ rh.weight.T, top_targets(None, b["tgt"], b["doc"]), m.cfg.seq_len)
        assert abs(float(s2) / float(l2) - 1) < 1e-5
        total = total + l1 + s2
        ntp, top = ntp + float(l1), top + float(s2)
    (total / n_sup).backward()
    assert out["mtp_w"] == 1.0 and out["mtp_n"] == n_sup              # weight 1 in warmup; every supervised t
    assert abs(out["loss"] / (ntp / n_sup) - 1) < 1e-6 and abs(out["mtp_loss"] / (top / n_sup) - 1) < 1e-6
    for g, r in zip(grads[0], [p.grad for p in [*rm.parameters(), *rh.parameters()]]):
        torch.testing.assert_close(g, r, rtol=1e-4, atol=1e-7)
    assert (head.weight.grad is None) and len(grads[0]) == len(params)


def test_settings_and_mtp_combination_refused(tmp_path):
    from top import top_settings
    assert top_settings({}) is False and top_settings({"top": True}) is True
    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError):
            top_settings({"top": bad})
    import train
    from make_fake_data import make
    from testutil import write_run
    make(str(tmp_path / "d"), docs=40, chats=30)
    path = write_run(str(tmp_path / "r"), str(tmp_path / "d"), train={"top": True, "mtp": 1, "total_steps": 2})
    with pytest.raises(ValueError, match="two arms"):
        train.main([path])
