"""S017 span curriculum (train.span_curriculum; span.py). CPU.
  settings   only {short, until_step} integers in range, pack mode; absent or null = off.
  split      split_batch relabels exactly the documents that cross column `short` (a plain loop reference), and
             positions restart there; idx and tgt are the loader's tensors.
  run        a 30-step run with until_step 15: the model sees split rows at steps 1..15 only and the loader's rows
             after; idx and tgt equal the flag-off run's at every step (the same token stream); the start record.
  leak       on split rows the two halves are separate documents: the leak probes on the doc ids split_batch makes.
"""
from __future__ import annotations

import os

import pytest
import torch

import train
from make_fake_data import make
from model import build_model, positions_from_doc
from span import span_settings, split_batch
from test_s3_leak import jacobian_check, perturb_check
from testutil import scramble, tiny, write_run

HERE = os.path.dirname(os.path.abspath(__file__))


def test_settings():
    assert span_settings({}, 64, 40, "pack") is None and span_settings({"span_curriculum": None}, 64, 40, "pack") is None
    assert span_settings({"span_curriculum": {"short": 24, "until_step": 15}}, 64, 40, "pack") == (24, 15)
    for bad in ({"short": 64, "until_step": 3}, {"short": 1, "until_step": 3}, {"short": 24, "until_step": 0},
                {"short": 24, "until_step": 41}, {"short": 24.0, "until_step": 3}, {"short": True, "until_step": 3},
                {"short": 24}, {"short": 24, "until_step": 3, "x": 1}, [24, 3], 24):
        with pytest.raises(ValueError):
            span_settings({"span_curriculum": bad}, 64, 40, "pack")
    with pytest.raises(ValueError, match="pack"):
        span_settings({"span_curriculum": {"short": 24, "until_step": 3}}, 64, 40, "bucket")


def split_loop(doc: list[int], short: int) -> list[int]:
    """Runs of the split rows by hand: a new run at every original document start and at column short."""
    out, r = [], 0
    for t in range(len(doc)):
        if t > 0 and (doc[t] != doc[t - 1] or t == short):
            r += 1
        out.append(r)
    return out


def runs(doc: list[int]) -> list[int]:
    out = [0]
    for t in range(1, len(doc)):
        out.append(out[-1] + (doc[t] != doc[t - 1]))
    return out


@pytest.mark.parametrize("short", [2, 5, 9, 11, 19])
def test_split_matches_loop(short):
    rows = [[0] * 4 + [1] + [2] * 6 + [0] * 3 + [3] * 3 + [9] * 3, [7] * 20, [1] * 9 + [2] * 11]
    b = {"idx": torch.arange(60).view(3, 20), "tgt": torch.arange(60).view(3, 20) + 1, "doc": torch.tensor(rows),
         "pos": positions_from_doc(torch.tensor(rows))}
    s = split_batch(b, short)
    assert s["idx"] is b["idx"] and s["tgt"] is b["tgt"]
    for i, r in enumerate(rows):
        assert runs(s["doc"][i].tolist()) == split_loop(r, short)
    assert torch.equal(s["pos"], positions_from_doc(s["doc"])) and (s["pos"][:, short] == 0).all()


def test_leak_probes_on_split_rows():
    doc = [0] * 4 + [1] + [2] * 6 + [0] * 3 + [3] * 3 + [9] * 3
    split = split_batch({"idx": None, "tgt": None, "doc": torch.tensor([doc]), "pos": None}, 8)["doc"][0].tolist()
    m = scramble(build_model(tiny()), 0)
    for grad in (True, False):
        perturb_check(m, split, grad)
    jacobian_check(m, split)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("span_data")
    make(str(d), docs=150, chats=120)
    return str(d)


def capture(monkeypatch):
    seen = []
    orig = train.Trainer.train_step

    def spy(self):
        f = self.fwd
        self.fwd = lambda idx, tgt, doc, pos, **kw: (seen.append((self.step, idx.clone(), tgt.clone(), doc.clone(),
                                                                 pos.clone())), f(idx, tgt, doc, pos, **kw))[1]
        try:
            return orig(self)
        finally:
            self.fwd = f
    monkeypatch.setattr(train.Trainer, "train_step", spy)
    return seen


def test_run_splits_only_before_until_and_keeps_the_stream(tmp_path, data, monkeypatch):
    tr = {"total_steps": 30, "span_curriculum": {"short": 24, "until_step": 15}}
    on = write_run(str(tmp_path / "on"), data, train=tr)
    off = write_run(str(tmp_path / "off"), data, train={"total_steps": 30})
    s_on = capture(monkeypatch)
    assert train.main([on]) == 0
    monkeypatch.undo()
    s_off = capture(monkeypatch)
    assert train.main([off]) == 0
    assert len(s_on) == len(s_off) == 30 * 2                      # grad_accum 2
    crossed = 0
    for (st, i1, t1, d1, p1), (st0, i0, t0, d0, p0) in zip(s_on, s_off):
        assert st == st0 and torch.equal(i1, i0) and torch.equal(t1, t0)
        if st < 15:
            for r in range(d0.size(0)):
                assert runs(d1[r].tolist()) == split_loop(d0[r].tolist(), 24)
            assert torch.equal(p1, positions_from_doc(d1))
            crossed += int((d0[:, 24] == d0[:, 23]).sum())
        else:
            assert torch.equal(d1, d0) and torch.equal(p1, p0)
    assert crossed > 0                                           # the split touched real documents


@pytest.mark.parametrize("aux", [{"top": True}, {"mtp": 1}])
def test_span_with_an_aux_head_refused(tmp_path, data, aux):
    path = write_run(str(tmp_path / "r"), data, train={"total_steps": 4, **aux,
                                                       "span_curriculum": {"short": 24, "until_step": 2}})
    with pytest.raises(ValueError, match="one change per arm"):
        train.main([path])
