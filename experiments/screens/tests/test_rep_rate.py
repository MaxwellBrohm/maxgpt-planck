"""S016's repetition rate (rep_rate.py). No GPU, tiny models.
  rate      a looping continuation scores near 1, one that never repeats 0, a constant one (n - 1)/n; only the
            continuation is searched (a 4-gram seen in the prompt does not count).
  greedy    stub decoders: one that loops (next = last + 1 mod 3) gives a looping continuation and a rate near 1;
            one that counts up never repeats (rate 0); with a real tiny model, greedy equals argmax of the full
            forward recomputed at every step (the KV path is the model's).
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import rep_rate as R  # noqa: E402


def test_rate_fixtures():
    loop = [1, 2, 3] * 43
    assert len(loop) == 129 and abs(R.rate(loop[:128]) - 122 / 125) < 1e-12
    assert R.rate(list(range(128))) == 0.0
    assert abs(R.rate([7] * 128) - 124 / 125) < 1e-12
    assert R.rate([1, 2, 3, 4]) == 0.0 and R.rate([]) == 0.0


class Stub:
    def __init__(self, step, V=50):
        self.step, self.V = step, V

    def __call__(self, model):
        return self

    def forward(self, ids, device):
        out = torch.full((len(ids), self.V), -10.0)
        for i, t in enumerate(ids):
            out[i, self.step(t) % self.V] = 10.0
        return out


def test_greedy_with_stub_decoders():
    g = R.greedy(None, [5, 9, 1], 128, "cpu", decoder=Stub(lambda t: (t % 3) + 1))
    assert len(g) == 128 and R.rate(g) > 0.95
    g = R.greedy(None, [0], 40, "cpu", decoder=Stub(lambda t: t + 1, V=1000))
    assert g == list(range(1, 41)) and R.rate(g) == 0.0


def test_greedy_matches_full_forward_argmax():
    from model import build_model
    from testutil import scramble, tiny
    for kw in ({}, {"mos": 2}, {"meta_tokens": 5}):
        m = scramble(build_model(tiny(**kw)), 3)
        prompt = torch.randint(0, 97, (10,), generator=torch.Generator().manual_seed(1)).tolist()
        g = R.greedy(m, prompt, 12, "cpu")
        seq = list(prompt)
        with torch.no_grad():
            for _ in range(12):
                seq.append(int(m(torch.tensor([seq]))[0][0, -1].argmax()))
        assert g == seq[len(prompt):], kw
