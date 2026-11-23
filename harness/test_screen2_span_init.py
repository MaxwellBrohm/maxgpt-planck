"""S017 init isolation (SCREENS2 round 3, N6: S017 is read as SIA, so its flag must keep every BASE draw). CPU,
train.main on the synthetic data. With train.span_curriculum on (the split active at step 0), every parameter at
build and the torch RNG state just after build equal the flag-off run's, bitwise, and so does the torch RNG state
after the first step (the checkpoint's rng_torch): the split draws nothing.
"""
from __future__ import annotations

import pytest
import torch

import runio
import train
from make_fake_data import make
from test_screen2_run import cfg

SPAN = {"train": {"span_curriculum": {"short": 24, "until_step": 15}}}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("span_init_data")
    make(str(d), docs=150, chats=120)
    return str(d)


def built_and_first_step(tmp_path, data, name, over, monkeypatch):
    seen = {}
    real = train.build_model

    def spy(*a, **k):
        m = real(*a, **k)
        seen["params"] = {n: p.detach().clone() for n, p in m.named_parameters()}
        seen["rng"] = torch.get_rng_state().clone()
        return m

    monkeypatch.setattr(train, "build_model", spy)
    path = cfg(tmp_path, name, data, over, 20)
    assert train.main([path, "--max-steps", "1"]) == 0
    ck = runio.load_checkpoint(runio.latest_checkpoint(str(tmp_path / name / "out")))
    assert ck["step"] == 1
    return seen, ck


def test_span_flag_draws_nothing(tmp_path, data, monkeypatch):
    off, ck_off = built_and_first_step(tmp_path, data, "off", {}, monkeypatch)
    on, ck_on = built_and_first_step(tmp_path, data, "on", SPAN, monkeypatch)
    assert off["params"].keys() == on["params"].keys()
    assert all(torch.equal(p, on["params"][n]) for n, p in off["params"].items())
    assert torch.equal(off["rng"], on["rng"])
    assert torch.equal(ck_off["rng_torch"], ck_on["rng_torch"])
    assert not all(torch.equal(p, ck_on["model"][n]) for n, p in ck_off["model"].items())   # the split acted
