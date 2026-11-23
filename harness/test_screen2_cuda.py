"""SCREENS batch 2 flags on CUDA (the PC; every test skips without CUDA): the real flash varlen kernel against the
fp32 mask reference under bf16 (test_s3_docattn's parity rule: varlen no further from fp32 than the bf16 mask path,
x1.5), the bitwise leak probes on both engines, and the startup self-test on varlen. S015's varlen path runs
[meta keys, document] streams through the same kernel, so its parity here is the check the notes ask for.
"""
from __future__ import annotations

import pytest
import torch

import docattn
import selftest
from model import build_model
from test_s3_docattn import BF16, ROWS, cuda_leak_probes, cuda_only, fwd_bwd, make_batches, rel
from test_s3_leak import DOC
from testutil import ARMS, scramble, tiny

B2 = ["relu2", "multipliers", "dwa", "hc4", "role_segments", "meta_tokens", "mos2",
      "canon_acd", "smear_post", "smear_kv"]   # S019, S020 (2026-10-19)
BIG = dict(vocab_size=8192, d_model=192, n_layers=4, n_heads=3, n_kv_heads=3, head_dim=64, mlp_hidden=488,
           seq_len=2048)


@cuda_only
@pytest.mark.parametrize("arm", B2 + ["meta_big"])
def test_cuda_varlen_parity_b2(arm):
    if arm == "meta_big":
        g = torch.Generator().manual_seed(1)
        starts = torch.rand(2, 2048, generator=g) < 8 / 2048
        starts[:, 0] = True
        rows, kw = torch.cumsum(starts.long(), 1), {**BIG, "meta_tokens": 128}
    else:
        rows, kw = ROWS, ARMS[arm]
    torch.manual_seed(0)
    m = scramble(build_model(tiny(**kw)), 0).cuda()
    batches = make_batches(rows, m.cfg.vocab_size, "cuda")
    lr, sr, gr = fwd_bwd(m, "mask", batches)
    lm, sm, gm = fwd_bwd(m, "mask", batches, BF16)
    lv, sv, gv = fwd_bwd(m, "varlen", batches, BF16)
    em, ev = rel(lm, lr), rel(lv, lr)
    print(f"\n{arm}: logits rel err mask {em:.3g} varlen {ev:.3g}; loss {sr:.5f} {sm:.5f} {sv:.5f}")
    assert ev <= 1.5 * em + 1e-4 and abs(sv - sr) <= 1.5 * abs(sm - sr) + 1e-4 * abs(sr)
    flat = lambda d: torch.cat([d[n].flatten() for n in sorted(d)])  # noqa: E731
    assert rel(flat(gv), flat(gr)) <= 1.5 * rel(flat(gm), flat(gr)) + 1e-4


@cuda_only
@pytest.mark.parametrize("impl", ["mask", "varlen"])
@pytest.mark.parametrize("arm", B2)
def test_cuda_leak_probes_b2(arm, impl):
    m = scramble(build_model(tiny(**ARMS[arm])), 0).cuda()
    m.doc_attn = impl
    cuda_leak_probes(m, DOC)


@cuda_only
@pytest.mark.parametrize("arm", B2)
def test_cuda_selftest_varlen_b2(arm):
    torch.manual_seed(0)
    m = build_model(tiny(**ARMS[arm])).cuda()
    docattn.set_doc_attn(m, "varlen", "cuda")
    out = selftest.run_selftests(m, "cuda", BF16)
    assert len(out) == 12 and all(v < 3e-2 for v in out.values()), out


# ---------------- S021 PaTH (2026-11-21): the mask engine only, so no varlen parity; bf16 against fp32 instead ----
@cuda_only
@pytest.mark.parametrize("case", ["tiny", "big"])
def test_cuda_path_bf16_against_fp32(case):
    """PaTH's products run in fp32 under bf16 autocast: the arm's bf16 error against its own fp32 run is no larger than
    BASE's bf16 mask-path error against BASE's fp32 run (x1.5 + 1e-4), on logits, loss and gradients; all finite."""
    if case == "big":
        g = torch.Generator().manual_seed(1)
        starts = torch.rand(2, 2048, generator=g) < 8 / 2048
        starts[:, 0] = True
        rows, kw = torch.cumsum(starts.long(), 1), BIG
    else:
        rows, kw = ROWS, {}
    err = {}
    for name, extra in (("base", {}), ("path", {"path_attn": True})):
        torch.manual_seed(0)
        m = scramble(build_model(tiny(**{**kw, **extra})), 0).cuda()
        batches = make_batches(rows, m.cfg.vocab_size, "cuda")
        lr, sr, gr = fwd_bwd(m, "mask", batches)
        lm, sm, gm = fwd_bwd(m, "mask", batches, BF16)
        flat = lambda d: torch.cat([d[n].flatten() for n in sorted(d)])  # noqa: E731
        assert torch.isfinite(lm).all() and torch.isfinite(flat(gm)).all()
        err[name] = (rel(lm, lr), abs(sm - sr) / abs(sr), rel(flat(gm), flat(gr)))
        print(f"\n{case} {name}: bf16 vs fp32 rel err logits {err[name][0]:.3g} loss {err[name][1]:.3g} "
              f"grads {err[name][2]:.3g}")
    assert all(p <= 1.5 * b + 1e-4 for p, b in zip(err["path"], err["base"])), err


@cuda_only
def test_cuda_path_leak_probes_and_varlen_refused():
    m = scramble(build_model(tiny(path_attn=True)), 0).cuda()
    m.doc_attn = "mask"
    cuda_leak_probes(m, DOC)
    with pytest.raises(ValueError, match="path_attn"):
        docattn.set_doc_attn(m, "varlen", "cuda")


@cuda_only
def test_cuda_path_forms_and_selftest():
    import path as P
    g = torch.Generator().manual_seed(2)
    q, k = (torch.randn(2, 3, 300, 64, generator=g, dtype=torch.float64) for _ in range(2))
    w = torch.nn.functional.normalize(torch.randn(2, 3, 300, 64, generator=g, dtype=torch.float64), dim=-1)
    beta = 2 * torch.rand(2, 3, 300, generator=g, dtype=torch.float64)
    want = P.logits_chunked(q, k, w, beta, 7)                        # fp64 on the CPU
    got = P.logits_chunked(*(t.float().cuda() for t in (q, k, w, beta))).double().cpu()
    fin = torch.isfinite(want)
    assert torch.equal(fin, torch.isfinite(got)) and torch.allclose(got[fin], want[fin], atol=1e-3, rtol=1e-3)
    torch.manual_seed(0)
    m = build_model(tiny(path_attn=True)).cuda()
    out = selftest.run_selftests(m, "cuda", BF16)
    assert len(out) == 12 and all(v < 3e-2 for v in out.values()), out
