"""SCREENS batch 2 flags on CUDA (the PC; every test skips without CUDA): the real flash varlen kernel against the
fp32 mask reference under bf16 (test_s3_docattn's parity rule: varlen no further from fp32 than the bf16 mask path,
x1.5), the bitwise leak probes on both engines, and the startup self-test on varlen. S015's varlen path runs
[meta keys, document] streams through the same kernel, so its parity here is the check the notes ask for.
"""
from __future__ import annotations

from contextlib import nullcontext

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
# REVISED 2026-11-29 (SCREENS2.txt BATCH 2 KIT FIXES, problem C). The 11-21 form compared the arm's SIGNED summed-loss
# error with BASE's on one draw, x1.5 + 1e-4 (test_s3_docattn's varlen rule, where both sides are one model with one set
# of weights). Between two models a signed sum of per-token errors is a cancellation draw: on the CPU under bf16 autocast
# BASE against BASE at the next draw failed that clause 6 times in 20 (PaTH against BASE 5 in 20), and on the 5070 it
# failed PaTH at 2.745e-4 against 2.422e-4 while PaTH's logits and gradient errors were below BASE's. Every term is now
# a norm (as logits and gradients always were): the loss term is the per-token loss vector's relative error, and each
# term is the median over DRAWS draws (weights and tokens), the same draws for both arms. The x1.5 + 1e-4 is unchanged.
DRAWS = (0, 1, 2)


def tok_loss(m, impl, batches, amp=None):
    """Per-token losses (fp32, supervised positions only) of every micro-batch, no grad: the terms the summed loss adds."""
    m.doc_attn = impl
    out = []
    with torch.no_grad():
        for idx, tgt, doc in batches:
            with (amp() if amp else nullcontext()):
                _, ls = m(idx, tgt, doc, reduction="none")
            out.append(ls.float()[tgt.reshape(-1) != -100])
    return torch.cat(out)


def path_bf16_errs(rows, kw, device, amp, draws=DRAWS):
    """{base, path}: (logits, per-token loss, grads) relative errors of the bf16 run against the same draw's fp32 run,
    each the median over draws; the signed summed-loss error rides along for the record (never asserted)."""
    flat = lambda d: torch.cat([d[n].flatten() for n in sorted(d)])  # noqa: E731
    err = {}
    for name, extra in (("base", {}), ("path", {"path_attn": True})):
        per = []
        for s in draws:
            torch.manual_seed(0)
            m = scramble(build_model(tiny(**{**kw, **extra})), s).to(device)
            batches = make_batches(rows, m.cfg.vocab_size, device, seed=s)
            lr, sr, gr = fwd_bwd(m, "mask", batches)
            lm, sm, gm = fwd_bwd(m, "mask", batches, amp)
            assert torch.isfinite(lm).all() and torch.isfinite(flat(gm)).all()
            tr, tm = tok_loss(m, "mask", batches), tok_loss(m, "mask", batches, amp)
            assert torch.isfinite(tm).all()
            per.append((rel(lm, lr), rel(tm, tr), rel(flat(gm), flat(gr)), abs(sm - sr) / abs(sr)))
        err[name] = tuple(float(x) for x in torch.tensor(per).median(0).values)
        print(f"\n{name}: bf16 vs fp32 rel err (median of {len(draws)}) logits {err[name][0]:.3g} per-token loss "
              f"{err[name][1]:.3g} grads {err[name][2]:.3g} (summed loss {err[name][3]:.3g}, not asserted); draw "
              f"{draws[0]} logits {per[0][0]:.6g} grads {per[0][2]:.6g} summed loss {per[0][3]:.6g}")
    return err


def bf16_within(err) -> bool:
    return all(p <= 1.5 * b + 1e-4 for p, b in zip(err["path"][:3], err["base"][:3]))


@cuda_only
@pytest.mark.parametrize("case", ["tiny", "big"])
def test_cuda_path_bf16_against_fp32(case):
    """PaTH's products run in fp32 under bf16 autocast: the arm's bf16 error against its own fp32 run is no larger than
    BASE's bf16 mask-path error against BASE's fp32 run (x1.5 + 1e-4), on logits, per-token loss and gradients (each the
    median over DRAWS); all finite."""
    if case == "big":
        g = torch.Generator().manual_seed(1)
        starts = torch.rand(2, 2048, generator=g) < 8 / 2048
        starts[:, 0] = True
        rows, kw = torch.cumsum(starts.long(), 1), BIG
    else:
        rows, kw = ROWS, {}
    err = path_bf16_errs(rows, kw, "cuda", BF16)
    assert bf16_within(err), err


def test_path_bf16_against_fp32_cpu():
    """The same rule on the CPU's bf16 autocast at the tiny shape (so it runs, and is watched failing, on the Mac:
    mutant path_probs_fp8_under_autocast)."""
    err = path_bf16_errs(ROWS, {}, "cpu", lambda: torch.autocast("cpu", dtype=torch.bfloat16))
    assert bf16_within(err), err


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
