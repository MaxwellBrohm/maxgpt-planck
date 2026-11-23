"""SCREENS batch 2 model flags against plain references, part 2 (split from test_screen2_semantics.py for the file
size): S015 meta tokens (the literal prepend; input-independent meta keys), S016 MoS (normalised log-probabilities,
a loop mixture, numerical rank, the loss reads log p, the chunked loss refused), S014's decoder carrying the segment,
and data_prep/bpb.py's scoring path on these flags. CPU, tiny, scrambled weights.
"""
from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn.functional as F

from model import build_model
from test_screen2_semantics import ROLES, G, arm, seg_loop  # noqa: F401
from testutil import scramble, tiny


def meta_reference(m, ids: list[int]) -> torch.Tensor:
    """The literal form: a BASE-shape model with m's weights runs [M meta embeddings, the document] as one causal
    sequence at positions 0..M+L-1, and the M meta outputs are dropped."""
    M = m.cfg.meta_tokens
    ref = build_model(tiny(seq_len=m.cfg.seq_len + M))
    ref.load_state_dict({k: v for k, v in m.state_dict().items() if k != "meta_tok"})
    h = ref.tok_emb.register_forward_hook(lambda mod, i, o: torch.cat([m.meta_tok[None], o[:, M:]], dim=1))
    try:
        return ref(torch.tensor([[0] * M + ids]))[0][:, M:]
    finally:
        h.remove()


def test_meta_tokens_equal_literal_prepend():
    m = arm(meta_tokens=5)
    docs = [torch.randint(0, 97, (n,), generator=G(n)).tolist() for n in (7, 1, 13, 4)]
    row = sum(docs, [])
    doc = torch.tensor([sum(([i] * len(d) for i, d in enumerate(docs)), [])])
    with torch.no_grad():
        packed, at = m(torch.tensor([row]), doc=doc)[0], 0
        for d in docs:
            want = meta_reference(m, d)
            torch.testing.assert_close(m(torch.tensor([d]))[0], want, atol=2e-5, rtol=1e-4)     # doc=None
            torch.testing.assert_close(packed[:, at:at + len(d)], want, atol=2e-5, rtol=1e-4)
            at += len(d)


def test_meta_keys_do_not_depend_on_the_input():
    m = arm(meta_tokens=5)
    caps = []
    for s in (1, 2):
        got = []
        hooks = [b.attn.register_forward_pre_hook(
            lambda mod, a, kw: got.append([t.clone() for t in kw["meta"]]) if not isinstance(kw.get("meta"), list)
            else None, with_kwargs=True) for b in m.blocks]
        try:
            with torch.no_grad():
                m(torch.randint(0, 97, (2, 20), generator=G(s)), doc=torch.tensor([[0] * 9 + [1] * 11] * 2))
        finally:
            for h in hooks:
                h.remove()
        caps.append(got)
    assert len(caps[0]) == m.cfg.depth
    assert all(torch.equal(a, b) for la, lb in zip(*caps) for a, b in zip(la, lb))


def test_mos_reference_normalised_and_rank():
    m = arm(mos=2)
    idx = torch.randint(0, 97, (4, 50), generator=G(5))
    with torch.no_grad():
        lp, _ = m(idx)
        torch.testing.assert_close(torch.logsumexp(lp, -1), torch.zeros(4, 50), atol=1e-5, rtol=0)
        st = {}
        h = m.norm.register_forward_hook(lambda mod, i, o: st.setdefault("z", o))
        m(idx)
        h.remove()
        zz, E = st["z"], m.lm_head.weight
        pi = torch.softmax(zz @ m.mos_prior.T, -1)
        p = sum(pi[..., k:k + 1] * torch.softmax(torch.tanh(zz @ m.mos_w[k].T) @ E.T, -1) for k in range(2))
        torch.testing.assert_close(lp, torch.log(p), atol=2e-5, rtol=1e-4)
        # numerical rank in float64 (rtol 1e-9): one softmax's log-probabilities have rank <= d + 1 = 33
        flat = m.double()(idx)[0].reshape(-1, 97)
        assert torch.linalg.matrix_rank(flat, rtol=1e-9) > 33
        bl = F.log_softmax(scramble(build_model(tiny()), 0).double()(idx)[0], -1).reshape(-1, 97)
        assert torch.linalg.matrix_rank(bl, rtol=1e-9) <= 33
    with pytest.raises(ValueError, match="ce_chunk_rows"):
        m(idx, idx, ce_chunk=2)


def test_mos_loss_reads_log_p():
    m = arm(mos=2)
    idx, tgt = torch.randint(0, 97, (2, 20), generator=G(6)), torch.randint(0, 97, (2, 20), generator=G(7))
    lp, loss = m(idx, tgt)
    want = -lp.gather(-1, tgt[..., None]).mean()
    assert math.isclose(float(loss), float(want), rel_tol=1e-5)
    mm = copy.deepcopy(m)
    with torch.no_grad():
        mm.mos_w[1].copy_(mm.mos_w[0])
        mm.mos_prior.zero_()
    one = scramble(build_model(tiny()), 0)
    one.load_state_dict({k: v for k, v in mm.state_dict().items() if not k.startswith("mos_")})
    with torch.no_grad():                    # equal components: the mixture is that one softmax of tanh contexts
        st = {}
        h = mm.norm.register_forward_hook(lambda mod, i, o: st.setdefault("z", o))
        lp2 = mm(idx)[0]
        h.remove()
        one_lp = F.log_softmax(torch.tanh(st["z"] @ mm.mos_w[0].T) @ mm.lm_head.weight.T, -1)
        torch.testing.assert_close(lp2, one_lp, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("prefill", [1, 2, 5])
def test_role_decode_carries_the_segment(prefill):
    """KVDecoder across turn boundaries (test_decode's random ids may hold no role token)."""
    from decode import KVDecoder
    m = arm(11, role_segments=ROLES)
    ids = [1, 3, 9, 9, 5, 4, 8, 8, 8, 5, 3, 7, 7, 9, 2, 8, 9, 6, 9, 9]
    with torch.no_grad():
        full = m(torch.tensor([ids]))[0][0]
    dec = KVDecoder(m)
    got = [dec.forward(ids[:prefill], "cpu")] + [dec.forward([t], "cpu") for t in ids[prefill:]]
    torch.testing.assert_close(torch.cat(got), full, atol=2e-5, rtol=1e-4)
    assert dec.seg == 4                                       # the tool turn is current at the end


@pytest.mark.parametrize("kw", [{"mos": 2}, {"meta_tokens": 5}, {"role_segments": ROLES}])
def test_bpb_nll_equals_the_loss_path(kw):
    """data_prep/bpb.py's nll_items on a batch 2 model equals the model's own summed loss (the training path)."""
    import os
    import sys
    dp = os.environ.get("PLANCK_DATA_PREP") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
        __file__))), "data_prep")
    if dp not in sys.path:
        sys.path.insert(0, dp)
    import bpb
    m = arm(4, **kw)
    g = G(9)
    items = [(torch.randint(0, 97, (n,), generator=g).tolist(), c, 0, None) for n, c in ((30, 10), (17, 3), (8, 1))]
    nll, ntok = bpb.nll_items(m, items, "cpu", 0, 4096)
    with torch.no_grad():
        for (ids, c, _, _), got in zip(items, nll):
            tgt = torch.full((1, len(ids)), -100)
            tgt[0, c - 1:len(ids) - 1] = torch.tensor(ids[c:])
            want = float(m(torch.tensor([ids]), tgt, reduction="sum")[1])
            assert abs(got - want) <= 1e-4 * abs(want)
