"""Mutants for tests/test_k_cuda.py (K3 round 16, 2026-11-22), on mutation_k.py's runner. PC ONLY for the first two:
each breaks a path only CUDA exercises, so where CUDA is missing the kit's cuda cases skip and both survive by design;
the last two are controls the kit's cpu cases kill as well. The PC runs this list after the kit passes (code/notes.txt
K3 ROUND 16, PC PLAN step 2) and expects all four killed.
2026-12-03 (Track K fix F3): kc_route_grad_dtype ("return gh, gw, None, None" for the casts to h's and w's dtypes)
survived on the PC because it is equivalent there: autograd's engine casts each gradient a backward returns to its
input's dtype (validate_outputs), so a bf16 gradient for an fp32 weight arrives as the same fp32 values; the PC
showed equal gradients and weights bit for bit after AdamW steps with and without the casts (code/notes.txt). It is
retired for kc_route_reserved_rolled, a CUDA-only path that is not equivalent.
  python tests/mutation_kcuda.py [--id NAME ...] [--list] [--baseline] [--why] [--log FILE]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mutation_k as MK  # noqa: E402

KC = "test_k_cuda.py"
M = [
    ("kc_route_mask_on_cpu", "kroute.py", "self.ctx.mask = torch.isin(src, self.fact).to(idx.device)",
     "self.ctx.mask = torch.isin(src, self.fact)", [KC],
     "the routed fact mask stays on the CPU while the run is on CUDA"),
    ("kc_route_reserved_rolled", "kroute.py", "res = self._k_reserved = res.to(h.device)",
     "res = self._k_reserved = res.roll(1).to(h.device)", [KC],
     "the reserved mask, moved to the model's device (CUDA only: on the CPU it never moves), is off by one unit"),
    ("kc_route_grad_unmasked_down", "kroute.py", "hm = (h * allowed).to(gy.dtype)", "hm = h.to(gy.dtype)", [KC],
     "control: W_down gets every position's gradient (the CPU lists kill it too: s14_down_grad_unmasked)"),
    ("kc_probe_draws_before_its_guard", "kprobe.py", "        cpu = torch.get_rng_state()\n",
     "        torch.rand(1)\n        cpu = torch.get_rng_state()\n", [KC],
     "control: the hook draws from the torch RNG where its own guard cannot see it"),
]


def main(argv=None) -> int:
    MK.M = M
    return MK.main(argv)


if __name__ == "__main__":
    sys.exit(main())
