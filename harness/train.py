"""MaxGPT-Planck trainer entry point. Config-file driven; refuses to start without a
prereg.yaml next to the config.

  python train.py path/to/run_dir/config.yaml [--device cpu] [--max-steps N]
                  [--no-resume] [--require-committed]

Relative paths in the config (out_dir, runs_jsonl, data paths, schedule.init_from)
resolve against the config's directory. See configs/sample_tiny/ for every key and
notes.txt for the schedule modes (full, trunk, branch).
Exit codes: 0 done or stopped cleanly, 2 prereg gate refused, 1 anything else.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time

from device import mps_env_defaults

mps_env_defaults()   # before torch touches MPS (PLAN.md Guards)

import numpy as np   # noqa: E402
import torch         # noqa: E402

import runio         # noqa: E402
import schedule as S  # noqa: E402
from config import PlanckConfig        # noqa: E402
from count_params import count_module   # noqa: E402
from data import build_loader          # noqa: E402
from device import amp_factory, env_info, pick_device, resolve_precision  # noqa: E402
from docattn import resolve_doc_attn, set_doc_attn  # noqa: E402
from model import build_model, ce_chunk_rows, compile_forward, compile_mode  # noqa: E402
from mtp import MTPHead, mtp_settings   # noqa: E402
from optim import make_optimizer       # noqa: E402
from selftest import run_selftests     # noqa: E402
from trainer import Trainer            # noqa: E402


def _abs(p: str, base: str) -> str:
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))


def build_schedule(sc: dict, total_steps: int, n_params: int, batch_tokens: int, init_ck):
    """-> (WSD, stable checkpoint steps)."""
    mode = sc.get("mode", "full")
    wf, ws = float(sc.get("warmup_frac", 0.01)), sc.get("warmup_steps")
    if mode == "full":
        return S.full(total_steps, wf, float(sc.get("decay_frac", 0.2)), ws), set()
    if mode == "trunk":
        pts = set(int(s) for s in sc.get("branch_points", []))
        pts |= set(S.branch_steps_from_tpp(sc.get("branch_points_tpp", []), n_params, batch_tokens))
        sched = S.trunk(total_steps, wf, ws)
        bad = [p for p in pts if not sched.warmup_steps <= p <= total_steps]
        assert not bad, f"branch points outside the stable phase: {sorted(bad)}"
        return sched, pts
    if mode == "branch":
        assert init_ck is not None, "schedule.mode branch needs schedule.init_from"
        parent = S.WSD.from_dict(init_ck["schedule"])
        return S.branch(parent, int(init_ck["step"]), sc.get("decay_frac", 0.2),
                        sc.get("decay_steps")), set()
    raise ValueError(f"unknown schedule mode {mode!r}")


# train.compile modes a training run may use: "default" passed parity on the old tree and on the
# 2026-09-26 defaults (notes.txt SPEED V3 PROVE). max-autotune-no-cudagraphs failed one 20M parity check
# on the old tree and was never re-proved: model.compile_mode accepts it for pc/bench_micro.py arms only.
TRAIN_COMPILE_MODES = ("default",)


def check_compile(cmode: str | None, dynamic, doc_attn: str) -> None:
    """Refuse the train.compile settings no parity run validated (notes.txt SPEED V3 FOLLOW-UPS).
    A mode outside TRAIN_COMPILE_MODES (max-autotune-no-cudagraphs: a bench arm only).
    compile_dynamic false with doc_attn varlen: every new document count recompiles until Dynamo's
    recompile limit, then the frames after the cu_seqlens break (attention, loss) run eager for
    good. The loss stays correct and the speedup is lost without a message. Unset (null) is the
    validated setting: the graph count settles at 6."""
    if cmode is not None and cmode not in TRAIN_COMPILE_MODES:
        raise ValueError(f"train.compile {cmode!r} is not validated for training (a pc/bench_micro.py arm "
                         f"only; notes.txt SPEED V3); use one of {TRAIN_COMPILE_MODES} or false")
    if cmode is not None and dynamic is False and doc_attn == "varlen":
        raise ValueError("train.compile_dynamic false with doc_attn varlen recompiles per document count and "
                         "falls back to eager at Dynamo's recompile limit; leave compile_dynamic unset")


def data_seed_of(cfg: dict, seed: int) -> int:
    """The loader's seed (E3 Part 3: experiments/E3_seed_noise/notes.txt, PART 3 REOPENED). Default off: a config
    without data_seed gives the run seed, so every config written before it trains exactly as before (notes.txt
    DATA SEED). Set, it must be a non-negative int, and it moves the token stream alone: torch's RNG, which draws the
    init, stays seeded by seed."""
    if "data_seed" not in cfg:
        return seed
    ds = cfg.get("data_seed")
    if isinstance(ds, bool) or not isinstance(ds, int) or ds < 0:
        raise ValueError(f"data_seed must be a non-negative integer, got {ds!r}")
    return ds


def check_data_seed(ck: dict, data_seed: int, cfg: dict, what: str) -> None:
    """A resumed run or a decay branch continues its checkpoint's stream: refuse a loader seed other than the one the
    checkpoint trained on (its data_seed, else its seed). Read only when the config or the checkpoint carries data_seed,
    so a run without it starts, resumes and branches exactly as before."""
    if "data_seed" not in cfg and "data_seed" not in ck:
        return
    was = ck.get("data_seed", ck.get("seed"))
    if was != data_seed:
        raise ValueError(f"{what} trained on data seed {was}; this config gives data seed {data_seed}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--require-committed", action="store_true")
    a = ap.parse_args(argv)

    cfg_path = os.path.abspath(a.config)
    base = os.path.dirname(cfg_path)
    try:
        prereg = runio.check_prereg(cfg_path, a.require_committed)
    except runio.PreregError as e:
        print(f"[train] {e}", file=sys.stderr, flush=True)
        return 2
    cfg = runio.load_yaml(cfg_path)
    cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
    tc, sc, oc = cfg.get("train", {}), cfg.get("schedule", {}), cfg.get("optim", {})
    seed = int(cfg.get("seed", 0))
    data_seed = data_seed_of(cfg, seed)    # E3 Part 3: the loader's seed, = seed unless the config sets data_seed
    name = cfg.get("name", os.path.basename(base))
    out_dir = _abs(cfg.get("out_dir", "out"), base)
    runs_jsonl = _abs(cfg.get("runs_jsonl", "runs.jsonl"), base)
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = pick_device(a.device or tc.get("device", "auto"))
    precision = resolve_precision(tc.get("precision", "auto"), device)
    amp = amp_factory(precision, device)

    mcfg = PlanckConfig.from_dict(cfg["model"])
    model = build_model(mcfg, "cpu").to(device)
    n_params = count_module(model)["total"]
    mtp, mtp_weight = mtp_settings(tc)     # S006 (train.mtp, mtp.py): 0 = off, the default
    head = MTPHead(mcfg.d_model, mcfg.rms_eps).to(device) if mtp else None   # training only, draws nothing
    top_on = False
    if tc.get("top", False) is not False:  # S012: top.py is imported only for a set value (absent or false: never)
        from top import TOPHead, top_settings
        top_on = top_settings(tc)
    if top_on:                             # S012 (train.top, top.py): default off; the TOP head copies tok_emb
        if mtp:
            raise ValueError("train.top and train.mtp are two arms (S012, S006), not one")
        head = TOPHead(model.tok_emb.weight, mcfg.seq_len).to(device)
    dmode = cfg["data"].get("mode", "pack")
    # packed-row attention kernel (docattn.py); auto = varlen on cuda+bf16, else mask
    doc_attn = resolve_doc_attn(tc.get("doc_attn", "auto"), device, precision)
    set_doc_attn(model, doc_attn, device)
    # train.compile (default off = eager; model.compile_mode): torch.compile the training forward only.
    # The self-test below, eval hooks, the optimizer, clipping and checkpoints use the plain module.
    cmode = compile_mode(tc.get("compile", False))
    cdyn = tc.get("compile_dynamic")          # None = Dynamo's automatic dynamic shapes (validated)
    check_compile(cmode, cdyn, model.doc_attn)
    if tc.get("selftest", True):
        st = run_selftests(model, device, amp, packed=(dmode == "pack"))
        print(f"[train] leak self-test passed {st}", flush=True)

    micro, accum = int(tc.get("micro_batch", 8)), int(tc.get("grad_accum", 1))
    loader = build_loader(cfg["data"], mcfg.seq_len, micro, base, data_seed)
    per_micro = micro * mcfg.seq_len if dmode == "pack" else loader.tokens_per_micro
    batch_tokens = per_micro * accum
    total_steps = int(tc["total_steps"]) if "total_steps" in tc else \
        S.steps_for_tokens(float(tc["total_tokens"]), batch_tokens)
    fwd = compile_forward(model, cmode, tc.get("compile_backend", "inductor"), cdyn)
    ce_chunk = ce_chunk_rows(tc.get("ce_chunk_rows", 0))   # default 0 = the reference loss path
    opt = make_optimizer(model, oc, device, extra=head)

    init_ck = None
    if sc.get("init_from"):
        init_ck = runio.load_checkpoint(_abs(sc["init_from"], base))
        assert init_ck["model_cfg"] == mcfg.to_dict(), "init_from checkpoint has another model shape"
        check_data_seed(init_ck, data_seed, cfg, "the init_from checkpoint")
    sched, stable_pts = build_schedule(sc, total_steps, n_params, batch_tokens, init_ck)
    span = None                            # S017: None = off, the default; span.py only for a set value
    if tc.get("span_curriculum") is not None:
        from span import span_settings
        span = span_settings(tc, mcfg.seq_len, sched.total_steps, dmode)
    if span is not None and head is not None:
        raise ValueError("train.span_curriculum with train.top or train.mtp is refused (one change per arm)")

    meta = {"model_cfg": mcfg.to_dict(), "n_params": n_params, "prereg_sha256": prereg["sha256"],
            "config_sha256": cfg_sha, "seed": seed, "precision": precision}
    if head is not None:                   # n_params stays the deployed model's total
        meta[f"{getattr(head, 'tag', 'mtp')}_params"] = sum(p.numel() for p in head.parameters())
    if "data_seed" in cfg:                 # E3 Part 3: in the checkpoints only when set
        meta["data_seed"] = data_seed
    tr = Trainer(model=model, optimizer=opt, loader=loader, sched=sched, device=device, amp=amp,
                 cfg=cfg, out_dir=out_dir, grad_accum=accum, grad_clip=float(tc.get("grad_clip", 1.0)),
                 log_every=int(tc.get("log_every", 10)), ckpt_every=int(tc.get("ckpt_every", 500)),
                 keep_last=int(tc.get("keep_last", 2)), stable_points=stable_pts, meta=meta,
                 lazy_metrics=bool(tc.get("lazy_metrics", False)), mtp=head, mtp_weight=mtp_weight,
                 forward=fwd, ce_chunk=ce_chunk, span=span)

    if (cfg.get("eval") or {}).get("rc12"):   # off unless eval.rc12.every > 0 (rc12_eval.py)
        from rc12_eval import make_hook
        hook = make_hook(cfg, base, out_dir, device, amp, mcfg.seq_len)
        if hook is not None:
            tr.hooks.append(hook)
            print(f"[train] RC-12 eval every {hook.every} steps on {len(hook.recs)} conversations", flush=True)
    ind = None
    if (cfg.get("eval") or {}).get("induction"):   # off unless eval.induction.every > 0 (induction.py, SCREENS C6)
        from induction import make_hook as induction_hook
        ind = induction_hook(cfg, base, out_dir, device, model)
        if ind is not None:
            tr.hooks.append(ind)
            print(f"[train] IND every {ind.every} steps, GATE {ind.gate_rows is not None}", flush=True)

    resumed_from = None
    last = None if a.no_resume else runio.latest_checkpoint(out_dir)
    if last:
        ck = runio.load_checkpoint(last)
        assert ck["model_cfg"] == mcfg.to_dict(), f"{last} has another model shape"
        assert ck["schedule"] == sched.to_dict(), f"{last} was trained on another schedule"
        check_data_seed(ck, data_seed, cfg, last)
        tr.load_state(ck)
        resumed_from = last
    elif init_ck is not None:           # a decay branch starts from the trunk's state
        tr.load_state(init_ck)
        resumed_from = _abs(sc["init_from"], base)

    signal.signal(signal.SIGTERM, lambda *_: setattr(tr, "stop_requested", True))
    start = {"event": "start", "run": name, "prereg_id": prereg["id"],
             "prereg_sha256": prereg["sha256"], "prereg_committed": prereg["committed"],
             "config": cfg_path, "config_sha256": cfg_sha, "out_dir": out_dir,
             "n_params": n_params, "step": tr.step, "schedule": sched.to_dict(),
             "batch_tokens": batch_tokens, "precision": precision, "resumed_from": resumed_from,
             "env": env_info(device)}
    if model.doc_attn != "mask":            # the speed switches, recorded when not the reference
        start["doc_attn"] = model.doc_attn
    if opt.batched:
        start["optim_batched"] = True
    if tr.lazy_metrics:
        start["lazy_metrics"] = True
    if cmode:                               # SPEED V3 switches, both opt-in
        start["compile"] = cmode
        start["compile_dynamic"] = cdyn     # recorded even when unset (null = automatic)
        if tc.get("compile_backend", "inductor") != "inductor":
            start["compile_backend"] = tc["compile_backend"]
    if ce_chunk:
        start["ce_chunk_rows"] = ce_chunk
    if head is not None and tr.aux_tag == "mtp":   # S006: deployed total (n_params) and training-only, apart
        start["mtp"] = {"heads": mtp, "weight": mtp_weight, "training_only_params": meta["mtp_params"]}
    if head is not None and tr.aux_tag == "top":   # S012: the same, W = seq_len, weight 1
        start["top"] = {"window": head.window, "weight": 1.0, "training_only_params": meta["top_params"]}
    if span is not None:                    # S017
        start["span_curriculum"] = {"short": span[0], "until_step": span[1]}
    if ind is not None:                     # SCREENS C6: logging only, recorded when on
        start["induction"] = {"every": ind.every, "file_sha256": ind.file_sha256, "gate": ind.gate_rows is not None}
    if "data_seed" in cfg:                  # E3 Part 3: in the start record only when set
        start["data_seed"] = data_seed
    runio.append_jsonl(runs_jsonl, start)
    print(f"[train] {name}: {n_params:,} params, {device}/{precision}, steps {tr.step}->"
          f"{sched.total_steps} ({sched.mode}), {batch_tokens:,} tokens/step"
          + (f", compile {cmode}" if cmode else "") + (f", ce_chunk_rows {ce_chunk}" if ce_chunk else ""),
          flush=True)
    t0 = time.time()
    try:
        last_rec = tr.run(a.max_steps)
    except Exception as e:
        runio.append_jsonl(runs_jsonl, {"event": "error", "run": name, "step": tr.step,
                                        "error": f"{type(e).__name__}: {e}"})
        raise
    done = tr.step >= sched.total_steps
    runio.append_jsonl(runs_jsonl, {
        "event": "end" if done else "pause", "run": name, "prereg_id": prereg["id"],
        "step": tr.step, "total_steps": sched.total_steps, "loss": last_rec.get("loss"),
        "tokens": tr.tokens, "sup_tokens": tr.sup_tokens, "seconds": round(time.time() - t0, 1),
        "checkpoint": runio.latest_checkpoint(out_dir), **loader.stats()})
    print(f"[train] {'finished' if done else 'paused'} at step {tr.step}, loss {last_rec.get('loss')}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
