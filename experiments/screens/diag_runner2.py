"""Batch 2's C6 diagnostics runner (experiments/SCREENS2.txt B6: "diag_runner.py must learn each batch 2 flag (its flag
checks and attn_diag's rebuilt-output check) before any batch 2 diagnostic is read"). Batch 1's diag_runner.py is not
edited (it is batch 1's); this runner reuses its checkpoint handling and diag_lib's readings and adds batch 2's runs,
flag checks and per-module readings (diag2_lib). Report-only: no verdict. Writes one JSON per (run, job) into
<runs root>/SCREENS2/<run>/c6/<job>.json, opening nothing else in a run directory but final_*.pt and the stop markers.

  python diag_runner2.py list --plans P1[,P2]
  python diag_runner2.py run --runs-root R --evalset E --plans P1[,P2] [--only RUN,..] [--device cuda] [--budget-s 1500]
Runs: every "train" line of the named plans2 plans (screens2_seeds, screens2_look2: the seed sets, their IND-only
runs, look-2 runs and replays; never the seed-1 g-checks). Jobs: ind, hd, attn (every run; attn_diag's rebuilt-output
check must pass, so a flag attn_diag cannot rebuild fails loudly), modules2 (CPU, every run with a batch 2 or batch 1
module flag), dyn2 (S010 relu2, S013 hc4, S016 mos), path2 (S021's arm and its own BASE at S021's setting).
FLAG CHECK: the checkpoint's model_cfg must equal its run's committed config's model block (PlanckConfig.to_dict of the
config this run was trained from, so every batch 2 flag at its registered value and every other key at BASE's), at
step 7,630 and d_model 192; else the run is refused (exit 2) and nothing is written for it.
Exit codes as diag_runner.py: 0 done, 3 budget, 1 a job raised, 2 refused.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import diag_runner as DR  # noqa: E402  (its sys.path set-up, final_ckpt's markers, worst, sha256)
import diag2_lib as D2  # noqa: E402
import diag_lib as DL  # noqa: E402
import screens2_lib as L2  # noqa: E402
import screens_lib as L  # noqa: E402

EXP, STEP, D = "SCREENS2", 7630, 192
CODE = DR.CODE + ["experiments/screens/diag_runner2.py", "experiments/screens/diag2_lib.py", "harness/arch2.py",
                  "harness/config.py", "harness/path.py"]


def plan_runs(plans: list[str]) -> list[str]:
    out = []
    for p in plans:
        for ln in open(os.path.join(HERE, "plans2", p + ".txt")):
            if ln.startswith("train ") and ln.split()[1] not in out:
                out.append(ln.split()[1])
    return out


def wanted_cfg(run: str) -> dict:
    """The model_cfg the run's checkpoint must carry: its committed config's model block, as PlanckConfig writes it."""
    from config import PlanckConfig
    path = L2.find2(run)
    if len(path) != 1:
        raise DR.Refused(f"{run}: {len(path)} batch 2 configs")
    return PlanckConfig.from_dict(L.resolve(path[0])["model"]).to_dict()


def jobs_of(run: str) -> list[str]:
    from config import PlanckConfig
    c = PlanckConfig.from_dict(wanted_cfg(run))
    js = ["modules2", "ind", "hd", "attn"]
    if c.mlp_act == "relu2" or c.hyper_connections or c.mos:
        js.append("dyn2")
    s021 = L2.ENGINE2.get("S021.path")
    if c.path_attn or (s021 and run.startswith(f"base2{s021}_s")):    # S021 DIAGNOSTICS, beside its own BASE
        js.append("path2")
    return js


def check_ck(ck: dict, run: str) -> None:
    want, got = wanted_cfg(run), ck.get("model_cfg")
    if ck.get("step") != STEP or (got or {}).get("d_model") != D or got != want:
        diff = sorted(k for k in set(want) | set(got or {}) if (got or {}).get(k) != want.get(k))
        raise DR.Refused(f"{run}: checkpoint step {ck.get('step')}, model_cfg differs from its config in {diff}")


def final_ckpt(rdir: str, run: str) -> str:
    if not os.path.isdir(rdir):
        raise DR.Refused(f"{run}: no run directory")
    names = os.listdir(rdir)
    bad = [s for s in DR.STOPS if s in names]
    if bad:
        raise DR.Refused(f"{run}: {bad[0]} in its run directory")
    fin = sorted(n for n in names if n.startswith("final_") and n.endswith(".pt"))
    if fin != [f"final_{STEP:08d}.pt"]:
        raise DR.Refused(f"{run}: {fin}, want exactly final_{STEP:08d}.pt")
    return os.path.join(rdir, fin[0])


def compute(job, model, cfg, sd, device, evalset, cache):
    if job == "modules2":
        return D2.modules2(sd)
    if job in ("dyn2", "path2"):
        import attn_diag as AD
        if cfg.seq_len not in cache:
            cache[cfg.seq_len] = AD.eval_rows(evalset, "oasst2", DL.TOK_FILE, DL.WINDOWS, cfg.seq_len)
        rows, meta = cache[cfg.seq_len]
        f = D2.dyn2 if job == "dyn2" else D2.path2
        return {**f(model, rows, device, meta["pad_id"], DL.ATTN_BATCH), **meta, "set": "oasst2"}
    return DL.compute(job, model, cfg, sd, device, evalset, cache)


def run(a) -> int:
    import torch
    t0, status, cache = time.time(), 0, {}
    if DR.sha256(DL.TOK_FILE) != DL.TOK_SHA:
        raise DR.Refused(f"tokenizer {DL.TOK_FILE} is not {DL.TOK_SHA[:16]}")
    man = json.load(open(os.path.join(a.evalset, "manifest.json")))
    if man.get("evalset_sha256") != DL.EVALSET_SHA:
        raise DR.Refused(f"eval set {a.evalset} is {man.get('evalset_sha256')}, not {DL.EVALSET_SHA[:16]}")
    code = {p: DR.sha256(os.path.join(DR.ROOT, p)) for p in CODE}
    for r in plan_runs(a.plans):
        if a.only and r not in a.only:
            continue
        todo = [(j, os.path.join(a.runs_root, EXP, r, "c6", f"{j}.json")) for j in jobs_of(r)]
        todo = [(j, o) for j, o in todo if not os.path.exists(o)]
        if not todo:
            continue
        if time.time() - t0 > a.budget_s:
            print(f"budget: {time.time() - t0:.0f} s spent: stopping before {r}", flush=True)
            return DR.worst(status, 3)
        try:
            ckp = final_ckpt(os.path.join(a.runs_root, EXP, r), r)
            ck = torch.load(ckp, map_location="cpu", weights_only=False)
            check_ck(ck, r)
            ck_sha = DR.sha256(ckp)
            import bpb
            model, cfg, _ = bpb.load_model(ckp, a.device)
        except DR.Refused as e:
            print(f"REFUSED {e}", flush=True)
            status = DR.worst(status, 2)
            continue
        for j, out in todo:
            ts = time.time()
            try:
                res = compute(j, model, cfg, ck["model"], a.device, a.evalset, cache)
            except Exception as e:      # one failed job does not stop the others; it writes nothing
                print(f"FAILED {r} {j}: {type(e).__name__}: {e}", flush=True)
                status = DR.worst(status, 1)
                continue
            DL.write_json(out, {"run": r, "exp": EXP, "job": j, "checkpoint": os.path.basename(ckp),
                                "checkpoint_sha256": ck_sha, "step": ck.get("step"), "device": a.device,
                                "torch": torch.__version__, "code_sha256": code, "seconds": round(time.time() - ts, 2),
                                "evalset_sha256": DL.EVALSET_SHA, "tokenizer_sha256": DL.TOK_SHA, "result": res})
            print(f"done {EXP}/{r} {j} {time.time() - ts:.1f} s", flush=True)
        del model, ck
    return status


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run"])
    for k in ("--runs-root", "--evalset", "--plans", "--only"):
        ap.add_argument(k, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--budget-s", type=float, default=1500.0)
    a = ap.parse_args(argv)
    a.plans = a.plans.split(",") if a.plans else ["screens2_seeds"]
    a.only = a.only.split(",") if a.only else None
    try:
        if a.cmd == "list":
            for r in plan_runs(a.plans):
                print(f"{EXP}/{r}\t{','.join(jobs_of(r))}")
            return 0
        if not a.runs_root or not a.evalset:
            print("run needs --runs-root and --evalset")
            return 2
        return run(a)
    except DR.Refused as e:
        print(f"REFUSED {e}", flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
