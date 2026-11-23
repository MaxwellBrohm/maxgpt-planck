"""S016's REPETITION RATE (experiments/S016_mos_head/notes.txt DIAGNOSTICS; P-113's own reading). Reads a model; never
trains. CPU or CUDA, fp32 (no autocast).

  rate(gen)    share of the continuation's 4-grams (positions 4..n) equal to an earlier 4-gram of the SAME
               continuation (the prompt is not searched); 0 for a continuation shorter than 5 tokens
  greedy       KVDecoder (harness/decode.py, the model's own modules): the prompt, then argmax one token at a time
  windows      the 200 lowest-h windows of the CHAT eval set (oasst2), attn_diag.eval_rows (bpb.py's --max-windows
               rule); prompt = the first 256 tokens of each (a window shorter than 256 tokens uses all of its tokens,
               counted as "short_prompts"); 128 tokens generated. CHAT eval windows only, never RC-12.
    python rep_rate.py CKPT EVALSET_DIR --tokenizer TOK [--windows 200] [--prompt 256] [--gen 128] [--device cuda]
        [--out result.json]
Reported per checkpoint: the mean rate, the per-window rates, short_prompts. The arm-vs-BASE paired difference and
the seeds per sign are read by the batch 2 analysis, with no rule (the notes).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "harness"))


def rate(gen: list[int], n: int = 4) -> float:
    grams = [tuple(gen[i - n + 1:i + 1]) for i in range(n - 1, len(gen))]
    if len(grams) < 2:
        return 0.0
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / len(grams)


@torch.no_grad()
def greedy(model, prompt: list[int], n_new: int, device: str, decoder=None) -> list[int]:
    if decoder is None:
        from decode import KVDecoder as decoder
    dec = decoder(model)
    logits = dec.forward(prompt, device)
    out = []
    for _ in range(n_new):
        t = int(logits[-1].argmax())
        out.append(t)
        if len(out) == n_new:
            break
        logits = dec.forward([t], device)
    return out


def run(model, rows: list[list[int]], prompt_len: int, n_new: int, device: str) -> dict:
    rates, short = [], 0
    for r in rows:
        p = r[:prompt_len]
        short += len(r) < prompt_len
        assert len(p) + n_new <= model.cfg.seq_len, "prompt + continuation exceed seq_len"
        rates.append(rate(greedy(model, p, n_new, device)))
    return {"mean_rate": sum(rates) / max(1, len(rates)), "rates": rates, "windows": len(rows),
            "short_prompts": short, "prompt": prompt_len, "gen": n_new, "ngram": 4}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("evalset_dir")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--set", default="oasst2")
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--prompt", type=int, default=256)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.set != "oasst2":
        raise SystemExit("rep_rate reads the CHAT eval set (oasst2) only")
    from attn_diag import eval_rows
    from config import PlanckConfig
    from model import build_model
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_model(PlanckConfig.from_dict(ck["model_cfg"]), "cpu")
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    model = model.to(a.device).eval()
    rows, meta = eval_rows(a.evalset_dir, a.set, a.tokenizer, a.windows, model.cfg.seq_len)
    res = run(model, rows, a.prompt, a.gen, a.device)
    res.update(meta, checkpoint=os.path.basename(a.ckpt), step=ck.get("step"), set=a.set)
    txt = json.dumps(res, sort_keys=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "rates"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
