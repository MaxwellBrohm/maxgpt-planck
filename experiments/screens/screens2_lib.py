"""SCREENS2 config library: batch 2's registry, names and check (experiments/SCREENS2.txt B1-B9; each S0xx/notes.txt).
Mac or PC, no model built. Batch 1's screens_lib is imported and never changed: BASE (configs/screens_base.yaml, key for
key, B1), LR5 and its pins, the LR rule, the hook keys and the C1-b engine values are batch 1's.

  base2     configs2/base2_s<seed>.yaml: batch 2's own BASE run per screen seed (B1 FRESH BASE RUNS), out_dir
            runs/SCREENS2/<name>. An own BASE per engine/micro setting (B4 (4)): base2<setting>_s<seed>, one per
            setting shared by every arm at it; an arm joins a setting only by a logged edit of ENGINE2 ("SID.arm")
            after its smoke (the notes say when).
  arm       <sid>_<arm>_g<g>_s<seed>, in experiments/<dir>/configs: base2 + the arm's registered keys at g x LR5.
  check2    B2 (only registered keys differ, each at its value; two-key allowances are just the registered keys),
            the RC-12 GUARD, C1-b's engine values, the C6 hook, seeds 1 and 101..105 (k 5, B4 (1)), seeds 106-110
            only for a run a recorded look-1 extension needs and <run>_rp<n> only for a registered replay
            (screens2_reg, SEQUENTIAL RULE), the 2% rule with S018's registered exception only, S014's role ids
            against the tokenizer, S017's split against BASE, one engine setting for S019's two arms and for
            S020's three (their notes: E1 and V2 pair within a setting).
  has_code  an arm whose flag the harness does not know yet has no config, nor (2026-11-21) an arm whose engine setting
            waits on its smoke (SETTING_FIRST: S021, mask engine only, m8 or m4 by a logged ENGINE2 edit after its
            smoke); check2 refuses such an arm's config at any other setting.
No cap code: batch 2 has no GPU-hour cap (SCREENS2 NO CAP), so nothing here reads hours.
"""
from __future__ import annotations

import json
import math
import os
import re

import screens2_reg as R
import screens_lib as L

RUN_ROOT = "runs/SCREENS2"
K, SEEDS, GSEED = 5, [101, 102, 103, 104, 105], 1
TOK = os.path.join(L.ROOT, "tokenizer", "v0", "tok_v0_8k.json")
ROLE_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>", "<|tool|>"]


def role_ids() -> list[int]:
    """S014: the [system, user, assistant, tool] ids of tok_v0_8k, read from the tokenizer file."""
    added = {a["content"]: a["id"] for a in json.load(open(TOK))["added_tokens"]}
    return [added[t] for t in ROLE_TOKENS]


SPAN = {"short": 1024, "until_step": 3815}           # S017: half of seq_len 2,048, half of 7,630 steps
SCREENS2 = {   # dir, class (B4; S015/S016 NEW INIT after critique R2), arms {arm: registered keys}
    "S009": {"dir": "S009_qk_share8", "cls": "new init",
             "arms": {"qkshare": {"model.qk_share": 2, "model.mlp_hidden": 552}}},
    "S010": {"dir": "S010_relu2", "cls": "new init",
             "arms": {"relu2": {"model.mlp_act": "relu2", "model.mlp_hidden": 732}}},
    "S011": {"dir": "S011_multipliers", "cls": "SIA", "arms": {"mult": {"model.multipliers": True}}},
    "S012": {"dir": "S012_top_aux", "cls": "SIA", "arms": {"top": {"train.top": True}}},
    "S013": {"dir": "S013_hyperconn", "cls": "SIA",
             "arms": {"dwa": {"model.dwa": True}, "hc4": {"model.hyper_connections": 4}}},
    "S014": {"dir": "S014_role_emb", "cls": "SIA", "arms": {"role": {"model.role_segments": "ROLE_IDS"}}},
    "S015": {"dir": "S015_meta_tokens", "cls": "new init", "arms": {"meta": {"model.meta_tokens": 128}}},
    "S016": {"dir": "S016_mos_head", "cls": "new init", "arms": {"mos": {"model.mos": 2}}},
    "S017": {"dir": "S017_seqlen_curr", "cls": "SIA",   # round 3, N6 (it read "same init" before)
             "arms": {"span": {"train.span_curriculum.short": SPAN["short"],
                               "train.span_curriculum.until_step": SPAN["until_step"]}}},
    "S018": {"dir": "S018_smear_depth", "cls": "new init", "param_exception": True,
             "arms": {"base7": {"model.n_layers": 7}, "smear7": {"model.n_layers": 7, "model.smear_key": True}}},
    "S019": {"dir": "S019_canon_acd", "cls": "SIA",
             "arms": {"ac": {"model.canon": "AC", "model.canon_kernel": 4},
                      "acd": {"model.canon": "ACD", "model.canon_kernel": 4}}},
    "S020": {"dir": "S020_smear_forms", "cls": "SIA",
             "arms": {"raw": {"model.smear_key": True},
                      "post": {"model.smear_key": True, "model.smear_site": "post_norm"},
                      "kv": {"model.smear_key": True, "model.smear_value": True}}},
    "S021": {"dir": "S021_path_attn", "cls": "new init",
             "arms": {"path": {"model.path_attn": True, "model.mlp_hidden": 465}}},
}
# S018 D2 pairs smear7 with base7, S019 E1 acd with ac, S020 V2 kv with raw (their notes); the contrasts, with the
# arms' BASE pairings, are screens2_reg.CONTRASTS. PAIR is the non-BASE reference of an arm's first contrast.
PAIR = {("S018", "smear7"): ("S018", "base7"), ("S019", "acd"): ("S019", "ac"), ("S020", "kv"): ("S020", "raw")}
ONE_SETTING = [("S019", ("ac", "acd")), ("S020", ("raw", "post", "kv"))]   # each group at one engine setting
SETTINGS = {   # B4 (4): own-BASE settings; a screen enters ENGINE2 only by a logged edit after its smoke
    "v8": {"train.micro_batch": 8, "train.grad_accum": 2},
    "m8": {"train.doc_attn": "mask", "train.micro_batch": 8, "train.grad_accum": 2},
    "v4": {"train.micro_batch": 4, "train.grad_accum": 4},
    "m4": {"train.doc_attn": "mask", "train.micro_batch": 4, "train.grad_accum": 4},
}
# "SID.arm" -> setting. Logged 2026-10-12 from the eager smokes (SCREENS2 BATCH 2 CODE AND SMOKES), before any g-check:
# at micro 16 these three exceeded the card (mem_fit "over", peak reserved 11.29 / 12.29 / 15.83 GiB of 11.94); at
# varlen micro 8 x accum 2 each fits (5.78 / 6.74 / 8.02 GiB). Every other arm fits at BASE's micro 16.
# Logged 2026-11-29 from the 5070 smoke of 2026-11-23 (SCREENS2 BATCH 2 KIT FIXES, D): s019_acd at micro 16 was over
# (peak reserved 11.88 GiB of 11.94), so both S019 arms go to v8 (its notes' ENGINE: one setting for E1).
# Logged 2026-12-02 from the 5070 kit of 2026-12-01 (SCREENS2 KIT RESULTS, SETTINGS AND HOURS): S021's eager smoke
# at m8 fit (mem_fit ok, peak reserved 6.71 GiB of 11.94; RESULT E setting m8), so S021 runs at m8 with own BASE
# base2m8.
ENGINE2: dict[str, str] = {"S012.top": "v8", "S013.hc4": "v8", "S016.mos": "v8", "S019.ac": "v8", "S019.acd": "v8",
                           "S021.path": "m8"}
# S021 notes ENGINE: PaTH refuses varlen; its registered plan is m8 (S005's), m4 if the smoke's mem_fit is not ok there.
SETTING_FIRST = {"S021.path": ("m8", "m4")}
ORDER2 = ["S009", "S018", "S010", "S011", "S012", "S013", "S014", "S015", "S016", "S017", "S019", "S020", "S021"]
NAME2_RE = re.compile(r"^(?:(?P<sid>s0(?:09|1[0-9]|2[01]))_)?(?P<arm>[a-z][a-z0-9]*)(?:_g(?P<g>[0-9.]+))?"
                      r"_s(?P<seed>\d+)(?:_(?P<rp>rp|rr)[1-9][0-9]*)?$")   # ORDER 1 above; _rp replay, _rr rerun


def has_code(sid: str, arm: str) -> bool:
    """The harness knows every model key the arm registers, and an arm in SETTING_FIRST has its logged ENGINE2 entry."""
    import dataclasses
    from config import PlanckConfig
    known = {f.name for f in dataclasses.fields(PlanckConfig)}
    if f"{sid}.{arm}" in SETTING_FIRST and ENGINE2.get(f"{sid}.{arm}") not in SETTING_FIRST[f"{sid}.{arm}"]:
        return False
    return all(k.split(".", 1)[1] in known for k in SCREENS2[sid]["arms"][arm] if k.startswith("model."))


def registered(sid: str, arm: str) -> dict:
    keys = dict(SCREENS2[sid]["arms"][arm])
    return {k: (role_ids() if v == "ROLE_IDS" else v) for k, v in keys.items()}


def engine2(sid: str | None, arm: str | None = None) -> dict:
    key = f"{sid}.{arm}"
    return dict(SETTINGS[ENGINE2[key]]) if key in ENGINE2 else {}


def base_name(setting: str | None, seed: int) -> str:
    return f"base2{setting or ''}_s{seed}"


def pair_base(sid: str, arm: str, seed: int, picks: dict) -> str:
    """The run an arm's d_s at a screen seed is taken against (B4 (4); S018 D2: smear7 against base7 at its pick)."""
    if (sid, arm) in PAIR:
        psid, parm = PAIR[(sid, arm)]
        return f"{psid.lower()}_{parm}_g{L.num(picks[(psid, parm)])}_s{seed}"
    return base_name(ENGINE2.get(f"{sid}.{arm}"), seed)


def nest(keys: dict) -> dict:
    out: dict = {}
    for dk, v in keys.items():
        cur = out
        parts = dk.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return out


def yv2(v) -> str:
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {yv2(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(yv2(x) for x in v) + "]"
    return L.yv(v)


def config_text2(name: str, header: str, extends: str, seed: int, keys: dict) -> str:
    body = "".join(f"{s}: {yv2(kv)}\n" for s, kv in nest(keys).items())
    return (f"# {header} (screens2.py)\nextends: {extends}\nname: {name}\nout_dir: {L.ROOTREL}/{RUN_ROOT}/{name}\n"
            f"seed: {seed}\n{body}")


def config_dir2(sid: str | None) -> str:
    return os.path.join(L.EXPD, SCREENS2[sid]["dir"], "configs") if sid else os.path.join(L.EXPD, "screens", "configs2")


def check2(path: str, p: dict | None = None) -> list[str]:
    """B2 + RC-12 GUARD + C1-b + the C6 hook + seeds + the 2% rule for one batch 2 run config. [] = ok."""
    from budget import count_analytic
    from config import PlanckConfig
    p = p or L.params()
    cfg = L.resolve(path)
    f, name, bad = L.flat(cfg), cfg.get("name", ""), []
    if "rc12" in (cfg.get("eval") or {}):
        bad.append("RC-12 GUARD: eval.rc12 is set (no RC-12 scoring before the lock)")
    m = NAME2_RE.match(name)
    if not m or os.path.basename(path) != f"{name}.yaml" or not str(cfg.get("out_dir", "")).endswith(f"{RUN_ROOT}/{name}"):
        return bad + [f"name {name!r}: not a SCREENS2 run name, or file name / out_dir do not match it"]
    sid = m["sid"].upper() if m["sid"] else None
    arm, seed = m["arm"], int(m["seed"])
    if sid and sid not in SCREENS2:
        return bad + [f"{name}: {sid} is not a batch 2 screen"]
    home = (SCREENS2[sid]["dir"], "configs") if sid else ("screens", "configs2")
    d = os.path.dirname(os.path.abspath(path))
    if (os.path.basename(os.path.dirname(d)), os.path.basename(d)) != home:
        bad.append(f"{name}: not in experiments/{home[0]}/{home[1]}")
    lr5, allowed = p["lr5"], {"name", "out_dir", "seed"}
    ref = L.flat(L.resolve(L.BASE_YAML))
    ref.update(L.lrs(*lr5))
    if sid is None:
        mb = re.fullmatch(r"base2(?P<set>[a-z0-9]*)", arm)
        if not mb or m["g"] or (mb["set"] and mb["set"] not in SETTINGS):
            return bad + [f"{name}: a shared run must be base2_s<seed> or base2<setting>_s<seed> {sorted(SETTINGS)}"]
        regd = dict(SETTINGS[mb["set"]]) if mb["set"] else {}
    else:
        if sid not in SCREENS2 or arm not in SCREENS2[sid]["arms"]:
            return bad + [f"{name}: {sid} has no arm {arm!r}"]
        g = float(m["g"] or "nan")
        if g not in L.G_ALLOWED:
            bad.append(f"{name}: g {m['g']} is not a power of 2 in [1/8, 8] (B3 as C3)")
        regd = {**registered(sid, arm), **engine2(sid, arm)}
        for k, v in L.lrs(*lr5, g if g == g else 1.0).items():
            if not math.isclose(float(f.get(k, -1)), v, rel_tol=1e-9):
                bad.append(f"{name}: {k} = {f.get(k)} but B3 gives {v:.6g}")
        allowed |= set(L.LRK)
    allowed |= set(regd)
    for k in sorted(L.diff(f, ref) - allowed):
        bad.append(f"B2: {name} differs from BASE in {k}: {ref.get(k, '<absent>')!r} -> {f.get(k, '<absent>')!r}")
    for k, v in regd.items():
        if f.get(k, "<absent>") != v:
            bad.append(f"B2: {name} must set {k} = {v!r} (registered), has {f.get(k, '<absent>')!r}")
    if (f.get("train.compile"), f.get("train.compile_dynamic"), f.get("train.ce_chunk_rows")) != (L.COMPILE, None, 0):
        bad.append(f"C1-b: {name} engine compile/compile_dynamic/ce_chunk_rows differ from eager BASE")
    if f.get("engine_fixed") != L.ENGINE_FIXED:
        bad.append(f"C1-b: {name} engine_fixed {f.get('engine_fixed')!r} != {L.ENGINE_FIXED!r}")
    hk = L.hook_keys()
    if not hk or any(f.get(k, "<absent>") != v for k, v in hk.items()):
        bad.append(f"C6: {name} does not carry BASE's eval.induction hook unchanged")
    if m["rp"] or (seed != GSEED and seed not in SEEDS):
        try:
            ok = R.allowed_seed(name, seed, R.load_look2())
        except ValueError as e:
            ok, bad = False, bad + [str(e)]
        if not ok:
            bad.append(f"B4: {name} seed {seed}: not the g-check seed 1 or a screen seed 101..105, and not a look-2 "
                       "run or replay a recorded look-1 extension needs (SEQUENTIAL RULE; screens2_reg.LOOK2_FILE)")
    if sid is None and seed == GSEED:
        bad.append(f"B4: {name}: BASE runs only at the screen seeds (seed-1 runs select an arm's LR)")
    if cfg.get("seed") != seed:
        bad.append(f"{name}: seed key {cfg.get('seed')} does not match the name")
    if sid and f"{sid}.{arm}" in SETTING_FIRST and ENGINE2.get(f"{sid}.{arm}") not in SETTING_FIRST[f"{sid}.{arm}"]:
        bad.append(f"{name}: {sid}.{arm} runs only at {SETTING_FIRST[sid + '.' + arm]}, set by a logged ENGINE2 edit "
                   f"after its smoke; ENGINE2 has {ENGINE2.get(sid + '.' + arm)!r}")
    for gsid, arms in ONE_SETTING:
        if sid == gsid and len({ENGINE2.get(f"{gsid}.{a}") for a in arms}) != 1:
            bad.append(f"{name}: {gsid}'s arms {arms} are not at one engine setting (ENGINE2)")
    if sid == "S014" and f.get("model.role_segments") != role_ids():
        bad.append(f"{name}: role_segments {f.get('model.role_segments')} != the tokenizer's {role_ids()}")
    if sid == "S017" and (2 * f.get("train.span_curriculum.short", 0) != f.get("model.seq_len") or
                          f.get("train.span_curriculum.until_step") != f.get("train.total_steps") // 2):
        bad.append(f"{name}: span_curriculum is not half of seq_len and half of the steps")
    n = count_analytic(PlanckConfig.from_dict(cfg["model"]))["total"]
    exc = sid is not None and SCREENS2[sid].get("param_exception")
    if abs(n - L.BASE_PARAMS) > 0.02 * L.BASE_PARAMS and not exc:
        bad.append(f"B2: {name} has {n:,} params, outside 2% of BASE {L.BASE_PARAMS:,}")
    return bad


def all_configs2() -> list[str]:
    dirs = [config_dir2(None)] + [config_dir2(s) for s in SCREENS2]
    return sorted(os.path.join(d, x) for d in dirs if os.path.isdir(d) for x in os.listdir(d)
                  if x.endswith(".yaml") and x != "prereg.yaml")


def find2(name: str) -> list[str]:
    dirs = [config_dir2(None)] + [config_dir2(s) for s in SCREENS2]
    return [os.path.join(d, name + ".yaml") for d in dirs if os.path.isfile(os.path.join(d, name + ".yaml"))]
