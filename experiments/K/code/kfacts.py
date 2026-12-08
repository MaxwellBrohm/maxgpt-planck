"""K1 build WP4: the fact-side estimators K0-cap's and K1's readers share (SPEC 9's stored bits and name term,
SPEC 7's P_used and drawn exposures, SPEC 9's BIO_acc and QA_acc; K1 notes' K0-cap sample). Pure functions over
probes.py rows, item records, run files and the data root; no model is loaded.

Strata (decisions E4 (a): each stratum's sample mean scaled to its own N, summed; the pooled figure beside):
  low  [0, N_LOW)        FB-PROBE blocks low_qa + low_held (2,048 + 2,048 entities)
  mid  [N_LOW, N_HIGH)   FB-PROBE block high (4,096)
  cap  [N_HIGH, N_CAP)   FB-PROBE-CAP blocks cap_qa + cap_held (2,048 + 2,048)
An arm's strata: FL {low}; FH and F0's floor for FH {low, mid}; F0's floor for FL {low}; CAP {low, mid, cap}.
Coupled strata (Amendment 1 R8): bio_prompts restarts its draw on every call, so the k-th entity of cap_qa,
cap_held, low_qa, low_held and of high's first 2,048 share gold position, prompt length, the other attributes and
most distractor slots. A difference between coupled blocks gets paired_diff's SE over matched keys.
Joins and keys (R4): rows and items join on (set, id); a key seen twice is refused.
Row guard: read_rows refuses a k_eval*.jsonl row with fam "name" or a "qi" field (their own files, WP2 and WP9).
Late checkpoints (E11, E34, R7): reported beside, never deciding.
histogram_bits (R9): what a rule storing only each attribute's value histogram can express; printed beside S,
it enters no label, gate or threshold.
Every refusal is a ValueError naming the run (or file) and the cause.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys

import numpy as np

import kcommon as K

STRATA = {"low": (0, K.N_LOW), "mid": (K.N_LOW, K.N_HIGH), "cap": (K.N_HIGH, K.N_CAP)}
SAMPLE = {"low": ("FB-PROBE", ("low_qa", "low_held"), 4096), "mid": ("FB-PROBE", ("high",), 4096),
          "cap": ("FB-PROBE-CAP", ("cap_qa", "cap_held"), 4096)}
ARM_STRATA = {"FL": ("low",), "FH": ("low", "mid"), "CAP": ("low", "mid", "cap")}
GRID, FINAL_STEP, LATE_FLOOR = [7344, 7497], 7630, 7191
OFF_GRID = "LATE STEPS MOVED BY A PAUSE"
FINAL_WEIGHTS = "A LATE CHECKPOINT IS THE FINAL'S WEIGHTS"
SET_FILE = {"K-EVAL-ID": "k_eval_id", "K-EVAL-S": "k_eval_s", "FB-PROBE": "fb_probe", "FB-PROBE-CAP": "fb_probe_cap",
            "CONFLICT": "conflict", "K-DEV": "k_dev", "K-PROBE": "k_probe"}
ROOT_PREFIX = "../../../planck_root/"
LATE_RE = re.compile(r"k_eval_ckpt_(\d+)\.jsonl")
POOL = (dict(K.CAP_POOLS)["F2"], dict(K.CAP_POOLS)["F3"])


def set_file(s: str) -> str | None:
    return "k_eval_ood" if s.startswith("OOD-") else SET_FILE.get(s)


def guard(o: dict, where: str = "") -> dict:
    if o.get("fam") == "name" or "qi" in o:
        raise ValueError(f"{where}: {'a name' if o.get('fam') == 'name' else 'a split'} row in a k_eval file "
                         f"({o.get('id')}): name and split rows have their own files")
    return o


def read_rows(path: str, sets=None):
    """k_eval*.jsonl rows one line at a time, each through the row guard; sets: keep rows of these sets only."""
    with open(path) as f:
        for line in f:
            if line.strip():
                o = guard(json.loads(line), path)
                if sets is None or o.get("set") in sets:
                    yield o


def item_index(items) -> dict:
    """{(set, id): (block, pos)}; pos = the entity's rank, in item order, among its (set, block)'s entities."""
    idx, ranks = {}, {}
    for r in items:
        key = (r.get("set", ""), r["id"])
        if key in idx:
            raise ValueError(f"item {key} twice")
        blk = r.get("block", "")
        n = ranks.setdefault((key[0], blk), {})
        p = n.setdefault(r.get("ent"), len(n))
        idx[key] = (blk, p)
    return idx


def ijoin(rows, items, run: str = ""):
    """join's generator form (readers stream it); the unmatched-item refusal comes after the last row."""
    idx = items if isinstance(items, dict) else item_index(items)
    seen = set()
    for o in rows:
        key = (o.get("set", ""), o["id"])
        if key not in idx:
            raise ValueError(f"{run}: row {key} matches no item")
        if key in seen:
            raise ValueError(f"{run}: row {key} twice")
        seen.add(key)
        blk, p = idx[key]
        yield {**o, "block": blk, "pos": p}
    if len(seen) != len(idx):
        miss = next(k for k in idx if k not in seen)
        raise ValueError(f"{run}: item {miss} has no row ({len(idx) - len(seen)} unmatched)")


def join(rows, items, run: str = "") -> list[dict]:
    """rows + the item's block (and pos), on (set, id); refuses an unmatched row or item, or a key twice."""
    return list(ijoin(rows, items, run))


def _bio_keys(rows, strata, key: str, run: str) -> dict:
    want = {(SAMPLE[h][0], b): h for h in strata for b in SAMPLE[h][1]}
    per = {}
    for o in rows:
        if o.get("fam") == "qa":
            raise ValueError(f"{run}: a qa row passed to value_bits ({o['id']})")
        h = want.get((o.get("set"), o.get("block")))
        if h is None:
            continue
        x = float(o[key])
        if not math.isfinite(x):
            raise ValueError(f"{run}: {key} of {o['id']} is not finite ({x})")
        lo, hi = STRATA[h]
        if not lo <= int(o["ent"]) < hi:
            raise ValueError(f"{run}: entity {o['ent']} of block {o['block']} is outside stratum {h} [{lo}, {hi})")
        per.setdefault((h, o["block"], int(o["ent"]), int(o["attr"])), []).append(x)
    for k, v in per.items():
        if len(v) != 2:
            raise ValueError(f"{run}: BIO key (ent {k[2]}, attr {k[3]}) of {k[1]} has {len(v)} rows, not 2 orders")
    for h in strata:
        _, blocks, n = SAMPLE[h]
        for b in blocks:
            ents = {k[2] for k in per if k[1] == b}
            nk = sum(1 for k in per if k[1] == b)
            if len(ents) != n // len(blocks) or nk != len(ents) * K.N_ATTR:
                raise ValueError(f"{run}: block {b} of stratum {h} holds {len(ents)} entities and {nk} keys, not "
                                 f"{n // len(blocks)} entities x {K.N_ATTR} attributes")
    return per


def value_bits(rows, strata, key: str = "ce_full", vbits: float = 11.0, run: str = "") -> dict:
    """Per stratum h: S_h = N_h x 6 x (vbits - mean over the sample's (ent, attr) keys of the mean of its 2 BIO rows'
    key / ln 2); "total" = sum over h; "pooled" = probes.stored_bits's estimator on the same keys and N (printed
    beside, E4). key "ce_v" gives latent bits. rows: joined (block); qa rows are refused, other sets ignored."""
    per = _bio_keys(rows, strata, key, run)
    out = {}
    for h in strata:
        keys = [k for k in per if k[0] == h]
        ce = float(np.mean([sum(per[k]) / 2 for k in keys])) / math.log(2)
        N = STRATA[h][1] - STRATA[h][0]
        out[h] = {"N": N, "n": SAMPLE[h][2], "ce_bits": ce, "bits": N * K.N_ATTR * (vbits - ce)}
    allk = [k for k in per if k[0] in strata]
    pce = float(np.mean([sum(per[k]) / 2 for k in allk])) / math.log(2)
    n_all = sum(out[h]["N"] for h in strata)
    total = sum(out[h]["bits"] for h in strata)
    return {"key": key, "strata": out, "total": total, "pooled": n_all * K.N_ATTR * (vbits - pce)}


def name_stratum(o: dict, run: str = "") -> str:
    e, s = int(o["ent"]), o.get("set")
    for h in (("low", "mid") if s == "FB-PROBE" else ("cap",) if s == "FB-PROBE-CAP" else ()):
        if STRATA[h][0] <= e < STRATA[h][1]:
            return h
    raise ValueError(f"{run}: name row {o.get('id')} of set {s} is outside its sample's strata")


def name_bits(name_rows, strata, pool=POOL, run: str = "") -> dict:
    """Per stratum h: N_h x (log2(pool[0] x pool[1]) - mean over the sample's entities of (ce_m + ce_l) / ln 2);
    pool = SPEC 1's F2 and F3 sizes (112 each). Rows keyed by (set, id); a key twice is refused."""
    per, seen = {h: {} for h in strata}, set()
    for o in name_rows:
        k = (o.get("set"), o["id"])
        if k in seen:
            raise ValueError(f"{run}: name row {k} twice")
        seen.add(k)
        h = name_stratum(o, run)
        if h not in per:
            continue
        x = (float(o["ce_m"]) + float(o["ce_l"])) / math.log(2)
        if not math.isfinite(x):
            raise ValueError(f"{run}: name CE of {o['id']} is not finite")
        per[h][int(o["ent"])] = x
    out = {}
    for h in strata:
        if len(per[h]) != SAMPLE[h][2]:
            raise ValueError(f"{run}: stratum {h} has {len(per[h])} name rows, not {SAMPLE[h][2]}")
        ce = float(np.mean(list(per[h].values())))
        N = STRATA[h][1] - STRATA[h][0]
        out[h] = {"N": N, "n": len(per[h]), "ce_bits": ce, "bits": N * (math.log2(pool[0] * pool[1]) - ce)}
    return {"strata": out, "total": sum(out[h]["bits"] for h in strata)}


def accuracies(rows, world) -> dict:
    """BIO_acc (greedy == gold over bio rows) and QA_acc over qa rows split by world.qa_train (train, held), each
    with GEN (the row's gen) and n beside; None where a group is empty."""
    acc = {g: [0, 0, 0] for g in ("bio", "qa_train", "qa_held")}
    for o in rows:
        f = o.get("fam")
        if f == "bio":
            g = "bio"
        elif f == "qa":
            g = "qa_train" if bool(world.qa_train[int(o["ent"])]) else "qa_held"
        else:
            continue
        a = acc[g]
        a[0] += 1
        a[1] += int(o["greedy"]) == int(o["gold"])
        a[2] += bool(o["gen"])
    out = {}
    for g, (n, right, gen) in acc.items():
        out.update({f"{g}_acc": right / n if n else None, f"{g}_gen": gen / n if n else None, f"n_{g}": n})
    return out


def paired_diff(rows, pairs, key: str = "ce_full", run: str = "") -> dict:
    """R8: "diff" = stored bits per value of block a minus block b (vbits cancels), that is mean CE bits of b minus
    mean CE bits of a, over keys matched by (pos, attr) within each (a, b) pair of coupled blocks; "se" = the
    sample sd (ddof 1) of the matched differences / sqrt(n). rows: joined (block, pos), BIO only."""
    want = {b for p in pairs for b in p}
    x = {}
    for o in rows:
        if o.get("fam") == "qa":
            raise ValueError(f"{run}: a qa row passed to paired_diff ({o['id']})")
        if o.get("block") in want:
            x.setdefault((o["block"], int(o["pos"]), int(o["attr"])), []).append(float(o[key]))
    xa, xb = [], []
    for a, b in pairs:
        ka = sorted(k[1:] for k in x if k[0] == a)
        if not ka or ka != sorted(k[1:] for k in x if k[0] == b):
            raise ValueError(f"{run}: blocks {a} and {b} do not pair key for key")
        for k in ka:
            va, vb = x[(a, *k)], x[(b, *k)]
            if len(va) != 2 or len(vb) != 2:
                raise ValueError(f"{run}: key {k} of {a} or {b} has not 2 BIO rows")
            xa.append(sum(va) / 2 / math.log(2))
            xb.append(sum(vb) / 2 / math.log(2))
    d = np.asarray(xb) - np.asarray(xa)
    return {"diff": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))), "n": len(d),
            "pairs": [list(p) for p in pairs], "key": key}


def histogram_bits(world, arm: str, vbits: float = 11.0) -> dict:
    """R9, decides nothing: per stratum h of the arm, N_h x 6 x (vbits - the mean, over h's entities and their 6
    attributes, of -log2 of the relative frequency of the entity's value for that attribute among ALL the arm's
    trained entities [0, n_fb)). World tables only."""
    import world as Wd
    n = Wd.FactCfg(arm=arm).n_fb
    if n == 0:
        raise ValueError(f"{arm} trains no entity: no value histogram to store")
    vals = world.values[:n]
    out = {}
    for h in ARM_STRATA[arm]:
        lo, hi = STRATA[h]
        ref = vals
        nl = 0.0
        for j in range(K.N_ATTR):
            u, cnt = np.unique(ref[:, j], return_counts=True)
            p = cnt[np.searchsorted(u, world.values[lo:hi, j])] / len(ref)
            nl += float(np.mean(-np.log2(p))) / K.N_ATTR
        out[h] = {"N": hi - lo, "neglog2": nl, "bits": (hi - lo) * K.N_ATTR * (vbits - nl)}
    return {"arm": arm, "strata": out, "total": sum(v["bits"] for v in out.values())}


def item_shas(rows, data_root: str, run: str = "") -> dict:
    """{set: item_sha256}: refuses a set whose rows carry two item_sha256 values, or one that is not the data
    root's evals/manifest.json sha256 for that set's file."""
    seen = {}
    for o in rows:
        seen.setdefault(o.get("set"), set()).add(o.get("item_sha256"))
    with open(os.path.join(data_root, "evals", "manifest.json")) as f:
        man = json.load(f)["sets"]
    out = {}
    for s, v in seen.items():
        if len(v) != 1:
            raise ValueError(f"{run}: rows of {s} carry {len(v)} item_sha256 values")
        f = set_file(s or "")
        if f not in man:
            raise ValueError(f"{run}: set {s} has no file in the evals manifest")
        (sha,) = v
        if sha != man[f]["sha256"]:
            raise ValueError(f"{run}: {s} was scored on item file {sha}, not the manifest's {man[f]['sha256']}")
        out[s] = sha
    return out


def _resolve(p: str, planck_root: str) -> str:
    if os.path.isabs(p):
        return p
    if p.startswith(ROOT_PREFIX):
        return os.path.join(planck_root, p[len(ROOT_PREFIX):])
    raise ValueError(f"source path {p} is neither absolute nor under {ROOT_PREFIX}")


def _mark_tokens(path: str, here: np.ndarray) -> None:
    if os.path.getsize(path) == 0:
        return
    a = np.memmap(path, dtype=np.uint16, mode="r")
    for i in range(0, len(a), 1 << 26):
        u = np.unique(a[i:i + (1 << 26)])
        if u[-1] >= len(here):
            raise ValueError(f"{path}: token {int(u[-1])} outside the vocabulary ({len(here)})")
        here[u] = True


def _mark_chat(path: str, tmpl, here: np.ndarray) -> None:
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                ids, _ = tmpl.render(json.loads(line))
            except AssertionError as e:
                raise ValueError(f"{path}: a record the template cannot render without a tokenizer ({e})")
            if len(ids) and ids.max() >= len(here):
                raise ValueError(f"{path}: token {int(ids.max())} outside the vocabulary ({len(here)})")
            here[ids] = True


def rows_touched(cfg: dict, planck_root: str) -> dict:
    """Distinct token ids in the written files of every source the resolved config names (globs expanded by harness
    sources.expand after its planck_root prefix is replaced), chat records rendered by harness ChatTemplate with
    the config's role ids and end id, PAD excluded (E7 (a)). -> {"rows", "P_used": body + rows x d if rows < vocab
    else total, "body", "total", "per_source": {name: {"files", "rows"}}}; body and total from harness
    budget.count_analytic on the config's model. Refuses untied embeddings (an untied head's rows all train)."""
    if K.HARNESS not in sys.path:
        sys.path.insert(0, K.HARNESS)
    import budget
    from chat_template import ChatTemplate
    from config import PlanckConfig
    from sources import expand
    mc = PlanckConfig.from_dict(cfg["model"])
    if not mc.tie_embeddings:
        raise ValueError("untied embeddings: P_used is not body + rows x d")
    cnt = budget.count_analytic(mc)
    dc = cfg["data"]
    ch = dc.get("chat", {})
    tmpl = (ChatTemplate({r: int(i) for r, i in ch["role_ids"].items()}, int(ch["end_id"]),
                         ch.get("loss", "assistant"), ch.get("tool_role", "tool")) if "role_ids" in ch else None)
    seen, per = np.zeros(mc.vocab_size, dtype=bool), {}
    for s in dc["sources"]:
        paths = expand([_resolve(p, planck_root) for p in s["paths"]])
        if not paths:
            raise ValueError(f"source {s['name']}: no files match {s['paths']}")
        here = np.zeros(mc.vocab_size, dtype=bool)
        for p in paths:
            if s["kind"] == "tokens":
                _mark_tokens(p, here)
            elif s["kind"] == "chat" and tmpl is not None:
                _mark_chat(p, tmpl, here)
            else:
                raise ValueError(f"source {s['name']}: kind {s['kind']} without a reader")
        per[s["name"]] = [len(paths), here]
        seen |= here
    pad = int(dc["pad_id"])
    for h in [seen] + [v[1] for v in per.values()]:
        h[pad] = False
    n = int(seen.sum())
    p_used = cnt["body"] + n * mc.d_model if n < mc.vocab_size else cnt["total"]
    return {"rows": n, "P_used": p_used, "body": cnt["body"], "total": cnt["total"], "d": mc.d_model,
            "per_source": {k: {"files": f, "rows": int(h.sum())} for k, (f, h) in per.items()}}


def require_start(run_dir: str) -> None:
    p = os.path.join(run_dir, "k_start.jsonl")
    if not (os.path.isfile(p) and os.path.getsize(p) > 0):
        raise ValueError(f"{os.path.basename(os.path.normpath(run_dir))}: no k_start.jsonl (a K run starts through "
                         f"ktrain.py; the run-reading step refuses a K run without it, code/notes.txt K OPEN)")


def fact_manifest(data_root: str, arm: str, source: str = "fact_bio") -> dict:
    with open(os.path.join(data_root, arm, source, "manifest.json")) as f:
        return json.load(f)


def region_tokens(data_root: str, arm: str) -> dict:
    """{source: tokens up to the end of its FB region} from the arm's fact_bio manifest layout (SPEC 7)."""
    lay = fact_manifest(data_root, arm)["layout"]
    return {"fact_bio": lay["bio_region"] * K.BIO_LEN, "fact_qa": lay["qa_region"] * K.QA_LEN}


def drawn_exposures(run_dir: str, data_root: str, arm: str, ents, world=None) -> dict:
    """SPEC 7's drawn exposures (E29 (a)): bio docs drawn = the last log.jsonl record's drawn_fact_bio / 16 (the
    streams are read in order, shuffle False), QA records drawn = drawn_fact_qa / 10 (a fact QA chat renders to 10
    tokens); per probe entity, its plan slots below those indices (world.plan of the manifest's FactCfg, the plan's
    sha256 checked against the arm's fact_bio manifest). -> {"min", "max" (bio), "qa_min", "qa_max" (QA-train
    entities, all 6 attributes), "deviations": [ent ...] with fewer than E bio or E_QA x 6 QA exposures}."""
    import world as Wd
    run = os.path.basename(os.path.normpath(run_dir))
    require_start(run_dir)
    man = fact_manifest(data_root, arm)
    c = Wd.FactCfg(**man["cfg"])
    if c.arm != arm:
        raise ValueError(f"{run}: the {arm} manifest describes arm {c.arm}")
    if world is None:
        import pools as P
        world = Wd.make_world(P.get())
    pl = Wd.plan(world, c)
    sha = K.sha256_bytes(pl["bio"].tobytes() + pl["qa_ent"].tobytes() + pl["qa_attr"].tobytes())
    if sha != man["plan_sha256"]:
        raise ValueError(f"{run}: the recomputed {arm} plan's sha256 {sha} is not the manifest's")
    with open(os.path.join(run_dir, "log.jsonl")) as f:
        last = [json.loads(x) for x in f if x.strip()][-1]
    docs, qrec = int(last["drawn_fact_bio"]) // K.BIO_LEN, int(last["drawn_fact_qa"]) // K.QA_LEN
    if docs > len(pl["bio"]) or qrec > len(pl["qa_ent"]):
        raise ValueError(f"{run}: drawn past the written end ({docs} of {len(pl['bio'])} bio docs, {qrec} of "
                         f"{len(pl['qa_ent'])} QA records)")
    ents = np.asarray(list(ents), dtype=np.int64)
    if len(ents) == 0 or ((ents < 0) | (ents >= c.n_fb)).any():
        raise ValueError(f"{run}: probe entities outside {arm}'s trained entities [0, {c.n_fb})")
    slot, qslot = np.arange(len(pl["bio"])), np.arange(len(pl["qa_ent"]))
    b = np.bincount(pl["bio"][(slot < docs) & (pl["bio"] >= 0)], minlength=c.n_cap)[ents]
    q = np.bincount(pl["qa_ent"][(qslot < qrec) & (pl["qa_ent"] >= 0)], minlength=c.n_cap)[ents]
    qt = world.qa_train[ents]
    dev = ents[(b < c.e_bio) | (qt & (q < c.e_qa * K.N_ATTR))]
    return {"min": int(b.min()), "max": int(b.max()), "qa_min": int(q[qt].min()) if qt.any() else None,
            "qa_max": int(q[qt].max()) if qt.any() else None, "docs_drawn": docs, "qa_drawn": qrec,
            "deviations": sorted(int(e) for e in dev)}


def region_end_step(log, region_end_tokens: int, source: str, run: str = "") -> int:
    """The first logged step whose drawn_<source> reaches the FB region's end (log_every 10); log: records or a
    log.jsonl path (the refusal then names the run, its directory)."""
    if isinstance(log, str):
        run = run or os.path.basename(os.path.dirname(os.path.abspath(log)))
        with open(log) as f:
            log = [json.loads(x) for x in f if x.strip()]
    for r in log:
        if int(r.get(f"drawn_{source}", -1)) >= region_end_tokens:
            return int(r["step"])
    raise ValueError(f"{run}: drawn_{source} never reaches the FB region's end ({region_end_tokens} tokens)")


def late_steps(run_dir: str) -> dict:
    """The two late checkpoints WP3 scored (k_eval_ckpt_<step>.jsonl): {"steps", "on_grid", "label": None or
    OFF_GRID (E34), "final_label": None or FINAL_WEIGHTS (R7: a STOP at the last step leaves a rolling checkpoint
    at the final's step), "labels"}. Refuses other than two, or a step outside (7191, 7630]; never refuses an
    off-grid pair (a pause moves them)."""
    run = os.path.basename(os.path.normpath(run_dir))
    require_start(run_dir)
    steps = sorted(int(m.group(1)) for m in map(LATE_RE.fullmatch, os.listdir(run_dir)) if m)
    if len(steps) != 2:
        raise ValueError(f"{run}: {len(steps)} late checkpoints scored, not 2")
    bad = [s for s in steps if not LATE_FLOOR < s <= FINAL_STEP]
    if bad:
        raise ValueError(f"{run}: late step {bad[0]} outside ({LATE_FLOOR}, {FINAL_STEP}]")
    on = steps == GRID
    out = {"steps": steps, "on_grid": on, "label": None if on else OFF_GRID,
           "final_label": FINAL_WEIGHTS if FINAL_STEP in steps else None}
    out["labels"] = [x for x in (out["label"], out["final_label"]) if x]
    return out


def past_region(steps, region_end_step: int) -> dict:
    """{step: step - region_end_step} for each late step and the final."""
    return {int(s): int(s) - int(region_end_step) for s in sorted(set(steps) | {FINAL_STEP})}


def tail_share(cfg: dict) -> float:
    """The FACT share of a batch after the FB region ends: the fact_* sources' shares over all shares (the loader
    normalizes by the sum), from the config's mix."""
    src = cfg["data"]["sources"]
    tot = sum(float(s.get("share", 1.0)) for s in src)
    return sum(float(s.get("share", 1.0)) for s in src if s["name"].startswith("fact_")) / tot
