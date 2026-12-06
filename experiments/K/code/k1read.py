"""K0-cap's and K1's readers (K1 build). WP5, K0-cap's reading (K1 notes STAGE 0 K0-cap; SPEC 7 P_used, SPEC 9
stored bits and name term), CPU only, no model:

  python k1read.py cap RUNS_DIR --data DATA_ROOT --readings FILE     RUNS_DIR holds k0cap_s200/

R_cap = (expressed value bits + name term) / P_used on the final checkpoint's rows of FB-PROBE and FB-PROBE-CAP:
value bits per stratum low, mid, cap (kfacts.value_bits, decisions E4 (a); the pooled figure beside), the name term
over the same strata (kfacts.name_bits), P_used from the rows touched in the run config's written files
(kfacts.rows_touched, E7 (a)). Label CALIBRATED at R_cap >= 0.75, PARTIAL at 0.50 <= R_cap < 0.75, UNDER-LOADS
below. The final checkpoint decides (E11). Printed beside, deciding nothing: the same quantities at each late
checkpoint keyed by its actual step with the label it would give (E34, R7), steps past the FB region, the tail FACT
share, latent bits, BIO_acc and QA_acc per stratum, drawn exposures of the 12,288 sampled entities (a DEVIATION
label, no stop, E29), the counted rows against SPEC 7's "about 2,518" (a flag over 5%), the histogram rule's bits
(R9) and the cap minus low difference with its SE paired over matched keys (R8).

One K0-cap line is ever on file. `inputs` is the sha256 of the sorted (file, sha256) of every file the reading reads
(files named relative to the run, the data root or the planck root, so a moved mount does not change it). A line
with the same inputs already on file: nothing is appended. A line on other inputs: refused, nothing appended. A
DIVERGED run's line holds R_cap null and label DIVERGED (E12 (a1)).

Exit: 0 the K0-cap line is on file (now or before, on the same inputs); 2 a refusal or any other error (stderr).

WP6, the gates the queue runs (queue_k.sh `gate KIND [RUN]`, CPU, no GPU lock):

  python k1read.py gate cap   --runs RUNS_DIR --data DATA_ROOT --readings FILE
  python k1read.py gate k1b   --runs RUNS_DIR --data DATA_ROOT --readings FILE
  python k1read.py gate floor --run k1_f0_sS --runs RUNS_DIR --data DATA_ROOT --readings FILE

gate cap: WP5's reading; it passes when the K0-cap line holds an R_cap (E12 (a1): a DIVERGED K0-cap fails).
gate k1b (K1 notes K1-b): LOADED(FH) at seed 201 on the final checkpoint (E11). R_cap and the label are READ from
the one K0-cap line in FILE, never recomputed. S = expressed value bits of k1_fh_s201 over strata low and mid, floor
0 (E8 (a): no F0 run exists yet), P = rows touched in its config's files (E7 (a)), x = (S - floor) / P. thr = 0.50
when K0-cap reads CALIBRATED, else 0.6 x R_cap (E9 (a)); the line records min(0.50, 0.6 x R_cap) and the term that
applied. LOADED iff x >= thr; a DIVERGED FH run is NOT-LOADED (SPEC 10's worst value).
gate floor (K1 notes, F0 at the floor): BIO_acc over the final checkpoint's 98,304 FB-PROBE BIO rows (its QA rows never
counted) < 0.01; a DIVERGED F0 run fails (E12 (b1)).
Each gate prints its late checkpoints' values beside (deciding nothing) and puts one line per gate (per run for a
floor) on file, idempotent by its inputs digest as the K0-cap line is; a second line on other inputs is refused.
A GAP run is refused at every gate, naming GAP (R2). Exit (R11): 0 the gate passed; 1 a line appended now fails the
registered rule; 2 everything else: a refusal, an error, or a failing line already on file (nothing appended now).
The queue's marks and output files use queue_k.sh's slug of "gate KIND RUN passed" and "KIND RUN", so a gate without
a run carries an empty run (R6): marks/gate_cap__passed, marks/gate_k1b__passed,
marks/gate_floor_k1_f0_s201_passed; check/gate_cap_.txt, check/gate_k1b_.txt, check/gate_floor_k1_f0_s201.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter

import analyze_k as A
import kcommon as K
import kconfig as KC
import kfacts as F

CAP_RUN, CAP_SEED, CAP_ARM = "k0cap_s200", 200, "CAP"
CAP_STRATA = ("low", "mid", "cap")
CAP_ROWS = {"FB-PROBE": 147_456, "FB-PROBE-CAP": 73_728}
CAP_NAMES = 12_288
CAP_ITEMS = ("fb_probe", "fb_probe_cap")
ROWS_SPEC7, ROWS_TOL = 2518, 0.05
ROWS_FLAG = "rows touched differ from SPEC 7's estimate"
DEVIATION = "DEVIATION"
PAIRS = [("low_qa", "cap_qa"), ("low_held", "cap_held")]


def label(r: float) -> str:
    if r >= 0.75:
        return "CALIBRATED"
    if r >= 0.50:
        return "PARTIAL"
    return "UNDER-LOADS"


def run_state(run_dir: str) -> str:
    """SCORED or DIVERGED; refuses anything else, naming GAP (R2: a GAP run is never read as DIVERGED)."""
    run = os.path.basename(os.path.normpath(run_dir))
    have = sorted(m for m in ("SCORED", "DIVERGED", "GAP") if os.path.exists(os.path.join(run_dir, m)))
    if "GAP" in have:
        raise ValueError(f"{run}: GAP (a second crash): neither SCORED nor DIVERGED; a person looks at the crash")
    if have not in (["SCORED"], ["DIVERGED"]):
        raise ValueError(f"{run}: {' and '.join(have) or 'neither SCORED nor DIVERGED'}: refusing to read it")
    return "DIVERGED" if have == ["DIVERGED"] else "SCORED"


def cfg_sha(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def run_config(run_dir: str, name: str, seed: int) -> tuple[str, dict]:
    """The checkout's config for NAME, checked by kconfig.check at final_pick's g, with its seed, and the run's
    k_start.jsonl records all naming that config's sha256 (ktrain.py's rule)."""
    import runio
    path = os.path.join(KC.CONF, name + ".yaml")
    if not os.path.isfile(path):
        raise ValueError(f"{name}: no config {name}.yaml in the checkout")
    cfg = runio.load_yaml(path)
    if cfg.get("seed") != seed:
        raise ValueError(f"{name}: seed {cfg.get('seed')}, not {seed}")
    bad = KC.check(path, KC.final_pick())
    if bad:
        raise ValueError(f"{name}: not kconfig's config: " + "; ".join(bad))
    F.require_start(run_dir)
    sha = cfg_sha(cfg)
    starts = K.read_jsonl(os.path.join(run_dir, "k_start.jsonl"))
    other = sorted({s.get("config_sha256") for s in starts} - {sha}, key=str)
    if other:
        raise ValueError(f"{name}: k_start.jsonl names config {other[0]}, not the checkout's {sha}")
    return path, cfg


def planck_root(data_root: str) -> str:
    d = os.path.abspath(data_root)
    if (os.path.basename(os.path.dirname(d)), os.path.basename(d)) != ("data", "k"):
        raise ValueError(f"the data root must be <planck_root>/data/k (the configs' paths), not {data_root}")
    return os.path.dirname(os.path.dirname(d))


def source_files(cfg: dict, root: str) -> list[str]:
    from sources import expand
    return [p for s in cfg["data"]["sources"] for p in expand([F._resolve(x, root) for x in s["paths"]])]


def digest(files: dict) -> tuple[str, dict]:
    """files {name: path} -> (sha256 of the sorted (name, sha256) pairs, {name: sha256})."""
    shas = {n: K.sha256_file(p) for n, p in files.items()}
    return hashlib.sha256(json.dumps(sorted(shas.items())).encode()).hexdigest(), shas


def lines_of(readings: str, kind: str) -> list[dict]:
    if not os.path.exists(readings):
        return []
    with open(readings, "rb") as f:
        raw = f.read()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"{readings}: the last line is incomplete")
    return [r for r in map(json.loads, raw.splitlines()) if r.get("reading") == kind]


def _items(paths, ents: set):
    for p in paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    ents.add(int(r["ent"]))
                    yield r


def read_ckpt(run_dir: str, tag: str, idx: dict, data_root: str, world, run: str) -> dict:
    """One checkpoint's FB numbers (tag "" for the final, "_ckpt_<step>" for a late one), streamed pass by pass."""
    ev, nm = (os.path.join(run_dir, f"{x}{tag}.jsonl") for x in ("k_eval", "k_names"))
    where = f"{run}/{os.path.basename(ev)}"
    n, w = Counter(), set()

    def tap(rows):
        for o in rows:
            n[o.get("set")] += 1
            w.add(o.get("weights_sha256"))
            yield o
    shas = F.item_shas(tap(F.read_rows(ev)), data_root, where)
    if dict(n) != CAP_ROWS:
        raise ValueError(f"{where}: rows per set {dict(n)}, not {CAP_ROWS}")
    names = K.read_jsonl(nm)
    if len(names) != CAP_NAMES:
        raise ValueError(f"{run}/{os.path.basename(nm)}: {len(names)} name rows, not {CAP_NAMES}")
    if F.item_shas(names, data_root, where) != shas:
        raise ValueError(f"{where}: name rows and value rows were scored on different item files")
    w |= {o.get("weights_sha256") for o in names}
    if len(w) != 1 or None in w:
        raise ValueError(f"{where}: rows of one checkpoint carry {len(w)} weights_sha256 values")

    def joined(keep):
        return (o for o in F.ijoin(F.read_rows(ev), idx, where) if keep(o))
    bio = lambda o: o["fam"] == "bio"                                         # noqa: E731
    vb = F.value_bits(joined(bio), CAP_STRATA, "ce_full", run=where)
    lb = F.value_bits(joined(bio), CAP_STRATA, "ce_v", run=where)
    nb = F.name_bits(names, CAP_STRATA, run=where)
    acc = {}
    for h in CAP_STRATA:
        s, blocks, _ = F.SAMPLE[h]
        acc[h] = F.accuracies(joined(lambda o: o["set"] == s and o["block"] in blocks), world)
    nbio = sum(acc[h]["n_bio"] for h in CAP_STRATA)
    return {"weights_sha256": w.pop(), "item_sha256": shas, "vb": vb, "lb": lb, "nb": nb, "acc": acc,
            "bio_acc": sum(acc[h]["bio_acc"] * acc[h]["n_bio"] for h in CAP_STRATA) / nbio,
            "paired": F.paired_diff(joined(bio), PAIRS, run=where) if not tag else None}


def strata_of(d: dict) -> dict:
    out = {}
    for h in CAP_STRATA:
        a = d["acc"][h]
        out[h] = {"N": d["vb"]["strata"][h]["N"], "n": d["vb"]["strata"][h]["n"],
                  "value_bits": d["vb"]["strata"][h]["bits"], "latent_bits": d["lb"]["strata"][h]["bits"],
                  "name_bits": d["nb"]["strata"][h]["bits"], "bio_acc": a["bio_acc"],
                  "qa_acc": {"train": a["qa_train_acc"], "held": a["qa_held_acc"]}, "acc": a}
    return out


def cap_numbers(run_dir: str, data_root: str, cfg: dict, root: str) -> dict:
    import pools as P
    import world as Wd
    run = os.path.basename(os.path.normpath(run_dir))
    world = Wd.make_world(P.get())
    ents: set = set()
    idx = F.item_index(_items([os.path.join(data_root, "evals", f + ".jsonl") for f in CAP_ITEMS], ents))
    late = F.late_steps(run_dir)
    rt = F.rows_touched(cfg, root)
    p_used = rt["P_used"]
    fin = read_ckpt(run_dir, "", idx, data_root, world, run)
    r_cap = (fin["vb"]["total"] + fin["nb"]["total"]) / p_used
    end = F.region_end_step(os.path.join(run_dir, "log.jsonl"), F.region_tokens(data_root, CAP_ARM)["fact_bio"],
                            "fact_bio")
    past = F.past_region(late["steps"], end)
    lt = {}
    for s in late["steps"]:
        d = read_ckpt(run_dir, f"_ckpt_{s:08d}", idx, data_root, world, run)
        r = (d["vb"]["total"] + d["nb"]["total"]) / p_used
        lt[str(s)] = {"value_bits": d["vb"]["total"], "latent_bits": d["lb"]["total"], "name_bits": d["nb"]["total"],
                      "R_cap": r, "label_if_read_here": label(r), "bio_acc": d["bio_acc"],
                      "steps_past_region": past[s], "weights_sha256": d["weights_sha256"],
                      "strata": {h: {k: v[k] for k in ("value_bits", "name_bits", "bio_acc")}
                                 for h, v in strata_of(d).items()}}
    drawn = F.drawn_exposures(run_dir, data_root, CAP_ARM, sorted(ents), world)
    flag = abs(rt["rows"] - ROWS_SPEC7) > ROWS_TOL * ROWS_SPEC7
    labels = []
    if flag:
        side = "more: P_used higher, R_cap lower" if rt["rows"] > ROWS_SPEC7 else "fewer: P_used lower, R_cap higher"
        labels.append(f"{ROWS_FLAG} ({rt['rows']} rows against about {ROWS_SPEC7}; {side})")
    labels += late["labels"]
    if drawn["deviations"]:
        labels.append(f"{DEVIATION}: {len(drawn['deviations'])} sampled entities drawn fewer than E times")
    return {"weights_sha256": fin["weights_sha256"], "item_sha256": fin["item_sha256"], "diverged": False,
            "strata": strata_of(fin), "value_bits": fin["vb"]["total"], "latent_bits": fin["lb"]["total"],
            "name_bits": fin["nb"]["total"], "pooled_value_bits": fin["vb"]["pooled"], "bio_acc": fin["bio_acc"],
            "rows": rt["rows"], "rows_spec7": ROWS_SPEC7, "rows_flag": flag, "rows_per_source": rt["per_source"],
            "P_used": p_used, "P_body": rt["body"], "R_cap": r_cap, "label": label(r_cap),
            "late": lt, "late_label": late["label"], "late_labels": late["labels"],
            "fb_region_end_step": end, "final_steps_past_region": past[F.FINAL_STEP],
            "tail_fact_share": F.tail_share(cfg), "histogram_bits": F.histogram_bits(world, CAP_ARM),
            "paired_cap_low": fin["paired"], "drawn": {**drawn, "n_deviations": len(drawn["deviations"])},
            "labels": labels}


def cap(runs_dir: str, data_root: str, readings: str) -> tuple[dict, bool]:
    """-> (the K0-cap line on file, appended now)."""
    run_dir = os.path.join(runs_dir, CAP_RUN)
    state = run_state(run_dir)
    path, cfg = run_config(run_dir, CAP_RUN, CAP_SEED)
    root = planck_root(data_root)
    files = {f"config/{CAP_RUN}.yaml": path, f"run/{CAP_RUN}/k_start.jsonl": os.path.join(run_dir, "k_start.jsonl"),
             f"run/{CAP_RUN}/{state}": os.path.join(run_dir, state)}
    if state == "SCORED":
        late = F.late_steps(run_dir)["steps"]
        for b in ["k_eval", "k_names"] + [f"{x}_ckpt_{s:08d}" for s in late for x in ("k_eval", "k_names")]:
            files[f"run/{CAP_RUN}/{b}.jsonl"] = os.path.join(run_dir, b + ".jsonl")
        files[f"run/{CAP_RUN}/log.jsonl"] = os.path.join(run_dir, "log.jsonl")
        for f in ["evals/manifest.json", f"{CAP_ARM}/fact_bio/manifest.json"] + [f"evals/{x}.jsonl" for x in CAP_ITEMS]:
            files[f"data/{f}"] = os.path.join(data_root, f)
        for p in source_files(cfg, root):
            files["root/" + os.path.relpath(p, root)] = p
    inputs, shas = digest(files)
    prev = lines_of(readings, "K0-cap")
    if len(prev) > 1:
        raise ValueError(f"{readings}: {len(prev)} K0-cap lines on file: a person decides")
    if prev and prev[0].get("inputs") == inputs:
        return prev[0], False
    if prev:
        raise ValueError("K0-cap read twice on different inputs: a person decides")
    rec = {"reading": "K0-cap", "run": CAP_RUN, "seed": CAP_SEED, "g": KC.final_pick(), "inputs": inputs,
           "input_files": shas}
    if state == "DIVERGED":
        rec.update(diverged=True, R_cap=None, label="DIVERGED", labels=[])
    else:
        with open(os.path.join(data_root, "evals", "manifest.json")) as f:
            man = json.load(f)["sets"]
        for x in CAP_ITEMS:
            if shas[f"data/evals/{x}.jsonl"] != man[x]["sha256"]:
                raise ValueError(f"evals/{x}.jsonl is not the manifest's file")
        rec.update(cap_numbers(run_dir, data_root, cfg, root))
    return A.append_reading(readings, rec), True


FB, FB_ROWS, FB_BIO, FB_NAMES = "FB-PROBE", 147_456, 98_304, 8_192
FH_RUN, FH_SEED, FH_STRATA = "k1_fh_s201", 201, ("low", "mid")
ABS_THR, REL = 0.50, 0.6
TERMS = ("absolute 0.50", "relative 0.6 x R_cap")
FLOOR_ACC = 0.01
F0_RUNS = {f"k1_f0_s{s}": s for s in (201, 202, 203)}
NOMINAL_FH = sum(F.STRATA[h][1] - F.STRATA[h][0] for h in FH_STRATA) * K.N_ATTR * 11
GATES = ("cap", "k1b", "floor")


def thr_of(r_cap: float, k0label: str) -> dict:
    """E9 (a): 0.50 when K0-cap reads CALIBRATED, else 0.6 x R_cap; the registered formula's min beside."""
    rel = REL * r_cap
    fm = min(ABS_THR, rel)
    if k0label == "CALIBRATED":
        return {"thr": ABS_THR, "term": TERMS[0], "thr_min_formula": fm}
    return {"thr": rel, "term": TERMS[1], "thr_min_formula": fm}


def floor_ok(acc: float) -> bool:
    return acc < FLOOR_ACC


def bio_acc(rows) -> tuple[float, int]:
    """(greedy == gold over BIO rows, their count); QA rows are never counted."""
    n = right = 0
    for o in rows:
        if o.get("fam") == "bio":
            n += 1
            right += int(o["greedy"]) == int(o["gold"])
    return (right / n if n else None), n


def k0cap_line(readings: str) -> dict:
    """The one K0-cap line on file, read and never recomputed; refused if absent, twice, or without an R_cap."""
    k0s = lines_of(readings, "K0-cap")
    if len(k0s) != 1:
        raise ValueError(f"{readings}: {len(k0s)} K0-cap lines on file, not 1 (no K0-cap line: gate cap first)")
    k0 = k0s[0]
    if k0.get("R_cap") is None:
        raise ValueError(f"the K0-cap line holds R_cap null (label {k0.get('label')}): a person decides")
    if k0.get("label") != label(k0["R_cap"]):
        raise ValueError(f"the K0-cap line's label {k0.get('label')} is not its R_cap's {label(k0['R_cap'])}")
    return k0


def on_file(readings: str, kind: str, run: str, inputs: str) -> dict | None:
    """The KIND line of RUN already on file on the same inputs, or None; another one is refused."""
    have = [r for r in lines_of(readings, kind) if r.get("run") == run]
    if len(have) > 1:
        raise ValueError(f"{readings}: {len(have)} {kind} lines of {run} on file: a person decides")
    if have and have[0].get("inputs") != inputs:
        raise ValueError(f"{kind} of {run} read twice on different inputs: a person decides")
    return have[0] if have else None


def fb_files(run_dir: str, run: str, state: str, path: str, data_root: str, arm: str, names: bool) -> dict:
    files = {f"config/{run}.yaml": path, f"run/{run}/k_start.jsonl": os.path.join(run_dir, "k_start.jsonl"),
             f"run/{run}/{state}": os.path.join(run_dir, state)}
    if state == "SCORED":
        tags = [""] + [f"_ckpt_{s:08d}" for s in F.late_steps(run_dir)["steps"]]
        for b in [f"{x}{t}" for t in tags for x in (("k_eval", "k_names") if names else ("k_eval",))]:
            files[f"run/{run}/{b}.jsonl"] = os.path.join(run_dir, b + ".jsonl")
        files[f"run/{run}/log.jsonl"] = os.path.join(run_dir, "log.jsonl")
        for f in ("evals/manifest.json", f"{arm}/fact_bio/manifest.json", "evals/fb_probe.jsonl"):
            files[f"data/{f}"] = os.path.join(data_root, f)
    return files


def check_item_file(shas: dict, data_root: str) -> None:
    with open(os.path.join(data_root, "evals", "manifest.json")) as f:
        want = json.load(f)["sets"]["fb_probe"]["sha256"]
    if shas["data/evals/fb_probe.jsonl"] != want:
        raise ValueError("evals/fb_probe.jsonl is not the manifest's file")


def read_fb(run_dir: str, tag: str, data_root: str, run: str, idx: dict | None = None) -> dict:
    """FB-PROBE at one checkpoint of a K1 run (tag "" the final, "_ckpt_<step>" a late one); other sets in the file
    are skipped. BIO_acc always; with idx, value bits over FH's strata and the name term from k_names too."""
    ev, nm = (os.path.join(run_dir, f"{x}{tag}.jsonl") for x in ("k_eval", "k_names"))
    where = f"{run}/{os.path.basename(ev)}"
    nfb, wts = Counter(), set()

    def fb_only(rows):
        for o in rows:
            wts.add(o.get("weights_sha256"))
            if o.get("set") == FB:
                nfb[o.get("fam")] += 1
                yield o
    shas = F.item_shas(fb_only(F.read_rows(ev)), data_root, where)
    if sum(nfb.values()) != FB_ROWS:
        raise ValueError(f"{where}: {sum(nfb.values())} FB-PROBE rows, not {FB_ROWS}")
    acc, n = bio_acc(F.read_rows(ev, {FB}))
    if n != FB_BIO:
        raise ValueError(f"{where}: {n} FB-PROBE BIO rows, not {FB_BIO}")
    out = {"item_sha256": shas, "bio_acc": acc, "n_bio": n}
    if idx is not None:
        nrows = K.read_jsonl(nm)
        if len(nrows) != FB_NAMES:
            raise ValueError(f"{run}/{os.path.basename(nm)}: {len(nrows)} name rows, not {FB_NAMES}")
        if F.item_shas(nrows, data_root, where) != shas:
            raise ValueError(f"{where}: name rows and value rows were scored on different item files")
        wts |= {o.get("weights_sha256") for o in nrows}
        bio = (o for o in F.ijoin(F.read_rows(ev, {FB}), idx, where) if o["fam"] == "bio")
        out["vb"] = F.value_bits(bio, FH_STRATA, "ce_full", run=where)
        out["nb"] = F.name_bits(nrows, FH_STRATA, run=where)
    if len(wts) != 1 or None in wts:
        raise ValueError(f"{where}: rows of one checkpoint carry {len(wts)} weights_sha256 values")
    out["weights_sha256"] = wts.pop()
    return out


def fh_numbers(run_dir: str, data_root: str, cfg: dict, root: str, t: dict) -> dict:
    import pools as P
    import world as Wd
    ents: set = set()
    idx = F.item_index(_items([os.path.join(data_root, "evals", "fb_probe.jsonl")], ents))
    late = F.late_steps(run_dir)
    rt = F.rows_touched(cfg, root)
    floor = 0.0
    fin = read_fb(run_dir, "", data_root, FH_RUN, idx)
    s_fh = fin["vb"]["total"]
    x = (s_fh - floor) / rt["P_used"]
    loaded = x >= t["thr"]
    end = F.region_end_step(os.path.join(run_dir, "log.jsonl"), F.region_tokens(data_root, "FH")["fact_bio"],
                            "fact_bio")
    past = F.past_region(late["steps"], end)
    lt = {}
    for s in late["steps"]:
        d = read_fb(run_dir, f"_ckpt_{s:08d}", data_root, FH_RUN, idx)
        bpp = (d["vb"]["total"] - floor) / rt["P_used"]
        lt[f"{s}"] = {"bits_per_param": bpp, "loaded_if_read_here": bpp >= t["thr"], "bio_acc": d["bio_acc"],
                      "value_bits": d["vb"]["total"], "name_bits": d["nb"]["total"], "steps_past_region": past[s],
                      "weights_sha256": d["weights_sha256"]}
    drawn = F.drawn_exposures(run_dir, data_root, "FH", sorted(ents), Wd.make_world(P.get()))
    labels = list(late["labels"])
    dev = drawn["deviations"]
    if dev:
        labels.append(f"{DEVIATION}: {len(dev)} sampled entities drawn fewer than E times")
    return {"weights_sha256": fin["weights_sha256"], "item_sha256": fin["item_sha256"], "diverged": False,
            "S_value_bits": s_fh, "S_name_bits": fin["nb"]["total"], "S_strata": {
                h: {"N": fin["vb"]["strata"][h]["N"], "value_bits": fin["vb"]["strata"][h]["bits"],
                    "name_bits": fin["nb"]["strata"][h]["bits"]} for h in FH_STRATA},
            "pooled_value_bits": fin["vb"]["pooled"], "bio_acc": fin["bio_acc"],
            "floor": floor, "P_used": rt["P_used"], "rows": rt["rows"], "bits_per_param": x,
            "loaded": loaded, "label": "LOADED" if loaded else "NOT-LOADED",
            "nominal_share": s_fh / NOMINAL_FH, "nominal_share_net": (s_fh - floor) / NOMINAL_FH,
            "late": lt, "late_label": late["label"], "late_labels": late["labels"], "fb_region_end_step": end,
            "final_steps_past_region": past.get(F.FINAL_STEP), "tail_fact_share": F.tail_share(cfg=cfg),
            "drawn": {**drawn, "n_deviations": len(dev)}, "labels": labels}


def gate_k1b(runs_dir: str, data_root: str, readings: str) -> tuple[dict, bool]:
    run_dir = os.path.join(runs_dir, FH_RUN)
    state = run_state(run_dir)
    k0 = k0cap_line(readings)
    path, cfg = run_config(run_dir, FH_RUN, FH_SEED)
    root = planck_root(data_root)
    files = fb_files(run_dir, FH_RUN, state, path, data_root, "FH", names=True)
    if state == "SCORED":
        for p in source_files(cfg, root):
            files["root/" + os.path.relpath(p, root)] = p
    _, shas = digest(files)
    shas["readings/K0-cap"] = hashlib.sha256(json.dumps(k0, sort_keys=True).encode()).hexdigest()
    inputs = hashlib.sha256(json.dumps(sorted(shas.items())).encode()).hexdigest()
    had = on_file(readings, "K1-b", FH_RUN, inputs)
    if had:
        return had, False
    t = thr_of(k0["R_cap"], k0["label"])
    rec = {"reading": "K1-b", "run": FH_RUN, "seed": FH_SEED, "g": KC.final_pick(), "inputs": inputs,
           "input_files": shas, "R_cap": k0["R_cap"], "k0cap_label": k0["label"], "k0cap_inputs": k0.get("inputs"),
           "k0cap_time": k0.get("time"), **t, "floor": 0.0, "floor_source": "none: no F0 run before K1-b"}
    if state == "DIVERGED":
        rec.update(diverged=True, S_value_bits=None, bits_per_param=None, loaded=False, label="NOT-LOADED",
                   labels=["DIVERGED: NOT-LOADED (SPEC 10's worst value)"])
    else:
        check_item_file(shas, data_root)
        rec.update(fh_numbers(run_dir, data_root, cfg, root, t))
    return A.append_reading(readings, rec), True


def gate_floor(run: str, runs_dir: str, data_root: str, readings: str) -> tuple[dict, bool]:
    if run not in F0_RUNS:
        raise ValueError(f"gate floor reads an F0 run ({', '.join(F0_RUNS)}), not {run}")
    run_dir = os.path.join(runs_dir, run)
    state = run_state(run_dir)
    path, _ = run_config(run_dir, run, F0_RUNS[run])
    files = fb_files(run_dir, run, state, path, data_root, "F0", names=False)
    inputs, shas = digest(files)
    had = on_file(readings, "K1-F0-floor", run, inputs)
    if had:
        return had, False
    rec = {"reading": "K1-F0-floor", "run": run, "seed": F0_RUNS[run], "g": KC.final_pick(), "inputs": inputs,
           "input_files": shas, "threshold": FLOOR_ACC}
    if state == "DIVERGED":
        rec.update(diverged=True, bio_acc=None, n=None, labels=["DIVERGED: the floor gate fails (E12 (b1))"])
        rec["pass"] = False
        return A.append_reading(readings, rec), True
    check_item_file(shas, data_root)
    late = F.late_steps(run_dir)
    fin = read_fb(run_dir, "", data_root, run)
    end = F.region_end_step(os.path.join(run_dir, "log.jsonl"), F.region_tokens(data_root, "F0")["fact_bio"],
                            "fact_bio")
    past = F.past_region(late["steps"], end)
    lt = {}
    for s in late["steps"]:
        d = read_fb(run_dir, f"_ckpt_{s:08d}", data_root, run)
        lt[f"{s}"] = {"bio_acc": d["bio_acc"], "steps_past_region": past[s], "weights_sha256": d["weights_sha256"]}
    rec.update(diverged=False, bio_acc=fin["bio_acc"], n=fin["n_bio"], weights_sha256=fin["weights_sha256"],
               item_sha256=fin["item_sha256"], late=lt, late_label=late["label"], late_labels=late["labels"],
               fb_region_end_step=end, final_steps_past_region=past[F.FINAL_STEP], labels=list(late["labels"]))
    rec["pass"] = floor_ok(fin["bio_acc"])
    return A.append_reading(readings, rec), True


def passed(kind: str, row: dict) -> bool:
    if kind == "cap":
        return row.get("R_cap") is not None and row.get("label") != "DIVERGED"
    if kind == "k1b":
        return row.get("loaded") is True
    return row.get("pass") is True


def gate(kind: str, run: str | None, runs_dir: str, data_root: str, readings: str) -> tuple[dict, bool, int]:
    """-> (the line on file, appended now, exit code); a failing line already on file is refused (exit 2)."""
    if kind != "floor" and run is not None:
        raise ValueError(f"gate {kind} takes no --run (its run is fixed), got {run}")
    if kind == "floor" and run is None:
        raise ValueError("gate floor needs --run k1_f0_sS")
    if kind == "cap":
        row, new = cap(runs_dir, data_root, readings)
    elif kind == "k1b":
        row, new = gate_k1b(runs_dir, data_root, readings)
    else:
        row, new = gate_floor(run, runs_dir, data_root, readings)
    if passed(kind, row):
        return row, new, 0
    if not new:
        raise ValueError(f"the {row['reading']} line of {row['run']} on file fails ({row.get('label', 'pass false')}); "
                         "nothing appended now: a person decides")
    return row, new, 1


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cap", help="K0-cap's reading (WP5)")
    c.add_argument("runs_dir")
    c.add_argument("--data", required=True)
    c.add_argument("--readings", default=KC.READINGS)
    g = sub.add_parser("gate", help="a queue gate (WP6): cap, k1b or floor --run k1_f0_sS")
    g.add_argument("kind", choices=GATES)
    g.add_argument("--run")
    g.add_argument("--runs", required=True)
    g.add_argument("--data", required=True)
    g.add_argument("--readings", required=True)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    code = 0
    try:
        if a.cmd == "cap":
            row, new = cap(a.runs_dir, a.data, a.readings)
        else:
            row, new, code = gate(a.kind, a.run, a.runs, a.data, a.readings)
    except Exception as e:                      # every refusal, and anything unforeseen, exits 2 with its message
        print(f"k1read {a.cmd} refused: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 2
    keep = ("reading", "run", "label", "R_cap", "value_bits", "name_bits", "P_used", "rows", "rows_flag",
            "S_value_bits", "bits_per_param", "thr", "term", "thr_min_formula", "loaded", "bio_acc", "n", "pass",
            "late", "late_label", "fb_region_end_step", "final_steps_past_region", "tail_fact_share", "labels", "inputs")
    print(("appended " if new else "already on file (same inputs) ") + json.dumps({k: row[k] for k in keep if k in row}))
    return code


if __name__ == "__main__":
    sys.exit(main())
