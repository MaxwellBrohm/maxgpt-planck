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
(R9) and low's stored bits per value minus cap's (cap's mean CE bits minus low's) with its SE paired over matched
keys (R8), the line's paired_low_minus_cap.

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
Each gate prints its late checkpoints' values beside with the result each would give (deciding nothing, E11) and
puts one line per gate (per run for a floor) on file, idempotent by its inputs digest as the K0-cap line is; a
second line on other inputs is refused.
A GAP run is refused at every gate, naming GAP (R2). Exit (R11): 0 the gate passed; 1 a line appended now fails the
registered rule; 2 everything else: a refusal, an error, or a failing line already on file (nothing appended now).
The queue's marks and output files use queue_k.sh's slug of "gate KIND RUN passed" and "KIND RUN", so a gate without
a run carries an empty run (R6): marks/gate_cap__passed, marks/gate_k1b__passed,
marks/gate_floor_k1_f0_s201_passed; check/gate_cap_.txt, check/gate_k1b_.txt, check/gate_floor_k1_f0_s201.txt.

WP7, K1's reading (K1 notes MANIPULATION CHECK, READINGS, per family, K1-X, EXTRA REPORTS; SPEC 9, 10, 12):

  python k1read.py k1 RUNS_DIR --data DATA_ROOT --readings FILE --out DIR     (DIR gets results.json, tables.txt)

Refuses until all nine runs k1_{f0,fl,fh}_s{201,202,203} are SCORED or DIVERGED (R2). R_cap and K0-cap's label are
READ from the one K0-cap line, never recomputed. check.json must be this checkout's check code's (R10) on the
manifest's eval files; E3's results.json must carry the sha256 the FIXED log in K1 notes records (a line
"E3 results.json sha256 <64 hex>"). Rows are streamed one checkpoint at a time. Order: the manipulation checks per
seed (floor = F0's expressed bits on the arm's strata, E10; a diverged FH or FL seed is not loaded, a diverged F0
seed leaves both arms not loaded there, E12 (b3)); KR on S_ID and S_ID-S with CE-DISAGREE (E15); the verdict (E19
(b) table; a failed floor reads INCONCLUSIVE labelled F0-NOT-AT-FLOOR, then NOT-LOADED, then the table); labels;
K1-X (E21; when it reads true under F0-NOT-AT-FLOOR, R13's sentence and FH's per-seed LOADED beside); per family on
K-EVAL-ID, K-EVAL-S's beside (E16 (c1)); both Holm readings (E17); the reports. Every difference printed is a contrast
between runs on the same items (paired by seed); no SE of a difference between two coupled strata is printed (R8).
The histogram rule's bits are printed beside S per arm (R9; F0 trains no entity: None). One K1 line ever, idempotent
by its inputs digest (the queue log, read for hours only, is not in it).
Exit: 0 the K1 line is on file; 2 a refusal or any other error.

WP9's readers in the K1 line (SPEC 9's split reports; R1, R4): for every SCORED run, split_reports runs analyze_k's
frames and a_splits on the final checkpoint's K-EVAL-ID, K-EVAL-S and K-EVAL-OOD rows (score's rows alone) and
split_join, wrong_picks, p_by_distance and earlier on its k_splits.jsonl (in the inputs digest), its rows carrying the
final rows' weights_sha256 and each set's item_sha256. A SCORED run without k_splits.jsonl is refused by name (R16).
Reports, no rule. Late manipulation (R12, deciding nothing): per seed and late position, x_FH, x_FL and
loaded_if_read_here against F0's floor of the same seed at the same position, steps that differ labelled.

WP11, the record (K1 notes' FIXED BEFORE THE FIRST SCORED RUN; part D steps 0 and 5; the registry lines owed for K0):

  python k1read.py fixed --data DATA_ROOT --mutants FILE     the FIXED block but the K0-cap label, in a clean checkout
  python k1read.py fixed --cap-line READINGS     the block's K0-cap label line, from the one K0-cap line on file
  python k1read.py registry RUNS_DIR --data DATA_ROOT --runs-jsonl FILE --out FILE     (on the PC: K0's 11 runs)

fixed prints the code commit and the tracked .py sha256s (a digest per directory, by E2 FIXED 2's recipe, and each
K code file), the tokenizer, the item files (evals/manifest.json), every shard the configs of K0-cap and K1 read
(each stream manifest's files; the manifest must be the one gen.py check read), the SPEC 5 acceptance report from
check.json (passed, this checkout's check code on the manifest's eval files; every oracle per family and column, the
balance rates and purity counts, R14) with the mutant results from FILE (one tally line per K mutation list, every
mutant killed), E2's and E3's results.json sha256 and
the values read (the E3 line is exactly "E3 results.json sha256 <hex>", the line k1 reads), g_K and the K0-g table,
the config and plan sha256s and the smoke line. registry writes one models/registry.py line per K0 run (the final
checkpoint hashed there, runs.jsonl's start and end events, the queue log's commit and code list), validated against
the registry file; the parent appends them with registry.py add --json. Exit 0, or 2 on a refusal (stderr).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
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


def rows_flag(rows: int) -> str | None:
    """E7: the counted rows against SPEC 7's "about 2,518"; a label when they differ by more than 5%, else None."""
    if abs(rows - ROWS_SPEC7) <= ROWS_TOL * ROWS_SPEC7:
        return None
    side = "more: P_used higher, R_cap lower" if rows > ROWS_SPEC7 else "fewer: P_used lower, R_cap higher"
    return f"{ROWS_FLAG} ({rows} rows against about {ROWS_SPEC7}; {side})"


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


def named(where: str, fn, *a):
    """fn(*a), a refusal (ValueError) or a missing key (KeyError) re-raised as a ValueError naming where."""
    try:
        return fn(*a)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None
    except KeyError as e:
        raise ValueError(f"{where}: KeyError {e}") from None


def index_of(data_root: str, files, ents: set) -> dict:
    """kfacts.item_index over the item files evals/<f>.jsonl, a refusal naming the files; ents gains their entities."""
    rel = [f"evals/{f}.jsonl" for f in files]
    return named(", ".join(rel), F.item_index, _items([os.path.join(data_root, x) for x in rel], ents))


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
    idx = index_of(data_root, CAP_ITEMS, ents)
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
    fl = rows_flag(rt["rows"])
    flag = fl is not None
    labels = [fl] if flag else []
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
            "paired_low_minus_cap": fin["paired"], "drawn": {**drawn, "n_deviations": len(drawn["deviations"])},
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
    idx = index_of(data_root, ("fb_probe",), ents)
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
        lt[f"{s}"] = {"bio_acc": d["bio_acc"], "floor_pass_if_read_here": floor_ok(d["bio_acc"]),
                      "steps_past_region": past[s], "weights_sha256": d["weights_sha256"]}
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


SEEDS = (201, 202, 203)
K1_ARMS = ("F0", "FL", "FH")
K1_RUNS = {f"k1_{a.lower()}_s{s}": (a, s) for s in SEEDS for a in K1_ARMS}
K1_SET = "k1_{f0,fl,fh}_s{201,202,203}"
CONTRASTS = {"FH-F0": "FH", "FL-F0": "FL"}
FAMS = "RUBFAP"
DELTA_SID, FL_THR, K1X_DBAR = 0.03, 0.10, -0.015
NOMINAL = {"FH": NOMINAL_FH, "FL": (F.STRATA["low"][1] - F.STRATA["low"][0]) * K.N_ATTR * 11}
K1_FILES = ("k_eval_id", "k_eval_s", "k_eval_ood", "fb_probe", "conflict", "k_dev")
SKILL_FILES = ("k_eval_id", "k_eval_s", "k_eval_ood")
SKILL_SETS = ("K-EVAL-ID", "K-EVAL-S")
LOW_MID = ("low", "mid")
FB_KEYS = ("id", "set", "fam", "ent", "attr", "gold", "greedy", "gen", "ce_full", "ce_v")
F_MARKS = {"no reference resolved": 0.625, "one reference kind": 0.81, "both kinds": 1.00}
SPEC13_T = 0.31
FLOOR_WORD = "F0-NOT-AT-FLOOR"
K1X_FLOOR = ("K1-X trigger read under F0-NOT-AT-FLOOR: FH's LOADED status rests on a failed floor; a person "
             "decides")
LATE_POS = ("earlier", "later")
LATE_DIFFER = "LATE STEPS DIFFER"
FINAL_CKPT = "a final-checkpoint verdict: a TRANSIENT label stands beside it (K1 notes)"
PHYSICS = "Physics' 1 bit/param"
CROWD = ("CROWD-OUT", "CROWD-OUT (TRAINED NAMES)")
BPB_METRICS = {"F(CHAT)": "CHAT", "F(PROSE)": "PROSE"}
K1_NOTES = os.path.join(K.HERE, "..", "K1_capacity", "notes.txt")
E3_RESULTS = os.path.join(K.ROOT, "experiments", "E3_seed_noise", "results.json")
E3_FIXED = re.compile(r"^\s*E3 results\.json sha256 ([0-9a-f]{64})\s*$", re.M)
QLOG = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (?:train (\S+)\.yaml|done (\S+) rc)")
HOLM_SRC = {"k1n_126_family": "K1 notes: Holm over the 12 family contrasts (K-EVAL-ID LIK)",
            "spec_479_all": "SPEC 10: Holm over every K1 contrast that ran (S_ID, S_ID-S, the K-EVAL-ID and K-EVAL-S "
                            "family contrasts; CE_C excluded)"}
TABLE = {("LOWER", "LOWER"): "CROWD-OUT", ("LOWER", "EQUAL"): "NAME-TRANSFER",
         ("LOWER", "HIGHER"): "INCONCLUSIVE", ("LOWER", "UNRESOLVED"): "NAME-TRANSFER",
         ("EQUAL", "LOWER"): "CROWD-OUT (TRAINED NAMES)", ("EQUAL", "EQUAL"): "NO-CROWD-OUT",
         ("EQUAL", "HIGHER"): "INCONCLUSIVE", ("EQUAL", "UNRESOLVED"): "INCONCLUSIVE",
         ("HIGHER", "LOWER"): "INCONCLUSIVE", ("HIGHER", "EQUAL"): "INCONCLUSIVE",
         ("HIGHER", "HIGHER"): "FACTS-HELP", ("HIGHER", "UNRESOLVED"): "INCONCLUSIVE",
         ("UNRESOLVED", "LOWER"): "CROWD-OUT (TRAINED NAMES)", ("UNRESOLVED", "EQUAL"): "INCONCLUSIVE",
         ("UNRESOLVED", "HIGHER"): "INCONCLUSIVE", ("UNRESOLVED", "UNRESOLVED"): "INCONCLUSIVE"}


def verdict(v: str, vs: str, floor_failed: bool, loaded_fh: bool) -> tuple[str, list]:
    """E19 (b) and (i): v, vs the labelled FH - F0 verdicts on S_ID and S_ID-S."""
    if floor_failed:
        return "INCONCLUSIVE", [FLOOR_WORD]
    if not loaded_fh:
        return "NOT-LOADED", ["NOT-LOADED: the S_ID contrasts are reported at the load reached"]
    return TABLE[(v, vs)], []


def k1x(word: str, dbar) -> bool:
    """E21: both CROWD-OUT words, or INCONCLUSIVE with dbar(FH - F0 on S_ID) <= -0.015."""
    return word in CROWD or (word == "INCONCLUSIVE" and dbar is not None and dbar <= K1X_DBAR)


def series(vals: dict, arm: str, key: str) -> dict:
    return {s: None if vals[arm][s] is None else vals[arm][s][key] for s in SEEDS}


def skill_kr(vals: dict, key: str, ce_key: str) -> dict:
    """KR on FH - F0 and FL - F0 (SD_ref pooled over both), CE-DISAGREE from the same contrasts on CE_C, whose dbar
    is printed and never read as a verdict. vals {arm: {seed: numbers or None (diverged)}}."""
    lik = A.kr({c: A.paired(series(vals, a, key), series(vals, "F0", key)) for c, a in CONTRASTS.items()}, DELTA_SID)
    ce = A.kr({c: A.paired(series(vals, a, ce_key), series(vals, "F0", ce_key), higher_better=False)
               for c, a in CONTRASTS.items()}, DELTA_SID)
    return {c: {**A.skill_label(lik[c], ce[c]), "ce_c": {"dbar": ce[c]["dbar"], "d": ce[c]["d"]}} for c in CONTRASTS}


def manip(vals: dict, thr: float, p_used: dict) -> dict:
    """Per seed: x_FH = (S_FH - S_F0) / P_FH on {low, mid}, x_FL = (S_FL - S_F0) / P_FL on {low} (E10), F0's
    BIO_acc < 0.01. A diverged FH or FL seed is not loaded; a diverged F0 seed leaves both not loaded (E12 (b3))."""
    per = {}
    for s in SEEDS:
        fh, fl, f0 = (vals[a][s] for a in ("FH", "FL", "F0"))
        r = {"labels": []}
        if f0 is None:
            r.update(F0_bio_acc=None, floor_pass=None, floor_FH=None, floor_FL=None, x_FH=None, x_FL=None,
                     loaded_FH=False, loaded_FL=False)
            r["labels"].append(f"F0 seed {s} DIVERGED: FH and FL read not loaded at this seed (E12 (b3))")
        else:
            fh_floor, fl_floor = f0["S_low"] + f0["S_mid"], f0["S_low"]
            r.update(F0_bio_acc=f0["bio_acc"], floor_pass=floor_ok(f0["bio_acc"]), floor_FH=fh_floor,
                     floor_FL=fl_floor)
            r["x_FH"] = None if fh is None else (fh["S_low"] + fh["S_mid"] - fh_floor) / p_used["FH"]
            r["x_FL"] = None if fl is None else (fl["S_low"] - fl_floor) / p_used["FL"]
            r["loaded_FH"] = r["x_FH"] is not None and r["x_FH"] >= thr
            r["loaded_FL"] = r["x_FL"] is not None and r["x_FL"] >= FL_THR
        for a, x, fl_ in (("FH", fh, r["floor_FH"]), ("FL", fl, r["floor_FL"])):
            if x is None:
                r["labels"].append(f"{a} seed {s} DIVERGED: not loaded (SPEC 10's worst value)")
                r[f"share_{a}"] = r[f"share_net_{a}"] = None
                continue
            sv = x["S_low"] + (x["S_mid"] if a == "FH" else 0.0)
            r[f"share_{a}"] = sv / NOMINAL[a]
            r[f"share_net_{a}"] = None if fl_ is None else (sv - fl_) / NOMINAL[a]
        per[str(s)] = r
    rows = [per[str(s)] for s in SEEDS]
    return {"seeds": per, "thr_FL": FL_THR, "P_used": p_used, "nominal": NOMINAL,
            "LOADED_FH": all(r["loaded_FH"] for r in rows),
            "LOADED_FL": all(r["loaded_FL"] for r in rows),
            "floor_failed": [s for s, r in zip(SEEDS, rows) if r["floor_pass"] is False]}


def late_pair(v: dict | None) -> list | None:
    """A run's two late checkpoints sorted by step, [(step, numbers), (step, numbers)]; None without a pair."""
    lt = (v or {}).get("late") or {}
    return sorted((int(st), x) for st, x in lt.items()) if len(lt) == 2 else None


def late_manip(vals: dict, thr: float, p_used: dict) -> dict:
    """R12 (E11: printed beside, deciding nothing): per seed and late position (each run's two late steps sorted,
    earlier and later), x_FH and x_FL against F0's floor of the same seed at the same position, on the final's P_used
    and thresholds, and loaded_if_read_here per arm. A position whose arm step differs from F0's carries LATE_DIFFER.
    None with the reason when F0's seed or the arm's run is diverged or has no late pair (a GAP run never gets here:
    k1 refuses it, R2)."""
    out = {}
    for s in SEEDS:
        f0 = vals["F0"][s]
        p0 = late_pair(f0)
        why0 = f"F0 seed {s} DIVERGED" if f0 is None else None if p0 else f"F0 seed {s} has no late pair"
        per = {}
        for i, pos in enumerate(LATE_POS):
            b = p0[i] if p0 else None
            r = {"steps": {"F0": b[0] if b else None}, "labels": [], "reason": {}, "loaded_if_read_here": {}}
            for a, keys, thr_a in (("FH", LOW_MID, thr), ("FL", ("low",), FL_THR)):
                pa = late_pair(vals[a][s])
                r["steps"][a] = pa[i][0] if pa else None
                why = why0 or (f"{a} seed {s} DIVERGED" if vals[a][s] is None else None if pa else
                               f"{a} seed {s} has no late pair")
                r[f"floor_{a}"] = sum(b[1][f"S_{h}"] for h in keys) if b else None
                if why:
                    r[f"x_{a}"] = r["loaded_if_read_here"][a] = None
                    r["reason"][a] = why
                    continue
                r[f"x_{a}"] = (sum(pa[i][1][f"S_{h}"] for h in keys) - r[f"floor_{a}"]) / p_used[a]
                r["loaded_if_read_here"][a] = r[f"x_{a}"] >= thr_a
                if pa[i][0] != b[0]:
                    r["labels"].append(f"{LATE_DIFFER} (arm {a} {pa[i][0]}, F0 {b[0]})")
            per[pos] = r
        out[str(s)] = per
    return out


def decide(vals: dict, k0: dict, p_used: dict) -> dict:
    """Steps 1 to 3, 5 and 6 of the reading on per-run numbers; R_cap and the label are the K0-cap line's."""
    t = thr_of(k0["R_cap"], k0["label"])
    m = {**manip(vals, t["thr"], p_used), **t, "R_cap": k0["R_cap"], "k0cap_label": k0["label"]}
    for s, per in late_manip(vals, t["thr"], p_used).items():
        m["seeds"][s]["late"] = per
    kr_id, kr_s = skill_kr(vals, "S_ID", "CE_ID"), skill_kr(vals, "S_ID_S", "CE_S")
    v, vs = kr_id["FH-F0"]["verdict"], kr_s["FH-F0"]["verdict"]
    word, why = verdict(v, vs, bool(m["floor_failed"]), m["LOADED_FH"])
    dbar = kr_id["FH-F0"]["dbar"]
    fam = {f: skill_kr(vals, f"LIK_{f}", f"CE_{f}") for f in FAMS}
    fam_s = {f: skill_kr(vals, f"LIK_S_{f}", f"CE_S_{f}") for f in FAMS}
    ps = {f"K-EVAL-ID {f} {c}": fam[f][c]["p"] for f in FAMS for c in CONTRASTS}
    ps_s = {f"K-EVAL-S {f} {c}": fam_s[f][c]["p"] for f in FAMS for c in CONTRASTS}
    prim = {f"{n} {c}": k[c]["p"] for n, k in (("S_ID", kr_id), ("S_ID_S", kr_s)) for c in CONTRASTS}
    every = {**prim, **ps, **ps_s}
    holm = {"k1n_126_family": {"source": HOLM_SRC["k1n_126_family"], "p": ps, "holds": A.holm(ps)}}
    holm["spec_479_all"] = {"source": HOLM_SRC["spec_479_all"], "p": every, "holds": A.holm(every)}
    labels = [f"K0-cap {k0['label']}", f"LOADED(FH) term: {t['term']}"] + why
    labels += [x for s in SEEDS for x in m["seeds"][str(s)]["labels"]]
    labels += [f"seed {s} {pos} late step: {x}" for s in SEEDS for pos in LATE_POS
               for x in m["seeds"][str(s)]["late"][pos]["labels"]]
    mono = None
    if word == "CROWD-OUT":
        dfl = kr_id["FL-F0"]["dbar"]
        mono = {"monotone": dbar <= dfl <= 0, "dbar_FH": dbar, "dbar_FL": dfl,
                "S_ID_S": {"dbar_FH": kr_s["FH-F0"]["dbar"], "dbar_FL": kr_s["FL-F0"]["dbar"]},
                "FL_loaded": m["LOADED_FL"]}
    f0, fh = vals["F0"][201], vals["FH"][201]
    ce = {n: {c: k[c]["ce_c"] for c in CONTRASTS} for n, k in (("S_ID", kr_id), ("S_ID_S", kr_s))}
    trig = k1x(word, dbar)
    note = None
    if trig and FLOOR_WORD in why:
        note = {"sentence": K1X_FLOOR, "FH_loaded": {str(s): m["seeds"][str(s)]["loaded_FH"] for s in SEEDS}}
    return {"manip": m, "kr": {"S_ID": kr_id, "S_ID_S": kr_s, "CE_C": ce, "family": fam, "family_S": fam_s},
            "verdict": word,
            "verdict_raw": {"S_ID": v, "S_ID_S": vs}, "labels": labels, "holm": holm,
            "k1x_trigger": trig, "k1x_floor_note": note,
            "gap_B": None if f0 is None or fh is None else f0["S_ID"] - fh["S_ID"], "monotone": mono}


def lang_cost(vals: dict, e3: dict) -> dict:
    """E22 (a): WORSE_bpb on F(CHAT) or F(PROSE), d_s = bpb_FH - bpb_F0 at the final checkpoint, sd_ref = u(df) x
    E3's SD_d_rel x the mean F0 bpb (SCREENS C4, C7), df E3's."""
    from e3analyze import ub
    out = {}
    for name, key in BPB_METRICS.items():
        n = e3[name]
        f0 = [vals["F0"][s]["bpb"][key] for s in SEEDS if vals["F0"][s] is not None]
        sd = ub(n["df"]) * n["SD_d_rel"] * (sum(f0) / len(f0))
        d = A.paired({s: None if vals["FH"][s] is None else vals["FH"][s]["bpb"][key] for s in SEEDS},
                     {s: None if vals["F0"][s] is None else vals["F0"][s]["bpb"][key] for s in SEEDS},
                     higher_better=False)
        out[name] = {**A.bpb_cost(d, sd, n["df"]), "d": d, "sd_ref": sd, "df": n["df"], "u": ub(n["df"]),
                     "SD_d_rel": n["SD_d_rel"]}
    return out


def k1_check(data_root: str, man: dict) -> dict:
    """check.json, refused unless written by this checkout's check code (R10) on the manifest's eval files."""
    import check_k as CK
    with open(os.path.join(data_root, "check.json")) as f:
        c = json.load(f)
    mine = {x: K.sha256_file(os.path.join(K.HERE, x)) for x in CK.CHECK_CODE}
    if c.get("code_sha256") != mine:
        raise ValueError("check.json was written by other gate code than this checkout's (code_sha256): no OOD column "
                         "or ceiling is printed beside it (R10)")
    if c.get("evals_sha256") != {f"{n}.jsonl": s["sha256"] for n, s in man.items()}:
        raise ValueError("check.json's eval files (evals_sha256) are not the manifest's: its ceilings would be of "
                         "other files")
    return c


def e3_noise() -> tuple[dict, str]:
    with open(K1_NOTES) as f:
        rec = E3_FIXED.findall(f.read())
    if len(rec) != 1:
        raise ValueError(f"K1 notes' FIXED log records {len(rec)} lines 'E3 results.json sha256 <hex>', not 1")
    sha = K.sha256_file(E3_RESULTS)
    if sha != rec[0]:
        raise ValueError(f"E3's results.json sha256 {sha} is not the one the FIXED log records ({rec[0]})")
    with open(E3_RESULTS) as f:
        return json.load(f)["noise_5M_250M"], sha


def scan(path: str, want: dict, data_root: str, where: str, keep=()) -> dict:
    """One streamed pass: rows per item file against want {file: n}, one weights_sha256, the item shas (item_shas'
    refusals), FB-PROBE rows cut to FB_KEYS, rows of the files in keep whole (the small sets)."""
    cnt, wts, fb, kept = Counter(), set(), [], []

    def tap(rows):
        for o in rows:
            wts.add(o.get("weights_sha256"))
            f = F.set_file(o.get("set") or "")
            cnt[f] += 1
            if o.get("set") == FB:
                fb.append({k: o.get(k) for k in FB_KEYS})
            elif f in keep:
                kept.append(o)
            yield o
    shas = F.item_shas(tap(F.read_rows(path)), data_root, where)
    if dict(cnt) != want:
        raise ValueError(f"{where}: rows per item file {dict(sorted(cnt.items(), key=str))}, not the manifest's "
                         f"{dict(sorted(want.items()))}")
    if None in wts or len(wts) != 1:
        raise ValueError(f"{where}: rows of one checkpoint carry {len(wts)} weights_sha256 values")
    return {"shas": shas, "weights": wts.pop(), "fb": fb, "kept": kept}


def fb_side(fb: list, names_path: str, idx: dict, world, where: str, wsha: str, fbsha: str) -> dict:
    """FB-PROBE at one checkpoint: expressed and latent bits on {low, mid}, the name term, BIO_acc, QA_acc train and
    held, per stratum accuracies, and each key's BIO recall (both orders right: "known", E23)."""
    names = K.read_jsonl(names_path)
    if len(names) != FB_NAMES:
        raise ValueError(f"{where}: {len(names)} name rows in {os.path.basename(names_path)}, not {FB_NAMES}")
    if {o.get("set") for o in names} != {FB} or {o.get("item_sha256") for o in names} != {fbsha}:
        raise ValueError(f"{where}: name rows and value rows were scored on different item files")
    if {o.get("weights_sha256") for o in names} != {wsha}:
        raise ValueError(f"{where}: rows of one checkpoint carry 2 weights_sha256 values (names)")
    j = list(F.ijoin(fb, idx, where))
    bio = [o for o in j if o["fam"] == "bio"]
    if len(bio) != FB_BIO:
        raise ValueError(f"{where}: {len(bio)} FB-PROBE BIO rows, not {FB_BIO}")
    vb, lb = F.value_bits(bio, LOW_MID, "ce_full", run=where), F.value_bits(bio, LOW_MID, "ce_v", run=where)
    nb = F.name_bits(names, LOW_MID, run=where)
    right = {}
    for o in bio:
        right.setdefault((int(o["ent"]), int(o["attr"])), []).append(int(o["greedy"]) == int(o["gold"]))
    acc = F.accuracies(j, world)
    per = {h: F.accuracies((o for o in j if o["block"] in F.SAMPLE[h][1]), world) for h in LOW_MID}
    out = {"bio_acc": acc["bio_acc"], "n_bio": acc["n_bio"], "qa_train": acc["qa_train_acc"],
           "qa_held": acc["qa_held_acc"], "gen_bio": acc["bio_gen"], "acc": acc, "acc_strata": per,
           "known": {k: len(v) == 2 and all(v) for k, v in right.items()}, "pooled": vb["pooled"]}
    for h in LOW_MID:
        out[f"S_{h}"], out[f"latent_{h}"] = vb["strata"][h]["bits"], lb["strata"][h]["bits"]
        out[f"names_{h}"] = nb["strata"][h]["bits"]
    return out



def conflict_rates(rows: list, known: dict, world, where: str) -> dict:
    """E23: picks by greedy over the vocabulary: follow (the stated value, gold), memory (the key's FB value),
    other; split known / unknown by the arm's own BIO recall of the key (both orders right); CONSISTENT accuracy."""
    g = {k: Counter() for k in ("all", "known", "unknown")}
    cons = [0, 0]
    for o in rows:
        key = (int(o["ent"]), int(o["attr"]))
        if o["fam"] == "consistent":
            cons[0] += 1
            cons[1] += int(o["greedy"]) == int(o["gold"])
            continue
        if key not in known:
            raise ValueError(f"{where}: CONFLICT key {key} has no FB-PROBE BIO rows")
        p = int(o["greedy"])
        c = "follow" if p == int(o["gold"]) else "memory" if p == int(world.values[key]) else "other"
        for part in ("all", "known" if known[key] else "unknown"):
            g[part][c] += 1
            g[part]["n"] += 1
    out = {part: {"n": c["n"], **{k: c[k] / c["n"] if c["n"] else None for k in ("follow", "memory", "other")}}
           for part, c in g.items()}
    out["consistent"] = {"n": cons[0], "acc": cons[1] / cons[0] if cons[0] else None}
    return out


def half_step(curve: list):
    fin = A.course(curve)["final"]
    return next((s for s, v in sorted(curve) if v >= fin / 2), None)


def bpb_final(path: str, where: str) -> dict:
    out = {}
    for r in K.read_jsonl(path):
        if str(r.get("ckpt", "")).startswith("final") and r.get("split") == "all" and r.get("set") in ("CHAT", "PROSE"):
            if r["set"] in out:
                raise ValueError(f"{where}: bpb.jsonl holds two final {r['set']} lines")
            out[r["set"]] = float(r["bpb"])
    if set(out) != {"CHAT", "PROSE"}:
        raise ValueError(f"{where}: bpb.jsonl has no final CHAT and PROSE lines")
    return out


def queue_hours(runs_dir: str) -> dict:
    """Measured hours per K1 run from the queue log: its first `train` line to its `done` line (SPEC 13)."""
    p = os.path.join(runs_dir, "queue_k.txt")
    t0, out = {}, {}
    if not os.path.exists(p):
        return {"source": None, "runs": {}}
    with open(p, errors="replace") as f:
        for line in f:
            m = QLOG.match(line)
            if not m:
                continue
            ts = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
            if m.group(2) in K1_RUNS:
                t0.setdefault(m.group(2), [ts, 0])[1] += 1
            elif m.group(3) in t0:
                out[m.group(3)] = {"hours": (ts - t0[m.group(3)][0]) / 3600, "train_lines": t0[m.group(3)][1]}
    return {"source": "queue_k.txt", "runs": out, "spec13_estimate": SPEC13_T}


def split_reports(path: str, krows: list, items: list, lex, wsha: str, shas: dict, where: str) -> dict:
    """WP9's readers on one run's final K-EVAL-ID, K-EVAL-S and K-EVAL-OOD rows (frames, a_splits) and on its
    k_splits.jsonl (split_join, wrong_picks, p_by_distance, earlier). A reader's refusal is re-raised naming the
    run."""
    out = {"frames": named(where, A.frames, krows, items, lex), "a_splits": named(where, A.a_splits, krows, items, lex)}
    rows = K.read_jsonl(path)
    if {o.get("weights_sha256") for o in rows} != {wsha}:
        raise ValueError(f"{where}: k_splits.jsonl was not scored on the final checkpoint's weights")
    foreign = sorted({str(o.get("set")) for o in rows if o.get("item_sha256") != shas.get(o.get("set"))})
    if foreign:
        raise ValueError(f"{where}: split rows of {', '.join(foreign)} were scored on another item file than "
                         "k_eval.jsonl's")
    out.update(join=named(where, A.split_join, rows, krows, items),
               wrong_picks=named(where, A.wrong_picks, rows, items, lex, krows),
               p_by_distance=named(where, A.p_by_distance, rows, items), earlier=named(where, A.earlier, rows))
    return out


def drawn_ents(arm: str, ents) -> list:
    """The FB-PROBE entities inside the arm's trained strata (FL: low; FH: low and mid), whose draws E29 counts."""
    return sorted(e for e in ents if e < F.STRATA[F.ARM_STRATA[arm][-1]][1])


def probe_report(path: str, end: int) -> dict:
    """K1 notes EXTRA REPORTS 5 from one run's k_probe.jsonl: the curves of skill (K-PROBE LIK) and fact recall
    (BIO_acc) by step, the first step at which each curve reaches half its final value (the mean of the last 5;
    the sentence's S is read as the skill curve, the fact-recall curve's step printed beside it, R15), the last 5
    BIO_acc readings with their mean and how many lie past the FB region's end step."""
    skill_c, fact_c = A.probe_curve(path, "skill_lik"), A.probe_curve(path, "fact_acc")
    last5 = sorted(fact_c)[-5:]
    return {"skill": skill_c, "fact": fact_c, "half_final_step": {"skill_lik": half_step(skill_c),
                                                                  "fact_bio_acc": half_step(fact_c)},
            "course": A.course(skill_c),
            "bio_last5": last5, "bio_final": sum(v for _, v in last5) / len(last5),
            "bio_last5_past_region": sum(s > end for s, _ in last5)}


def read_k1_run(run_dir: str, name: str, ctx: dict) -> dict:
    """One SCORED K1 run's numbers: the final checkpoint's sets (counts the manifest's n), FB at the late
    checkpoints, steps past the FB region, drawn exposures, the K-PROBE curves, bpb."""
    arm, seed = K1_RUNS[name]
    dr, man, world = ctx["data"], ctx["man"], ctx["world"]
    where = f"{name}/k_eval.jsonl"
    fin = scan(os.path.join(run_dir, "k_eval.jsonl"), {f: man[f]["n"] for f in K1_FILES}, dr, where,
               SKILL_FILES + ("conflict",))
    side = fb_side(fin.pop("fb"), os.path.join(run_dir, "k_names.jsonl"), ctx["idx"], world, where, fin["weights"],
                   fin["shas"][FB])
    skill = [o for o in fin["kept"] if F.set_file(o["set"]) in SKILL_FILES]
    sm = A.summary(skill, ctx["items"])
    ood_sha = {v for s, v in fin["shas"].items() if s.startswith("OOD-")}
    ood = A.ood_beside(sm, ctx["check"], ood_sha.pop() if len(ood_sha) == 1 else None)
    late = F.late_steps(run_dir)
    end = F.region_end_step(os.path.join(run_dir, "log.jsonl"), F.region_tokens(dr, arm)["fact_bio"], "fact_bio")
    past = F.past_region(late["steps"], end)
    lt = {}
    for s in late["steps"]:
        tag = f"_ckpt_{s:08d}"
        w = f"{name}/k_eval{tag}.jsonl"
        sc = scan(os.path.join(run_dir, f"k_eval{tag}.jsonl"), {"fb_probe": man["fb_probe"]["n"]}, dr, w)
        if sc["shas"] != {FB: fin["shas"][FB]}:
            raise ValueError(f"{w}: scored on another FB-PROBE item file than the final's")
        d = fb_side(sc.pop("fb"), os.path.join(run_dir, f"k_names{tag}.jsonl"), ctx["idx"], world, w, sc["weights"],
                    fin["shas"][FB])
        key = str(s)
        lt[key] = {k: d[k] for k in ("S_low", "S_mid", "latent_low", "latent_mid", "names_low", "names_mid",
                                        "bio_acc", "qa_train", "qa_held")}
        lt[key].update(steps_past_region=past[s], weights_sha256=sc["weights"], known=d["known"])
        if arm == "F0":
            lt[key]["floor_pass_if_read_here"] = floor_ok(d["bio_acc"])
    conf_rows = [o for o in fin["kept"] if o["set"] == "CONFLICT"]
    early = str(min(late["steps"]))
    conf = {"final": conflict_rates(conf_rows, side["known"], world, where),
            "late": conflict_rates(conf_rows, lt[early]["known"], world, where), "late_step": int(early)}
    for v in lt.values():
        v.pop("known")
    drawn = None
    if arm != "F0":
        drawn = F.drawn_exposures(run_dir, dr, arm, drawn_ents(arm, ctx["ents"]), world)
        drawn["n_deviations"] = len(drawn["deviations"])
    allr = sm["sets"]
    splits = split_reports(os.path.join(run_dir, "k_splits.jsonl"), skill, ctx["items"], ctx["lex"], fin["weights"],
                           fin["shas"], name)
    out = {"arm": arm, "seed": seed, "weights_sha256": fin["weights"], "item_sha256": fin["shas"],
           "S_ID": sm["S_ID"], "S_ID_S": sm["S_ID_S"], "CE_ID": allr["K-EVAL-ID"]["all"]["ce_c"],
           "CE_S": allr["K-EVAL-S"]["all"]["ce_c"], "GEN_ID": allr["K-EVAL-ID"]["all"]["gen"],
           "GEN_S": allr["K-EVAL-S"]["all"]["gen"], "summary": {s: e for s, e in allr.items()
                                                                  if s in SKILL_SETS}, "ood": ood,
           "late": lt, "late_label": late["label"], "late_labels": late["labels"], "fb_region_end_step": end,
           "final_steps_past_region": past.get(F.FINAL_STEP), "tail_fact_share": ctx["tail"][arm],
           "drawn": drawn, "conflict": conf, "bpb": bpb_final(os.path.join(run_dir, "bpb.jsonl"), name),
           "k_probe": named(name, probe_report, os.path.join(run_dir, "k_probe.jsonl"), end),
           "splits": splits}
    out.update({k: v for k, v in side.items() if k != "known"})
    for f in FAMS:
        for pre, s in (("", "K-EVAL-ID"), ("S_", "K-EVAL-S")):
            e = allr[s]["family"].get(f, {})
            out[f"LIK_{pre}{f}"], out[f"CE_{pre}{f}"], out[f"GEN_{pre}{f}"] = e.get("lik"), e.get("ce_c"), e.get("gen")
    return out



def k1_files(runs_dir: str, data_root: str, root: str, states: dict, paths: dict, cfgs: dict) -> dict:
    files = {}
    for name, st in states.items():
        d = os.path.join(runs_dir, name)
        files.update({f"config/{name}.yaml": paths[name], f"run/{name}/k_start.jsonl": os.path.join(d, "k_start.jsonl"),
                      f"run/{name}/{st}": os.path.join(d, st)})
        if st == "SCORED":
            tags = [""] + [f"_ckpt_{s:08d}" for s in F.late_steps(d)["steps"]]
            for b in [f"{x}{t}" for t in tags for x in ("k_eval", "k_names")] + ["log", "k_probe", "bpb"]:
                files[f"run/{name}/{b}.jsonl"] = os.path.join(d, b + ".jsonl")
            files[f"run/{name}/k_splits.jsonl"] = os.path.join(d, "k_splits.jsonl")
    for f in (["evals/manifest.json", "check.json"] + [f"evals/{x}.jsonl" for x in K1_FILES]
              + [f"{a}/fact_bio/manifest.json" for a in K1_ARMS]):
        files[f"data/{f}"] = os.path.join(data_root, f)
    for arm in ("FL", "FH"):
        for p in source_files(cfgs[arm], root):
            files["root/" + os.path.relpath(p, root)] = p
    files["e3/results.json"] = E3_RESULTS
    return files


def k1_reports(vals: dict, k0: dict, hist: dict, p_used: dict) -> dict:
    """Step 7's reports (no rule): fact side per arm and seed, FH against K0-cap per entity and in bits/param on
    {low, mid} with the totals (and K0-cap's R_cap) beside, at the final and each late checkpoint (E28), CONFLICT,
    bpb, the K-PROBE curves (EXTRA REPORTS 5), late FB rows, drawn exposures."""
    fact, dil, conf, bpb, probe, late = {}, {}, {}, {}, {}, {}
    nh = {h: F.STRATA[h][1] - F.STRATA[h][0] for h in LOW_MID}
    for arm in K1_ARMS:
        for s in SEEDS:
            v, key = vals[arm][s], f"{arm} {s}"
            if v is None:
                fact[key] = {"diverged": True}
                continue
            fact[key] = {k: v[k] for k in ("S_low", "S_mid", "latent_low", "latent_mid", "names_low", "names_mid",
                                           "pooled", "bio_acc", "qa_train", "qa_held", "gen_bio", "acc_strata",
                                           "weights_sha256", "drawn")}
            fact[key]["histogram_bits"] = hist[arm]
            conf[key] = v["conflict"]
            bpb[key] = v["bpb"]
            probe[key] = {k: v["k_probe"][k] for k in ("half_final_step", "course", "bio_last5", "bio_final",
                                                       "bio_last5_past_region")}
            probe[key]["skill_curve"] = [[st, x] for st, x in sorted(v["k_probe"]["skill"])]
            probe[key]["fact_curve"] = [[st, x] for st, x in sorted(v["k_probe"]["fact"])]
            late[key] = {k: v[k] for k in ("late", "late_label", "late_labels", "fb_region_end_step",
                                           "final_steps_past_region", "tail_fact_share")}
            if arm == "FH":
                tot = {"final": tot_of(v["S_low"] + v["S_mid"], p_used["FH"])}
                tot.update({st: tot_of(x["S_low"] + x["S_mid"], p_used["FH"]) for st, x in v["late"].items()})
                dil[str(s)] = {"final": {h: v[f"S_{h}"] / nh[h] for h in LOW_MID},
                               "late": {st: {h: x[f"S_{h}"] / nh[h] for h in LOW_MID} for st, x in v["late"].items()},
                               "totals": tot, "tail_fact_share": v["tail_fact_share"]}
    k0s = k0["strata"]
    k0l = {st: x for st, x in (k0.get("late") or {}).items() if "strata" in x}
    tot = {"final": {**tot_of(sum(k0s[h]["value_bits"] for h in LOW_MID), k0["P_used"]), "R_cap": k0["R_cap"]}}
    tot.update({st: {**tot_of(sum(x["strata"][h]["value_bits"] for h in LOW_MID), k0["P_used"]),
                     "R_cap": x.get("R_cap")} for st, x in k0l.items()})
    dil["K0-cap"] = {"final": {h: k0s[h]["value_bits"] / k0s[h]["N"] for h in LOW_MID},
                     "late": {st: {h: x["strata"][h]["value_bits"] / nh[h] for h in LOW_MID} for st, x in k0l.items()},
                     "totals": tot, "tail_fact_share": k0.get("tail_fact_share")}
    return {"fact": fact, "dilution": dil, "conflict": conf, "bpb": bpb, "k_probe": probe, "late": late}


def tot_of(bits: float, p_used: int) -> dict:
    return {"bits_low_mid": bits, "bits_per_param_low_mid": bits / p_used}


def k1(runs_dir: str, data_root: str, readings: str, out_dir: str) -> tuple[dict, bool]:
    """-> (the K1 line on file, appended now); results.json and tables.txt written to out_dir from it."""
    import pools as P
    import world as Wd
    k0 = dict(k0cap_line(readings))
    states, paths, cfgs = {}, {}, {}
    for name, (arm, seed) in K1_RUNS.items():
        d = os.path.join(runs_dir, name)
        if not os.path.isdir(d):
            raise ValueError(f"{name}: missing from {runs_dir}: k1 reads all nine runs")
        states[name] = run_state(d)
        if states[name] == "SCORED" and not os.path.isfile(os.path.join(d, "k_splits.jsonl")):
            raise ValueError(f"{name}: SCORED without k_splits.jsonl: every K1 final is scored with its split rows "
                             "(E26 (a)), so this run was scored by other code; score it again from its checkpoint "
                             "(R16)")
    for name, (arm, seed) in K1_RUNS.items():
        paths[name], cfg = run_config(os.path.join(runs_dir, name), name, seed)
        cfgs.setdefault(arm, cfg)
    root = planck_root(data_root)
    with open(os.path.join(data_root, "evals", "manifest.json")) as f:
        man = json.load(f)["sets"]
    check = k1_check(data_root, man)
    e3, e3sha = e3_noise()
    inputs, shas = digest(k1_files(runs_dir, data_root, root, states, paths, cfgs))
    shas["readings/K0-cap"] = K.sha256_bytes(json.dumps(k0, sort_keys=True).encode())
    inputs = hashlib.sha256(json.dumps(sorted(shas.items())).encode()).hexdigest()
    had = on_file(readings, "K1", K1_SET, inputs)
    if had:
        write_out(had, out_dir)
        return had, False
    for x in K1_FILES:
        if shas[f"data/evals/{x}.jsonl"] != man[x]["sha256"]:
            raise ValueError(f"evals/{x}.jsonl is not the manifest's file")
    world = Wd.make_world(P.get())
    items, ents = [], set()
    for x in SKILL_FILES:
        items += K.read_jsonl(os.path.join(data_root, "evals", x + ".jsonl"))
    ctx = {"data": data_root, "man": man, "world": world, "items": items, "check": check, "lex": P.Lex(P.get()),
           "idx": index_of(data_root, ("fb_probe",), ents), "ents": ents,
           "tail": {a: F.tail_share(cfgs[a]) for a in K1_ARMS}}
    vals = {a: {} for a in K1_ARMS}
    for name, (arm, seed) in K1_RUNS.items():
        vals[arm][seed] = None if states[name] == "DIVERGED" else read_k1_run(os.path.join(runs_dir, name), name, ctx)
    shas_seen = {json.dumps(v["item_sha256"], sort_keys=True) for a in vals.values() for v in a.values() if v}
    if len(shas_seen) > 1:
        raise ValueError("the K1 runs were scored on different item files")
    p_used, rows = {}, {}
    for a in ("FH", "FL"):
        rt = F.rows_touched(cfgs[a], root)
        p_used[a], rows[a] = rt["P_used"], rt["rows"]
    rec = {"reading": "K1", "run": K1_SET, "seeds": list(SEEDS), "g": KC.final_pick(), "inputs": inputs,
           "input_files": shas,
           "k0cap_inputs": k0.get("inputs"), "k0cap_time": k0.get("time"), "e3_sha256": e3sha,
           "states": states, "rows_touched": rows}
    rec.update(decide(vals, k0, p_used))
    cost = lang_cost(vals, e3)
    rec["labels"] += [f"GENERAL-LANGUAGE COST ({n})" for n, c in cost.items() if c["worse"]]
    tr = {}
    for a in K1_ARMS:
        cur = {s: vals[a][s]["k_probe"]["skill"] for s in SEEDS if vals[a][s] is not None}
        tr[a] = A.transient(cur) if len(cur) >= 2 else {"transient": False, "labels": ["fewer than 2 seeds"]}
        tr[a].pop("per_seed", None)
        if tr[a]["transient"]:
            rec["labels"].append(f"TRANSIENT({a})")
    rec["transient"] = tr
    rec["verdict_note"] = FINAL_CKPT if any(t["transient"] for t in tr.values()) else None
    for name, (arm, seed) in K1_RUNS.items():
        v = vals[arm][seed]
        if v is None:
            continue
        if v["drawn"] and v["drawn"]["deviations"]:
            rec["labels"].append(f"{DEVIATION}: {name}, {v['drawn']['n_deviations']} sampled entities drawn fewer than "
                                 "E times")
        rec["labels"] += [f"{name}: {x}" for x in v["late_labels"]]
    hist = {a: F.histogram_bits(world, a) if a != "F0" else None for a in K1_ARMS}
    rec["fact"] = k1_reports(vals, k0, hist, p_used)
    rec["conflict"] = rec["fact"].pop("conflict")
    rec["bpb"] = {"runs": rec["fact"].pop("bpb"), "cost": cost}
    rec["ceilings"] = family_reports(vals, check)
    rec["ood"] = {f"{a} {s}": vals[a][s]["ood"] for a in K1_ARMS for s in SEEDS if vals[a][s] is not None}
    rec["hours"] = queue_hours(runs_dir)
    rec["splits"] = {n: vals[a][s]["splits"] for n, (a, s) in K1_RUNS.items() if vals[a][s] is not None}
    row = A.append_reading(readings, rec)
    write_out(row, out_dir)
    return row, True


def family_reports(vals: dict, check: dict) -> dict:
    """Each family's LIK beside its check.json ceiling and source and its chance, GEN beside LIK; F-TURNK and F's
    marks beside F, F per reference kind; B cube, small and groups; both files."""
    out = {}
    for x, s in (("k_eval_id", "K-EVAL-ID"), ("k_eval_s", "K-EVAL-S")):
        tab = {}
        for f in FAMS:
            c = check.get("ceilings", {}).get(f, {}).get(x, {})
            e = {"ceiling": c.get("value"), "ceiling_from": c.get("from"), "runs": {}}
            for a in K1_ARMS:
                for sd in SEEDS:
                    v = vals[a][sd]
                    if v is None:
                        continue
                    fe = v["summary"][s]["family"].get(f, {})
                    e["runs"][f"{a} {sd}"] = {k: fe.get(k) for k in ("lik", "gen", "ce_c", "chance", "n")}
                    if f == "F":
                        e["runs"][f"{a} {sd}"]["by_kref"] = v["summary"][s].get("F_by_kref")
                    if f == "B":
                        e["runs"][f"{a} {sd}"].update({k: v["summary"][s].get(k) for k in ("B_cube", "B_small",
                                                                                            "B_groups")})
            if f == "F":
                e["F-TURNK"] = check.get("sets", {}).get(x, {}).get("oracles", {}).get("F", {}).get("F-TURNK")
                e["marks"] = F_MARKS
            tab[f] = e
        out[s] = tab
    return out


def write_out(row: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rt = json.loads(json.dumps(row, sort_keys=True, default=str))
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        f.write(json.dumps(rt, sort_keys=True, indent=1) + "\n")
    with open(os.path.join(out_dir, "tables.txt"), "w") as f:
        f.write(render(rt))


def _f(x, n=4) -> str:
    return "None" if x is None else f"{x:.{n}f}" if isinstance(x, float) else str(x)


def load_lines(m: dict) -> list:
    """The load per seed in bits/param and as a share of R_cap; beside Physics' wording only under the absolute
    term (K1 notes: never under the relative term; an UNDER-LOADS K0-cap never takes the absolute term)."""
    out = []
    for s in SEEDS:
        x = m["seeds"][str(s)]["x_FH"]
        if x is None:
            out.append(f"  seed {s}: FH not read (diverged)")
            continue
        line = f"  seed {s}: FH (S - floor) / P = {x:.4f} bits/param, {x / m['R_cap']:.3f} of R_cap"
        if m["term"] == TERMS[0]:
            line += f"; against {PHYSICS}: {x:.4f}"
        out.append(line)
    return out


def late_lines(m: dict) -> list:
    """R12's late manipulation lines, per seed and late position, beside the final's (deciding nothing, E11)."""
    out = []
    for s in SEEDS:
        for pos, r in m["seeds"][str(s)]["late"].items():
            st, ld = r["steps"], r["loaded_if_read_here"]
            line = (f"  seed {s} late {pos} (deciding nothing, E11): steps FH {st['FH']} FL {st['FL']} F0 {st['F0']}; "
                    + "; ".join(f"x_{a} {_f(r['x_' + a])} (F0 floor {_f(r['floor_' + a], 0)}) loaded_if_read_here "
                                f"{ld[a]}" + (f" ({r['reason'][a]})" if a in r["reason"] else "")
                                for a in ("FH", "FL")))
            out.append(line + "".join(f"; {x}" for x in r["labels"]))
    return out


def split_lines(splits: dict) -> list:
    """tables.txt's lines for WP9's split reports, one block per run."""
    L = []
    for run, v in sorted(splits.items()):
        j = v["join"]
        L.append(f"splits {run}: {j['n_items']} items, {j['n_split_rows']} question rows; "
                 f"{j['n_final_greedy_differs']} final split rows differ from k_eval.jsonl in greedy, "
                 f"{j['n_final_wrong_differs']} in wrongness (reported, refuses nothing: R4)")
        for part, sets in v["wrong_picks"].items():
            for s, fams in sets.items():
                for f, c in fams.items():
                    L.append(f"wrong picks {run} {part} {s} {f}: n {c['n']} wrong {c['wrong']} (" + ", ".join(
                        f"{k} {c[k]}" for k in A.WRONG) + f"; tied {c['tied']})")
        for s, fams in v["frames"].items():
            for f, c in fams.items():
                L.append(f"frames {run} {s} {f}: " + ", ".join(
                    f"{k} LIK {_f(c[k]['lik'])} GEN {_f(c[k]['gen'])} (n {c[k]['n']})" for k in ("matched", "crossed")))
        for s, c in v["a_splits"].items():
            L.append(f"A splits {run} {s}: " + "; ".join(f"{sp} " + ", ".join(
                f"{k} LIK {_f(x['lik'])} (n {x['n']})" for k, x in d.items()) for sp, d in c.items()))
        for s, d in v["p_by_distance"].items():
            L.append(f"P marker by answer turn {run} {s}: " + ", ".join(
                f"turn {t} {_f(x['marker'])} (n {x['n']}, final {x['n_final']})" for t, x in d.items()))
        for s, fams in v["earlier"].items():
            L.append(f"earlier questions {run} {s}: " + ", ".join(
                f"{f} LIK {_f(c['lik'])} CE_C {_f(c['ce_c'])} (n {c['n']})" for f, c in fams.items()))
    return L


def render(rec: dict) -> str:
    m, kr = rec["manip"], rec["kr"]
    L = [f"K1 reading (k1read.py k1), seeds {rec['seeds']}, g {rec['g']}, inputs {rec['inputs']}",
         f"VERDICT {rec['verdict']}" + (f" ({rec['verdict_note']})" if rec.get("verdict_note") else ""),
         "labels: " + "; ".join(rec["labels"]),
         f"K0-cap {m['k0cap_label']} R_cap {_f(m['R_cap'])}; LOADED(FH) thr {_f(m['thr'])} ({m['term']}; "
         f"min(0.50, 0.6 x R_cap) = {_f(m['thr_min_formula'])}); LOADED(FL) thr {_f(m['thr_FL'], 2)}",
         f"LOADED(FH) {m['LOADED_FH']}, LOADED(FL) {m['LOADED_FL']}, F0 floor failed at seeds {m['floor_failed']}"]
    L += load_lines(m)
    for s in SEEDS:
        r = m["seeds"][str(s)]
        L.append(f"  seed {s}: x_FL {_f(r['x_FL'])}, F0 BIO_acc {_f(r['F0_bio_acc'])}, share of nominal FH "
                 f"{_f(r.get('share_FH'))} (net {_f(r.get('share_net_FH'))}), FL {_f(r.get('share_FL'))} "
                 f"(net {_f(r.get('share_net_FL'))})")
    L += late_lines(m)
    for name, block in (("S_ID", kr["S_ID"]), ("S_ID-S", kr["S_ID_S"])):
        for c, k in block.items():
            L.append(f"KR {name} {c}: dbar {_f(k['dbar'])} thr {_f(k['thr'])} sd_ref {_f(k['sd_ref'])} df {k['df']} "
                     f"{k['verdict']} {' '.join(k['labels'])}; CE_C dbar {_f(k['ce_c']['dbar'])}")
    if rec.get("monotone"):
        mo = rec["monotone"]
        L.append(f"CROWD-OUT monotone {mo['monotone']} (dbar FH {_f(mo['dbar_FH'])}, FL {_f(mo['dbar_FL'])}; FL "
                 f"LOADED {mo['FL_loaded']})")
    L.append(f"K1-X trigger {rec['k1x_trigger']}, gap(B) {_f(rec['gap_B'])}")
    if rec.get("k1x_floor_note"):
        n = rec["k1x_floor_note"]
        L.append(f"  {n['sentence']}; FH LOADED per seed: " + ", ".join(f"{s} {v}" for s, v in n["FH_loaded"].items()))
    for fk, name in (("family", "K-EVAL-ID"), ("family_S", "K-EVAL-S")):
        for f in FAMS:
            for c, k in kr[fk][f].items():
                L.append(f"family {name} {f} {c}: dbar {_f(k['dbar'])} thr {_f(k['thr'])} df {k['df']} "
                         f"{k['verdict']} {' '.join(k['labels'])} p {_f(k['p'])}")
    for key, h in rec["holm"].items():
        L.append(f"Holm {key} ({h['source']}): " + ", ".join(f"{n} {v}" for n, v in sorted(h["holds"].items())))
    for s, fr in rec["ceilings"].items():
        for f, e in fr.items():
            liks = ", ".join(f"{r} {_f(v['lik'])} (GEN {_f(v['gen'])})" for r, v in e["runs"].items())
            extra = f"; F-TURNK {_f(e['F-TURNK'])}, marks {e['marks']}" if f == "F" else ""
            L.append(f"{s} {f} ceiling {_f(e['ceiling'])} from {e['ceiling_from']}{extra}: {liks}")
    for name, c in rec["bpb"]["cost"].items():
        L.append(f"bpb {name}: dbar {_f(c.get('dbar'))} thr {_f(c.get('thr'))} sd_ref {_f(c['sd_ref'])} df {c['df']} "
                 f"worse {c['worse']}")
    for arm, t in rec["transient"].items():
        L.append(f"TRANSIENT({arm}) {t['transient']}")
    for key, v in rec["fact"]["fact"].items():
        if v.get("diverged"):
            L.append(f"fact {key}: DIVERGED")
            continue
        L.append(f"fact {key}: S low {_f(v['S_low'], 0)} mid {_f(v['S_mid'], 0)} latent low {_f(v['latent_low'], 0)} "
                 f"mid {_f(v['latent_mid'], 0)} names low {_f(v['names_low'], 0)} mid {_f(v['names_mid'], 0)} "
                 f"BIO_acc {_f(v['bio_acc'])} QA train {_f(v['qa_train'])} held {_f(v['qa_held'])}; pooled "
                 f"{_f(v['pooled'], 0)}; histogram rule {_f((v['histogram_bits'] or {}).get('total'), 0)}")
    for key, v in rec["fact"]["late"].items():
        L.append(f"late {key}: " + ", ".join(f"step {st} S {_f(x['S_low'] + x['S_mid'], 0)} BIO_acc "
                                               f"{_f(x['bio_acc'])} past region {x['steps_past_region']}"
                                               + (f" floor pass {x['floor_pass_if_read_here']}"
                                                  if "floor_pass_if_read_here" in x else "")
                                               for st, x in v["late"].items())
                 + f"; final past region {v['final_steps_past_region']}; tail FACT share {v['tail_fact_share']}; "
                   f"{v['late_label'] or 'on grid'}")
    for key, v in rec["fact"]["dilution"].items():
        L.append(f"bits per entity {key}: final {v['final']}, late {v['late']}, tail FACT share {v['tail_fact_share']}")
        L.append(f"bits on low and mid {key}: " + ", ".join(
            f"{st} {_f(t['bits_low_mid'], 0)} bits, {_f(t['bits_per_param_low_mid'])} bits/param"
            + (f" (R_cap {_f(t['R_cap'])})" if "R_cap" in t else "")
            for st, t in sorted(v["totals"].items(), key=lambda kv: (kv[0] != "final", kv[0]))))
    for key, v in rec["conflict"].items():
        L.append(f"CONFLICT {key}: final {v['final']}, late step {v['late_step']} {v['late']}")
    for key, v in rec["fact"]["k_probe"].items():
        h = v["half_final_step"]
        L.append(f"K-PROBE {key}: half-final step skill LIK {h['skill_lik']}, fact BIO_acc {h['fact_bio_acc']}; "
                 f"course {v['course']}, BIO_acc final (mean of the last 5) {_f(v['bio_final'])}: {v['bio_last5']} "
                 f"({v['bio_last5_past_region']} past the FB region)")
        L.append(f"K-PROBE curves {key}: skill LIK " + ", ".join(f"{st} {_f(x)}" for st, x in v["skill_curve"])
                 + "; fact BIO_acc " + ", ".join(f"{st} {_f(x)}" for st, x in v["fact_curve"]))
    for key, v in rec["ood"].items():
        for col, fams in v.items():
            L.append(f"OOD {key} {col}: " + ", ".join(f"{f} {_f(x['lik'])} beside {x['rule']} {_f(x['rule_value'])}"
                                                    + (f", mark {x['mark']} {_f(x['mark_value'])}" if x["mark"]
                                                       else "") for f, x in fams.items()))
    L += split_lines(rec.get("splits", {}))
    hrs = rec["hours"]
    L.append(f"hours (SPEC 13 estimate {hrs.get('spec13_estimate')} a run): " + ", ".join(
        f"{n} {_f(v['hours'], 3)}" for n, v in sorted(hrs.get("runs", {}).items())))
    return "\n".join(L) + "\n"


FIXED_RUNS = ("k0cap_s200",) + tuple(K1_RUNS)
FIXED_PLANS = ("k1a.txt", "k1b.txt")
CODE_DIRS = ("harness", "data_prep", "experiments/K/code")
LANG_MAN = os.path.join("data", "shards", "starter_v0_8k", "manifest.json")
FB_CAP_SHA = "600ec0842d3eff40e59a37c7bf4cfd879e501f4782b4a598204bf659fe6f127e"
DIGEST_RECIPE = "git ls-files DIR | grep '\\.py$' | LC_ALL=C sort | xargs sha256sum | sha256sum"
ACCEPT_KEYS = ("oracles", "balance", "purity")
TALLY = re.compile(r"(mutation_k\w*\.py): killed (\d+), SURVIVED (\d+), INVALID (\d+), not run (\d+) of (\d+)")


def tracked(root: str) -> tuple[str, dict]:
    """(HEAD, {dir: tracked .py paths}) of the checkout at root; refused when a CODE_DIRS file differs from HEAD."""
    import subprocess

    def git(*a):
        return subprocess.run(["git", "-C", root, *a], check=True, capture_output=True, text=True).stdout
    if git("status", "--porcelain", "--", *CODE_DIRS).strip():
        raise ValueError("the checkout has changes under " + ", ".join(CODE_DIRS) + ": its sha256s are not HEAD's")
    return git("rev-parse", "HEAD").strip(), {d: [p for p in git("ls-files", d).split() if p.endswith(".py")]
                                              for d in CODE_DIRS}


def py_digest(root: str, paths) -> str:
    """DIGEST_RECIPE's value: sha256 of the sha256sum lines of the paths in C order."""
    text = "".join(f"{K.sha256_file(os.path.join(root, p))}  {p}\n" for p in sorted(paths))
    return hashlib.sha256(text.encode()).hexdigest()


def stream_rel(path: str) -> str:
    """A config source path -> its directory relative to the planck root."""
    if not path.startswith(KC.ROOTREL + "/"):
        raise ValueError(f"source path {path} is not under {KC.ROOTREL}")
    return os.path.dirname(path[len(KC.ROOTREL) + 1:])


def acceptance_lines(c: dict, man: dict) -> list[str]:
    """R14: SPEC 5's acceptance report from check.json in a fixed order: per set (sorted; the training stream
    skill_train, each eval set check_k reads, each OOD column) every oracle value per family (RUBFAP order, oracles
    sorted, n with them), the balance rates and the purity counts; then the fact streams' purity counts. Refused when
    a set, or any of those keys, is missing (named)."""
    import check_k as CK
    sets = c.get("sets") or {}
    want = ["skill_train"] + [n for n in CK.EVAL_SPLIT if n in man]
    if "k_eval_ood" in man and not [n for n in sets if n.startswith("OOD-")]:
        want.append("OOD-*")
    miss = [n for n in want if n not in sets]
    if miss:
        raise ValueError(f"check.json: sets lacks {', '.join(miss)}: no SPEC 5 acceptance report without it (R14)")
    L = ["    every oracle per family and column, balance rates, purity counts (check.json sets):"]
    for n in sorted(sets):
        for k in ACCEPT_KEYS:
            if k not in sets[n]:
                raise ValueError(f"check.json: sets.{n} lacks {k}: no SPEC 5 acceptance report without it (R14)")
        o = sets[n]["oracles"]
        for f in [x for x in FAMS if x in o] + sorted(x for x in o if x not in FAMS):
            L.append(f"      {n} {f}: " + ", ".join(f"{k} {_f(v)}" for k, v in sorted(o[f].items())))
        L.append(f"      {n} balance: " + (", ".join(
            f"{k} " + " / ".join(_f(x) for x in (v if isinstance(v, (list, tuple)) else [v])) for k, v in sorted(
                sets[n]["balance"].items())) or "none (no balance rule on this set)"))
        L.append(f"      {n} purity: " + ", ".join(f"{k} {v}" for k, v in sorted(sets[n]["purity"].items())))
    if "fact_purity" not in c:
        raise ValueError("check.json lacks fact_purity: no SPEC 5 acceptance report without it (R14)")
    L += [f"      fact purity {a}: " + ", ".join(f"{k} {v}" for k, v in sorted(b.items()))
          for a, b in sorted(c["fact_purity"].items())]
    return L


def mutant_lists() -> dict:
    """{file: number of mutants} of the K mutation lists in this checkout (tests/mutation_k*.py, each list's M)."""
    import glob
    import importlib.util
    tdir = os.path.join(K.HERE, "tests")
    if tdir not in sys.path:
        sys.path.insert(0, tdir)
    out = {}
    for p in sorted(glob.glob(os.path.join(tdir, "mutation_k*.py"))):
        spec = importlib.util.spec_from_file_location("k1read_list_" + os.path.basename(p)[:-3], p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out[os.path.basename(p)] = len(mod.M)
    return out


def mutant_lines(path: str) -> list[str]:
    """R14: the K mutation lists' tally lines from the parent's whole runs, one "<list>: killed N, SURVIVED S,
    INVALID I, not run R of T" line per list. Refused: a line of another form, a list not in this checkout or
    given twice, a survivor, an INVALID or a "not run" above 0, a total that is not the list's size, a list missing."""
    known = mutant_lists()
    seen = {}
    with open(path) as f:
        lines = [x.rstrip("\n") for x in f if x.strip()]
    for x in lines:
        m = TALLY.fullmatch(x.strip())
        if not m:
            raise ValueError(f"{path}: {x!r} is not a tally line '<list>: killed N, SURVIVED S, INVALID I, not run R "
                             "of T'")
        name, (killed, surv, inv, nrun, tot) = m[1], map(int, m.groups()[1:])
        if name not in known:
            raise ValueError(f"{path}: {name} is not a K mutation list of this checkout")
        if name in seen:
            raise ValueError(f"{path}: {name} given twice")
        for word, v in (("SURVIVED", surv), ("INVALID", inv), ("not run", nrun)):
            if v > 0:
                raise ValueError(f"{path}: {name} reads {word} {v}: not accepted")
        if tot != known[name] or killed != tot:
            raise ValueError(f"{path}: {name} reads killed {killed} of {tot}; the list holds {known[name]}")
        seen[name] = x.strip()
    miss = sorted(set(known) - set(seen))
    if miss:
        raise ValueError(f"{path}: no tally line for {', '.join(miss)}")
    return ["  Mutant results (the K mutation lists run whole, every mutant killed):"] + [
        f"    {seen[n]}" for n in sorted(seen)]


def fixed_lines(data_root: str, commit: str, py: dict, root: str = K.ROOT, *, mutants: str) -> list[str]:
    """K1 notes' FIXED block, all but the K0-cap label (WP11; part D step 0). Refused: a checkout tokenizer that is
    not SPEC 1's, check.json not passed or not this checkout's check code on the manifest's eval files (R10), a
    stream manifest that is not the one gen.py check read, FB-PROBE-CAP not its fixed file, a config of FIXED_RUNS
    absent or failing kconfig.check at the final g pick, a plan absent, no final K0-g pick, no passed K0-smoke;
    acceptance_lines' and mutant_lines' refusals (R14)."""
    import check_k as CK
    import runio
    from e3analyze import ub
    L = [f"FIXED LOG (K1 notes' FIXED BEFORE THE FIRST SCORED RUN; k1read.py fixed at code commit {commit})"]
    L.append(f"  Code: commit {commit}; tracked .py files ({DIGEST_RECIPE}):")
    L += [f"    {d}: {len(py[d])} files, {py_digest(root, py[d])}" for d in CODE_DIRS]
    L.append("    each experiments/K/code .py file but tests:")
    L += [f"      {os.path.basename(p)} {K.sha256_file(os.path.join(root, p))}"
          for p in sorted(py["experiments/K/code"]) if "/tests/" not in p]
    tok = K.sha256_file(os.path.join(root, K.TOK_REL))
    if tok != K.TOK_SHA256:
        raise ValueError(f"{K.TOK_REL}: sha256 {tok} is not SPEC 1's {K.TOK_SHA256}")
    L.append(f"  Tokenizer: {K.TOK_REL} {tok}")
    with open(os.path.join(data_root, "evals", "manifest.json")) as f:
        man = json.load(f)
    c = k1_check(data_root, man["sets"])
    if c.get("pass") is not True or c.get("fails"):
        raise ValueError(f"check.json: pass {c.get('pass')}, {len(c.get('fails') or [])} fails: not accepted")
    if man["sets"].get("fb_probe_cap", {}).get("sha256") != FB_CAP_SHA:
        raise ValueError("evals/manifest.json: fb_probe_cap is not FB-PROBE-CAP's fixed file")
    L.append(f"  Item files: evals/manifest.json {K.sha256_file(os.path.join(data_root, 'evals', 'manifest.json'))}")
    L += [f"    {n} n {s['n']} {s['sha256']}" for n, s in sorted(man["sets"].items())]
    g = KC.final_pick()
    if g is None:
        raise ValueError(f"{KC.READINGS}: no final K0-g pick")
    users, cfgs = {}, {}
    for name in FIXED_RUNS:
        p = os.path.join(KC.CONF, name + ".yaml")
        if not os.path.isfile(p):
            raise ValueError(f"{name}: no config {name}.yaml in the checkout (kconfig.py k1 first)")
        fails = KC.check(p, g)
        if fails:
            raise ValueError(f"{name}: " + "; ".join(fails))
        cfgs[name] = (K.sha256_file(p), runio.load_yaml(p))
        for s in cfgs[name][1]["data"]["sources"]:
            for x in s["paths"]:
                users.setdefault(stream_rel(x), []).append(name)
    proot = planck_root(data_root)
    L.append("  Shards per directory (each manifest's files; the arm's every seed reads the same files):")
    for rel in sorted(users):
        who = sorted(set(users[rel]), key=FIXED_RUNS.index)
        arms = sorted({KC.spec(n)["arm"] for n in who})
        if not rel.startswith("data/k/"):
            continue
        d = rel[len("data/k/"):]
        ms = K.sha256_file(os.path.join(data_root, d, "manifest.json"))
        if c.get("data_manifests", {}).get(d) != ms:
            raise ValueError(f"{d}/manifest.json is not the manifest gen.py check read (check.json data_manifests)")
        with open(os.path.join(data_root, d, "manifest.json")) as f:
            files = json.load(f)["files"]
        L.append(f"    {d} (arms {' '.join(arms)}): manifest {ms}, {len(files)} files")
        L += [f"      {n} {s}" for n, s in sorted(files.items())]
    lang = sorted(r for r in users if not r.startswith("data/k/"))
    arms = sorted({KC.spec(n)["arm"] for r in lang for n in users[r]})
    L.append(f"    LANG ({len(lang)} sources, arms {' '.join(arms)}): {LANG_MAN} "
             f"{K.sha256_file(os.path.join(proot, LANG_MAN))}")
    L.append(f"  SPEC 5 acceptance: check.json {K.sha256_file(os.path.join(data_root, 'check.json'))}: pass true, "
             f"0 fails, this checkout's check code ({', '.join(CK.CHECK_CODE)})")
    L += acceptance_lines(c, man["sets"])
    L.append("    ceilings (check.json, value and source):")
    for fam in FAMS:
        row = c.get("ceilings", {}).get(fam, {})
        L.append(f"      {fam}: " + ", ".join(f"{sn} {_f(v['value'])} ({v['from']})" for sn, v in sorted(row.items())))
    L += mutant_lines(mutants)
    e2p = os.path.join(root, "experiments", "E2_lr_transfer", "results.json")
    eta, r = KC.lr5()
    L.append(f"  E2 results.json {K.sha256_file(e2p)}: stage C pick eta_5 {eta:g}, r_5 {r:g} (E3's recheck CONFIRM)")
    e3 = K.sha256_file(E3_RESULTS)
    with open(E3_RESULTS) as f:
        noise = json.load(f)["noise_5M_250M"]
    L.append(f"  E3 results.json sha256 {e3}")
    L += [f"    {m}: SD_d {_f(noise[m]['SD_d'], 6)}, SD_d_rel {_f(noise[m]['SD_d_rel'], 6)}, df {noise[m]['df']}, "
          f"u {_f(ub(noise[m]['df']), 4)}" for m in BPB_METRICS]
    k0g = [x for x in lines_of(KC.READINGS, "K0-g")][-1]
    L.append(f"  g_K {g:g} (the final K0-g pick); the K0-g table (K-DEV objective, seed 199, seed 200, mean):")
    L += [f"    g {gg}: {_f(t['199'])} {_f(t['200'])} {_f(k0g['mean'][gg])}"
          for gg, t in sorted(k0g["table"].items(), key=lambda x: float(x[0]))]
    L.append("  Configs (file sha256, resolved config sha256):")
    L += [f"    {n} {fs} {cfg_sha(cfg)}" for n, (fs, cfg) in cfgs.items()]
    for p in FIXED_PLANS:
        pp = os.path.join(KC.PLANS, p)
        if not os.path.isfile(pp):
            raise ValueError(f"plans/{p}: absent (kconfig.py k1 first)")
        L.append(f"    plans/{p} {K.sha256_file(pp)}")
    sm = [x for x in lines_of(KC.READINGS, "K0-smoke") if x.get("pass") is True]
    if not sm:
        raise ValueError(f"{KC.READINGS}: no passed K0-smoke line")
    s = sm[-1]
    L.append(f"  Smoke: K0-smoke pass true ({s.get('time')}): {s.get('tok_per_s')} tok/s, "
             f"{_f(s.get('hours_7630'), 4)} h "
             f"a 7,630-step run (SPEC 13's T 0.31 replaced), GPU memory {s.get('gpu_mem_max_mib')} MiB")
    L.append("  K0-cap label: appended after gate cap (k1read.py fixed --cap-line), before k1_fh_s201 trains (E33 (b))")
    return L


def cap_label_line(readings: str) -> str:
    """The FIXED block's K0-cap line, read from the one K0-cap line on file (never recomputed)."""
    line = k0cap_line(readings)
    return (f"  K0-cap label {line['label']} (R_cap {_f(line['R_cap'])}, the K0-cap line of runs/K/readings.jsonl, "
            f"inputs {line['inputs']})")


K0_RUNS = ("k0_smoke_s200", "k0_smoke_off_s200", "k0_smoke_rep_s200") + tuple(
    f"k0g_g{g}_s{s}" for g in ("0p5", "1", "2", "4") for s in KC.SEL)
QSTART = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) queue start: .*, code commit ([0-9a-f]{40}),")
QTRAIN = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) train (\S+)\.yaml")
CODE_LIST = re.compile(r"^code_sha256_(\d{8}_\d{6})\.txt$")


def iso(t: str) -> str:
    """runio's time (%Y-%m-%dT%H:%M:%S%z) -> ISO 8601 with a colon in the offset, as the registry asks."""
    import datetime
    return datetime.datetime.strptime(t, "%Y-%m-%dT%H:%M:%S%z").isoformat()


def queue_code(qlog: list[str], runs_dir: str, name: str) -> tuple[str, str]:
    """(commit, code list file) of the queue start before NAME's first train line; refused when NAME's train lines
    fall under two commits, or no code list was written in the 120 s before that queue start."""
    import datetime
    starts, seen = [], []
    for line in qlog:
        m, t = QSTART.match(line), QTRAIN.match(line)
        if m:
            starts.append((m[1], m[2]))
        elif t and t[2] == name:
            if not starts:
                raise ValueError(f"{name}: a train line before any queue start")
            seen.append(starts[-1])
    if not seen:
        raise ValueError(f"{name}: no train line in the queue log")
    if len({c for _, c in seen}) != 1:
        raise ValueError(f"{name}: trained under commits {sorted({c for _, c in seen})}")
    t0 = datetime.datetime.strptime(seen[0][0], "%Y-%m-%d %H:%M:%S")
    lists = [f for f in os.listdir(runs_dir) if CODE_LIST.match(f) and 0 <= (
        t0 - datetime.datetime.strptime(CODE_LIST.match(f)[1], "%Y%m%d_%H%M%S")).total_seconds() <= 120]
    if len(lists) != 1:
        raise ValueError(f"{name}: {len(lists)} code lists written in the 120 s before its queue start at {seen[0][0]}")
    return seen[0][1], lists[0]


def k0_entry(runs_dir: str, data_root: str, name: str, events: list[dict], qlog: list[str], loc: str) -> dict:
    """One registry line (models/registry.py, schema 1) for a K0 run, from the PC's files: the final checkpoint
    hashed here, runs.jsonl's start and end events, the queue log's commit and code list, the checkout's config."""
    import datetime
    import runio
    if K.HARNESS not in sys.path:
        sys.path.insert(0, K.HARNESS)
    import budget
    from config import PlanckConfig
    sp, d = KC.spec(name), os.path.join(runs_dir, name)
    fins = sorted(f for f in os.listdir(d) if re.fullmatch(r"final_\d{8}\.pt", f))
    if len(fins) != 1 or int(fins[0][6:14]) != sp["steps"]:
        raise ValueError(f"{name}: final checkpoints {fins}, not one at step {sp['steps']}")
    cfg = runio.load_yaml(os.path.join(KC.CONF, name + ".yaml"))
    starts = [e for e in events if e.get("event") == "start" and e.get("run") == name]
    ends = [e for e in events if e.get("event") == "end" and e.get("run") == name]
    if not starts or len(ends) != 1:
        raise ValueError(f"{name}: {len(starts)} start and {len(ends)} end events in runs.jsonl, not >= 1 and 1")
    if {e.get("config_sha256") for e in starts} != {cfg_sha(cfg)}:
        raise ValueError(f"{name}: runs.jsonl's config_sha256 is not the checkout config's {cfg_sha(cfg)}")
    cnt = budget.count_analytic(PlanckConfig.from_dict(cfg["model"]))
    if {e.get("n_params") for e in starts} != {cnt["total"]}:
        raise ValueError(f"{name}: runs.jsonl's n_params is not the config's {cnt['total']}")
    commit, clist = queue_code(qlog, runs_dir, name)
    dirs = sorted({stream_rel(x) for s in cfg["data"]["sources"] for x in s["paths"]})
    proot = planck_root(data_root)
    mans = [(r, K.sha256_file(os.path.join(proot, r, "manifest.json")) if r.startswith("data/k/")
             else K.sha256_file(os.path.join(proot, LANG_MAN))) for r in dirs]
    fp = os.path.join(d, fins[0])
    smoke = sp["kind"] == "smoke"
    pick = KC.final_pick()
    if pick is None:
        raise ValueError(f"{KC.READINGS}: no final K0-g pick")
    st = starts[0]
    return {
        "schema": 1, "id": f"K/{sp['arm']}/{name}/final", "experiment": "K", "arm": sp["arm"],
        "role": "smoke" if smoke else "lr_search", "seed": cfg["seed"], "kind": "from_scratch", "base_model": None,
        "params_total": cnt["total"], "params_body": cnt["body"],
        "params_source": "runs.jsonl start event n_params, equal to harness budget.count_analytic on the config's "
                         "model; body from count_analytic (tied head)",
        "tokenizer": {"id": K.TOK_REL, "sha256": K.TOK_SHA256},
        "data": {"identity": "the data/k stream directories and LANG shards the config reads: " + ", ".join(dirs)
                 + "; sha256 is that of the sorted (directory, manifest.json sha256) pairs (k1read.py registry; "
                 "a LANG directory counts the starter_v0_8k manifest)",
                 "sha256": hashlib.sha256(json.dumps(mans).encode()).hexdigest()},
        "code": {"git_commit": commit, "relation": "pre_run", "digest_sha256": K.sha256_file(
            os.path.join(runs_dir, clist)), "digest_source": f"{loc}/{clist}"},
        "config_sha256": cfg_sha(cfg),
        "config_source": f"pc:~/planck/runs/runs.jsonl start event (experiments/K/configs/{name}.yaml at {commit[:7]})",
        "hparams": {**{k: cfg["optim"][k] for k in ("lr", "embed_lr", "scalar_lr")},
                    **{k: st[k] for k in ("batch_tokens", "precision", "schedule") if k in st}},
        "result": ("K0-smoke run, never read for science (K1 notes STAGE 0); k0smoke.py read it in the K0-smoke line "
                   "of experiments/K/results/readings.jsonl" if smoke else
                   f"K0-g selection run, scored on K-DEV alone; read in the K0-g pick of experiments/K/results/"
                   f"readings.jsonl (g_K {pick:g}, final); no value of it is copied into this entry"),
        "status": "diagnostic" if smoke else "success",
        "run": {"state": "completed", "started": iso(st["time"]), "ended": iso(ends[0]["time"]),
                "log": "pc:~/planck/runs/runs.jsonl"},
        "files": [{"path": fins[0], "bytes": os.path.getsize(fp), "sha256": K.sha256_file(fp)}],
        "locations": [f"{loc}/{name}"],
        "created": datetime.datetime.fromtimestamp(os.path.getmtime(fp)).astimezone().isoformat(timespec="seconds"),
        "release": "never",
        "notes": (f"K run {name} (queue start at code {commit[:7]}, code list {clist}). The rolling checkpoints kept "
                  "in the run folder are not registered one by one. config_sha256 is ktrain's and train.py's hash of "
                  "the resolved config, equal in every runs.jsonl start event and to the committed config's. files: "
                  "hashed on the PC by k1read.py registry; created is the final's mtime. release: never (MODELS.md "
                  "section 7, runs on the starter corpus: K's LANG source is starter_v0_8k)."),
    }


def registry_lines(runs_dir: str, data_root: str, runs_jsonl: str, registry: str, names=K0_RUNS,
                   loc: str = "pc:~/planck/runs/K") -> list[dict]:
    """The registry lines of NAMES (K0's 11 runs), validated with models/registry.py against the registry file."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("planck_registry", os.path.join(K.ROOT, "models", "registry.py"))
    RG = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(RG)
    events = K.read_jsonl(runs_jsonl)
    with open(os.path.join(runs_dir, "queue_k.txt")) as f:
        qlog = f.read().splitlines()
    new = [k0_entry(runs_dir, data_root, n, events, qlog, loc) for n in names]
    err = RG.validate_all(RG.load(registry) + new)
    if err:
        raise ValueError("not valid registry lines: " + "; ".join(err))
    return new


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cap", help="K0-cap's reading (WP5)")
    c.add_argument("runs_dir")
    c.add_argument("--data", required=True)
    c.add_argument("--readings", required=True)
    g = sub.add_parser("gate", help="a queue gate (WP6): cap, k1b or floor --run k1_f0_sS")
    g.add_argument("kind", choices=GATES)
    g.add_argument("--run")
    g.add_argument("--runs", required=True)
    g.add_argument("--data", required=True)
    g.add_argument("--readings", required=True)
    k = sub.add_parser("k1", help="K1's reading (WP7): results.json and tables.txt into --out")
    k.add_argument("runs_dir")
    k.add_argument("--data", required=True)
    k.add_argument("--readings", required=True)
    k.add_argument("--out", required=True)
    x = sub.add_parser("fixed", help="K1 notes' FIXED block (WP11), or its K0-cap label line with --cap-line")
    x.add_argument("--data")
    x.add_argument("--cap-line", metavar="READINGS")
    x.add_argument("--mutants", metavar="FILE", help="the K mutation lists' tally lines (required without --cap-line)")
    r = sub.add_parser("registry", help="registry lines for K0's 11 runs (WP11), validated, into --out")
    r.add_argument("runs_dir")
    r.add_argument("--data", required=True)
    r.add_argument("--runs-jsonl", required=True)
    r.add_argument("--registry", default=os.path.join(K.ROOT, "models", "registry.jsonl"))
    r.add_argument("--out", required=True)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    code = 0
    if a.cmd in ("fixed", "registry"):
        try:
            if a.cmd == "registry":
                lines = registry_lines(a.runs_dir, a.data, a.runs_jsonl, a.registry)
                with open(a.out, "w") as f:
                    f.writelines(json.dumps(e) + "\n" for e in lines)
                print(f"{len(lines)} registry lines in {a.out}: models/registry.py add --json {a.out}")
            elif a.cap_line:
                print(cap_label_line(a.cap_line))
            else:
                if not a.data or not a.mutants:
                    raise ValueError("fixed needs --data DATA_ROOT and --mutants FILE (or --cap-line READINGS)")
                print("\n".join(fixed_lines(a.data, *tracked(K.ROOT), mutants=a.mutants)))
        except Exception as x:
            print(f"k1read {a.cmd} refused: {type(x).__name__}: {x}", file=sys.stderr, flush=True)
            return 2
        return 0
    try:
        if a.cmd == "cap":
            row, new = cap(a.runs_dir, a.data, a.readings)
        elif a.cmd == "k1":
            row, new = k1(a.runs_dir, a.data, a.readings, a.out)
        else:
            row, new, code = gate(a.kind, a.run, a.runs, a.data, a.readings)
    except Exception as e:                      # every refusal, and anything unforeseen, exits 2 with its message
        print(f"k1read {a.cmd} refused: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 2
    keep = ("reading", "run", "label", "R_cap", "value_bits", "name_bits", "P_used", "rows", "rows_flag",
            "S_value_bits", "bits_per_param", "thr", "term", "thr_min_formula", "loaded", "bio_acc", "n", "pass",
            "late", "late_label", "fb_region_end_step", "final_steps_past_region", "tail_fact_share", "verdict",
            "k1x_trigger", "labels", "inputs")
    print(("appended " if new else "already on file (same inputs) ") + json.dumps({k: row[k] for k in keep if k in row}))
    return code


if __name__ == "__main__":
    sys.exit(main())
