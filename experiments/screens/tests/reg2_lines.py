"""models/registry.jsonl lines for batch 2 (experiments/SCREENS2.txt B9: "Every final checkpoint is kept and registered
in models/registry.jsonl ... selection runs included"; models/MODELS.md section 16): one line per "train" line of the
four plans2 plans (screens2_select 54, screens2_ext1 10, screens2_seeds 155, screens2_look2 36; 255), built from the
plan files, the run configs in this tree and the Mac's copies of the PC's small run files (status markers, latest.json,
log.jsonl, train.out, fingerprint.json, the queue log and its code lists; never a checkpoint). No model is loaded.

The weights stay on the PC, so files[].sha256, files[].bytes and created are null and the notes say why; on the PC,
"registry.py verify --where pc --fill" fills the hash and size and never changes a recorded one. A run with no copy,
or a copy missing a file a line needs, is refused (Refused), never guessed. The GAP run is registered with its last
rolling checkpoint (MODELS.md section 1), status failure, run.state killed, id .../killed-<its last log time>.

  ~/.venvs/planck/bin/python -B experiments/screens/tests/reg2_lines.py --copies DIR --out FILE [--check-commits]
then: python3 models/registry.py add --json FILE && python3 models/registry.py validate
--check-commits (needs git) also refuses a run whose config, or a file its config extends, differs at the run's
code commit from this tree's, so config_sha256 (train.py's hash of the resolved config) is the run's own.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SX = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SX))
sys.path[:0] = [SX, os.path.join(ROOT, "harness"), os.path.join(ROOT, "models")]
import runio  # noqa: E402
import screens2_lib as L2  # noqa: E402

EXP, STEP = "SCREENS2", 7630
PLANS = ("screens2_select", "screens2_ext1", "screens2_seeds", "screens2_look2")
COUNTS = {"screens2_select": 54, "screens2_ext1": 10, "screens2_seeds": 155, "screens2_look2": 36}
QUEUE = "queue_screens2.txt"
NEEDED = ("latest.json", "log.jsonl", "train.out", "fingerprint.json")
LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (.*)$")
PARAMS = re.compile(r"^\[train\] (\S+): ([\d,]+) params,")
REGISTERED = "2026-12-11"
READ = {   # where each plan's runs are read (a registered entry of SCREENS2.txt); no value is copied into a line
    "screens2_select": "C3 g-check at seed 1 (selection only, never a verdict); read for B3's picks in SCREENS2.txt "
                       "SELECTION RESULT (2026-12-06)",
    "screens2_ext1": "B3 extension g-check at seed 1 (selection only, never a verdict); read for B3's picks in "
                     "SCREENS2.txt EXTENSION 1 RESULT (2026-12-06)",
    "screens2_seeds": "a look-1 seed-set run (seeds 101-105); the bpb readings that use it are SCREENS2.txt LOOK 1 "
                      "RESULT's (2026-12-10)",
    "screens2_look2": "a look-2 run (SEQUENTIAL RULE); the bpb readings that use it are SCREENS2.txt LOOK 2 RESULT's "
                      "(2026-12-11)",
}


class Refused(Exception):
    pass


def plan_runs(plan: str, root: str = ROOT) -> list[str]:
    out = [ln.split()[1] for ln in open(os.path.join(root, "experiments", "screens", "plans2", plan + ".txt"))
           if ln.startswith("train ")]
    if len(out) != len(set(out)):
        raise Refused(f"{plan}: a run is named twice")
    return out


def all_runs(root: str = ROOT) -> list[tuple[str, str]]:
    rows = [(p, r) for p in PLANS for r in plan_runs(p, root)]
    if len({r for _, r in rows}) != len(rows):
        raise Refused("a run is named by two plans")
    return rows


def parse_name(run: str) -> dict:
    m = L2.NAME2_RE.match(run)
    if not m or m["rp"] == "rr":
        raise Refused(f"{run}: not a batch 2 run name this scheme knows")
    rp = run.rsplit("_", 1)[1] if m["rp"] else None
    seed = int(m["seed"])
    if m["sid"]:
        sid, arm, g = m["sid"].upper(), m["arm"], m["g"]
        if arm not in L2.SCREENS2.get(sid, {}).get("arms", {}) or g is None:
            raise Refused(f"{run}: unknown arm or no g")
        armname, tag = f"{sid}_{arm}", f"g{g}_s{seed}"
    else:
        if not m["arm"].startswith("base2") or m["g"]:
            raise Refused(f"{run}: not a batch 2 BASE name")
        st = m["arm"][len("base2"):]
        if st and st not in L2.SETTINGS:
            raise Refused(f"{run}: unknown BASE setting {st!r}")
        sid, arm, g = None, None, None
        armname, tag = "BASE" + (f"_{st}" if st else ""), f"s{seed}"
    tag += f"_{rp}" if rp else ""
    return {"sid": sid, "arm": arm, "g": g, "seed": seed, "rp": rp, "armname": armname,
            "id": f"{EXP}/{armname}/{tag}"}


def roles(rows: list[tuple[str, str]]) -> dict[str, str]:
    """select and ext1: lr_search. seeds: a BASE and an arm at its pick are scored; the second run of an arm at a seed
    (the plan writes the pick first, then g 1 when the pick is not g 1, screens2.py seeds2) is ind_matched_lr. look2:
    a _rp run is a replay, every other run scored."""
    out, seen = {}, set()
    for plan, run in rows:
        n = parse_name(run)
        if plan in ("screens2_select", "screens2_ext1"):
            out[run] = "lr_search"
        elif plan == "screens2_look2":
            out[run] = "replay" if n["rp"] else "scored"
        else:
            key = (n["armname"], n["seed"])
            if key in seen:
                if n["g"] != "1":
                    raise Refused(f"{run}: a second run of its arm at seed {n['seed']} that is not at g 1")
                out[run] = "ind_matched_lr"
            else:
                out[run] = "scored"
            seen.add(key)
    return out


def parse_queue(path: str) -> dict:
    """run -> {start, commit, trains [times], done, gap}; start is the queue start line of the run's first train."""
    if not os.path.isfile(path):
        raise Refused(f"no queue log {os.path.basename(path)} in the copies")
    out, cur = {}, None
    for ln in open(path, encoding="utf-8"):
        m = LINE.match(ln.rstrip("\n"))
        if not m:
            continue
        t, msg = m.groups()
        q = re.match(r"queue start: exp SCREENS2, plan (\S+) \(sha256 \w+\), code commit ([0-9a-f]{40})$", msg)
        if q:
            cur = {"time": t, "plan": q[1][:-len(".txt")], "commit": q[2]}
            continue
        w = re.match(r"train (\S+)\.yaml --require-committed$", msg)
        if w:
            r = out.setdefault(w[1], {"start": cur, "trains": [], "done": None, "gap": None})
            if cur is None or cur["commit"] != r["start"]["commit"]:
                raise Refused(f"{w[1]}: trained under two code commits")
            r["trains"].append(t)
            continue
        d = re.match(r"done (\S+) rc (\d+)$", msg)
        if d and d[1] in out:
            out[d[1]]["done"] = (t, int(d[2]))
        gp = re.match(r"GAP (\S+): ", msg)
        if gp and gp[1] in out:
            out[gp[1]]["gap"] = t
    return out


def code_list(copies: str, qstart: str) -> tuple[str, str]:
    """The queue's code list written at its start: code_sha256_<YYYYmmdd_HHMMSS>.txt within 5 s before the start line."""
    t0 = dt.datetime.strptime(qstart, "%Y-%m-%d %H:%M:%S")
    hits = []
    for f in sorted(os.listdir(copies)):
        m = re.fullmatch(r"code_sha256_(\d{8}_\d{6})\.txt", f)
        if m and 0 <= (t0 - dt.datetime.strptime(m[1], "%Y%m%d_%H%M%S")).total_seconds() <= 5:
            hits.append(f)
    if len(hits) != 1:
        raise Refused(f"queue start {qstart}: {len(hits)} code lists")
    return hits[0], hashlib.sha256(open(os.path.join(copies, hits[0]), "rb").read()).hexdigest()


def iso(t: str, off: str) -> str:
    return t.replace(" ", "T") + off


def run_facts(copies: str, run: str) -> dict:
    d = os.path.join(copies, run)
    if not os.path.isdir(d):
        raise Refused(f"{run}: no copy of its run folder")
    marks = [m for m in ("SCORED", "GAP") if os.path.isfile(os.path.join(d, m))]
    if len(marks) != 1:
        raise Refused(f"{run}: markers {marks}, want exactly one of SCORED, GAP")
    miss = [f for f in NEEDED if not os.path.isfile(os.path.join(d, f))]
    if miss:
        raise Refused(f"{run}: no copy of {miss}")
    latest = json.load(open(os.path.join(d, "latest.json")))
    events = [json.loads(x) for x in open(os.path.join(d, "log.jsonl")) if x.strip()]
    if not events:
        raise Refused(f"{run}: empty log.jsonl")
    params = {int(m[2].replace(",", "")) for x in open(os.path.join(d, "train.out"))
              for m in [PARAMS.match(x)] if m and m[1] == run}
    if len(params) != 1:
        raise Refused(f"{run}: train.out gives {len(params)} parameter counts")
    offs = {e["time"][-5:] for e in events}
    if len(offs) != 1:
        raise Refused(f"{run}: log.jsonl has {len(offs)} UTC offsets")
    off = offs.pop()
    return {"mark": marks[0], "latest": latest, "last": events[-1], "params": params.pop(),
            "fp": json.load(open(os.path.join(d, "fingerprint.json"))), "off": off[:3] + ":" + off[3:],
            "crashes": os.path.isfile(os.path.join(d, "crashes.txt"))}


def config_of(run: str) -> tuple[str, dict]:
    paths = L2.find2(run)
    if len(paths) != 1:
        raise Refused(f"{run}: {len(paths)} batch 2 configs")
    return paths[0], runio.load_yaml(paths[0])


def extends_chain(path: str) -> list[str]:
    import yaml
    out = [path]
    while True:
        base = (yaml.safe_load(open(out[-1])) or {}).get("extends")
        if not base:
            return out
        out.append(os.path.normpath(os.path.join(os.path.dirname(out[-1]), base)))


def hparams(cfg: dict, n: dict, f: dict) -> dict:
    tc, oc, sc, mc = cfg["train"], cfg["optim"], cfg["schedule"], cfg["model"]
    hp = {"lr": oc["lr"], "embed_lr": oc["embed_lr"], "scalar_lr": oc["scalar_lr"], "optim_kind": oc["kind"],
          "batch_tokens": mc["seq_len"] * tc["micro_batch"] * tc["grad_accum"], "micro_batch": tc["micro_batch"],
          "grad_accum": tc["grad_accum"], "precision": tc["precision"],
          "schedule": {"mode": sc["mode"], "total_steps": tc["total_steps"], "warmup_steps": sc["warmup_steps"],
                       "decay_frac": sc["decay_frac"]},
          "doc_attn": tc["doc_attn"], "optim_batched": oc["batched"],
          "arm_keys": L2.registered(n["sid"], n["arm"]) if n["sid"] else {},
          "final_step": f["latest"]["step"],
          "tokens_seen": f["last"]["tokens"] if f["mark"] == "SCORED" else None}
    return hp


def entry(plan: str, run: str, role: str, copies: str, queue: dict, root: str = ROOT) -> dict:
    n, f = parse_name(run), run_facts(copies, run)
    q = queue.get(run)
    if q is None or not q["trains"]:
        raise Refused(f"{run}: no train line in the queue log")
    if q["start"]["plan"] != plan:
        raise Refused(f"{run}: trained by plan {q['start']['plan']}, listed in {plan}")
    commit = q["start"]["commit"]
    if f["fp"].get("commit") != commit:
        raise Refused(f"{run}: fingerprint commit {f['fp'].get('commit')} is not the queue's {commit}")
    clname, clsha = code_list(copies, q["start"]["time"])
    if f["fp"].get("code_list_sha256") != clsha:
        raise Refused(f"{run}: fingerprint code list sha256 is not {clname}'s")
    cpath, cfg = config_of(run)
    if cfg.get("seed") != n["seed"]:
        raise Refused(f"{run}: config seed {cfg.get('seed')}")
    mc = cfg["model"]
    if mc.get("tie_embeddings") is not True:
        raise Refused(f"{run}: untied output head; params_body needs its own rule")
    gap = f["mark"] == "GAP"
    ck, step = f["latest"].get("path"), f["latest"].get("step")
    if gap:
        if q["gap"] is None or q["done"] is not None:
            raise Refused(f"{run}: GAP marker without the queue's GAP line, or with a done line")
        if not (isinstance(step, int) and 0 < step < STEP and ck == f"ckpt_{step:08d}.pt"
                and f["last"]["step"] >= step):
            raise Refused(f"{run}: GAP run without a rolling checkpoint at or before its last logged step")
        ended = iso(f["last"]["time"][:19].replace("T", " "), f["off"])
        rid = f"{n['id']}/killed-{f['last']['time'][:19].replace('-', '').replace(':', '')}"
    else:
        if q["done"] is None or q["done"][1] != 0 or q["gap"] is not None:
            raise Refused(f"{run}: SCORED without a done rc 0 line")
        if (ck, step, f["last"]["step"], cfg["train"]["total_steps"]) != (f"final_{STEP:08d}.pt", STEP, STEP, STEP):
            raise Refused(f"{run}: final checkpoint {ck} at step {step}, last logged step {f['last']['step']}")
        ended = iso(q["done"][0], f["off"])
        rid = f"{n['id']}/final"
    rel = os.path.relpath(cpath, root)
    chash = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
    prov = cfg["provenance"]
    tokemb = mc["vocab_size"] * mc["d_model"]
    resumed = len(q["trains"]) > 1
    if resumed != f["crashes"]:
        raise Refused(f"{run}: {len(q['trains'])} train lines but crashes.txt {'present' if f['crashes'] else 'absent'}")
    if gap:
        result = ("not scored: GAP (its second crash, SCREENS DEVIATION 1's crash counting; no GAP run is rerun); "
                  "never in a verdict; its last rolling checkpoint is kept as the record (MODELS.md section 1)")
    elif role == "ind_matched_lr":
        result = ("IND-only run at g 1 (SCREENS2.txt B6 MATCHED LR, widened; never in a bpb verdict); its B6 readings "
                  "wait for the c6 pass and B6-READ; no value of it is copied into this entry")
    else:
        result = READ[plan] + "; the queue scored it (SCORED, bpb.jsonl on the PC); no value of it is copied into " \
                              "this entry"
    hist = (f" The queue was cut while it trained (counted as its one crash, SCREENS DEVIATION 1) and resumed once "
            f"from its last rolling checkpoint ({len(q['trains'])} train lines); run.started is the first.") \
        if resumed and not gap else ""
    if gap:
        hist = (f" GAP: the queue was cut twice while it trained ({len(q['trains'])} train lines; the second cut is "
                f"its second crash, SCREENS DEVIATION 1), and the queue wrote GAP at {q['gap']}; no GAP run is "
                f"rerun. The file is the run's last rolling checkpoint as latest.json names it ({ck}, step {step}; "
                "MODELS.md section 1: a crashed run keeps its last finite checkpoint, and its rolling checkpoints "
                "are not pruned); the run logged a finite loss to step "
                f"{f['last']['step']}. The id's killed- suffix is the last log event's time, as MODELS.md section 3 "
                "asks (the cut itself left no record); run.ended is that time. hparams.tokens_seen is null: the log "
                "has no event at the checkpoint's step.")
    notes = (
        f"SCREENS2 run {run} (plan {plan}, queue start at code {commit[:7]} on {q['start']['time']}), role {role}."
        + hist +
        (" The two scored rolling checkpoints (ckpt_00007344.pt, ckpt_00007497.pt; keep_last 2) stay in the run "
         "folder, not registered one by one (not checked on the PC for this entry)." if not gap else "") +
        " code: the queue ran a clone of code.git_commit (train.py --require-committed), so the commit is the run's "
        "exact code; code.digest is the sha256 of the queue's code list written at its start (the copy on the Mac "
        "equals the run's fingerprint.json code_list_sha256). config_sha256: train.py's hash of the resolved config "
        "(runio.load_yaml, sorted-key JSON), computed on the Mac from the config file named in config_source, which "
        "is byte-identical at code.git_commit (reg2_lines.py --check-commits); the PC's runs.jsonl start event, "
        "which records train.py's own value, was not copied to the Mac, so the two are compared on the PC "
        "(REG2_PREP_NOTES). params_total: train.out's parameter line; params_body: total minus tok_emb "
        f"({mc['vocab_size']:,} x {mc['d_model']} = {tokemb:,}; the output head is tied). hparams: the run's "
        "config; final_step from latest.json" + ("" if gap else "; tokens_seen from log.jsonl's last event") +
        ". files.sha256 and files.bytes "
        "are null: the weights are on the PC only and were not read for this entry (Mac only, "
        f"{REGISTERED}); registry.py verify --where pc --fill on the PC fills both and never changes a recorded "
        "hash. created is null for the same reason (it is the weights file's mtime, not read); run.started and "
        "run.ended are the queue log's train and "
        + ("last log event" if gap else "done") + " times. release: never (MODELS.md section 7 and SCREENS.txt C1, "
        "E2 FIXED 7: starter-corpus screen runs are decision runs only, never released, never an init for a recipe "
        "run). Locations: the run folder only; add pc:/mnt/d/planck-archive/SCREENS2/<run> once a copy is hashed "
        f"equal there. Registered {REGISTERED} (SCREENS2.txt B9; MODELS.md section 16).")
    return {
        "schema": 1, "id": rid, "experiment": EXP, "arm": n["armname"], "role": role, "seed": n["seed"],
        "kind": "from_scratch", "base_model": None, "params_total": f["params"],
        "params_body": f["params"] - tokemb,
        "params_source": "train.out parameter line; body = total minus tok_emb (see notes)",
        "tokenizer": {"id": prov["tokenizer"], "sha256": prov["tokenizer_sha256"]},
        "data": {"identity": f"{prov['shard_manifest']} (starter corpus v0 shards, tok_v0_8k; source shares in the "
                             "run's config)", "sha256": prov["shard_manifest_sha256"]},
        "code": {"git_commit": commit, "relation": "pre_run", "digest_sha256": clsha,
                 "digest_source": f"pc:~/planck/runs/SCREENS2/{clname}"},
        "config_sha256": chash,
        "config_source": f"computed on the Mac from {rel} at {commit[:7]} as train.py hashes it (see notes)",
        "hparams": hparams(cfg, n, f),
        "result": result,
        "status": "failure" if gap else "success",
        "run": {"state": "killed" if gap else "completed", "started": iso(q["trains"][0], f["off"]),
                "ended": ended, "log": f"pc:~/planck/runs/SCREENS2/{QUEUE}"},
        "files": [{"path": ck, "bytes": None, "sha256": None}],
        "locations": [f"pc:~/planck/runs/SCREENS2/{run}"],
        "created": None,
        "release": "never",
        "notes": notes,
    }


def build(copies: str, root: str = ROOT) -> list[dict]:
    rows = all_runs(root)
    for p in PLANS:
        got = sum(1 for q, _ in rows if q == p)
        if got != COUNTS[p]:
            raise Refused(f"{p}: {got} train lines, the plan registered {COUNTS[p]}")
    rl = roles(rows)
    queue = parse_queue(os.path.join(copies, QUEUE))
    out = [entry(p, r, rl[r], copies, queue, root) for p, r in rows]
    if len({e["id"] for e in out}) != len(out):
        raise Refused("two lines share an id")
    return out


def check_commits(entries: list[dict], root: str = ROOT) -> list[str]:
    """Each run's config file and the files it extends: the blob at code.git_commit equals the blob at HEAD, and the
    tree's file is HEAD's (git diff --quiet). -> list of differences (empty = config_sha256 is the run's own)."""
    env = dict(os.environ, DEVELOPER_DIR="/Library/Developer/CommandLineTools")
    env.pop("GIT_DIR", None)
    run = lambda *a, **k: subprocess.run(["git", "-C", root, *a], env=env, capture_output=True, text=True, **k)  # noqa
    pairs = []
    for e in entries:
        loc = e["locations"][0].rsplit("/", 1)[1]
        for p in extends_chain(config_of(loc)[0]):
            rel = os.path.relpath(p, root)
            pairs.append((e["code"]["git_commit"], rel))
    rels = sorted({r for _, r in pairs})
    bad = []
    if run("diff", "--quiet", "HEAD", "--", *rels).returncode != 0:
        bad.append("a config file differs from HEAD in the tree")
    q = "".join(f"{c}:{r}\nHEAD:{r}\n" for c, r in sorted(set(pairs)))
    res = run("cat-file", "--batch-check", input=q).stdout.split("\n")
    for i, (c, r) in enumerate(sorted(set(pairs))):
        if res[2 * i].split()[0] != res[2 * i + 1].split()[0] or "missing" in res[2 * i]:
            bad.append(f"{r} at {c[:7]}: {res[2 * i]} != HEAD {res[2 * i + 1]}")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copies", required=True, help="the Mac's copy of the PC's runs/SCREENS2 small files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-commits", action="store_true")
    a = ap.parse_args(argv)
    try:
        es = build(a.copies)
    except Refused as x:
        print(f"REFUSED: {x}")
        return 2
    if a.check_commits:
        bad = check_commits(es)
        if bad:
            print("REFUSED (config differs at a run's commit):\n" + "\n".join(bad[:20]))
            return 2
    import registry as R
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.writelines(R.dumps(e) + "\n" for e in es)
    by = {p: sum(1 for e in es if f"(plan {p}," in e["notes"]) for p in PLANS}
    print(f"wrote {len(es)} lines ({', '.join(f'{p} {n}' for p, n in by.items())}) to {os.path.basename(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
