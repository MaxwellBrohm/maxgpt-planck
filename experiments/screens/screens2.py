"""SCREENS2 config generator and queue plans (experiments/SCREENS2.txt B1-B9, ORDER). Mac or PC, no model.

  python screens2.py build            prereg.yaml per config dir, base2_s101..105, every arm's g-check (seed 1,
                                      g 0.5 / 1 / 2), plans2/screens2_select.txt in ORDER 1 (S009, S018 first)
  python screens2.py config SID.ARM --g G [--seed S]   one arm config (an extension, or a seed run)
  python screens2.py seeds --pick SID.ARM=G ...         seed sets after every pick (B4, B6), seed-major:
                                      plans2/screens2_seeds.txt; for seed 101..105: base2, each own-BASE setting in
                                      use, then every arm at its pick and, where the pick is not 1, at g 1 (B6's
                                      matched-LR IND-only run)
  python screens2.py look2 [--replay N]  after a dated look-1 entry: screens2_reg.LOOK2_FILE's extending contrasts ->
                                      plans2/screens2_look2.txt: first the replays (LOOK-2 ENVIRONMENT's base2_s101
                                      and ARM REPLAYS, <run>_rp<N>), then seeds 106-110 seed-major, each seed's
                                      references before its arms (ORDER 3)
  python screens2.py rerun RUN [--n N]  <RUN>_rr<N>: a look-2 reference rerun at an extending arm's fingerprint, with
                                      its one-line plan (LOOK-2 ENVIRONMENT; check2 allows only look-2 references)
  python screens2.py check [RUN ...]  screens2_lib.check2 on every batch 2 config (or the named runs)
  python screens2.py smoke SID.ARM --setting S   only in an exported tree (no .git: the PC's smoke kit): the arm's g 1
                                      seed 1 config and base2<S>_s101 at setting S, as ENGINE2 "SID.arm": S would give
                                      them, for an eager smoke before the logged ENGINE2 edit (S021's ENGINE)
An arm whose model key the harness does not know yet, or whose engine setting waits on its smoke (S021 until its
ENGINE2 edit), is left out of build and seeds with a printed line (screens2_lib.has_code).
Every config is written, then checked; a refused config is deleted and the command fails. An existing config is
never overwritten with different content. No hour or cap code (SCREENS2 NO CAP). Plans use queue_screens.sh's plan
line format; the queue's batch 2 mode (runs/SCREENS2, check2) must land before any plan here is queued.
"""
from __future__ import annotations

import argparse
import os
import sys

import screens2_reg as R
import screens_lib as L
import screens2_lib as L2

PLANS2 = os.path.join(L.HERE, "plans2")
from screens2_text import HYP, PREREG, SOURCE_ARM, SOURCE_BASE  # noqa: E402  (the prereg text, rewritten 2026-10-19)


def write2(sid: str | None, name: str, txt: str, p: dict) -> str:
    path = os.path.join(L2.config_dir2(sid), name + ".yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        if open(path).read() != txt:
            sys.exit(f"refusing to overwrite {path} with different content")
    else:
        with open(path, "w") as f:
            f.write(txt)
    bad = L2.check2(path, p)
    if bad:
        os.unlink(path)
        sys.exit("refused (config deleted):\n  " + "\n  ".join(bad))
    return name


def extends2(sid: str | None) -> str:
    return "../configs/screens_base.yaml" if sid is None else "../../screens/configs/screens_base.yaml"


def prereg(sid: str | None) -> str:
    d = L2.config_dir2(sid)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "prereg.yaml")
    source = SOURCE_ARM.format(notes=f"experiments/{L2.SCREENS2[sid]['dir']}/notes.txt") if sid else SOURCE_BASE
    txt = PREREG.format(sid=sid or "SCREENS2_BASE", source=source, hyp=HYP[sid or "BASE2"])
    if os.path.exists(path) and open(path).read() != txt:
        sys.exit(f"refusing to overwrite {path} with different content")
    with open(path, "w") as f:
        f.write(txt)
    return path


def base2(seed: int, p: dict, setting: str | None = None) -> str:
    name = L2.base_name(setting, seed)
    head = f"SCREENS2 BASE{' own, setting ' + setting if setting else ''} (B1: batch 1's BASE key for key), LR5, seed {seed}"
    keys = {**L.lrs(*p["lr5"]), **(L2.SETTINGS[setting] if setting else {})}
    return write2(None, name, L2.config_text2(name, head, extends2(None), seed, keys), p)


def arm2(sid: str, a: str, g: float, seed: int, p: dict, note: str = "") -> str:
    name = f"{sid.lower()}_{a}_g{L.num(g)}_s{seed}"
    keys = {**L.lrs(*p["lr5"], g), **L2.engine2(sid, a), **L2.registered(sid, a)}
    head = f"SCREENS2 {sid} arm {a}, g {L.num(g)} x LR5, seed {seed}{note}"
    return write2(sid, name, L2.config_text2(name, head, extends2(sid), seed, keys), p)


def plan2(name: str, runs: list[str], header: str, mark: str | None = None, wait: str | None = None) -> str:
    for r in runs:
        if len(L2.find2(r)) != 1:
            sys.exit(f"plan {name}: run {r} has {len(L2.find2(r))} configs (want exactly 1)")
    lines = [f"# {header} (screens2.py). train = screens check, preflight, train, score"]
    lines += [f"wait_mark SCREENS2 {wait}"] if wait else []      # batch 1's form: wait_mark EXP <the mark's full text>
    lines += [f"train {r}" for r in runs] + ([f"mark {mark}"] if mark else [])
    os.makedirs(PLANS2, exist_ok=True)
    path = os.path.join(PLANS2, name + ".txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def arms_with_code() -> list[tuple[str, str]]:
    out, left = [], []
    for sid in L2.ORDER2:
        for a in L2.SCREENS2[sid]["arms"]:
            (out if L2.has_code(sid, a) else left).append((sid, a))
    for sid, a in left:
        why = ("its engine setting waits on its smoke (screens2_lib.SETTING_FIRST, a logged ENGINE2 edit)"
               if f"{sid}.{a}" in L2.SETTING_FIRST else "the harness does not know its model keys yet")
        print(f"no config for {sid}.{a}: {why}")
    return out


def build(p: dict) -> list[str]:
    for sid in [None, *L2.SCREENS2]:
        prereg(sid)
    for s in L2.SEEDS:
        base2(s, p)
    sel = [arm2(sid, a, g, L2.GSEED, p, ": B3 g-check") for sid, a in arms_with_code() for g in (0.5, 1.0, 2.0)]
    print(plan2("screens2_select", sel, "SCREENS2 selection at seed 1 (ORDER 1: S009 and S018 first)",
                "SCREENS2 SELECTION DONE", "SCREENS2 PRECONDITIONS OK"))
    return sel


def seeds2(picks: dict, p: dict, wait: str | None = "SCREENS2 SELECTION DONE") -> str:
    """picks {(sid, arm): g} for every arm (B4: every arm runs every seed; no cut)."""
    arms = arms_with_code()
    missing = [k for k in arms if k not in picks]
    if missing:
        sys.exit(f"seeds: every arm needs its pick first (no arm is left out): {missing}")
    runs = []
    for seed in L2.SEEDS:
        runs.append(base2(seed, p))
        for st in sorted({L2.ENGINE2[f"{s}.{a}"] for s, a in arms if f"{s}.{a}" in L2.ENGINE2}):
            runs.append(base2(seed, p, st))
        for sid, a in arms:
            g = picks[(sid, a)]
            runs.append(arm2(sid, a, g, seed, p, ": screen seed at the g pick"))
            if g != 1.0:
                runs.append(arm2(sid, a, 1.0, seed, p, ": g 1 IND-only run (B6 matched LR)"))
    return plan2("screens2_seeds", runs, "SCREENS2 seed sets, seed-major (ORDER 2)", "SCREENS2 SEEDS DONE", wait)


def run_config(name: str, p: dict, note: str) -> str:
    """The config of one named run (base2<setting>_s<seed> or s0xx_<arm>_g<g>_s<seed>), written and checked."""
    m = L2.NAME2_RE.match(name)
    if not m or m["rp"]:
        sys.exit(f"not a batch 2 run name: {name}")
    seed = int(m["seed"])
    if not m["sid"]:
        st = m["arm"][len("base2"):]
        return base2(seed, p, st or None)
    return arm2(m["sid"].upper(), m["arm"], float(m["g"]), seed, p, note)


def replay(run: str, n: int, p: dict, kind: str = "rp") -> str:
    """<run>_rp<n>: a replayed run's own keys under a replay name (LOOK-2 ENVIRONMENT, ARM REPLAYS: its s101 run, or its
    REPLAY ANCHOR, critique round 6); kind "rr": <run>_rr<n>, a look-2 reference run again, to pair at an extending
    arm's fingerprint (LOOK-2 ENVIRONMENT)."""
    src = L2.find2(run)
    if len(src) != 1:
        sys.exit(f"{kind}: {run} has {len(src)} configs (its own config must exist)")
    name = f"{run}_{kind}{n}"
    txt = open(src[0]).read()
    head, rest = txt.split("\n", 1)
    rest = rest.replace(f"name: {run}\n", f"name: {name}\n").replace(f"/{L2.RUN_ROOT}/{run}\n", f"/{L2.RUN_ROOT}/{name}\n")
    m = L2.NAME2_RE.match(run)
    sid = m["sid"].upper() if m["sid"] else None
    what = "replay" if kind == "rp" else "rerun at the arm's fingerprint"
    return write2(sid, name, f"{head}; {what} {n} (SCREENS2 LOOK-2 ENVIRONMENT)\n{rest}", p)


def look2(p: dict, n: int = 1) -> str:
    """ORDER 3 after a dated look-1 entry: the replays, then seeds 106-110 for every extending contrast."""
    lk = R.load_look2()
    if not lk.get("extends"):
        sys.exit(f"look2: {R.LOOK2_FILE} names no extending contrast (no look-1 INCONCLUSIVE recorded)")
    runs = [replay(r, n, p) for r in R.replay_targets(lk)]
    runs += [run_config(r, p, ": look 2 (SEQUENTIAL RULE)") for r in R.look2_runs(lk)]
    return plan2("screens2_look2", runs, f"SCREENS2 look 2 ({lk['entry']}): replays, then seeds 106-110 (ORDER 3)",
                 "SCREENS2 LOOK2 DONE", "SCREENS2 SEEDS DONE")


def exported_tree(root: str | None = None) -> bool:
    """A git-archive export (the PC kit's scratch copy) has no .git; the checkout and its worktrees do."""
    return not os.path.exists(os.path.join(root or L.ROOT, ".git"))


def smoke(key: str, setting: str, p: dict) -> list[str]:
    """S021's ENGINE: the smoke runs the configs the ENGINE2 edit would give, before that edit, in a kit copy only."""
    if not exported_tree():
        sys.exit("smoke configs are written only in an exported tree (the PC kit's copy), never in the checkout")
    if key not in L2.SETTING_FIRST or setting not in L2.SETTING_FIRST[key]:
        sys.exit(f"smoke: {key} at {setting!r} is not a registered choice ({L2.SETTING_FIRST})")
    logged = L2.ENGINE2.get(key)    # 2026-12-02: after the logged edit the smoke runs build's own g 1 config
    if logged is not None and logged != setting:
        sys.exit(f"smoke: {key} is logged at {logged!r} (ENGINE2); a smoke at {setting!r} would contradict it")
    L2.ENGINE2[key] = setting                     # in this process only; the kit copy is thrown away
    sid, a = key.split(".")
    note = ": B3 g-check" if logged else f": eager smoke at {setting} (never read)"
    return [arm2(sid, a, 1.0, L2.GSEED, p, note), base2(101, p, setting)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    c = sub.add_parser("config")
    c.add_argument("arm")
    c.add_argument("--g", type=float, required=True)
    c.add_argument("--seed", type=int, default=L2.GSEED)
    s = sub.add_parser("seeds")
    s.add_argument("--pick", nargs="+", required=True)
    s.add_argument("--wait")
    lk = sub.add_parser("look2")
    lk.add_argument("--replay", type=int, default=1)
    rr = sub.add_parser("rerun")
    rr.add_argument("run")
    rr.add_argument("--n", type=int, default=1)
    k = sub.add_parser("check")
    k.add_argument("runs", nargs="*")
    sm = sub.add_parser("smoke")
    sm.add_argument("arm")
    sm.add_argument("--setting", required=True)
    a = ap.parse_args(argv)
    p = L.params()
    if a.cmd == "build":
        build(p)
    elif a.cmd == "smoke":
        for name in smoke(a.arm, a.setting, p):
            print(L2.find2(name)[0])
    elif a.cmd == "config":
        sid, arm = a.arm.split(".")
        print(arm2(sid.upper(), arm, a.g, a.seed, p))
    elif a.cmd == "seeds":
        picks = {}
        for x in a.pick:
            k_, g = x.split("=")
            sid, arm = k_.split(".")
            picks[(sid.upper(), arm)] = float(g)
        print(seeds2(picks, p, a.wait or "SCREENS2 SELECTION DONE"))
    elif a.cmd == "look2":
        print(look2(p, a.replay))
    elif a.cmd == "rerun":
        name = replay(a.run, a.n, p, "rr")
        print(plan2(f"screens2_rerun_{name}", [name], "SCREENS2 look-2 reference rerun (LOOK-2 ENVIRONMENT)",
                    None, "SCREENS2 SEEDS DONE"))
    else:
        paths = [q for r in a.runs for q in L2.find2(r)] if a.runs else L2.all_configs2()
        bad = {q: L2.check2(q, p) for q in paths}
        for q, b in bad.items():
            print(("ok  " if not b else "BAD ") + os.path.basename(q) + ("" if not b else "\n    " + "\n    ".join(b)))
        return 1 if any(bad.values()) or not paths else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
