"""SCREENS2 contrasts, look-2 gating and replay names (experiments/SCREENS2.txt B4, B7, SEQUENTIAL RULE, LOOK-2
ENVIRONMENT; each S0xx/notes.txt QUESTIONS). Pure data and functions, no model; screens2_lib holds the arms.

  CONTRASTS  B7's Holm family in registry order: name -> (arm, reference, class). An arm or reference is "SID.arm"
             or "BASE" (batch 2's BASE at the arm's engine setting: base2, base2v8, base2m8, ...). Class per
             contrast (S018's D1 and D3 are NEW INIT, its D2 SIA; SCREENS2 overview and B4).
  REPORTED   contrasts read and printed with no rule and never in the family (S019's and S020's replications, S020's
             site at one key).
  SIA_POOL   the SIA family contrasts whose look-1 residuals form the pooled check (POOLED SIA CHECK ACROSS LOOKS).
  look 2     seeds 106-110 run only for a contrast a recorded look-1 reading extended: LOOK2_FILE (committed, written
             from analyze2's look-1 output) names them; look2_runs gives the runs each extension needs (its arm and
             its reference, at their look-1 g picks); check2 refuses a 106-110 config outside that set.
  replays    LOOK-2 ENVIRONMENT and ARM REPLAYS: <run>_rp<n> is the n-th replay of the run <run> (its seed, the same
             keys), allowed only for base2 and the runs of extending arms and non-base2 references, each at its REPLAY
             ANCHOR (critique round 6): its s101 run, or its lowest scored look-1 seed when a GAP or a divergence
             ended s101.
  reruns     LOOK-2 ENVIRONMENT's one fingerprint per pair: <ref>_rr<n> reruns a look-2 REFERENCE run (seeds 106-110)
             at the extending arm's fingerprint; the earlier run is kept, registered and reported, never dropped.
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LOOK2_FILE = os.path.join(HERE, "look2_extends.json")
SEEDS_L2 = (106, 107, 108, 109, 110)
CONTRASTS = {   # B7: 19 (S009 1, S010 1, S011 1, S012 1, S013 2, S014 1, S015 1, S016 1, S017 1, S018 3, S019 2,
                # S020 3, S021 1)
    "S009": ("S009.qkshare", "BASE", "new init"), "S010": ("S010.relu2", "BASE", "new init"),
    "S011": ("S011.mult", "BASE", "SIA"), "S012": ("S012.top", "BASE", "SIA"),
    "S013 dwa": ("S013.dwa", "BASE", "SIA"), "S013 hc4": ("S013.hc4", "BASE", "SIA"),
    "S014": ("S014.role", "BASE", "SIA"), "S015": ("S015.meta", "BASE", "new init"),
    "S016": ("S016.mos", "BASE", "new init"), "S017": ("S017.span", "BASE", "SIA"),
    "S018 D1": ("S018.base7", "BASE", "new init"), "S018 D2": ("S018.smear7", "S018.base7", "SIA"),
    "S018 D3": ("S018.smear7", "BASE", "new init"),
    "S019 E1": ("S019.acd", "S019.ac", "SIA"), "S019 E2": ("S019.acd", "BASE", "SIA"),
    "S020 V1": ("S020.post", "BASE", "SIA"), "S020 V2": ("S020.kv", "S020.raw", "SIA"),
    "S020 V3": ("S020.kv", "BASE", "SIA"),
    "S021 H1": ("S021.path", "BASE", "new init"),
}
REPORTED = {"S019 replication": ("S019.ac", "BASE", "SIA"), "S020 replication": ("S020.raw", "BASE", "SIA"),
            "S020 site": ("S020.post", "S020.raw", "SIA")}
SIA_POOL = [c for c, (_, _, cls) in CONTRASTS.items() if cls == "SIA"]          # 12 at the registered settings
REPLAY_RE = re.compile(r"^(?P<run>.+_s(?P<seed>\d+))_(?P<kind>rp|rr)(?P<n>[1-9][0-9]*)$")


def screen_of(contrast: str) -> str:
    return contrast.split()[0]


def runs_of(contrast: str, picks: dict, engine2: dict, seed: int) -> tuple[str, str]:
    """(arm run, reference run) of one contrast at one seed; picks {"SID.arm": g}; engine2 screens2_lib.ENGINE2."""
    arm, ref, _ = {**CONTRASTS, **REPORTED}[contrast]
    return run_name(arm, picks, seed), (base_run(arm, engine2, seed) if ref == "BASE" else run_name(ref, picks, seed))


def run_name(key: str, picks: dict, seed: int) -> str:
    sid, arm = key.split(".")
    g = picks[key]
    gs = str(int(g)) if float(g).is_integer() else str(g)
    return f"{sid.lower()}_{arm}_g{gs}_s{seed}"


def base_run(arm_key: str, engine2: dict, seed: int) -> str:
    return f"base2{engine2.get(arm_key, '')}_s{seed}"


def load_look2(path: str | None = None) -> dict:
    """{"extends": [contrast, ...], "picks": {"SID.arm": g}, "engine2": {...}, "replay_anchors": {s101 run: anchor},
    "entry": "<dated entry>"} or {}."""
    path = path or LOOK2_FILE
    if not os.path.isfile(path):
        return {}
    d = json.load(open(path))
    bad = set(d.get("extends", [])) - set(CONTRASTS)
    if bad or not d.get("entry"):
        raise ValueError(f"{path}: not batch 2 family contrasts {sorted(bad)}, or no dated entry named")
    for k, v in (d.get("replay_anchors") or {}).items():
        if not k.endswith("_s101") or v not in {f"{k[:-len('_s101')]}_s{s}" for s in range(101, 106)}:
            raise ValueError(f"{path}: replay anchor {k} -> {v} is not the same run at a look-1 seed (REPLAY ANCHOR)")
    return d


def look2_runs(look2: dict) -> list[str]:
    """Every run seeds 106-110 need, seed-major (ORDER 3): for each seed, the references, then the arms."""
    out: list[str] = []
    for s in SEEDS_L2:
        pairs = [runs_of(c, look2["picks"], look2.get("engine2", {}), s) for c in look2["extends"]]
        for r in [p[1] for p in pairs] + [p[0] for p in pairs]:
            if r not in out:
                out.append(r)
    return out


def replay_runs(look2: dict) -> list[str]:
    """LOOK-2 ENVIRONMENT's base2_s101 and ARM REPLAYS' s101 runs: each extending arm, and each reference that is not
    base2 (base2v8, base2m8, base7, s019_ac, s020_raw), once each."""
    out = ["base2_s101"] if look2.get("extends") else []
    for c in look2.get("extends", []):
        a, r = runs_of(c, look2["picks"], look2.get("engine2", {}), 101)
        for x in (a, r):
            if x not in out:
                out.append(x)
    return out


def replay_targets(look2: dict) -> list[str]:
    """The runs replayed: each of replay_runs at its REPLAY ANCHOR (critique round 6, MEDIUM-1), the lowest look-1 seed
    at which it was scored, as analyze2's look 1 wrote it in the record's "replay_anchors" (s101 when not named)."""
    anchors = look2.get("replay_anchors") or {}
    return [anchors.get(x, x) for x in replay_runs(look2)]


def references(look2: dict, seed: int) -> list[str]:
    return [runs_of(c, look2["picks"], look2.get("engine2", {}), seed)[1] for c in look2.get("extends", [])]


def allowed_seed(name: str, seed: int, look2: dict) -> bool:
    """check2's seed rule beyond 1 and 101-105: 106-110 only for a run look2_runs names; a replay (_rp) only of a
    target at its REPLAY ANCHOR's seed (critique round 6); a rerun (_rr) only of a look-2 reference."""
    m = REPLAY_RE.match(name)
    if m and m["kind"] == "rp":
        return seed == int(m["seed"]) and bool(look2) and m["run"] in replay_targets(look2)
    if m:
        return seed in SEEDS_L2 and bool(look2) and m["run"] in references(look2, seed)
    return seed in SEEDS_L2 and bool(look2) and name in look2_runs(look2)
