"""SCREENS2 EXTENSION 1 RESULT (2026-12-06): what test_screens2_kit3.py's test_extension1_result recomputes from the
recorded facts (s2select2_record.py for the 54 g-checks, s2ext1_record.py for the 10 extension runs): the hours per
extension run beside SELECTION RESULT's expected hours, the readings of the extended arms on their whole axes, the
picks through analyze2.picks on a fixture tree that holds only the two C3 readings per run, the seeds plan as
screens2.seeds2 must write it, and its expected hours. Selection and extension runs are read for C3 picks only, never
as verdicts."""
from __future__ import annotations

import json
import os
import statistics

import s2ext1_record as REC2
import s2select2_lib as SL
import s2select2_record as REC1
import screens2_lib as L2
import screens_lib as L

VALUES = {**REC1.VALUES, **REC2.VALUES}
TPS = {**REC1.TPS, **REC2.TPS}
SEEDS_PLAN = "screens2_seeds"
SEEDS_MARK = "SCREENS2 SEEDS DONE"
# the BASE configs' smoke tok/s (no BASE run of batch 2 has trained yet): base2 and base2v8 from BATCH 2 CODE AND
# SMOKES' table (2026-10-12), base2m8 from KIT RESULTS, SETTINGS AND HOURS (2026-12-02)
BASE_TPS = {"base2": 251_838, "base2v8": 270_703, "base2m8": 190_729}


def fixture(root: str) -> str:
    """A runs root holding each of the 64 recorded runs' final checkpoint F(CHAT) and F(PROSE), split all, only."""
    for n, (chat, prose) in VALUES.items():
        os.makedirs(os.path.join(root, n), exist_ok=True)
        with open(os.path.join(root, n, "bpb.jsonl"), "w") as f:
            for s, v in (("CHAT", chat), ("PROSE", prose)):
                f.write(json.dumps({"ckpt": "final_00007630.pt", "split": "all", "set": s, "bpb": v}) + "\n")
    return root


def hours() -> dict:
    """{run: (lock h, train h, median tok/s, lock wait s)} of the 10 extension runs, as SELECTION RESULT's."""
    return {n: ((SL.ts(st) - SL.ts(h)).total_seconds() / 3600, (SL.ts(d) - SL.ts(t)).total_seconds() / 3600,
                REC2.TPS[n], (SL.ts(h) - SL.ts(w)).total_seconds()) for n, w, h, t, d, st in REC2.RUNS}


def all_hours() -> dict:
    """The same for all 64 runs (the 54 g-checks' from SELECTION RESULT's record)."""
    return {**SL.hours(), **hours()}


def hours_lines(expected: dict) -> list[str]:
    hs = hours()
    out = [f"    {'run':<19}lock  train tok/s  expected"]
    out += [f"    {n:<19}{hs[n][0]:.3f} {hs[n][1]:.3f} {hs[n][2] / 1000:4.0f}k  {expected[n]:.3f}" for n, *_ in REC2.RUNS]
    return out


def axis(s: str, a: str) -> list[float]:
    return sorted(float(n.rsplit("_g", 1)[1][:-3]) for n in VALUES if n.rsplit("_g", 1)[0] == f"{s.lower()}_{a}")


def readings_lines(pk: dict) -> list[str]:
    """The extended arms (4 points on the axis), in the registry's order."""
    out = [f"    {'arm':<14}F(CHAT) / F(PROSE) at g x LR5 (final checkpoint, split all) on the whole axis       pick"]
    for s, a in SL.arms():
        xs = axis(s, a)
        if len(xs) == 3:
            continue
        cells = [f"g {L.num(g):<4} {VALUES[SL.run(s, a, g)][0]:.5f}/{VALUES[SL.run(s, a, g)][1]:.5f}  " for g in xs]
        out.append(f"    {s + ' ' + a:<14}{''.join(cells)}{SL.pick_text(pk[f'{s}.{a}'])}")
    return out


def prose_over(s: str, a: str, g) -> float:
    """The pick's F(PROSE) over its whole axis's best, in %."""
    best = min(VALUES[SL.run(s, a, x)][1] for x in axis(s, a))
    return 100 * (VALUES[SL.run(s, a, g)][1] / best - 1)


def chat4(s: str, a: str) -> dict:
    return {g: round(VALUES[SL.run(s, a, g)][0], 4) for g in axis(s, a)}


def seeds_runs(picks: dict) -> list[str]:
    """ORDER 2's seed sets as screens2.seeds2 writes them: per seed base2, the own BASEs (ENGINE2's settings, sorted),
    then every arm at its pick and, beside a pick other than g 1, its g 1 IND-only run (B6)."""
    runs = []
    for seed in L2.SEEDS:
        runs.append(f"base2_s{seed}")
        runs += [f"base2{st}_s{seed}" for st in sorted(set(L2.ENGINE2.values()))]
        for s, a in SL.arms():
            g = picks[f"{s}.{a}"]
            runs.append(f"{s.lower()}_{a}_g{L.num(g)}_s{seed}")
            if g != 1.0:
                runs.append(f"{s.lower()}_{a}_g1_s{seed}")
    return runs


def overhead_runs() -> list[str]:
    """The runs overhead() averages over: the 64 measured runs less S021 path's 4 (its scoring is the slow one), 60."""
    return [n for n in all_hours() if not n.startswith("s021_")]


def overhead() -> float:
    """The mean lock time beyond training of the 60 measured runs other than S021's (overhead_runs())."""
    hs = all_hours()
    return statistics.mean(hs[n][0] - hs[n][1] for n in overhead_runs())


def seed_hours(picks: dict) -> dict:
    """Expected lock hours of each seed-set run: an arm's run at g, B over the median tok/s of the arm's seed-1 run
    at that g plus that run's lock time beyond training; a BASE, B over its smoke tok/s plus overhead()."""
    hs, ov, out = all_hours(), overhead(), {}
    for r in seeds_runs(picks):
        stem = r.rsplit("_s", 1)[0]
        if stem in BASE_TPS:
            out[r] = SL.B / BASE_TPS[stem] / 3600 + ov
        else:
            h = hs[stem + "_s1"]
            out[r] = SL.B / h[2] / 3600 + h[0] - h[1]
    return out
