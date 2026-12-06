"""SCREENS2 SELECTION RESULT (2026-12-06): what test_screens2_kit3.py's test_selection_result recomputes from the
recorded facts (s2select2_record.py): the hours per run, the readings table, the picks through analyze2.picks on a
fixture tree that holds only the two C3 readings per run, the extension runs and the next plan's expected hours.
Selection runs are read for C3 picks only, never as verdicts."""
from __future__ import annotations

import datetime
import json
import os
import statistics

import s2select2_record as REC
import screens2_lib as L2
import screens_lib as L

B = 250_019_840                     # slots per run (B1: 7,630 steps x 32,768)
EXT_PLAN = "screens2_ext1"
EXT_MARK = "SCREENS2 EXTENSION 1 DONE"


def ts(s: str) -> datetime.datetime:
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def hours() -> dict:
    """{run: (lock h, train h, median tok/s, lock wait s)}: lock = gpu.lock held to the status line, train = train to
    done (batch 1's STAGE 2 SELECTION RESULT)."""
    return {n: ((ts(st) - ts(h)).total_seconds() / 3600, (ts(d) - ts(t)).total_seconds() / 3600, REC.TPS[n],
                (ts(h) - ts(w)).total_seconds()) for n, w, h, t, d, st in REC.RUNS}


def hours_lines() -> list[str]:
    hs = hours()
    cells = [f"{n:<21}{hs[n][0]:.3f} {hs[n][1]:.3f} {hs[n][2] / 1000:4.0f}k" for n, *_ in REC.RUNS]
    head = f"{'run':<21}lock  train tok/s"
    out = [f"    {head} | {head}"]
    for i in range(0, len(cells), 2):
        out.append("    " + " | ".join(cells[i:i + 2]))
    return out


def arms() -> list[tuple[str, str]]:
    return [(s, a) for s in L2.ORDER2 for a in L2.SCREENS2[s]["arms"] if L2.has_code(s, a)]


def run(sid: str, a: str, g) -> str:
    return f"{sid.lower()}_{a}_g{L.num(float(g))}_s1"


def fixture(root: str) -> str:
    """A runs root holding each recorded run's final checkpoint F(CHAT) and F(PROSE), split all, and nothing else."""
    for n, (chat, prose) in REC.VALUES.items():
        os.makedirs(os.path.join(root, n), exist_ok=True)
        with open(os.path.join(root, n, "bpb.jsonl"), "w") as f:
            for s, v in (("CHAT", chat), ("PROSE", prose)):
                f.write(json.dumps({"ckpt": "final_00007630.pt", "split": "all", "set": s, "bpb": v}) + "\n")
    return root


def pick_text(r: dict) -> str:
    g = f"g {L.num(r['pick'])}"
    return g + (f", {r['at_edge']} edge" if r["at_edge"] else "")


def readings_lines(pk: dict) -> list[str]:
    out = [f"    {'arm':<14}{'g 0.5 CHAT / PROSE':<21}{'g 1 CHAT / PROSE':<21}{'g 2 CHAT / PROSE':<21}pick"]
    for s, a in arms():
        cells = [f"{REC.VALUES[run(s, a, g)][0]:.5f} / {REC.VALUES[run(s, a, g)][1]:.5f}  " for g in (0.5, 1, 2)]
        out.append(f"    {s + ' ' + a:<14}{''.join(cells)}{pick_text(pk[f'{s}.{a}'])}")
    return out


def prose_over(s: str, a: str, g) -> float:
    """The pick's F(PROSE) over the axis's best, in % (E2's guard moves a pick only above 1%)."""
    best = min(REC.VALUES[run(s, a, x)][1] for x in (0.5, 1, 2))
    return 100 * (REC.VALUES[run(s, a, g)][1] / best - 1)


def extension_runs(pk: dict) -> list[str]:
    return [run(s, a, x) for s, a in arms() for x in pk[f"{s}.{a}"]["extend_with"]]


def ext_hours(pk: dict) -> dict:
    """Expected lock hours of each extension run: B over the median tok/s of its arm's three g-checks, plus their mean
    lock time beyond training (scoring and gaps)."""
    hs = hours()
    out = {}
    for s, a in arms():
        for x in pk[f"{s}.{a}"]["extend_with"]:
            three = [hs[run(s, a, g)] for g in (0.5, 1, 2)]
            out[run(s, a, x)] = (B / statistics.median(h[2] for h in three) / 3600 +
                                 statistics.mean(h[0] - h[1] for h in three))
    return out
