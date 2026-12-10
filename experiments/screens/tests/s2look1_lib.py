"""SCREENS2 LOOK 1 RESULT (2026-12-10): what test_screens2_kit3.py's test_look1_result recomputes from the recorded
facts (s2look1_record.py): the hours per seed-set run beside EXTENSION 1 RESULT's expected hours, look 1 through
analyze2.look1 on a fixture tree that holds only the five final readings of the runs look 1 reads (and batch 1's ten
runs B1's REPLAY GATE and S021's OWN BASE CHECK read), the entry's tables from that output, the look-2 plan as
screens2.py look2 must write it from the extension record, and its expected hours. No value beyond what look 1 reads
and the health facts is here."""
from __future__ import annotations

import datetime
import json
import os
import statistics

import analyze2 as A2
import s2ext1_lib as XL
import s2look1_record as REC3
import s2select2_lib as SL
import screens2_reg as R
import screens_lib as L

SETS = ("CHAT", "PROSE", "cccc", "gutenberg", "wikimedia")
LOOK2_PLAN = "screens2_look2"
LOOK2_MARK = "SCREENS2 LOOK2 DONE"
ENTRY = "LOOK 1 RESULT (2026-12-10)"


def ts(t: str) -> datetime.datetime:
    return datetime.datetime.strptime("2026-" + t, "%Y-%m-%d %H:%M:%S")


def hours() -> dict:
    """{run: (lock h, train h, median tok/s, holds)}: each hold from "gpu.lock held" to its end (the status line, or
    the run's last log.jsonl record before a cut), training from the train line to its end, summed over the holds."""
    out = {}
    for n, hs in REC3.RUNS:
        lock = sum((ts(h[4]) - ts(h[1])).total_seconds() for h in hs) / 3600
        trn = sum((ts(h[3]) - ts(h[2])).total_seconds() for h in hs) / 3600
        out[n] = (lock, trn, REC3.TPS[n], len(hs))
    return out


def waits() -> list[float]:
    return [(ts(h[1]) - ts(h[0])).total_seconds() for _, hs in REC3.RUNS for h in hs]


def hours_lines(expected: dict) -> list[str]:
    """Two runs a line, in queue order: lock h, train h, median tok/s, expected h; * marks a run a cut hit."""
    hs = hours()
    cells = [f"{n + ('*' if hs[n][3] > 1 else ''):<21}{hs[n][0]:.3f} {hs[n][1]:.3f} {hs[n][2] / 1000:4.0f}k "
             f"{expected[n]:.3f}" for n, _ in REC3.RUNS]
    head = f"{'run':<21}lock  train tok/s  exp"
    out = [f"    {head}   | {head}"]
    out += [f"    {cells[i]} | {cells[i + 1]}" if i + 1 < len(cells) else f"    {cells[i]}"
            for i in range(0, len(cells), 2)]
    return out


def fixture(root: str, root1: str) -> tuple[str, str]:
    """Runs roots holding each recorded run's five final readings (split all) only: the seed-set runs look 1 reads
    in root, batch 1's ten runs in root1."""
    for r, vals in ((root, REC3.VALUES), (root1, REC3.VALUES1)):
        for n, v in vals.items():
            os.makedirs(os.path.join(r, n), exist_ok=True)
            with open(os.path.join(r, n, "bpb.jsonl"), "w") as f:
                for s, x in zip(SETS, v):
                    f.write(json.dumps({"ckpt": "final_00007630.pt", "split": "all", "set": s, "bpb": x}) + "\n")
    return root, root1


def e3() -> tuple[dict, dict]:
    return (json.load(open(os.path.join(L.E3D, "results.json"))),
            json.load(open(os.path.join(L.E3D, "results_part3.json"))))


def look1(root: str, root1: str, picks: dict) -> dict:
    e, p3 = e3()
    return A2.look1(root, root1, picks, e, p3)


def pct(x: float) -> str:
    return f"{100 * x:.4f}%"


def contrast_lines(out: dict) -> list[str]:
    """Four lines a contrast (five with labels), family first in B7's order, then the reported rows: who and the
    verdict; its labels; CHAT and PROSE as C7 reads them at the SD in use (bpb; SD as a share of the reference's mean)
    with the own check; the d_s of both."""
    lines = []
    for c, r in out["contrasts"].items():
        arm, ref, cls = {**R.CONTRASTS, **R.REPORTED}[c]
        a_run, r_run = r["arm_runs"][min(r["arm_runs"])], r["ref_runs"][min(r["ref_runs"])]
        who = f"{a_run.rsplit('_s', 1)[0]} - {r_run.rsplit('_s', 1)[0]}"
        tag = "" if r["family"] else " (reported, no rule)"
        ext = " (extends)" if r["family"] and r["extends"] else ""
        lines.append(f"    {c}{tag}: {who}, {cls}, k {len(r['seeds'])}: {r['verdict']}{ext}")
        if r["labels"]:
            lines.append(f"      labels: {', '.join(r['labels'])}")
        for m in ("CHAT", "PROSE"):
            x, nc = r["readings"][m], r["noise_check"][m]
            cc = "c" if m == "CHAT" else "t"
            lines.append(f"      {m:<5} {x['label']} dbar {x['dbar']:+.5f} thr {x['thr']:.5f} (SD {pct(x['sd_rel'])} "
                         f"df {x['df']}, {cc} {x['c']:.4f}); own SD {pct(nc['sd_rel'])} "
                         f"{'<=' if nc['ok'] else '>'} {pct(nc['limit_rel'])}")
        lines.append("      d_s CHAT " + " ".join(f"{v:+.5f}" for v in r["readings"]["CHAT"]["d"]) + "; PROSE "
                     + " ".join(f"{v:+.5f}" for v in r["readings"]["PROSE"]["d"]))
    return lines


def gate_lines(g: dict) -> list[str]:
    """B1's bar as analyze2 reads it: t over the seeds, and each seed's t (reported, no rule)."""
    return [f"      {m:<5} t {g[m]['t']:+.3f} (each seed " + " ".join(f"{t:+.2f}" for t in g[m]["seed_t"]) + "), "
            f"{'outside' if g[m]['beyond'] else 'inside'} |t| {g[m]['limit']:.3f}" for m in ("CHAT", "PROSE")]


def plan_runs(lk: dict) -> list[str]:
    """ORDER 3's plan as screens2.py look2 writes it from the extension record: the replays at their anchors, then
    seeds 106-110 seed-major, each seed's references before its arms."""
    return [f"{r}_rp1" for r in R.replay_targets(lk)] + R.look2_runs(lk)


def look2_hours(lk: dict) -> dict:
    """Expected lock hours of each look-2 plan run: B over the median tok/s of its stem's five look-1 runs, plus their
    mean lock time beyond training (a replay is its run again)."""
    hs, out = hours(), {}
    for r in plan_runs(lk):
        stem = r.split("_rp")[0].rsplit("_s", 1)[0]
        five = [hs[f"{stem}_s{s}"] for s in range(101, 106)]
        out[r] = SL.B / statistics.median(h[2] for h in five) / 3600 + statistics.mean(h[0] - h[1] for h in five)
    return out


def expected() -> dict:
    """EXTENSION 1 RESULT's HOURS EXPECTED per seed-set run (s2ext1_lib.seed_hours at the recorded picks)."""
    lk = R.load_look2()
    return XL.seed_hours({k: float(v) for k, v in lk["picks"].items()})
