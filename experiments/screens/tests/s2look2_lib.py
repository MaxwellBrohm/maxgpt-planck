"""SCREENS2 LOOK 2 RESULT (2026-12-11): what test_screens2_kit3.py's test_look2_result recomputes from the recorded
facts (s2look2_record.py, and LOOK 1 RESULT's s2look1_record.py): the hours per look-2 run beside LOOK 1 RESULT's
HOURS EXPECTED, look 1 and look 2 through analyze2.look1 and analyze2.look2 on a fixture tree that holds only the five
final readings of the runs they read (and each look-2 run's fingerprint.json), and the entry's tables from that
output: each extended contrast's reading, the replays, the 19 final verdicts with the look each became final at, and
B7's Holm over the 19. No value beyond what look 2 reads and the health facts is here."""
from __future__ import annotations

import json
import os

import analyze2 as A2
import s2look1_lib as LL
import s2look1_record as REC3
import s2look2_record as REC4
import screens2_reg as R

ENTRY = "LOOK 2 RESULT (2026-12-11)"


def hours() -> dict:
    """{run: (lock h, train h, median tok/s, holds)}, as LOOK 1 RESULT's hours: each hold from "gpu.lock held" to its
    end (the status line, or the run's last log.jsonl record before a cut), training from the train line to its end."""
    out = {}
    for n, hs in REC4.RUNS:
        lock = sum((LL.ts(h[4]) - LL.ts(h[1])).total_seconds() for h in hs) / 3600
        trn = sum((LL.ts(h[3]) - LL.ts(h[2])).total_seconds() for h in hs) / 3600
        out[n] = (lock, trn, REC4.TPS[n], len(hs))
    return out


def waits() -> list[float]:
    return [(LL.ts(h[1]) - LL.ts(h[0])).total_seconds() for _, hs in REC4.RUNS for h in hs]


def hours_lines(expected: dict) -> list[str]:
    """Two runs a line, in queue order: lock h, train h, median tok/s, expected h; * marks a run a cut hit."""
    hs = hours()
    cells = [f"{n + ('*' if hs[n][3] > 1 else ''):<25}{hs[n][0]:.3f} {hs[n][1]:.3f} {hs[n][2] / 1000:4.0f}k "
             f"{expected[n]:.3f}" for n, _ in REC4.RUNS]
    head = f"{'run':<25}lock  train tok/s  exp"
    out = [f"    {head}   | {head}"]
    out += [f"    {cells[i]} | {cells[i + 1]}" if i + 1 < len(cells) else f"    {cells[i]}"
            for i in range(0, len(cells), 2)]
    return out


def fixture(root: str, root1: str) -> tuple[str, str]:
    """LOOK 1 RESULT's fixture (the seed-set runs look 1 reads, batch 1's ten runs) plus each look-2 run's five final
    readings and the fingerprint.json it recorded (LOOK-2 ENVIRONMENT's pairs and replays read it)."""
    LL.fixture(root, root1)
    for n, v in REC4.VALUES.items():
        os.makedirs(os.path.join(root, n), exist_ok=True)
        with open(os.path.join(root, n, "bpb.jsonl"), "w") as f:
            for s, x in zip(LL.SETS, v):
                f.write(json.dumps({"ckpt": "final_00007630.pt", "split": "all", "set": s, "bpb": x}) + "\n")
        with open(os.path.join(root, n, "fingerprint.json"), "w") as f:
            f.write(json.dumps(REC4.FINGERPRINT) + "\n")
    return root, root1


def looks(root: str, root1: str, picks: dict) -> tuple[dict, dict]:
    """look 1 as analyze2.py look1 writes it (through JSON, as --out), then analyze2.py look2 on it, also as --out
    writes it."""
    e, p3 = LL.e3()
    l1 = json.loads(json.dumps(A2.look1(root, root1, picks, e, p3), sort_keys=True, default=str))
    return l1, json.loads(json.dumps(A2.look2(root, l1, e, p3), sort_keys=True, default=str))


def contrast_lines(out: dict) -> list[str]:
    """Each extended contrast at k 10 as analyze2.look2 reads it: who and the verdict; its labels; CHAT and PROSE at
    the SD in use with the own check (df 9); the ten d_s of each; the class-SD verdict before the re-read; its p."""
    lines = []
    for c, r in out["contrasts"].items():
        arm, ref, cls = R.CONTRASTS[c]
        a_run, r_run = r["pairs"]["106"]
        who = f"{a_run.rsplit('_s', 1)[0]} - {r_run.rsplit('_s', 1)[0]}"
        lines.append(f"    {c}: {who}, {cls}, k {len(r['seeds'])}: {r['verdict']} (final)")
        lines.append(f"      labels: {', '.join(r['labels'])}")
        for m in ("CHAT", "PROSE"):
            x, nc = r["readings"][m], r["noise_check"][m]
            cc = "c2" if m == "CHAT" else "t"
            lines.append(f"      {m:<5} {x['label']} dbar {x['dbar']:+.5f} thr {x['thr']:.5f} (SD {LL.pct(x['sd_rel'])} "
                         f"df {x['df']}, {cc} {x['c']:.4f}, {x['need']} of 10); own SD {LL.pct(nc['sd_rel'])} "
                         f"{'<=' if nc['ok'] else '>'} {LL.pct(nc['limit_rel'])}")
        for m in ("CHAT", "PROSE"):
            lines.append(f"      d_s {m:<5} " + " ".join(f"{v:+.5f}" for v in r["readings"][m]["d"]))
        lines.append(f"      read at the class SDs: {r['reread_from']}; p (stagewise, CHAT) "
                     f"{r['readings']['CHAT']['p_two_sided']:.5f}")
    return lines


def replay_lines(out: dict) -> list[str]:
    """Every replay analyze2.look2 read, once each, against its anchor by B1's bar at k 1."""
    seen, lines = set(), []
    for c, r in out["contrasts"].items():
        for n in r["replays"]:
            if n["replay"] in seen:
                continue
            seen.add(n["replay"])
            g = n["gate"]
            lines.append(f"      {n['replay']:<25} against {n['run']:<21} CHAT t {g['CHAT']['t']:+.3f} PROSE t "
                         f"{g['PROSE']['t']:+.3f}: {'outside' if g['flag'] else 'inside'}")
    return lines


def finals(l1: dict, l2: dict) -> dict:
    """{contrast: (verdict, look)} for B7's 19: look 1's when it is final there, look 2's for the extended four."""
    out = {}
    for c in R.CONTRASTS:
        if c in l2["contrasts"]:
            out[c] = (l2["contrasts"][c]["verdict"], 2)
        else:
            assert l1["contrasts"][c]["final"]
            out[c] = (l1["contrasts"][c]["verdict"], 1)
    return out


def final_lines(l1: dict, l2: dict) -> list[str]:
    f = finals(l1, l2)
    cells = [f"{c:<8} {v:<12} look {k} (k {5 * k})" for c, (v, k) in f.items()]
    return [f"    {cells[i]:<38}| {cells[i + 1]}" if i + 1 < len(cells) else f"    {cells[i]}"
            for i in range(0, len(cells), 2)]


def holm_lines(l1: dict, l2: dict) -> list[str]:
    """analyze2.look2's holm19 over the 19 final p in Holm's step-down order: rank, contrast, its look, its p (C7's at
    look 1, the stagewise p at look 2), the step-down threshold 0.05 / (20 - rank), holds or not."""
    f, h = finals(l1, l2), l2["holm"]
    order = sorted(h, key=lambda c: (h[c]["p"], c))
    lines = []
    for i, c in enumerate(order):
        thr = 0.05 / (len(order) - i)
        lines.append(f"    {i + 1:>2} {c:<8} {f[c][0]:<12} look {f[c][1]} p {h[c]['p']:.7f} threshold {thr:.5f}: "
                     f"{'holds' if h[c]['holds'] else 'does not hold'}")
    return lines
