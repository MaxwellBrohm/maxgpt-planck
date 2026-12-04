"""SCREENS2 analyzer: C3 picks, look 1 and look 2 of every contrast (experiments/SCREENS2.txt B1, B4 (1)-(5), B7 with its
SEQUENTIAL RULE; analyze2_lib, analyze2_pool). Reads run directories only (~/planck/runs/SCREENS2, batch 1's
~/planck/runs/SCREENS for B1's REPLAY GATE, or copies); runs nothing. B6's onsets and C6 readings: analyze2_b6.py.

  python analyze2.py picks --runs DIR [--out FILE]
  python analyze2.py look1 --runs DIR --runs1 DIR1 --picks FILE [--pool-record FILE] [--out FILE] [--look2-out FILE]
  python analyze2.py look2 --runs DIR --look1 FILE [--out FILE]
picks: C3 per arm through batch 1's analyze.c3_pick (E2's e2pick: pick, PROSE guard, ties to the lower LR, at most 2
extensions); --picks takes that output (every arm decided, or the command refuses).
look1: the REPLAY GATE first (base2_s101..105 against batch 1's base_s101..105): a FLAG prints no arm verdict. Then
every contrast at seeds 101-105; S021's OWN BASE CHECK (2026-11-21: base2m8 against batch 1's s005_base, the same keys,
by B1's bar) holds back H1 alone when it flags. The SIA family is read only when every family contrast's look 1 is complete (or with
--pool-record, a closed pool's recorded outcome: SCREENS2 POOLED SIA CHECK ACROSS LOOKS), its pooled check run ONCE.
--look2-out writes the extension record screens2_reg.LOOK2_FILE wants, with an EMPTY "entry": a person fills in the
dated entry that records this reading, then commits it (check2 refuses seeds 106-110 until then). It carries each
replayed run's REPLAY ANCHOR ("replay_anchors", critique round 6: its lowest look-1 seed that was scored).
look2: each extending contrast at k 10, after its replays (base2's and its ARM REPLAYS, <anchor>_rp<n> against their
anchor runs by B1's bar at k 1) and with one fingerprint per pair (a reference rerun <ref>_rr<n> at the arm's
fingerprint is used when the first run's differs); a missing or failed replay, or a pair across fingerprints, leaves
it unread.
Every replay is read, not only the last, and each fingerprint the contrast's look-2 runs used needs one inside the bar.
Then Holm over the 19 contrasts' final p (look-2 contrasts at their stagewise p), only once all 19 are final.
A GAP run (B9 as C9: E2's policy) ends its seed: look 1 is complete when every run has ended, and the seed is left out.
Every directory read is refused if it holds rc12_eval.jsonl (analyze.rc12_guard, C2's RC-12 GUARD).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import analyze as AN
import analyze2_lib as A2
import analyze2_pool as PL
import fingerprint2 as FP
import screens2_lib as L2
import screens2_reg as R
import screens_lib as L


def own_key(c: str) -> str | None:
    """The OWN-SIZE row of a family contrast; S018's rows take its depth reading (analyze2_b6), not a verdict."""
    if c.startswith("S018"):
        return None
    return c if c in A2.OWN_SIZE else c.split()[0]


def values(runs: str, name: str) -> dict | None:
    return AN.final(runs, name)


def gap(runs: str, name: str) -> bool:
    """A GAP run (DEVIATION 1 (3): a second crash or cut): B9 as C9, E2's policy, "logged and the stage decides
    without it". Its seed leaves the contrasts that use the run, as a diverged BASE seed does (k1 4 spends at 4/10).
    A run that DIVERGED and is also a GAP reads as diverged at both looks (C7; batch 1's analyze.final reads DIVERGED
    first; critique round 6, LOW-2)."""
    if os.path.exists(os.path.join(runs, name, "DIVERGED")):
        return False
    return os.path.exists(os.path.join(runs, name, "GAP"))


def anchor(runs: str, run101: str) -> str | None:
    """REPLAY ANCHOR (critique round 6, MEDIUM-1; SCREENS2.txt CHANGES AFTER CRITIQUE (ROUND 6)): the run a replay of
    run101's stem replays and is read against, its lowest look-1 seed (101-105) at which it was scored: s101 unless a
    GAP or a divergence ended s101. None when no look-1 seed of it was scored."""
    stem = run101.rsplit("_s", 1)[0]
    for s in A2.LOOK_SEEDS[1]:
        v = values(runs, f"{stem}_s{s}")
        if v is not None and not v.get("diverged"):
            return f"{stem}_s{s}"
    return None


def complete(runs: str, vals: tuple, seeds) -> bool:
    """Every run of the contrast at these seeds has ended: scored, diverged or a GAP (critique round 5, finding 1)."""
    av, rv, an, rn = vals
    return all((s in av or gap(runs, an[s])) and (s in rv or gap(runs, rn[s])) for s in seeds)


def gap_seeds(runs: str, vals: tuple, seeds) -> list:
    av, rv, an, rn = vals
    return [s for s in seeds if gap(runs, an[s]) or gap(runs, rn[s])]


OWN_BASE1 = {"S021 H1": ("m8", "s005_base")}   # contrast -> (the setting batch 1's run shares, its run prefix)


def own_base_check(runs: str, runs1: str, contrast: str, replay: dict) -> dict:
    """S021 notes OWN BASE CHECK: each base2<setting>_s<seed> beside batch 1's s005_base_s<seed> (mask engine, micro 8 x
    accum 2) wherever that run exists, by B1's REPLAY GATE bar; outside the bar is a FLAG for the contrast (its verdict
    is not read). At a setting batch 1 never ran (m4) the check does not apply. base2<setting> - base2 per seed is
    reported, no rule, at the seeds where neither run DIVERGED (C7; the bar drops a diverged seed too; critique round
    7, MEDIUM: a diverged base2 or base2m8 seed crashed look 1 here)."""
    st, pre = OWN_BASE1[contrast]
    setting = L2.ENGINE2.get(R.CONTRASTS[contrast][0])
    seeds = A2.LOOK_SEEDS[1]
    mine = {s: v for s in seeds if (v := values(runs, f"base2{setting}_s{s}")) is not None}
    b2 = {s: v for s in seeds if (v := values(runs, f"base2_s{s}")) is not None}
    both = [s for s in mine if s in b2 and not mine[s].get("diverged") and not b2[s].get("diverged")]
    out = {"setting": setting, "minus_base2": {s: {k: mine[s][k] - b2[s][k] for k in ("CHAT", "PROSE")}
                                               for s in both}}
    if setting != st:
        return {**out, "applies": False, "why": f"batch 1 has no run at setting {setting}", "flag": False}
    old = {s: v for s in seeds if (v := values(runs1, f"{pre}_s{s}")) is not None}
    common = [s for s in mine if s in old]
    if not common:
        return {**out, "applies": False, "why": f"no {pre}_s<seed> run in batch 1's runs", "flag": False}
    gate = A2.replay_gate({s: mine[s] for s in common}, {s: old[s] for s in common}, replay)
    return {**out, "applies": True, "gate": gate, "flag": gate["flag"]}


def picks(runs: str) -> dict:
    AN.rc12_guard(runs)
    return {f"{s}.{a}": AN.c3_pick(runs, s, a) for s in L2.ORDER2 for a in L2.SCREENS2[s]["arms"] if L2.has_code(s, a)}


def decided(pk: dict) -> dict:
    bad = sorted(k for k, v in pk.items() if not v.get("decided"))
    if bad:
        raise AN.Refused(f"picks not decided for {bad} (C3: every arm's pick first)")
    return {k: v["pick"] for k, v in pk.items()}


def pair_values(runs: str, contrast: str, g: dict, seeds) -> tuple[dict, dict, dict, dict]:
    """(arm values, reference values, arm run names, reference run names) by seed; a missing run is left out."""
    av, rv, an, rn = {}, {}, {}, {}
    for s in seeds:
        a, r = R.runs_of(contrast, g, L2.ENGINE2, s)
        an[s], rn[s] = a, r
        va, vr = values(runs, a), values(runs, r)
        if va is not None:
            av[s] = va
        if vr is not None:
            rv[s] = vr
    return av, rv, an, rn


def look1(runs: str, runs1: str, g: dict, e3: dict, part3: dict, pool_record: dict | None = None) -> dict:
    AN.rc12_guard(runs)
    AN.rc12_guard(runs1)
    noise, u = e3["noise_5M_250M"], e3["quantiles"]["ub80_df7"]
    b2 = {s: v for s in A2.LOOK_SEEDS[1] if (v := values(runs, f"base2_s{s}")) is not None}
    b1 = {s: v for s in A2.LOOK_SEEDS[1] if (v := values(runs1, f"base_s{s}")) is not None}
    gate = A2.replay_gate(b2, b1, e3["replay"])
    out = {"rule": "SCREENS2 B4 (5) SEQUENTIAL RULE, look 1", "picks": g, "engine2": dict(L2.ENGINE2),
           "replay_gate": gate, "contrasts": {}, "waiting": {}}
    if gate["flag"]:
        out["flag"] = "B1 REPLAY GATE: base2 outside the replay bar (or missing); no arm verdict is read"
        return out
    every = {**R.CONTRASTS, **R.REPORTED}
    allc = {c: v for c, v in every.items() if all(x == "BASE" or x in g for x in v[:2])}
    vals = {c: pair_values(runs, c, g, A2.LOOK_SEEDS[1]) for c in allc}
    done = {c for c in vals if complete(runs, vals[c], A2.LOOK_SEEDS[1])}
    out["waiting"] = {c: "look 1 not complete" for c in allc if c not in done}
    out["waiting"].update({c: "no pick: its arm has no code or no g-check yet" for c in every if c not in allc})
    out["own_base_checks"] = {}
    for c in OWN_BASE1:
        if c in done:
            ob = own_base_check(runs, runs1, c, e3["replay"])
            out["own_base_checks"][c] = ob
            if ob["flag"]:
                done.discard(c)
                out["waiting"][c] = "OWN BASE CHECK: its own BASE outside B1's bar against batch 1's run (a FLAG)"
    pooled = None
    if pool_record is not None:
        pooled, out["pooled_sia_check"] = pool_record["outcome"], {**pool_record, "from_record": True}
    elif all(c in done for c in R.SIA_POOL):
        first = {c: A2.contrast2(vals[c][0], vals[c][1], "SIA", noise, part3, u) for c in R.SIA_POOL}
        contrib = {c: {"seeds": first[c]["seeds"], "arm_runs": vals[c][2], "ref_runs": vals[c][3]}
                   for c in R.SIA_POOL if first[c]["readings"] and len(A2.A.residuals(first[c], "CHAT")) >= 2}
        struct = PL.structure(contrib)
        bound = PL.mc_bound(struct)
        pooled = PL.check(first, struct, noise, u, bound)
        out["pooled_sia_check"] = {"outcome": pooled, "bound": bound, "left_out": sorted(set(R.SIA_POOL) - set(contrib))}
    for c, (arm, ref, cls) in allc.items():
        if c not in done:
            continue
        if cls == "SIA" and c in R.CONTRASTS and pooled is None:
            out["waiting"][c] = "SIA family: read only after the complete-pool check (POOLED SIA CHECK ACROSS LOOKS)"
            continue
        av, rv, an, rn = vals[c]
        r = A2.read(av, rv, cls, noise, part3, u, 1, pooled if c in R.CONTRASTS else None)
        r.update(arm_runs=an, ref_runs=rn, family=c in R.CONTRASTS, gap_seeds=gap_seeds(runs, vals[c], A2.LOOK_SEEDS[1]))
        if c in R.CONTRASTS and r.get("final") and own_key(c):
            r["own_size"] = A2.own_size(own_key(c), r["verdict"])
        out["contrasts"][c] = r
    fam = {c: r for c, r in out["contrasts"].items() if r["family"] and r["readings"]}
    out["holm_provisional"] = A2.holm19({c: r["readings"]["CHAT"]["p_two_sided"] for c, r in fam.items()})
    out["extends"] = [c for c, r in out["contrasts"].items() if r["family"] and r["extends"]]
    tg = {"extends": out["extends"], "picks": g, "engine2": out["engine2"]}
    out["replay_anchors"] = {x: a for x in R.replay_runs(tg) if (a := anchor(runs, x)) is not None}
    d = [out["contrasts"].get(f"S018 D{i}", {}) for i in (1, 2, 3)]
    if all(x.get("final") for x in d):
        out["S018_depth_inputs"] = [x["verdict"] for x in d]       # with D3's onset and IND (analyze2_b6) -> depth()
    return out


def fp_key(runs: str, name: str):
    fp = FP.load(os.path.join(runs, name))
    return None if fp is None else FP.key(fp)


def replays_ok(runs: str, contrast: str, look1_rec: dict, e3: dict, used=()) -> tuple[bool, list]:
    """LOOK-2 ENVIRONMENT and ARM REPLAYS: base2 and this contrast's arm (and non-base2 reference) each have replays
    <anchor>_rp<n> read by B1's bar at k 1 against their REPLAY ANCHOR (anchor(): s101 unless a GAP or a divergence
    ended it; critique round 6, MEDIUM-1). EVERY scored replay is read and listed (critique round 5, finding 2: the
    last one alone hid an earlier FLAG): one outside the bar is a FLAG for the contrast until a dated entry resolves it
    (look1_rec["replay_resolved"] {replay: entry}, filled in by a person; an empty or non-text entry resolves nothing,
    round 6, LOW-1), and each fingerprint in used (the contrast's look-2 runs') needs a replay inside the bar, or
    resolved, at it. A GAP replay is listed only."""
    g = look1_rec["picks"]
    resolved = {k: v for k, v in (look1_rec.get("replay_resolved") or {}).items() if isinstance(v, str) and v.strip()}
    a, r = R.runs_of(contrast, g, look1_rec["engine2"], 101)
    need = ["base2_s101", a] + ([r] if r != "base2_s101" else [])
    notes, ok = [], True
    for s101 in need:
        run = anchor(runs, s101)
        if run is None:
            notes.append(f"{s101}: no look-1 seed of it was scored, so its replay has no anchor (REPLAY ANCHOR)")
            ok = False
            continue
        reps = sorted((int(x.rsplit("_rp", 1)[1]), x) for x in os.listdir(runs) if x.startswith(run + "_rp"))
        ov, read, seen = values(runs, run), 0, set()
        for _, name in reps:
            if gap(runs, name):
                notes.append({"run": run, "replay": name, "gap": True})
                continue
            rv = values(runs, name)
            if rv is None or ov is None:
                notes.append({"run": run, "replay": name, "why": "not scored"})
                ok = False
                continue
            read += 1
            gt = A2.replay_gate({101: rv}, {101: ov}, e3["replay"])
            note = {"run": run, "replay": name, "gate": gt, "fingerprint": fp_key(runs, name)}
            if gt["flag"]:
                note["flag"] = "outside B1's bar (a FLAG for this contrast)"
                if name in resolved:
                    note["resolved_by"] = resolved[name]
                else:
                    ok = False
                    notes.append(note)
                    continue
            seen.add(note["fingerprint"])
            notes.append(note)
        if not read:
            notes.append(f"{run}: no scored replay (LOOK-2 ENVIRONMENT / ARM REPLAYS)")
            ok = False
        lack = sorted((k for k in set(used) if k not in seen), key=str)
        if read and lack:
            notes.append({"run": run, "why": "no replay inside the bar at a fingerprint its look-2 runs used",
                          "fingerprints": lack})
            ok = False
    return ok, notes


def look2(runs: str, look1_rec: dict, e3: dict, part3: dict) -> dict:
    AN.rc12_guard(runs)
    noise, u = e3["noise_5M_250M"], e3["quantiles"]["ub80_df7"]
    g, pooled = look1_rec["picks"], (look1_rec.get("pooled_sia_check") or {}).get("outcome")
    out = {"rule": "SCREENS2 B4 (5) SEQUENTIAL RULE, look 2", "contrasts": {}, "unread": {}}
    for c in look1_rec["extends"]:
        arm, ref, cls = R.CONTRASTS[c]
        av, rv, pairs, bad, gaps, used = {}, {}, {}, [], [], set()
        for s in A2.LOOK_SEEDS[2]:
            a, r = R.runs_of(c, g, look1_rec["engine2"], s)
            if gap(runs, a):
                gaps.append(s)
                continue
            if s in R.SEEDS_L2:
                alts = [r] + sorted((x for x in os.listdir(runs) if x.startswith(r + "_rr")), key=lambda x: int(x[len(r) + 3:]))
                r = next((x for x in alts if FP.load(os.path.join(runs, x)) is not None and
                          FP.load(os.path.join(runs, a)) is not None and
                          FP.key(FP.load(os.path.join(runs, x))) == FP.key(FP.load(os.path.join(runs, a)))), None)
                if r is None:
                    bad.append(s)
                    continue
                used.add(fp_key(runs, a))
            if gap(runs, r):
                gaps.append(s)
                continue
            va, vr = values(runs, a), values(runs, r)
            if va is not None and vr is not None:
                av[s], rv[s], pairs[s] = va, vr, (a, r)
        ok, notes = replays_ok(runs, c, look1_rec, e3, used)
        if not ok:
            out["unread"][c] = {"why": "replay missing or outside B1's bar: a FLAG for this contrast", "replays": notes}
            continue
        if bad or set(av) | set(gaps) != set(A2.LOOK_SEEDS[2]):
            out["unread"][c] = {"why": "look 2 incomplete, or a pair across fingerprints (rerun the reference at the "
                                       "arm's: screens2.py rerun)", "seeds_across_fingerprints": bad,
                                "missing": sorted(set(A2.LOOK_SEEDS[2]) - set(av) - set(bad) - set(gaps))}
            continue
        k1 = len(look1_rec["contrasts"][c]["seeds"])
        r_ = A2.read(av, rv, cls, noise, part3, u, 2, pooled if cls == "SIA" else None, k1)
        out["contrasts"][c] = {**r_, "pairs": pairs, "replays": notes, "gap_seeds": sorted(gaps),
                               **({"own_size": A2.own_size(own_key(c), r_["verdict"])} if own_key(c) else {})}
    final = {c: r for c, r in look1_rec["contrasts"].items() if r.get("family") and r.get("final") and r["readings"]}
    final.update({c: r for c, r in out["contrasts"].items() if r["readings"]})
    short = sorted(set(R.CONTRASTS) - set(final))
    if not out["unread"] and not short:     # B7: the whole family of 19 (critique round 5, finding 3)
        ps = {c: r["readings"]["CHAT"]["p_two_sided"] for c, r in final.items()}
        out["holm"] = A2.holm19(ps, {c: 2 for c in out["contrasts"]})
    else:
        out["holm_withheld"] = {"why": "Holm runs once, over all 19 contrasts' final p (B7)", "not_final": short,
                                "unread": sorted(out["unread"])}
        out["holm_withheld"]["look2_notes"] = {c: HOLM_WITHHELD for c, r in out["contrasts"].items()
                                               if r["verdict"] == "NOMINATE"}     # B7's ledger label (round 6, LOW-4)
    return out


HOLM_WITHHELD = ("Holm withheld until all 19 are final; structural: a look-2 p is at least 0.031, so this contrast "
                 "holds under Holm only if every other contrast is rejected first (B7)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["picks", "look1", "look2"])
    for k in ("--runs", "--runs1", "--picks", "--pool-record", "--out", "--look2-out", "--look1"):
        ap.add_argument(k, default=None)
    a = ap.parse_args(argv)
    e3 = json.load(open(os.path.join(L.E3D, "results.json")))
    part3 = json.load(open(os.path.join(L.E3D, "results_part3.json")))
    try:
        if a.cmd == "picks":
            out = picks(a.runs)
        elif a.cmd == "look1":
            rec = json.load(open(a.pool_record)) if a.pool_record else None
            out = look1(a.runs, a.runs1, decided(json.load(open(a.picks))), e3, part3, rec)
            if a.look2_out and not out.get("flag"):
                with open(a.look2_out, "w") as f:
                    f.write(json.dumps({"extends": out["extends"], "picks": out["picks"], "engine2": out["engine2"],
                                        "replay_anchors": out["replay_anchors"], "entry": ""}, indent=1,
                                       sort_keys=True) + "\n")
        else:
            out = look2(a.runs, json.load(open(a.look1)), e3, part3)
    except AN.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    txt = json.dumps(out, indent=1, sort_keys=True, default=str)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt + "\n")
    print(txt)
    return 1 if out.get("flag") else 0


if __name__ == "__main__":
    sys.exit(main())
