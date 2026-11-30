"""SCREENS.txt AMENDMENT SEEDS-103-105's reading code (its NOT YET BUILT list), with AMENDMENT NEW-INIT-SD ANSWER:
C7 at seeds 101 to 105 and 103 to 105, the onset rule at k = 5, C6-DIAG's checks and reading rule at five seeds,
BASE-REPLAY's label at k = 5, and the AGREE / DISAGREE table against the registered k = 2 readings. Report-only: no
verdict, onset, C6 or replay label of the record moves. Reads run directories (a copy of the PC's runs/SCREENS holding
the runs below) and the committed k = 2 records; runs nothing. Written 2026-11-29 before any robustness value was read.

  python robust_read.py record --sums FILE --no-final FILE --commit REV [--repo DIR] --out FILE
  python robust_read.py check --record-robust FILE --queue-copy DIR [--repo DIR]
  python robust_read.py read --runs DIR --record-robust FILE --queue-copy DIR [--repo DIR] [--out FILE] [--tables FILE]
         [--stage2 F] [--c6-k2 F] [--replay F] [--record F] [--part4d F]
The order (ROBUST_READ_STEPS.txt): on the PC robust_copyback.sh records (records only, no value file); record; check;
only if check exits 0, robust_copyback.sh runs (the first value files) and read (the first to open one).
record: from the copy-back's final_sha256.txt (lines "<sha256>  <run>/final_00007630.pt") and no_final.txt ("<run>
<state>", state DIVERGED, GAP, DIVERGED+GAP, none or absent), each of the 33 robustness runs in exactly one, and the
commit they ran from: the record c6read.checks reads for the C6 robust group's 30 (the three s006_mtp_g1 runs, which the
onset rule alone reads, are in it too): the checkpoint hashes of the runs with a final (a run with none fails C6 check
2, so no C6 value of it is read), the runs with none (no_final_read says what the reading did with each), and the sha256 of
each C6 code file (c6_record.json's paths) at that commit, read with git show (git's location variables removed).
check: the records checks alone (code_check; exit 0 with one summary line, or "refused: ..." and exit 3). Opens no
value. From --queue-copy (the records phase): rc12.txt empty (no run directory under the PC's runs/SCREENS holds
rc12_eval.jsonl, C2); queue_sha256.txt naming exactly queue_screens.txt and every code list, each sha256 matching;
--record-robust a record object agreeing with final_sha256.txt and no_final.txt; every robustness run trained from one
commit whose code paths are 77ab43f's (queue sessions, the robust clone in state.txt, each session's code list, no list
of two starts, no list without a start line followed by a robustness train line).
read: every run directory is refused if one holds rc12_eval.jsonl (C2), and each run read is checked again. Then the
records checks above, then the run files: the value and marker files of the 60 runs under --runs are exactly the runs
phase's files_sha256.txt (in --queue-copy), each with its sha256; only then is any value opened. The k = 2 records
default to the committed files, pinned by sha256: screens/stage2_verdicts.json, c6_readings.json, base_replay.json,
c6_record.json (the C6 record of every run the stage 2 C6 queue scored) and E3's results_part4d.json; E3's
results.json (screens_lib.params) and results_part3.json are pinned too. --record-robust: the record of the 33
robustness runs (the C6 record of the robust group's 30 among them), written by "record".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import textwrap

import analyze as A
import analyze_lib as AL
import basereplay as B
import c6read as C6
import c6read_lib as C
import robust_read_lib as RL
import screens_lib as L
import stage2_report as S2

SX = L.HERE
PINS = {   # path: sha256 of each committed input
    os.path.join(SX, "stage2_verdicts.json"): "2096bdf63bdd9b73583397fced27f20490452dad163de9553aebec1f87a0c8a2",
    os.path.join(SX, "c6_readings.json"): "c66ae31a2adaf74407debed05b8d8c152dcd9f6525e01095cf90038d05f61baf",
    os.path.join(SX, "base_replay.json"): "35f5c7027b8afa722f9bd4f9d62020bb7a983385387e2f7f93e874263a6843d9",
    os.path.join(SX, "c6_record.json"): "7fde2d43c16b98f9e76338d542afc286b3fe6c2911745778e31dfe55c6b6c094",
    os.path.join(L.E3D, "results_part4d.json"): "8a2afd7daed170f2ebef4a9723a4dfe42f9e02aebf2b6d4e93b0e2190e3afb57",
    os.path.join(L.E3D, "results_part3.json"): "17b1614d0e0f26337c9e39cf7f91a7e5057c0155c84c110d9dc6f0ccd32bb71c",
}
STAGE2, C6K2, REPLAY, C6REC, PART4D, PART3 = PINS
ROBUST_C6 = [f.format(s) for s in RL.NEW_SEEDS for k, (_, a, b) in RL.CONTRASTS.items()
             for f in ((b, a) if k == "S005.forget" else (a,))]      # the C6 robust group's 30 runs (diag_runner)
FINAL = "final_00007630.pt"
ROBUST_RUNS = ROBUST_C6 + [f"s006_mtp_g1_s{s}" for s in RL.NEW_SEEDS]   # the 33 robustness runs the queue trained
# AMENDMENT SEEDS-103-105, CODE PATH AND C4's PAIRING: the code paths a SCREENS run reads must equal 77ab43f's (the
# launch guard tests/test_screens_robust_code.py: git ls-tree -r over these paths, "path blob" lines, sha256)
CODE_DIRS = ("harness", "data_prep", "tokenizer", "corpus")
CODE_E2 = tuple(f"experiments/E2_lr_transfer/{x}" for x in ("configs/base5m.yaml", "configs/engine.yaml", "preflight.py",
                                                            "queue_lib.sh", "bpb_lines.py"))
REGISTERED = ("77ab43f3ca836793d0cde94146c6dc18d1192fc5", 256,
              "71433bfb97b0de5907fafd5462576ca21ab01da58842d9708186baaf9419e260")


def pinned(path: str) -> dict:
    want = PINS.get(os.path.abspath(path))
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if want is not None and got != want:
        raise A.Refused(f"{os.path.basename(path)}: sha256 {got[:16]}..., want {want[:16]}... (the committed record)")
    if want is None:
        raise A.Refused(f"{path}: not a pinned input; the k = 2 records are read only from the committed files")
    return json.load(open(path))


def bpb_values(runs: str) -> dict:
    return {k: (cls, {s: A.final(runs, a.format(s)) for s in RL.SEEDS5}, {s: A.final(runs, b.format(s)) for s in RL.SEEDS5})
            for k, (cls, a, b) in RL.CONTRASTS.items()}


def verdict_part(runs: str, p1: dict, p3n: dict, u: float) -> dict:
    vals = bpb_values(runs)
    out = {"k5": RL.read_set(vals, RL.SEEDS5, p1, p3n, u, holm=True),
           "k3": RL.read_set(vals, RL.SEEDS3, p1, p3n, u, holm=False)}
    for blk in out.values():
        for c in blk["contrasts"].values():
            c["verdict_at_e3_mean"] = S2.at_e3_mean(c, p1) if c["readings"] else None
    return out


def onset_part(runs: str) -> dict:
    """AMENDMENT BASE-DIAG's ONSET RULE with k = 5 (analyze.onset_readings at seeds 101 to 105, S004 at its g 1 pick);
    S005 descriptive against its own BASE; S006's k = 5 EARLIER is a flag to Max, never the trigger."""
    p = {"seeds": {c: list(RL.SEEDS5) for c in ("same init", "SIA", "new init")}}
    on = A.onset_readings(runs, p, {"S004.canonac": 1.0})
    a = {s: A.onset_half(runs, f"s005_forget_g1_s{s}") for s in RL.SEEDS5}
    b = {s: A.onset_half(runs, f"s005_base_s{s}") for s in RL.SEEDS5}
    d = [a[s][1] - b[s][1] for s in RL.SEEDS5 if a[s][1] is not None and b[s][1] is not None]
    on["s005_descriptive"] = {"arm_onset_half": {s: a[s][1] for s in RL.SEEDS5},
                              "base_onset_half": {s: b[s][1] for s in RL.SEEDS5},
                              "states": {s: [a[s][0], b[s][0]] for s in RL.SEEDS5}, **AL.onset_descriptive(d)}
    early = on["contrasts"].get("S006.mtp", {}).get("label") == "EARLIER"
    on["s006_trigger"] = {"k5_earlier": early, "fires": False,
                          "flag": "S006 reads EARLIER at k = 5: a flag to Max; the FOLLOW-UP TRIGGER reads the "
                                  "registered k = 2 onset and does not fire on this alone" if early else None}
    return on


def c6_part(runs: str, k5: dict, part4d: dict, rec_old: dict, rec_new: dict) -> dict:
    """AMENDMENT C6-DIAG's CHECKS and READING RULE at seeds 101 to 105 (c6read's functions; PART 4d's SDs, df 7, by
    class); the robust group's runs are checked against rec_new, every other run against the committed record."""
    seeds = list(RL.SEEDS5)
    cr = {k: (k.split(".")[0], cls, (lambda s, f=a: f.format(s)), (lambda s, f=b: f.format(s)))
          for k, (cls, a, b) in RL.CONTRASTS.items()}
    names = sorted({f(s) for _, _, a, b in cr.values() for f in (a, b) for s in seeds} | set(C6.BASE5))
    chk = {n: C6.checks(runs, n, rec_new if n in ROBUST_C6 else rec_old) for n in names}
    ok = lambda n: chk[n]["ok"]  # noqa: E731
    out: dict = {"rule": "SCREENS.txt AMENDMENT C6-DIAG, READING RULE, at k = 5 (AMENDMENT SEEDS-103-105)",
                 "checks": chk, "records": {"robust group": rec_new.get("commit"), "other runs": rec_old.get("commit")},
                 "metrics": {}}
    classes = {k: v[1] for k, v in cr.items()}
    for m in C.RULED + ("HDn_asst", "HDn_user"):
        job = C6.P4.METRICS[m][0]
        vals = {k: tuple({s: C6.value(C6.load(runs, f(s), job), m) if ok(f(s)) else None for s in seeds} for f in (a, b))
                for k, (_, _, a, b) in cr.items()}
        noise = part4d["metrics"][m]["part1_5M"]["noise"]
        if m in C.RULED:
            out["metrics"][m] = {**C.read_metric(vals, classes, noise), "part4d_noise": noise}
        else:
            out["metrics"][m] = {"contrasts": {k: {**C.descriptive(C.paired(a, b)[1]), "arm": a, "base": b}
                                               for k, (a, b) in vals.items()}, "part4d_noise": noise}
    chat = k5["contrasts"]["S005.forget"].get("readings", {}).get("CHAT", {}).get("label")
    hd5 = out["metrics"]["HD_asst"]["contrasts"].get("S005.forget")
    out["s005_flag"] = {"chat_label": chat, "hd_asst_label": (hd5 or {}).get("label"),
                        "flagged": C.s005_flag(chat or "", hd5)}
    out["scorer_replay"] = {m: part4d["metrics"][m]["part1_5M"].get("scorer_replay") for m in C6.P4.METRICS}
    rep = C6.reported(runs, cr, seeds, ok)
    sp = rep.get("s001_sink_paired")
    if sp:
        per = sp["gate_on_minus_off_per_seed"]
        nl = len(sp["seeds_negative_per_layer"])
        sp["seeds_positive_per_layer"] = [[s for s in seeds if per[s] and per[s][i] > 0] for i in range(nl)]
    out["reported"] = rep
    return out


def replay_part(k5: dict, onsets: dict, replay: dict) -> dict:
    """BASE REPLAY at k = 5: every shared-BASE arm's k = 5 reading with each d_s moved by -D(r) at all five seeds
    (basereplay.relabel at the reading's SD); each k = 5 onset with BASE moved by D_onset; S005 not applicable."""
    dmap = {k: r["D"]["value"] if isinstance(r.get("D"), dict) else None for k, r in replay["readings"].items()}
    labels = {k: B.relabel(c, dmap) if k in RL.SHARED else "not applicable" for k, c in k5["contrasts"].items()}
    on = {k: B.relabel_onset(o, replay["D_onset"]) for k, o in onsets["contrasts"].items()}
    return {"rule": "SCREENS.txt AMENDMENT BASE-REPLAY, LABEL, at k = 5", "D": dmap, "D_onset": replay["D_onset"],
            "labels": labels, "onset_labels": on}


def onset_label(o: dict) -> str:
    return o.get("label") or o.get("reading", "not read")


def no_final_read(runs: str, no_final: dict, v: dict, onsets: dict, checks: dict) -> dict:
    """What this reading did with each robustness run that has no final checkpoint on the PC, taken from the reading's
    own blocks, never from a rule's wording: {run: {"state", "c7", "onset", "c6"}}.
    c7: the fate of the run's seed in its C7 contrast, from the k = 5 block (the seed is in both seed sets and its fate
    is the same in both): missing, dropped with its diverged BASE, scored +inf (a diverged arm) or read; then every
    block (k = 5, k = 3) in which the contrast is left with fewer than 2 seeds and so reads no seed at all. S006's g 1
    run is in no C7 contrast.
    onset: where the onset rule reads the run (the onset arms and S005's pair): analyze.onset_half's state of it, and
    whether the run it is paired with at that seed (the arm's BASE; in S005 the other of the pair) has an onset in the
    onset block, since a difference is read at a seed only when both have one.
    c6: C6-DIAG's checks of the run (no run of the robust group passes them without its final in the record)."""
    sd, (arm5, base5) = onsets["s005_descriptive"], RL.CONTRASTS["S005.forget"][1:]
    out = {}
    for run, state in sorted(no_final.items()):
        s = int(run.rsplit("_s", 1)[1])
        c7 = "does not read this run"
        for key, (_, a, b) in RL.CONTRASTS.items():
            if run not in (a.format(s), b.format(s)):
                continue
            c, f = v["k5"]["contrasts"][key], A.final(runs, run)
            if s in c["seeds_missing"]:
                c7 = f"seed {s} is missing from {key}"
            elif s in c["dropped_base_diverged"]:
                c7 = f"seed {s} is dropped from {key} (its BASE diverged)"
            elif f and f.get("diverged"):
                c7 = f"seed {s} scores +inf in {key} (diverged, never dropped)"
            else:
                c7 = f"seed {s} is read in {key} (its bpb.jsonl holds its final rows)"
            few = [f"k = {v[blk]['k']}" for blk in ("k5", "k3") if not v[blk]["contrasts"][key]["readings"]]
            if few:
                c7 += f"; at {' and '.join(few)} {key} has fewer than 2 seeds left and reads no seed"
        pair, read = None, False
        for c in onsets["contrasts"].values():
            if run in c.get("runs", []):
                pair, read = c["base_onset_half"][s], True
        if run in (arm5.format(s), base5.format(s)):
            pair, read = sd["base_onset_half" if run == arm5.format(s) else "arm_onset_half"][s], True
        st = A.onset_half(runs, run)[0] if read else None
        onset = ("does not read this run" if st is None else f"has no onset of it ({st})" if st != "ok" else
                 "reads its onset" if pair is not None else
                 f"has its onset, but the run it is paired with at seed {s} has none: no difference is read there")
        ck = checks.get(run)
        c6 = "does not read this run" if ck is None else "reads it" if ck["ok"] else "reads no value of it"
        out[run] = {"state": state, "c7": c7, "onset": onset, "c6": c6}
    return out

def no_final_flag(run: str, how: dict) -> str:
    """The flag to Max for one run with no final checkpoint: its state on the PC and what each rule did with it."""
    return (f"{run}: no final checkpoint on the PC ({how['state']}). C7: {how['c7']}. Onset rule: {how['onset']}. "
            f"C6: {how['c6']}.")

def table(k2: dict, c6k2: dict, v: dict, onsets: dict, c6: dict, rp: dict, nfr: dict) -> dict:
    """The AGREE / DISAGREE table. nfr: no_final_read's account of the runs with no final checkpoint on the PC (the
    copy-back's no_final.txt, through the record), each a flag to Max."""
    rows = {}
    flags = [no_final_flag(n, h) for n, h in sorted(nfr.items())]
    for k in RL.CONTRASTS:
        c2, c5, c3 = k2["contrasts"][k], v["k5"]["contrasts"][k], v["k3"]["contrasts"][k]
        r = {"k2": c2["verdict"], "k5": c5["verdict"], "k5_labels": c5["labels"], "k5_holm": c5["holm"],
             "k3": c3["verdict"], "k3_labels": c3["labels"], "replay_k5": rp["labels"][k],
             "at_k5": RL.verdict_agree(c2["verdict"], c5["verdict"], "k = 5", k),
             "at_k3": RL.verdict_agree(c2["verdict"], c3["verdict"], "k = 3", k)}
        rows[k] = r
        flags += [f"{k}: {r[x]['says']}; {r[x]['would_change']}" for x in ("at_k5", "at_k3") if r[x]["agree"] == "DISAGREE"]
    ons = {}
    for k in RL.ONSET_KEYS:
        a, b = onset_label(k2["onsets"]["contrasts"][k]), onset_label(onsets["contrasts"][k])
        ons[k] = {"k2": a, "k5": b, "replay_k5": rp["onset_labels"][k],
                  **RL.label_agree(a, b, f"{k} onset", RL.ONSET_DECIDED[k])}
        if ons[k]["agree"] == "DISAGREE":
            flags.append(f"{ons[k]['says']}; {ons[k]['would_change']}")
    if onsets["s006_trigger"]["flag"]:
        flags.append(onsets["s006_trigger"]["flag"])
    c6r = {}
    for m in C.RULED:
        for k in RL.CONTRASTS:
            a = c6k2["metrics"][m]["contrasts"][k]
            b = c6["metrics"][m]["contrasts"][k]
            la, lb = a.get("label") or a["reading"], b.get("label") or b["reading"]
            x = c6r[f"{m} {k}"] = {"k2": la, "k5": lb, "k5_labels": b.get("labels", []), "k5_holm": b.get("holm"),
                                   **RL.label_agree(la, lb, f"{k} {m}", RL.c6_decided(m, k))}
            if x["agree"] == "DISAGREE":
                flags.append(f"{x['says']}; {x['would_change']}")
    f2, f5 = c6k2["s005_flag"]["flagged"], c6["s005_flag"]["flagged"]
    s5 = RL.label_agree("flagged" if f2 else "not flagged", "flagged" if f5 else "not flagged", "S005's FLAG",
                        RL.S005_FLAG_DECIDED)
    if s5["agree"] == "DISAGREE":
        flags.append(f"{s5['says']}; {s5['would_change']}")
    return {"verdicts": rows, "onsets": ons, "c6": c6r, "s005_flag": s5,
            "no_final": {n: h["state"] for n, h in sorted(nfr.items())}, "no_final_read": dict(sorted(nfr.items())),
            "flags_to_max": flags, "note": "nothing is adopted or dropped on the robustness reading alone; each flag goes to Max"}


WIDTH = 150         # no printed line is longer


def fit(line: str, sub: str = "      ") -> list:
    """One printed line, wrapped at spaces to WIDTH characters, each continuation line indented by sub."""
    if len(line) <= WIDTH:
        return [line]
    return textwrap.wrap(line, WIDTH, subsequent_indent=sub, break_long_words=False, break_on_hyphens=False)


def labels_text(xs: list) -> str:
    return "; ".join(xs) if xs else "none"


def text(t: dict) -> str:
    out = ["AGREE / DISAGREE (SCREENS.txt AMENDMENT SEEDS-103-105; the k = 2 verdicts stand)",
           f"{'arm':18}{'k = 2':12}{'k = 5':12}{'':10}{'k = 3':12}{'':10}{'Holm k = 5':15}BASE replay k = 5",
           "  (under each arm its labels at k = 5 and at k = 3, reported beside the verdict; AGREE compares the verdict alone)"]
    for k, r in t["verdicts"].items():
        out += fit(f"{k:18}{r['k2']:12}{r['k5']:12}{r['at_k5']['agree']:10}{r['k3']:12}{r['at_k3']['agree']:10}"
                   f"{str(r['k5_holm']):15}{r['replay_k5']}")
        out += fit(f"    k = 5 labels: {labels_text(r['k5_labels'])}")
        out += fit(f"    k = 3 labels: {labels_text(r['k3_labels'])}")
    out.append(f"{'onsets (k = 2 / k = 5)':52}BASE replay k = 5")
    for k, r in t["onsets"].items():
        out += fit(f"  {k:16}{r['k2']:12}{r['k5']:12}{r['agree']:10}{r['replay_k5']}")
    out.append(f"{'C6 (k = 2 / k = 5)':64}{'Holm k = 5':15}k = 5 labels")
    for k, r in t["c6"].items():
        out += fit(f"  {k:28}{r['k2']:12}{r['k5']:12}{r['agree']:10}{str(r['k5_holm']):15}{labels_text(r['k5_labels'])}")
    out += fit(f"  {t['s005_flag']['says']} ({t['s005_flag']['agree']})")
    out.append("RUNS WITH NO FINAL CHECKPOINT" + ("" if t["no_final"] else ": none"))
    out += [f"  {n}: {st}" for n, st in t["no_final"].items()]
    out.append("FLAGS TO MAX" + ("" if t["flags_to_max"] else ": none"))
    for f in t["flags_to_max"]:
        out += fit(f"  {f}", "    ")
    return "\n".join(out) + "\n"


def read(runs: str, rec_new: dict, copy: str, stage2: str = STAGE2, c6k2: str = C6K2, replay: str = REPLAY,
         record: str = C6REC, part4d: str = PART4D, repo: str = L.ROOT, want: tuple | None = None) -> dict:
    A.rc12_guard(runs)
    code = code_check(copy, repo, rec_new, want)             # before any value is opened
    code["run_files"] = files_check(runs, copy)
    k2, c2, rp2, rec_old, p4 = (pinned(x) for x in (stage2, c6k2, replay, record, part4d))
    p = L.params()                                   # E3 results.json pinned by sha256 (screens_lib)
    e3 = json.load(open(os.path.join(L.E3D, "results.json")))
    p1, u = e3["noise_5M_250M"], p["u"]
    p3n = RL.init_noise(pinned(PART3)["rule1"], p1)
    v = verdict_part(runs, p1, p3n, u)
    on = onset_part(runs)
    c6 = c6_part(runs, v["k5"], p4, rec_old, rec_new)
    rp = replay_part(v["k5"], on, rp2)
    return {"rule": "SCREENS.txt AMENDMENT SEEDS-103-105, THE ROBUSTNESS READING; AMENDMENT NEW-INIT-SD ANSWER",
            "code_records": code, "verdicts": v, "onsets": on, "c6": c6, "base_replay": rp,
            "table": table(k2, c2, v, on, c6, rp, no_final_read(runs, code["no_final"], v, on, c6["checks"]))}


def in_scope(path: str) -> bool:
    return path in CODE_E2 or path.split("/", 1)[0] in CODE_DIRS


def tree_rows(repo: str, rev: str) -> dict:
    out = git(repo, "ls-tree", "-r", rev, "--", *CODE_DIRS, *CODE_E2).decode()
    return {ln.split("\t", 1)[1]: ln.split()[2] for ln in out.splitlines()}


def digest(rows: dict) -> tuple:
    return len(rows), hashlib.sha256("".join(f"{p} {b}\n" for p, b in sorted(rows.items())).encode()).hexdigest()


RECORD_KEYS = (("commit", str), ("ckpt_sha256", dict), ("code_sha256", dict), ("no_final", dict))


def queue_records(copy: str) -> tuple:
    """The copy-back's records phase in --queue-copy, each checked before anything in it is parsed: rc12.txt empty;
    queue_sha256.txt naming exactly queue_screens.txt and every file in code_lists/, each sha256 matching. ->
    (queue log text, state.txt text, the code list names, final_sha256.txt text, no_final.txt text)."""
    try:
        rc12 = open(os.path.join(copy, "rc12.txt"), encoding="utf-8").read().split()
        lists = sorted(os.listdir(os.path.join(copy, "code_lists")))
        sums = open(os.path.join(copy, "queue_sha256.txt"), encoding="utf-8").read()
        got = {}
        for ln in sums.split("\n"):
            if not ln:
                continue
            m = re.fullmatch(r"([0-9a-f]{64}) [ *](\S+)", ln)
            if not m or m.group(2) in got:
                raise A.Refused(f"queue code records: queue_sha256.txt: not a sha256sum line, or a path twice: {ln[:80]}")
            got[m.group(2)] = m.group(1)
        want = ["queue_screens.txt"] + [f"code_lists/{n}" for n in lists]
        if sorted(got) != sorted(want):
            raise A.Refused(f"queue code records: queue_sha256.txt names {sorted(got)}, the copy holds {sorted(want)}")
        for p, h in sorted(got.items()):
            if hashlib.sha256(open(os.path.join(copy, p), "rb").read()).hexdigest() != h:
                raise A.Refused(f"queue code records: {p}: sha256 is not queue_sha256.txt's")
        log = open(os.path.join(copy, "queue_screens.txt"), encoding="utf-8", newline="").read()     # bytes as written
        state = open(os.path.join(copy, "state.txt"), encoding="utf-8").read()
        finals = open(os.path.join(copy, "final_sha256.txt"), encoding="utf-8").read()
        nofin = open(os.path.join(copy, "no_final.txt"), encoding="utf-8").read()
    except (OSError, UnicodeError) as e:
        raise A.Refused(f"queue code records: {e}")
    if rc12:
        raise A.Refused(f"queue code records: rc12.txt lists run directories holding rc12_eval.jsonl (C2): {rc12}")
    return log, state, lists, finals, nofin


def code_check(copy: str, repo: str, rec_new, want: tuple | None = None) -> dict:
    """The reading fails closed unless every robustness run's recorded code is the registered tree. From the copy-back's
    records (queue_records: rc12.txt empty, queue_sha256.txt whole): (0) --record-robust is a record object that
    agrees with the copy's final_sha256.txt and no_final.txt; (1) each of the 33 runs has a train line, and every
    queue session that trained it ran plan robustness_k5.txt from one code commit; (2) that commit's code paths give
    77ab43f's digest by git ls-tree; (3) it is a robust clone's HEAD in state.txt; (4) the code list each such session
    wrote equals 77ab43f's files (sha256 of git show) over the code paths; no list is the list of two starts, and no
    list whose start line is not in the log is followed by a robustness train line of the session it falls in; (5) the
    robust C6 record names that commit."""
    ref, n, dig = want or REGISTERED
    if not isinstance(rec_new, dict) or any(not isinstance(rec_new.get(k), t) for k, t in RECORD_KEYS):
        raise A.Refused("--record-robust: not a record object with commit, ckpt_sha256, code_sha256 and no_final")
    log, state, lists, finals, nofin = queue_records(copy)
    if (rec_new["ckpt_sha256"], rec_new["no_final"]) != (parse_finals(finals), parse_no_final(nofin)):
        raise A.Refused("--record-robust: its ckpt_sha256 or no_final is not the copy's final_sha256.txt and "
                        "no_final.txt (a stale or hand-made record)")
    covers(rec_new["ckpt_sha256"], rec_new["no_final"], "--record-robust and the copy")       # as record holds them
    sessions = RL.queue_sessions(log)
    per, bad = RL.run_commits(sessions, ROBUST_RUNS)
    bad += RL.hidden_train_lines(log, ROBUST_RUNS)
    commits = sorted({c for v in per.values() for _, c in v if c})
    for c in commits:
        if digest(tree_rows(repo, c)) != (n, dig):
            bad.append(f"commit {c[:12]}: its code paths differ from {ref[:7]}'s")
    clones = RL.state_clones(state)
    bad += [f"commit {c[:12]}: not a robust clone's HEAD in state.txt" for c in commits if c not in clones]
    if [c[:7] for c in commits] != [rec_new["commit"]]:
        bad.append(f"the robust C6 record's commit {rec_new['commit']} is not the queue's {[c[:7] for c in commits]}")
    reg = tree_rows(repo, ref)
    if digest(reg) != (n, dig):
        bad.append(f"{ref[:7]}'s code paths do not give the registered digest")
    files = {p: hashlib.sha256(git(repo, "show", f"{ref}:{p}")).hexdigest() for p in reg if RL.listed_by_queue(p)}
    matched, lbad = RL.list_problems(sessions, lists, ROBUST_RUNS)
    bad += lbad
    used = []
    for i, se in enumerate(sessions):
        if not set(se["trained"]) & set(ROBUST_RUNS):
            continue
        if se.get("unparsed"):
            bad.append(f"queue start {se['time']}: the start line does not parse")
            continue
        name = matched.get(i)
        if name is None:
            bad.append(f"queue start {se['time']}: no code_sha256 list written for it")
            continue
        used.append(name)
        try:
            got = RL.parse_code_list(open(os.path.join(copy, "code_lists", name), encoding="utf-8").read())
        except (OSError, UnicodeError, ValueError) as e:
            bad.append(f"{name}: {e}")
            continue
        bad += [f"{name}: {x}" for x in RL.compare_code_list(got, files, in_scope)]
    if bad:
        raise A.Refused(f"queue code records ({len(bad)}): " + "; ".join(bad[:12]))
    return {"rule": "SCREENS.txt AMENDMENT SEEDS-103-105, CODE PATH AND C4's PAIRING, at reading time", "ok": True,
            "commit": commits[0], "registered": ref, "runs": len(per), "code_lists": used,
            "sessions": [{k: se[k] for k in ("time", "plan", "commit")} for se in sessions
                         if set(se["trained"]) & set(ROBUST_RUNS)], "no_final": dict(rec_new["no_final"])}


def git(repo: str, *a: str) -> bytes:
    env = {k: x for k, x in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run(["git", "-C", repo, *a], capture_output=True, env=env)
    if r.returncode:
        raise A.Refused(f"git {' '.join(a)}: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


NO_FINAL = ("DIVERGED", "GAP", "DIVERGED+GAP", "none", "absent")     # robust_copyback.sh records' states


def parse_finals(text: str) -> dict:
    """final_sha256.txt (sha256sum lines "<sha256>  <run>/final_00007630.pt", blank lines skipped) -> {run: sha256}."""
    ck = {}
    for ln in text.split("\n"):
        if not ln.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64}) [ *]([^/\s]+)/(\S+)", ln.rstrip("\r"))
        if not m or m.group(3) != FINAL:
            raise A.Refused(f"--sums: not a sha256sum line of a {FINAL}: {ln.strip()[:80]}")
        if m.group(2) in ck:
            raise A.Refused(f"--sums: {m.group(2)} twice")
        ck[m.group(2)] = m.group(1)
    return dict(sorted(ck.items()))


def parse_no_final(text: str) -> dict:
    """no_final.txt ("<run> <state>" lines, blank lines skipped) -> {run: state}."""
    out = {}
    for ln in text.split("\n"):
        if not ln.strip():
            continue
        m = re.fullmatch(r"(\S+) (\S+)", ln.rstrip("\r"))
        if not m or m.group(2) not in NO_FINAL:
            raise A.Refused(f"--no-final: not a line \"<run> <state>\" with a state of {list(NO_FINAL)}: {ln.strip()[:80]}")
        if m.group(1) in out:
            raise A.Refused(f"--no-final: {m.group(1)} twice")
        out[m.group(1)] = m.group(2)
    return dict(sorted(out.items()))


def covers(ck: dict, nf: dict, what: str) -> None:
    """Each of the 33 robustness runs the queue trained is in exactly one of ck (a final checkpoint) and nf (none)."""
    both, seen = sorted(set(ck) & set(nf)), set(ck) | set(nf)
    miss, extra = sorted(set(ROBUST_RUNS) - seen), sorted(seen - set(ROBUST_RUNS))
    if miss or extra or both:
        raise A.Refused(f"{what}: missing {miss}, not a robustness run {extra}, in both {both}")


def record(sums: str, rev: str, repo: str, paths: list[str], no_final: str) -> dict:
    try:
        ck, nf = parse_finals(open(sums, encoding="utf-8").read()), parse_no_final(open(no_final, encoding="utf-8").read())
    except (OSError, UnicodeError) as e:
        raise A.Refused(f"record: {e}")
    covers(ck, nf, "--sums and --no-final")
    full = git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip()
    code = {q: hashlib.sha256(git(repo, "show", f"{full}:{q}")).hexdigest() for q in paths}
    return {"ckpt_sha256": ck, "code_sha256": code, "commit": full[:7], "no_final": nf}


VALUE_FILES = ("bpb.jsonl", "diag.jsonl", "log.jsonl", "DIVERGED", "GAP", "rc12_eval.jsonl")
READ_RUNS = [f"{a}_s{s}" for s in RL.SEEDS5 for a in ("base", "s005_base", "s001_nogate_g1", "s002_novres_g1",
             "s002_noqknorm_g1", "s002_nonormscale_g1", "s003_adamw_e3_r2", "s004_canonac_g1", "s005_forget_g1",
             "s006_mtp_g2", "s006_mtp_g1", "s007_smear_g1")]     # robust_copyback.sh's 60: every run the reading opens


def files_check(runs: str, copy: str) -> int:
    """The runs phase, before any value is opened: the value and marker files of the 60 runs under --runs are exactly
    the copy's files_sha256.txt, each with its sha256 (a half-extracted tar, or a file the PC did not send, refuses)."""
    want = {}
    try:
        for ln in open(os.path.join(copy, "files_sha256.txt"), encoding="utf-8").read().split("\n"):
            if not ln:
                continue
            m = re.fullmatch(r"([0-9a-f]{64}) [ *]((\S+?)/(?:c6/[^/\s]+\.json|[^/\s]+))", ln)
            if not m or m.group(3) not in READ_RUNS or m.group(2) in want or not (
                    "/c6/" in m.group(2) or m.group(2).split("/")[1] in VALUE_FILES):
                raise A.Refused(f"files_sha256.txt: not a line of a file the copy-back tars: {ln[:80]}")
            want[m.group(2)] = m.group(1)
        have = set()
        for r in READ_RUNS:
            have |= {f"{r}/{f}" for f in VALUE_FILES if os.path.lexists(os.path.join(runs, r, f))}
            c6 = os.path.join(runs, r, "c6")
            have |= {f"{r}/c6/{f}" for f in (os.listdir(c6) if os.path.isdir(c6) else []) if f.endswith(".json")}
        bad = [f"{p}: listed, not under --runs" for p in sorted(set(want) - have)]
        bad += [f"{p}: under --runs, not listed" for p in sorted(have - set(want))]
        bad += [f"{p}: sha256 is not files_sha256.txt's" for p in sorted(set(want) & have)
                if hashlib.sha256(open(os.path.join(runs, p), "rb").read()).hexdigest() != want[p]]
    except (OSError, UnicodeError) as e:
        raise A.Refused(f"run files: {e}")
    if bad:
        raise A.Refused(f"run files ({len(bad)}): " + "; ".join(bad[:12]))
    return len(want)


def load_record(path: str):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise A.Refused(f"--record-robust: {e}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--runs", required=True)
    r.add_argument("--record-robust", required=True)
    r.add_argument("--queue-copy", required=True)
    r.add_argument("--repo", default=L.ROOT)
    for k, d in (("--stage2", STAGE2), ("--c6-k2", C6K2), ("--replay", REPLAY), ("--record", C6REC),
                 ("--part4d", PART4D), ("--out", None), ("--tables", None)):
        r.add_argument(k, default=d)
    k = sub.add_parser("check")
    k.add_argument("--record-robust", required=True)
    k.add_argument("--queue-copy", required=True)
    k.add_argument("--repo", default=L.ROOT)
    c = sub.add_parser("record")
    c.add_argument("--sums", required=True)
    c.add_argument("--no-final", required=True)
    c.add_argument("--commit", required=True)
    c.add_argument("--repo", default=L.ROOT)
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "record":
            paths = sorted(pinned(C6REC)["code_sha256"])
            res = record(a.sums, a.commit, a.repo, paths, a.no_final)
            open(a.out, "w").write(json.dumps(res, indent=1, sort_keys=True) + "\n")
            return 0
        if a.cmd == "check":
            g = code_check(a.queue_copy, a.repo, load_record(a.record_robust))
            print(f"check passed: commit {g['commit']}, runs {g['runs']}, sessions {len(g['sessions'])}, lists compared "
                  f"{len(g['code_lists'])}, no-final runs {len(g['no_final'])} {sorted(g['no_final'])}")
            return 0
        res = read(a.runs, load_record(a.record_robust), a.queue_copy, a.stage2, a.c6_k2, a.replay, a.record, a.part4d,
                   a.repo)
    except A.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    txt = json.dumps(res, indent=1, sort_keys=True, default=str)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    if a.tables:
        open(a.tables, "w").write(text(res["table"]))
    if not a.out:
        print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
