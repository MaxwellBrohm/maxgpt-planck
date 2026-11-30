"""SCREENS.txt AMENDMENT SEEDS-103-105, THE ROBUSTNESS READING, with AMENDMENT NEW-INIT-SD ANSWER, as pure functions
(robust_read.py does the I/O). Written 2026-11-29, before any robustness value was read or copied to this machine.

  C7 at k = 5 (seeds 101 to 105) and at k = 3 (seeds 103 to 105, no Holm), each arm against its BASE at those seeds,
  through analyze_lib's contrast (C7's labels, the arm verdicts, DIVERGENCE, CCCC-ONLY) with the SD by C4 class:
    same init  SD_d (E3 Part 1, df 7)            SIA  u x SD_d (u = 1.3533, df 7)
    new init   sqrt(2) x sigma_init (E3 Part 3 results_part3.json rule1 "same stream, new init", df 4) carries the
               labels (Max's answer); sqrt(2) x sigma_seed (Part 1, df 7) is reported beside it, no rule.
  C4's checks at the reading's seeds: same init per arm (df k - 1), pooled SIA over every SIA arm (df sum of k - 1). A
  failed check re-reads at the new-init SD (sigma_init), labelled "noise check failed" or "noise check failed (pooled
  SIA)", plus "underpowered" only when that SD is larger than the one the arm was read at, on F(CHAT) or F(PROSE)
  (AUDIT CORRECTIONS (1)); beside each re-read, reported with no rule: the reading at sqrt(2) x sigma_seed and the
  reading at the SD it replaced.
  Holm over the contrasts read at k = 5 (two-sided p of F(CHAT) on the t of the SD that labels it). The AGREE /
  DISAGREE wording of DISAGREEMENT, REPORTED PLAINLY IN BOTH DIRECTIONS. Stdlib only.
"""
from __future__ import annotations

import datetime
import math
import re

import analyze_lib as AL

SEEDS5, SEEDS3 = (101, 102, 103, 104, 105), (103, 104, 105)
NEW_SEEDS = SEEDS3
NI = "same stream, new init"                      # E3 Part 3 rule1's class for an init bet
FAILED_SAME, FAILED_POOLED = "noise check failed", "noise check failed (pooled SIA)"
DECIDED = ("CHAT", "PROSE")
# key: (C4 class, arm run, BASE run) at the recorded picks (STAGE 1 VERDICTS, STAGE 2 VERDICTS; AMENDMENT SEEDS-103-105)
CONTRASTS = {
    "S001.nogate": ("new init", "s001_nogate_g1_s{}", "base_s{}"),
    "S002.novres": ("SIA", "s002_novres_g1_s{}", "base_s{}"),
    "S002.noqknorm": ("SIA", "s002_noqknorm_g1_s{}", "base_s{}"),
    "S002.nonormscale": ("SIA", "s002_nonormscale_g1_s{}", "base_s{}"),
    "S003.adamw": ("same init", "s003_adamw_e3_r2_s{}", "base_s{}"),
    "S004.canonac": ("SIA", "s004_canonac_g1_s{}", "base_s{}"),
    "S005.forget": ("SIA", "s005_forget_g1_s{}", "s005_base_s{}"),
    "S006.mtp": ("SIA", "s006_mtp_g2_s{}", "base_s{}"),
    "S007.smear": ("SIA", "s007_smear_g1_s{}", "base_s{}"),
}
SHARED = tuple(k for k, v in CONTRASTS.items() if v[2] == "base_s{}")   # every arm but S005 (BASE REPLAY at k = 5)
ONSET_KEYS = ("S004.canonac", "S006.mtp", "S007.smear")


def init_noise(rule1: dict, part1: dict) -> dict:
    """E3 Part 3's new-init reference in analyze_lib's noise shape: its "new init" SD is sqrt(2) x sigma_seed_rel, so
    sigma_seed_rel here is ref_rel / sqrt(2), i.e. sigma_init; df is Part 3's (4). SD_d_rel is Part 1's (never used
    for a new-init SD; analyze_lib.sd_ref reads it while building its table)."""
    return {m: {"sigma_seed_rel": rule1[m][NI]["ref_rel"] / math.sqrt(2), "df": int(rule1[m][NI]["df"]),
                "SD_d_rel": part1[m]["SD_d_rel"]} for m in AL.METRICS.values()}


def summary(c: dict) -> dict:
    """A contrast's verdict, labels and per-metric numbers (for the readings reported beside, no rule)."""
    keep = ("label", "d", "dbar", "thr", "delta", "sd_ref", "df", "p_two_sided")
    return {"verdict": c["verdict"], "labels": c["labels"],
            "readings": {k: {f: r[f] for f in keep} for k, r in c["readings"].items()}}


def read_one(arm: dict, base: dict, cls: str, p1: dict, p3n: dict, u: float) -> dict:
    """C7 for one arm at the SD that labels it; a new-init arm also at sqrt(2) x sigma_seed beside it."""
    c = AL.contrast(arm, base, cls, p3n if cls == "new init" else p1, u)
    c["sd_source"] = "sqrt(2) x sigma_init (E3 Part 3, df 4)" if cls == "new init" else f"{cls} (E3 Part 1, df 7)"
    if cls == "new init" and c["readings"]:
        c["beside_sigma_seed"] = summary(AL.contrast(arm, base, cls, p1, u))
    return c


def reread(c: dict, arm: dict, base: dict, p1: dict, p3n: dict, u: float, why: str) -> dict:
    """C4's re-read at the new-init SD (sigma_init); "underpowered" only if it is the larger on CHAT or PROSE."""
    r = AL.contrast(arm, base, "new init", p3n, u)
    larger = {k: r["readings"][k]["sd_ref"] > c["readings"][k]["sd_ref"] for k in DECIDED}
    r.update(class_registered=c["class"], sd_source="sqrt(2) x sigma_init (E3 Part 3, df 4)",
             sd_ref_registered={k: x["sd_ref"] for k, x in c["readings"].items()}, reread_sd_larger=larger,
             beside_sigma_seed=summary(AL.contrast(arm, base, "new init", p1, u)), at_registered_sd=summary(c))
    r["labels"] = r["labels"] + [why] + (["underpowered"] if any(larger.values()) else []) + \
        [x for x in c["labels"] if x.startswith("seeds missing")]
    r["seeds_missing"] = c.get("seeds_missing", [])
    return r


def read_set(vals: dict, seeds: tuple, p1: dict, p3n: dict, u: float, holm: bool) -> dict:
    """vals {key: (class, arm {seed: v or None}, BASE {seed: v or None})} -> the robustness reading at these seeds:
    C7 per arm, C4's checks and re-reads, and (holm True) Holm over every contrast read."""
    res, kept = {}, {}
    for key, (cls, arm, base) in vals.items():
        a = {s: arm[s] for s in seeds if arm.get(s) is not None}
        b = {s: base[s] for s in seeds if base.get(s) is not None}
        miss = [s for s in seeds if arm.get(s) is None or base.get(s) is None]
        c = read_one(a, b, cls, p1, p3n, u)
        c["seeds_missing"] = miss
        if miss:
            c["labels"] = c["labels"] + [f"seeds missing {miss}"]
        res[key], kept[key] = c, (a, b)
    checks: dict = {}
    for key, c in list(res.items()):
        if c["class"] == "same init" and c["readings"]:
            chk = checks[key] = AL.same_init_check(c, p1)
            if not all(x["ok"] for x in chk.values()):
                res[key] = reread(c, *kept[key], p1, p3n, u, FAILED_SAME)
            res[key]["noise_check"] = chk
    sia = [k for k, c in res.items() if c["class"] == "SIA" and c["readings"]]
    pooled = AL.pooled_sia_check([res[k] for k in sia], p1, u)
    if not all(x["ok"] for x in pooled.values()):
        for k in sia:
            res[k] = reread(res[k], *kept[k], p1, p3n, u, FAILED_POOLED)
    ps = {k: c["readings"]["CHAT"]["p_two_sided"] for k, c in res.items() if c["readings"]} if holm else {}
    hm = AL.holm(ps)
    for k, c in res.items():
        c["holm"] = None if k not in hm else ("holds" if hm[k] else "does not hold")
    return {"seeds": list(seeds), "k": len(seeds), "contrasts": res, "same_init_checks": checks,
            "pooled_sia_check": pooled, "holm_family": sorted(ps)}


# What a k = 2 REJECT ended, from the registered record (STAGE 1 VERDICTS' and STAGE 2 VERDICTS' consequences)
REJECT_ENDED = {
    "S002.novres": "S002 novres's REJECT: value residual stays in the baseline; no 30M arm removing it alone is queued "
                   "under row 19 (STAGE 1 VERDICTS)",
    "S003.adamw": "S003's REJECT: row 19's 30M check drops its AdamW arm, and a later optimizer flip at larger size is "
                  "not looked for (STAGE 1 VERDICTS)",
    "S006.mtp": "S006's REJECT: P-105 failed at 5M in this form (one t+2 head, weight decaying with the LR), never "
                "\"P-105 failed\" (STAGE 2 VERDICTS)",
}
# What each label decided at k = 2, from the registration (AMENDMENT BASE-DIAG's ONSET RULE, the screens' notes,
# AMENDMENT C6-DIAG's READING RULE, STAGE 2 VERDICTS)
ONSET_DECIDED = {
    "S004.canonac": "at k = 2 this onset was reported beside S004's verdict and changed no verdict (AMENDMENT BASE-DIAG, "
                    "ONSET RULE; S004's ONSET READING), so no registered consequence moves; reported to Max",
    "S006.mtp": "at k = 2 this onset (S006's Q2) decided its FOLLOW-UP TRIGGER and its ledger wording: only EARLIER "
                "pre-registers the three arms (the NTP-to-MTP curriculum, two aux heads, 20M) and makes the row "
                "\"earlier induction at a loss cost at 5M\"; the trigger reads the registered k = 2 onset, so neither "
                "moves on this reading alone; Max decides",
    "S007.smear": "at k = 2 this onset (S007's Q2) gave no reason to take S007's TIE to 20M (Q2 and, after the lock, "
                  "Tier 0 decide that); whether this reading gives one is Max's decision",
}
C6_DECIDED = ("at k = 2 this label was report-only and changed no verdict (AMENDMENT C6-DIAG, READING RULE), so no "
              "registered consequence moves; reported to Max")
C6_S005_HD = ("at k = 2 this label fed S005's FLAG (BETTER on CHAT with LOWER HD_asst) on S005's NOMINATE; the "
              "S005's FLAG line says whether the FLAG moves; reported to Max")
S005_FLAG_DECIDED = ("at k = 2 the FLAG marked S005's NOMINATE (P-020 a 5M loss candidate, FLAGGED for lower HD_asst; its "
                     "behaviour test PLAN 3d at 30M; nothing adopted, STAGE 2 VERDICTS); whether the flag is carried is "
                     "Max's decision")


def c6_decided(metric: str, key: str) -> str:
    return C6_S005_HD if (metric, key) == ("HD_asst", "S005.forget") else C6_DECIDED


def verdict_agree(k2: str, kx: str, at: str, key: str | None = None) -> dict:
    """DISAGREEMENT, REPORTED PLAINLY IN BOTH DIRECTIONS, for one arm's verdict read again at k = 5 or k = 3."""
    if kx == k2:
        return {"agree": "AGREE", "says": f"{k2} at k = 2 and at {at}", "would_change": None}
    if k2 == "NOMINATE":
        return {"agree": "DISAGREE", "says": f"k = 2 NOMINATE not confirmed at {at} (reads {kx})",
                "would_change": "the 20 to 30M confirmation its k = 2 NOMINATE leads to would not be supported by "
                                "this reading; Max decides whether it is still queued"}
    if kx == "NOMINATE":
        return {"agree": "DISAGREE", "says": f"nominated only at {at} (k = 2 {k2})",
                "would_change": "a 20 to 30M confirmation would be queued on this reading; none is queued unless "
                                "Max decides"}
    if k2 == "REJECT":
        ended = REJECT_ENDED.get(key, "the bet its k = 2 REJECT ended")
        return {"agree": "DISAGREE", "says": f"k = 2 REJECT not confirmed at {at} (reads {kx})",
                "would_change": f"whether the bet this REJECT ended is reopened: {ended}; the k = 2 REJECT stands and "
                                "reopening the bet is Max's decision"}
    return {"agree": "DISAGREE", "says": f"k = 2 {k2} not confirmed at {at} (reads {kx})",
            "would_change": "no 20 to 30M confirmation is queued at either reading; the wording of the verdict, if "
                            "Max decides"}


def label_agree(k2, k5, what: str, would_change: str | None = None) -> dict:
    """The same for an onset or C6 label (or the S005 FLAG): AGREE when equal, else DISAGREE with both said and what the
    disagreement would change (what that label decided at k = 2)."""
    if k2 == k5:
        return {"agree": "AGREE", "says": f"{what}: {k2} at k = 2 and at k = 5", "would_change": None}
    return {"agree": "DISAGREE", "says": f"{what}: {k2} at k = 2, {k5} at k = 5", "would_change": would_change}


# ---- the runs' queue code records (AMENDMENT SEEDS-103-105, CODE PATH AND C4's PAIRING), read before any value ----
QUEUE_PLAN = "robustness_k5.txt"
_START = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) queue start: exp SCREENS, plan (\S+) \(sha256 [0-9a-f]+\), "
                    r"code commit ([0-9a-f]{40})")
_TRAIN = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) train (\S+)\.yaml(?: .*)?")
_LIST = re.compile(r"code_sha256_(\d{8}_\d{6})\.txt")
_STAMP = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
LIST_LAG_S = 300           # code_hashes_screens writes the list just before the queue start line


_START_TEXT = re.compile(r"queuestart")      # what is left of "queue start:" with case, spaces and punctuation gone
_BREAK = re.compile(r"[\x00\r]+")             # a run of NUL bytes (a power cut's tail) or a lone CR inside a line


def log_fragments(log: str) -> list:
    """queue_screens.txt -> [(text, follows_break)]: lines split on "\n" only (bash's echo writes nothing else; Python's
    splitlines would also split on VT, FF, FS, GS, RS, NEL, LS and PS), one trailing "\r" dropped, then each line cut
    at every run of NUL bytes or lone CR (a power cut's NUL tail glues the cut session's last line in front of the next
    line written, pc/wsl/boot.d/40_screens.sh). follows_break: the piece comes after such a run on the same line."""
    out = []
    for ln in log.split("\n"):
        ln = ln[:-1] if ln.endswith("\r") else ln
        out += [(x, i > 0) for i, x in enumerate(_BREAK.split(ln))]
    return out


def starts_queue(text: str) -> bool:
    """Any text that could be a "queue start:" line, whatever its case, spacing or punctuation."""
    return bool(_START_TEXT.search(re.sub(r"[^a-z]", "", text.lower())))


def queue_sessions(log: str) -> list:
    """queue_screens.txt -> one dict per "queue start" line: its time, plan, code commit, the runs it trained (its
    "train <run>.yaml" lines) and each train line's time ("train_times"). A train line before any start line belongs to
    no session and is kept under None. Fails closed, never crediting a train line to the session before it, when:
    a line that could be a start line does not parse (it starts a session of its own, plan and commit None,
    "unparsed", with the time its line begins with, else None); a piece that follows a NUL run or a lone CR inside a
    line does not begin with a time stamp (it may be the rest of a start line the cut split: an unparsed session with
    time None)."""
    out = [{"time": None, "plan": None, "commit": None, "trained": [], "train_times": []}]
    for ln, after in log_fragments(log):
        m = _START.fullmatch(ln.strip())
        if m:
            out.append({"time": m.group(1), "plan": m.group(2), "commit": m.group(3), "trained": [], "train_times": []})
            continue
        if starts_queue(ln) or (after and ln.strip() and not _STAMP.match(ln)):
            t = _STAMP.match(ln.strip()) if starts_queue(ln) else None
            out.append({"time": t.group(0) if t else None, "plan": None, "commit": None, "trained": [], "train_times": [],
                        "unparsed": True})
            continue
        t = _TRAIN.fullmatch(ln.strip())
        if t:
            out[-1]["trained"].append(t.group(2))
            out[-1]["train_times"].append(t.group(1))
    return out if out[0]["trained"] else out[1:]


_TRAIN_TEXT = re.compile(r"(?:^|\s)train\s+(\S+)\.yaml")


def hidden_train_lines(log: str, runs) -> list:
    """A train text of one of runs that is not a whole train line of its own (glued after other text, inside a start
    line, or naming a config in a directory; train_run logs "train <basename of the config>"): its session cannot be
    told, so it is a problem."""
    want, bad = set(runs), []
    for ln, _ in log_fragments(log):
        whole = _TRAIN.fullmatch(ln.strip())
        for m in _TRAIN_TEXT.finditer(ln):
            r = m.group(1).rsplit("/", 1)[-1]
            if r in want and not (whole and whole.group(2) == m.group(1) == r):
                bad.append(f"{r}: a train text that is not a whole train line: {ln.strip()[:100]}")
    return bad


def run_commits(sessions: list, runs) -> tuple:
    """-> ({run: sorted set of (plan, commit) of every session that trained it}, the problems)."""
    got, bad = {r: set() for r in runs}, []
    for s in sessions:
        for r in s["trained"]:
            if r in got:
                got[r].add((s["plan"], s["commit"]))
    for r, v in got.items():
        if not v:
            bad.append(f"{r}: no train line in the queue log")
        elif any(p != QUEUE_PLAN or c is None for p, c in v):
            bad.append(f"{r}: trained by {sorted(v, key=str)}, not only by the {QUEUE_PLAN} queue")
    commits = {c for v in got.values() for _, c in v if c is not None}     # no commit (None) is refused just above
    if len(commits) > 1:
        bad.append(f"the runs were trained from {len(commits)} commits: {sorted(commits)}")
    return {r: sorted(v, key=str) for r, v in got.items()}, bad


def code_list_for(start: str, names) -> str | None:
    """The code_sha256_<stamp>.txt a queue start wrote: the latest stamp at or before the start line, at most
    LIST_LAG_S before it."""
    t0 = datetime.datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    best = None
    for n in names:
        m = _LIST.fullmatch(n)
        if not m:
            continue
        t = datetime.datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
        if t <= t0 and (t0 - t).total_seconds() <= LIST_LAG_S and (best is None or t > best[0]):
            best = (t, n)
    return best[1] if best else None


def _when(stamp: str) -> datetime.datetime:
    return datetime.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")


def list_problems(sessions: list, names, runs) -> tuple:
    """Every queue start writes its code_sha256 list just before its start line (queue_screens.sh; nothing between
    the two can refuse or exit). Each session with a time (any plan, parsed or not) is matched to its list
    (code_list_for). -> ({session index: list name}, the problems): a list matched by two sessions; a list matched by
    none (an orphan: its start line is not in the log) stamped after a session's start, or in a session with no time,
    and at or before one of that session's train lines of runs (a lost or mangled start line whose train lines were
    credited to the session before it)."""
    got, bad = {}, []
    for i, se in enumerate(sessions):
        if se["time"]:
            name = code_list_for(se["time"], names)
            if name is not None:
                got[i] = name
    seen: dict = {}
    for i, name in sorted(got.items()):
        seen.setdefault(name, []).append(i)
    bad += [f"{n}: the code list of two queue starts" for n, ix in sorted(seen.items()) if len(ix) > 1]
    want = set(runs)
    for n in sorted(names):
        m = _LIST.fullmatch(n)
        if not m or n in seen:
            continue
        t = datetime.datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
        for se in sessions:
            if se["time"] and not _when(se["time"]) < t:
                continue
            late = [(r, x) for r, x in zip(se["trained"], se["train_times"]) if r in want and t <= _when(x)]
            if late:
                bad.append(f"{n}: no queue start line for it, and {late[0][0]}'s train line at {late[0][1]} follows it")
                break
    return got, bad


def parse_code_list(text: str) -> dict:
    out = {}
    for ln in text.splitlines():
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", ln)
        if not m:
            raise ValueError(f"not a sha256sum line: {ln[:80]}")
        if m.group(2) in out:
            raise ValueError(f"{m.group(2)} listed twice")
        out[m.group(2)] = m.group(1)
    return out


def listed_by_queue(path: str) -> bool:
    """What qlib_screens.sh code_hashes_screens lists: *.py, *.yaml, *.sh, *.txt and tok_v0_8k.json, no __pycache__."""
    base = path.rsplit("/", 1)[-1]
    return "__pycache__" not in path and (base.endswith((".py", ".yaml", ".sh", ".txt")) or base == "tok_v0_8k.json")


def compare_code_list(listed: dict, want: dict, in_scope) -> list:
    """The queue's list against the registered tree's files (path -> sha256), over the paths in_scope(path) accepts."""
    mine = {p: h for p, h in listed.items() if in_scope(p)}
    bad = [f"{p}: sha256 {mine[p][:12]}..., registered {want[p][:12]}..." for p in sorted(set(mine) & set(want))
           if mine[p] != want[p]]
    bad += [f"{p}: listed, not in the registered tree" for p in sorted(set(mine) - set(want))]
    bad += [f"{p}: in the registered tree, not listed" for p in sorted(set(want) - set(mine))]
    return bad


def state_clones(text: str) -> set:
    """The robust clones' HEAD commits in the copy-back's state.txt (lines after "robust clones:")."""
    out, on = set(), False
    for ln in text.splitlines():
        if ln.strip() == "robust clones:":
            on = True
            continue
        m = re.fullmatch(r"\S+ ([0-9a-f]{40})", ln.strip()) if on else None
        if m:
            out.add(m.group(1))
        elif on and ln.strip() and ln.endswith(":"):
            on = False
    return out
