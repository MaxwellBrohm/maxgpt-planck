"""SPEC 5 acceptance over a generated data root (gen.py check OUT): the full kept SKILL stream, every eval file and
the FACT streams' purity. Writes OUT/check.json; pass only if every rule holds (E005 AUDIT Q7: full streams)."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import kcommon as K
import pools as P
import purity as U

EVAL_SPLIT = {"k_eval_id": "eval", "k_eval_s": "evals", "k_dev": "eval", "k_probe": "eval", "k2_a": "eval",
              "k2_b": "eval"}
CHECK_CODE = ("check_k.py", "cuegate.py", "cues.py", "purity.py", "oracles.py", "pools.py", "world.py", "kcommon.py")
#   K3 round 15 (2026-10-12, REVIEW 16b N-1): check.json records the sha256 of every module the check runs, so a pass
#   names the gate that produced it (check_k, cuegate and cues were in no manifest); no rule reads it


def _lines(path: str):
    """K.read_jsonl's records, one at a time."""
    with open(path) as fh:
        for x in fh:
            if x.strip():
                yield json.loads(x)


def fact_purity(root: str, pl) -> dict:
    """Fact streams: no skill-pool (S, T), held-out (VH, AH) or alias/marker token; F0 holds no F-pool name;
    FL holds F-pool names of FB_low entities only (checked on the bio docs' and the fact QA records' name triples;
    review 2026-09-27: a QA-only leak passed when only bio docs were read)."""
    import json
    import world as Wd
    own = pl.owner()
    w = Wd.make_world(pl)
    low = {tuple(int(x) for x in w.names[i]) for i in range(K.N_LOW)}
    f1 = set(pl["F1"].tolist())
    rep = {}
    for arm_dir in sorted(glob.glob(os.path.join(root, "*", "fact_bio"))):
        arm = os.path.basename(os.path.dirname(arm_dir))
        bad = {"skill_or_heldout_token": 0, "fb_name_in_F0": 0, "non_low_name_in_FL": 0, "qa_fb_name_in_F0": 0,
               "qa_non_low_name_in_FL": 0}
        forbidden = {"S1", "S2", "S3", "T1", "T2", "T3", "VH", "AH", "AL", "MK"}
        for f in sorted(glob.glob(os.path.join(arm_dir, "*.bin"))):
            docs = np.fromfile(f, dtype=np.uint16).reshape(-1, K.BIO_LEN)
            cls = {own.get(int(t), "") for t in np.unique(docs)}
            bad["skill_or_heldout_token"] += len(cls & forbidden)
            fb = np.isin(docs[:, 0], pl["F1"])
            if arm == "F0":
                bad["fb_name_in_F0"] += int(fb.sum())
            if arm == "FL":
                bad["non_low_name_in_FL"] += sum(tuple(int(x) for x in d[:3]) not in low for d in docs[fb])
        for f in sorted(glob.glob(os.path.join(os.path.dirname(arm_dir), "fact_qa", "*.jsonl"))):
            with open(f) as fh:
                for line in fh:
                    turns = json.loads(line)["turns"]
                    bad["skill_or_heldout_token"] += bool({own.get(x, "") for t in turns for x in t["ids"]} & forbidden)
                    name = tuple(turns[0]["ids"][:3])
                    if arm == "F0":
                        bad["qa_fb_name_in_F0"] += name[0] in f1
                    if arm == "FL":
                        bad["qa_non_low_name_in_FL"] += name[0] in f1 and name not in low
        rep[arm] = bad
    for arm_dir in sorted(glob.glob(os.path.join(root, "*", "fact_k5"))):
        arm = os.path.basename(os.path.dirname(arm_dir))
        bad = {"skill_or_heldout_token": 0, "hit_in_L0": 0, "miss_in_L100": 0, "non_low_name": 0}
        for f in sorted(glob.glob(os.path.join(arm_dir, "*.jsonl"))):
            for r in _lines(f):         # 2026-12-03: line by line (a K5 shard holds about a million chats)
                ids = {x for t in r["turns"] for x in t["ids"]}
                bad["skill_or_heldout_token"] += bool({own.get(x, "") for x in ids} & {
                    "S1", "S2", "S3", "T1", "T2", "T3", "VH", "AH", "AL", "MK"})
                tool = r["turns"][0]["ids"] if r["turns"][0]["role"] == "tool" else None
                if tool is None:
                    continue
                bad["hit_in_L0"] += arm == "L0" and K.NONE not in tool
                bad["miss_in_L100"] += arm == "L100" and K.NONE in tool
                bad["non_low_name"] += tuple(tool[1:4]) not in low
        rep[arm] = bad
    return rep


MARKS = ("O13e", "O13a", "O14e", "O14a", "SURFe", "SURFa")     # F's one-kind rules: skill marks, not cheap readers


def ceilings(out: dict) -> dict:
    """K3 round 7 (REVIEW 8a G-1): SPEC 9 reads each family's LIK against its ceiling, the largest of the fitted models
    (the gate's name-blind ceiling and the attribute-blind TA model's) and of the cheap rules barred on that family
    (oracles.TH, but MARKS, which resolve one of F's reference kinds) on the same set. U-TIGHTSPAN read about 0.60 on
    U against the gate's 0.555 (REVIEW 8a), so a fitted ceiling alone could sit under a rule's reading. -> {fam: {set:
    {"value", "from", "gate", "ta", "rule", "rule_value"}}} for the training stream ("train") and every eval set."""
    import oracles as O
    gate = out["cue_gate"]
    res = {}
    for fam, row in gate["ceiling"].items():
        for sn, g in row.items():
            tab = out["sets"].get("skill_train" if sn == "train" else sn, {}).get("oracles", {}).get(fam, {})
            rules = [o for o, (fs, _) in O.TH.items() if fam in fs and o not in MARKS and o in tab]
            best = max(rules, key=lambda o: tab[o], default=None)
            ta = gate.get("ta_model", {}).get("ceiling", {}).get(fam, {}).get(sn)
            cands = [("gate", g)] + ([("ta", ta)] if ta is not None else []) + ([(best, tab[best])] if best else [])
            top = max(cands, key=lambda c: c[1])
            res.setdefault(fam, {})[sn] = {"value": top[1], "from": top[0], "gate": g, "ta": ta, "rule": best,
                                           "rule_value": tab.get(best)}
    return res


class Stream:
    """The kept SKILL stream read from its files one line at a time (2026-12-03: held whole, with its facts and the
    tokenizer round trip, gen.py check grew past 15 GB on the full stream and the PC killed it). Iterating yields the
    records in file and line order (K.read_jsonl's); fam_index and take serve cuegate's seeded draws by position."""

    def __init__(self, files: list[str]):
        self.files = list(files)
        fams = [r["fam"] for r in self]
        self.fams = np.array([ord(f) for f in fams], dtype=np.uint8)

    def __iter__(self):
        for f in self.files:
            yield from _lines(f)

    def __len__(self) -> int:
        return len(self.fams)

    def fam_index(self, fams: str) -> np.ndarray:
        return np.flatnonzero(np.isin(self.fams, [ord(f) for f in fams])).astype(np.int64)

    def take(self, idx) -> list:
        want, out = np.asarray(idx, dtype=np.int64), []
        assert np.all(np.diff(want) > 0), "take: positions must increase"
        j = 0
        for i, r in enumerate(self):
            if j == len(want):
                break
            if i == want[j]:
                out.append(r)
                j += 1
        assert j == len(want), "take: a position past the stream's end"
        return out


def evals_fails(root: str, checked: dict | None = None, strict: bool = True, hashes: dict | None = None) -> list[str]:
    """K round 2 (2026-12-04): every eval, dev and probe file of root/evals is the file evals/manifest.json names
    (sha256), every set the manifest names is there and no other file is; with `checked` (check.json's evals_sha256),
    the files gen.py check read are these too. kpreflight.py refuses a run on any line (gen.py evals writes the
    manifest; until now no gate compared a file with it). K round 2, third pass (its verifier's LOW: gen.py check
    never called this): gen.py check calls it too, strict False (a root with no evals/manifest.json is kpreflight's to
    refuse, as streams_fails' directories without one) and with hashes, data_hashes(root) taken before it reads."""
    d = os.path.join(root, "evals")
    mp = os.path.join(d, "manifest.json")
    if not os.path.isfile(mp):
        return [f"evals: no {mp}"] if strict else []
    want = {f"{n}.jsonl": s["sha256"] for n, s in json.load(open(mp)).get("sets", {}).items()}
    if hashes is None:
        have = {os.path.basename(p): K.sha256_file(p) for p in sorted(glob.glob(os.path.join(d, "*.jsonl")))}
    else:
        have = {os.path.basename(k): v for k, v in hashes.items() if os.path.dirname(k) == "evals" and
                k.endswith(".jsonl")}
    bad = [f"evals: {f} is not in the data root" for f in sorted(set(want) - set(have))]
    bad += [f"evals: {f} is not in evals/manifest.json" for f in sorted(set(have) - set(want))]
    bad += [f"evals: {f} sha256 {h[:16]} is not the manifest's {want[f][:16]}" for f, h in sorted(have.items())
            if f in want and h != want[f]]
    if checked is not None and checked != have:
        bad.append("evals: check.json's eval files (evals_sha256) are not the data root's")
    return bad


STREAM_DIRS = ("skill", "*/fact_bio", "*/fact_qa", "*/fact_k5")       # each written with its manifest.json (gen.py)


def stream_dirs(root: str) -> list[str]:
    """The SKILL, FACT and K5 stream directories of a data root, relative to it ("skill", "FH/fact_bio", ...)."""
    return sorted({os.path.relpath(d, root) for p in STREAM_DIRS for d in glob.glob(os.path.join(root, p))
                   if os.path.isdir(d)})


def data_hashes(root: str) -> dict:
    """sha256 of every data file gen.py check reads, by path relative to root: the stream files and the eval files."""
    dirs = stream_dirs(root) + (["evals"] if os.path.isdir(os.path.join(root, "evals")) else [])
    return {f"{rel}/{os.path.basename(p)}": K.sha256_file(p) for rel in dirs for p in
            sorted(glob.glob(os.path.join(root, rel, "*.bin")) + glob.glob(os.path.join(root, rel, "*.jsonl")))}


def stream_manifests(root: str) -> dict:
    """{stream directory: sha256 of its manifest.json} for every stream directory that has one."""
    return {rel: K.sha256_file(os.path.join(root, rel, "manifest.json")) for rel in stream_dirs(root)
            if os.path.isfile(os.path.join(root, rel, "manifest.json"))}


def streams_fails(root: str, checked: dict | None = None, strict: bool = True, hashes: dict | None = None) -> list:
    """K round 2, second pass (2026-12-04; its verifier: a SKILL or FACT shard cut after gen.py check still passed
    kpreflight, as check.json named the eval files only): every skill, fact and K5 file is the file its directory's
    manifest.json names (sha256), every file a manifest names is there and no other .bin or .jsonl is; with `checked`
    (check.json's data_manifests), the manifests are the ones gen.py check read. strict (kpreflight): every stream
    directory has a manifest and the root has a SKILL stream; gen.py check (strict False) compares the directories
    that have one. hashes: data_hashes(root), when the caller has them."""
    hashes = data_hashes(root) if hashes is None else hashes
    have, bad = stream_manifests(root), []
    for rel in stream_dirs(root):
        if rel not in have:
            bad += [f"data: {rel} has no manifest.json"] if strict else []
            continue
        want = json.load(open(os.path.join(root, rel, "manifest.json"))).get("files", {})
        got = {k[len(rel) + 1:]: v for k, v in hashes.items() if os.path.dirname(k) == rel}
        bad += [f"data: {rel}/{f} is not in the data root" for f in sorted(set(want) - set(got))]
        bad += [f"data: {rel}/{f} is not in {rel}/manifest.json" for f in sorted(set(got) - set(want))]
        bad += [f"data: {rel}/{f} sha256 {h[:16]} is not the manifest's {want[f][:16]}" for f, h in sorted(got.items())
                if f in want and h != want[f]]
    if strict and "skill" not in have:
        bad.append("data: no skill/manifest.json (no SKILL stream)")
    if checked is not None and checked != have:
        bad.append("data: check.json's stream manifests (data_manifests) are not the data root's")
    return bad


def last_by_k(facts) -> dict:
    """K round 2, third pass (2026-12-04, D1 in notes): purity.balance's last-statement pair per k (item_facts' k,
    the item's names) for R, U, B and F, with the cell's n: {"F.last_k2": (rate, chance, n), ...}. Reported only:
    SPEC 4's rule is the pooled pair, so no fail is added."""
    rep = {}
    for fam in "RUBF":
        F = [f for f in facts if f["fam"] == fam and f["n_key"]]
        for k in sorted({f["k"] for f in F}):
            cell = [f for f in F if f["k"] == k]
            rep[f"{fam}.last_k{k}"] = (round(float(np.mean([f["is_last"] for f in cell])), 4),
                                       round(float(np.mean([f["n_key"] / f["n_st"] for f in cell])), 4), len(cell))
    return rep


_BALANCE = U.balance


def _balance_by_k(facts, block):
    rep, fails = _BALANCE(facts, block)
    return {**rep, **last_by_k(facts)}, fails


def _accept(*a, **kw) -> dict:
    """purity.accept with last_by_k's pairs in its balance report. purity.py is in gen.py's CODE, so a byte changed
    there moves every data manifest's code_sha256; the check adds the report here, purity.balance restored after."""
    U.balance = _balance_by_k
    try:
        return U.accept(*a, **kw)
    finally:
        U.balance = _BALANCE


def run(root: str, block: int = 512, cues: bool = True, chunk: int = 4096) -> dict:
    pl = P.get()
    lex = P.Lex(pl)
    tok = K.load_tokenizer()
    out = {"sets": {}, "fails": []}
    h0, m0 = data_hashes(root), stream_manifests(root)      # K round 2, second pass: the bytes this check reads and
                                                            # the stream manifests, hashed before it reads them
    out["fails"] += streams_fails(root, strict=False, hashes=h0)
    out["fails"] += evals_fails(root, strict=False, hashes=h0)      # K round 2, third pass: the eval files against
                                                                    # evals/manifest.json, from the same first hashes
    skill = Stream(sorted(glob.glob(os.path.join(root, "skill", "*.jsonl"))))
    fit = None
    if len(skill):
        rep = _accept(skill, pl, "train", lex, tok, block, chunk=chunk)
        out["sets"]["skill_train"] = rep
        out["fails"] += [f"skill_train: {x}" for x in rep["fails"]]
        fit = rep["surf_counts"]            # SURF on the eval sets: the surface rule the training stream teaches
    evsets = {}
    for name, split in EVAL_SPLIT.items():
        p = os.path.join(root, "evals", f"{name}.jsonl")
        if not os.path.exists(p):
            continue
        recs = [r for r in K.read_jsonl(p) if r.get("qs") and r.get("fam") in tuple("RUBFAP")]
        rep = _accept(recs, pl, split, lex, tok, block, surf_fit=fit)
        out["sets"][name] = rep
        out["fails"] += [f"{name}: {x}" for x in rep["fails"]]
        nb = sum(r["fam"] == "B" for r in recs)
        if name in ("k_eval_id", "k_eval_s") and rep["groups"].get("n", 0) != 3 * nb // 16:      # K3 round 4 (O-1):
            out["fails"].append(f"{name}: B groups {rep['groups'].get('n', 0)} of {nb} records, not 3n/16")  # BD-26
        evsets[name] = recs
    if len(skill) and cues:          # the fitted cue model (K3): training fit, every eval set scored with it
        import cuegate as G
        import torch
        nt = torch.get_num_threads()        # K round 2 (2026-12-04): the gate on one torch thread, so check.json is
        torch.set_num_threads(1)            # the same bytes on every run (with 4, the CPU backward of an index,
        try:                                # index_put_ with accumulate under the set learner's mx[qid] and
            out["cue_gate"] = G.run(skill, evsets, lex)     # mean[qid], adds its terms in a varying order)
        finally:
            torch.set_num_threads(nt)
        out["fails"] += [f"cue_gate: {x}" for x in out["cue_gate"]["fails"]]
        out["ceilings"] = ceilings(out)         # K3 round 7 (REVIEW 8a G-1): SPEC 9's ceiling per family and set
    p = os.path.join(root, "evals", "k_eval_ood.jsonl")
    if os.path.exists(p):
        recs = K.read_jsonl(p)
        for tag in sorted({r["set"] for r in recs}):
            rep = U.accept([r for r in recs if r["set"] == tag], pl, "eval", lex, tok, block, rules=False,
                           surf_fit=fit, p_questions=(5, 7) if tag == "OOD-PLONG" else (2, 4))
            out["sets"][tag] = rep
            out["fails"] += [f"{tag}: {x}" for x in rep["fails"]]
    out["fact_purity"] = fact_purity(os.path.join(root), pl)
    out["fails"] += [f"fact {arm}: {k} {v}" for arm, b in out["fact_purity"].items() for k, v in b.items() if v]
    if data_hashes(root) != h0 or stream_manifests(root) != m0:     # K round 2, second pass: changed under the check
        out["fails"].append("data: a data file changed while gen.py check ran")
    out["pass"] = not out["fails"]
    out["evals_sha256"] = {os.path.basename(k): v for k, v in h0.items()      # K round 2: the eval files it read,
                           if os.path.dirname(k) == "evals" and k.endswith(".jsonl")}     # hashed before reading
    out["data_manifests"] = m0          # K round 2, second pass: the stream manifests it read
    out["code_sha256"] = {c: K.sha256_file(os.path.join(K.HERE, c)) for c in CHECK_CODE}
    K.write_json(os.path.join(root, "check.json"), out)
    return out
