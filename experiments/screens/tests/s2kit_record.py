"""Recorded values for SCREENS2.txt KIT RESULTS, SETTINGS AND HOURS (2026-12-02), read by test_screens2_kit3.py and
its mutants: the 5070 kit run of 2026-12-01 (its committed copies in experiments/screens/s2cuda_out/20261201_020648/,
their sha256 as the Mac copied them from the PC), the smoke table's rows, and SCREENS2 HOURS' registered method with
the inputs each HOURS revision used. Data and formatting only; the test reads every number from the JSON files.
"""
from __future__ import annotations

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SX = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SX))
OUT = os.path.join(SX, "s2cuda_out", "20261201_020648")
SCREENS2 = os.path.join(ROOT, "experiments", "SCREENS2.txt")
TITLE = "KIT RESULTS, SETTINGS AND HOURS (2026-12-02"
# sha256 of each committed result file (equal to the PC's results/, copied 2026-12-01)
SHA = {
    "D_s019_ac_g1_s1.json": "bdd85b026c4fc90d71c8e527f4b79cfd45975da4d24161baef066e194bb3cafc",
    "D_s019_acd_g1_s1.json": "b210db2468ec67188b32f48f89f5e61fa136ddc19e78aad10c585a5cff1885c2",
    "D_s020_raw_g1_s1.json": "27fddcd6e51a7238da38b4bb6c45e24160d30810926bd58bc1bf888b78006e3b",
    "D_s020_post_g1_s1.json": "40e5187580f3f11a7ab1bdf2cf74b7b388d0788463bb32a842ca3cfecbb82232",
    "D_s020_kv_g1_s1.json": "71c48c6edd8449dfc429a87ffe78c813f86258f53faafaa5071d3655ec10c9c5",
    "D_s017_span_g1_s1.json": "8fd1c07d1a9c6274415dfda0d91f9e326b7045f3f74c58a2af76cb0c85f0b5e8",
    "E_m8_s021_path.json": "1e16af20b31f80d18128d7c95009edee925f95d8f373a8cea46932de6823d418",
    "D_base2m8_s101.json": "bff5a03ccbe356de72b84050d405b55297ccd407e1a82eb590bfe4c9a33cd8b5",
}
# the PC's s2cuda.log: its 24 other lines are s2cuda_log_lines.txt; lines 4 to 5,464 are this warning, 5,461 times
LOG_SHA = "a2675482e75f0a9280d30934719896ac8d87144ed4820296743df0fba314557f"
WARN = "tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'"
WARN_AT, WARN_N = 3, 5461
NEW, REF = "fe11516a8487d36cc66e66df85153b4fc95a91d1", "77ab43f3ca836793d0cde94146c6dc18d1192fc5"
# smoke table order (the kit's D order); the run's JSON file
RUNS = {"s019_ac_g1_s1": "D_s019_ac_g1_s1.json", "s019_acd_g1_s1": "D_s019_acd_g1_s1.json",
        "s020_raw_g1_s1": "D_s020_raw_g1_s1.json", "s020_post_g1_s1": "D_s020_post_g1_s1.json",
        "s020_kv_g1_s1": "D_s020_kv_g1_s1.json", "s017_span_g1_s1": "D_s017_span_g1_s1.json",
        "s021_path_g1_s1": "E_m8_s021_path.json", "base2m8_s101": "D_base2m8_s101.json"}

# SCREENS2 HOURS' method: 0.31 h x base2's 251,838 tok/s over each run's smoke tok/s
H0, B0 = 0.31, 251838
BASES = {"base2": 251838, "base2v8": 270703}          # BATCH 2 CODE AND SMOKES (2026-10-12)
T12 = {"s009_qkshare": 247549, "s010_relu2": 220770, "s011_mult": 202282, "s012_top": 198897, "s013_dwa": 216054,
       "s013_hc4": 94021, "s014_role": 232810, "s015_meta": 208098, "s016_mos": 159278, "s017_span": 259722,
       "s018_base7": 279324, "s018_smear7": 270015}   # the same table: S009 to S018's 12 arms, kept
S19S20_OLD = {"s019_ac": 0.426, "s019_acd": 0.589, "s020_post": 0.318, "s020_kv": 0.326, "s020_raw": 0.318}  # HOURS
# (2026-10-12), per run in h; S021 per run and base2m8 per run as each revision used them
S021_OLD = {"2026-10-19": (0.31 * B0 / 192092 * 3, 0.31 * B0 / 192092), "2026-11-29 planning": (3.87, 0.31 * B0 / 171784),
            "2026-11-29 measured": (0.31 * B0 / 15396, 0.31 * B0 / 171784)}
# the figures each revision recorded (rounded as printed): registered and every conditional run, the whole batch
RECORDED = {"2026-10-19": ("68.3", "168"), "2026-11-29 planning": ("89.7", "222"), "2026-11-29 measured": ("99.3", "246")}
ROWS = ("selection", "seed_sets", "registered", "ext", "ind", "look2", "total")


def sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load() -> dict:
    return {run: json.load(open(os.path.join(OUT, f))) for run, f in RUNS.items()}


def log_text() -> bytes:
    lines = open(os.path.join(OUT, "s2cuda_log_lines.txt"), "rb").read().split(b"\n")
    return b"\n".join(lines[:WARN_AT] + [WARN.encode()] * WARN_N + lines[WARN_AT:])


def section() -> str:
    """The entry: its header lines (column 0), then its indented body up to the next entry's first line."""
    txt = open(SCREENS2, encoding="utf-8").read()
    out, body = [], False
    for ln in txt[txt.index(TITLE):].split("\n"):
        if body and ln[:1].strip():
            break
        body = body or ln.startswith("  ")
        out.append(ln)
    return "\n".join(out).rstrip("\n")


def h(tps: float) -> float:
    return H0 * B0 / tps


def setting(cfg: dict) -> str:
    """v16 (BASE's varlen micro 16), v8, m8 or m4 from a resolved config's flat keys."""
    mask = cfg.get("train.doc_attn") == "mask"
    return ("m" if mask else "v") + str(cfg.get("train.micro_batch", 16))


def setting_of(run: str, L, L2) -> str:
    """An arm's setting from its committed config; an own BASE's from its name (screens2.py seeds writes those)."""
    if run.startswith("base2"):
        return run[len("base2"):].split("_")[0] or "v16"
    return setting(L.flat(L.resolve(L2.find2(run)[0])))


def smoke_row(run: str, j: dict, st: str) -> str:
    t = j["tok_per_s_median"]
    s2 = "none" if t["stage_2"] is None else f"{round(t['stage_2']):,}"
    lf = ", ".join(repr(x) for x in j["loss_first_last"])
    return (f"    {run:<16} {st:<4} {round(t['stage_1']):>7,}  {s2:<7}  {j['peak_reserved_gib']!r:<5}  "
            f"{j['mem_fit']:<3}  {lf:<16}  {j['start']['n_params']:,}  {j['seconds']!r}")


def table(s19s20: dict, s021: float, b2m8: float) -> tuple[dict, dict, dict]:
    """(without S021, S021, with S021), each over ROWS: HOURS' sums (selection 3 g-checks per arm; seed sets 5 x (arms
    + base2 + base2v8); extensions 2 per arm; IND-only 5 per arm; look 2 as the seed sets)."""
    a = sum(h(v) for v in T12.values()) + sum(s19s20.values())
    w = {"selection": 3 * a, "seed_sets": 5 * (a + h(BASES["base2"]) + h(BASES["base2v8"]))}
    s = {"selection": 3 * s021, "seed_sets": 5 * (s021 + b2m8)}
    for d, x in ((w, a), (s, s021)):
        d.update(registered=d["selection"] + d["seed_sets"], ext=2 * x, ind=5 * x, look2=d["seed_sets"])
        d["total"] = d["registered"] + d["ext"] + d["ind"] + d["look2"]
    return w, s, {k: w[k] + s[k] for k in ROWS}


def measured(js: dict) -> tuple[dict, float, float]:
    t = {r: j["tok_per_s_median"]["stage_1"] for r, j in js.items()}
    m = {r.rsplit("_g1_s1", 1)[0]: h(t[r]) for r in t if r.startswith(("s019", "s020"))}
    return m, h(t["s021_path_g1_s1"]), h(t["base2m8_s101"])


LABELS = {"selection": "selection (3 g-checks per arm)", "seed_sets": "seed sets (5 seeds, the BASEs with them)",
          "registered": "REGISTERED", "ext": "B3 extensions (at most 2 per arm)", "ind": "matched-LR IND-only runs",
          "look2": "look 2 (if every contrast extends)", "total": "with every conditional run"}


def hours_rows(js: dict) -> list[str]:
    """The entry's HOURS table: without S021, S021, with S021, and the 2026-11-29 planning figure beside each."""
    w, s, t = table(*measured(js))
    old = table(S19S20_OLD, *S021_OLD["2026-11-29 planning"])[2]
    return [f"    {LABELS[k]:<40} {w[k]:>6.1f}  {s[k]:>6.1f}  {t[k]:>8.1f}  {old[k]:>10.1f}" for k in ROWS]
