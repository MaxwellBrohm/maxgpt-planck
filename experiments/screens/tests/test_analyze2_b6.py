"""SCREENS2 B6 readings (analyze2_b6.py) on a synthetic runs tree: diag.jsonl IND curves, bpb.jsonl, c6/*.json. No model.
  onsets   matched LR: an arm whose pick is 2 is read at its g 1 IND-only run; a BASE contrast at base2's sigma
           (base2_s101..105), D2, E1 and V2 at their reference's own five-seed SD; seeds 106-110 never read; Holm
  c6       IND / HD at PART 4d's class SD; an arm noisier than its class fails its own check and is re-read at the
           larger SD (labelled underpowered); the SIA pool's check runs once over the family's rule readings
  depth    S018's reading from final verdicts, D3's onset and IND label (no verdict: no reading)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze2_b6 as B  # noqa: E402
import screens2_lib as L2  # noqa: E402
import screens2_reg as R  # noqa: E402
import screens_lib as L  # noqa: E402

P4 = json.load(open(os.path.join(L.E3D, "results_part4d.json")))["metrics"]
G = {f"{s}.{a}": 1.0 for s in L2.ORDER2 for a in L2.SCREENS2[s]["arms"] if L2.has_code(s, a)}
STEPS = list(range(153, 7630, 153)) + [7630]


def put(runs, name, half_at=3000, ind=1.0, hd=0.5, seeds_jit=0):
    d = os.path.join(runs, name)
    os.makedirs(os.path.join(d, "c6"), exist_ok=True)
    with open(os.path.join(d, "bpb.jsonl"), "w") as f:
        for k in ("CHAT", "PROSE", "cccc", "gutenberg", "wikimedia"):
            f.write(json.dumps({"ckpt": "final_00007630", "split": "all", "set": k, "bpb": 1.2}) + "\n")
    with open(os.path.join(d, "diag.jsonl"), "w") as f:
        for s in STEPS:
            f.write(json.dumps({"step": s, "ind": 0.1 if s < half_at else 1.0}) + "\n")
    json.dump({"result": {"ind": ind}}, open(os.path.join(d, "c6", "ind.json"), "w"))
    role = {"assistant": {"HD": hd, "HD_none": hd}, "user": {"HD": hd, "HD_none": hd}}
    json.dump({"result": {"sets": {"oasst2": {"hd": {"by_role": role}}}}}, open(os.path.join(d, "c6", "hd.json"), "w"))


def tree(tmp_path, arm_half=None, picks=G, ind_noise=None, ref_half=None, wide=()):
    runs = str(tmp_path)
    for i, s in enumerate(B.SEEDS):
        jit = [0, 153, 0, -153, 0][i]
        wjit = [0, 459, 0, -459, 0][i]                    # the "wide" arms' own onset spread (3x base2's)
        for b in ("base2", "base2v8"):
            put(runs, f"{b}_s{s}", 3060 + jit, 1.0 + 0.002 * (i - 2))
        for k in picks:
            for g in {picks[k], 1.0}:
                n = R.run_name(k, {k: g}, s)
                h = (arm_half or {}).get(k, (ref_half or {}).get(k, 3060)) + (wjit if k in wide else jit)
                put(runs, n, h, 1.0 + 0.002 * (i - 2) + (ind_noise or {}).get(k, [0] * 5)[i])
    return runs


def test_onsets_matched_lr_and_sigma(tmp_path):
    picks = {**G, "S011.mult": 2.0}
    runs = tree(tmp_path, {"S011.mult": 2295, "S019.acd": 2295}, picks, wide=("S019.ac",))
    out = B.onsets(runs, picks)
    assert abs(out["contrasts"]["S019 E1"]["sigma_seed"] - 3 * out["base2_sigma"]["sigma_seed"]) < 1e-9
    assert out["contrasts"]["S011"]["runs"][0] == ("s011_mult_g1_s101", "base2_s101")        # the g 1 IND-only run
    assert out["contrasts"]["S011"]["label"] == "EARLIER" and out["contrasts"]["S011"]["sigma_from"] == "base2"
    assert out["contrasts"]["S019 E1"]["sigma_from"] == "S019.ac" and out["contrasts"]["S019 E1"]["df"] == 4
    assert out["contrasts"]["S010"]["label"] == "UNRESOLVED" and "S011" in out["holm_family"]
    assert out["contrasts"]["S013 hc4"]["runs"][2] == ("s013_hc4_g1_s103", "base2v8_s103")
    assert all(x["runs"][-1][0].endswith("_s105") for x in out["contrasts"].values())


def test_c6_own_check_reread_and_pool(tmp_path):
    loud = [6.0, -6.0, 6.0, -6.0, 0.0]                # IND SD_d is about 1.95 nats (PART 4d)
    runs = tree(tmp_path, ind_noise={"S010.relu2": loud})
    noise = P4["IND"]["part1_5M"]["noise"]
    res = B.c6_metric(B.c6_values(runs, G, "IND"), noise)
    r = res["contrasts"]["S010"]
    assert r["noise_check"]["ok"] is False and "underpowered" in r["labels"] and r["sd_ref"] > r["sd_ref_registered"]
    assert res["contrasts"]["S011"]["reading"] == "rule" and res["pooled_sia_check"]["ok"]
    assert res["pooled_sia_check"]["df"] == 48 and "S019 replication" not in res["holm"]


def test_depth_needs_final_verdicts():
    ons = {"contrasts": {"S018 D3": {"label": "UNRESOLVED"}}}
    ind = {"contrasts": {"S018 D3": {"label": "UNRESOLVED"}}}
    l1 = {"contrasts": {"S018 D1": {"verdict": "REJECT", "final": True}, "S018 D2": {"verdict": "NOMINATE", "final": True},
                        "S018 D3": {"verdict": "INCONCLUSIVE", "final": False}}}
    assert B.depth_reading({"look1": l1}, ons, ind)["reading"] is None
    l2 = {"contrasts": {"S018 D3": {"verdict": "TIE", "final": True}}}
    d = B.depth_reading({"look1": l1, "look2": l2}, ons, ind)
    assert d["reading"] == "HOLDS" and d["own_size"] == "runs"
