"""SCREENS.txt AMENDMENT SEEDS-103-105's reading code (THE ROBUSTNESS READING, its NOT YET BUILT list) with AMENDMENT
NEW-INIT-SD ANSWER, through robust_read_lib.py and robust_read.py, on synthetic values and fixture run trees only.
Written 2026-11-29 before any robustness value was read: none has been copied to this machine, and the fixtures use
made-up values with the committed E3 noise and k = 2 records.
  ~/.venvs/planck/bin/python -m pytest -q experiments/screens/tests/test_robust_read.py
"""
import glob, hashlib, json, math, os, re, shutil, subprocess, sys  # noqa: E401

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import analyze as A  # noqa: E402
import analyze_lib as AL  # noqa: E402
import c6read as C6  # noqa: E402
import privacy  # noqa: E402
import robust_read as R  # noqa: E402
import robust_read_lib as RL  # noqa: E402
import screens_lib as L  # noqa: E402
import stage2_report as S2  # noqa: E402
from robust_lib import NEW as RB_NEW  # noqa: E402
from test_analyze import write_run  # noqa: E402
from test_screens_integration import lines  # noqa: E402

E3 = json.load(open(os.path.join(L.E3D, "results.json")))
P1, U = E3["noise_5M_250M"], E3["quantiles"]["ub80_df7"]
P3 = json.load(open(os.path.join(L.E3D, "results_part3.json")))["rule1"]
P3N = RL.init_noise(P3, P1)
T4, T7 = AL.t_ppf(0.975, 4), AL.t_ppf(0.975, 7)
NI = "same stream, new init"
HEAD = "AMENDMENT NEW-INIT-SD ANSWER ("
S2V = json.load(open(os.path.join(L.HERE, "stage2_verdicts.json")))


def entry():
    ls = lines()
    i = next(i for i, ln in enumerate(ls) if ln.startswith(HEAD))
    j = next((j for j in range(i, len(ls)) if not ls[j].strip()), len(ls))
    return ls, i, " ".join(" ".join(ls[i:j]).split())


def test_the_answer_entry_records_max_words_and_its_numbers():
    ls, i, f = entry()
    assert sum(ln.startswith(HEAD) for ln in ls) == 1
    assert i > next(k for k, ln in enumerate(ls) if ln.startswith("AMENDMENT SEEDS-103-105 ("))
    for ph in ('MAX (the PI), 2026-10-12 19:34:53 UTC, 15:34:53 EDT, verbatim: "The E3 Part 3 one (Recommended)".',
               "2026-10-12 16:39:13 UTC, 12:39:13 EDT", '"Which one sets the verdicts? The other is always reported '
               'beside it."', "recorded 2026-11-29 by Claude", "from the session record of 2026-10-12",
               "carries the k = 5 labels wherever NEW-INIT SD is used: S001's reference SD, and the SD a failed C4 "
               "check re-reads at", "is always reported beside it, no rule", "before any robustness value"):
        assert ph in f, ph
    pc = lambda x: f"{100 * x:.3f}%"  # noqa: E731
    ref = {m: P3[m][NI]["ref_rel"] for m in ("F(CHAT)", "F(PROSE)")}
    seed = {m: math.sqrt(2) * P1[m]["sigma_seed_rel"] for m in ref}
    ti = [pc(ref[m] * T4 / math.sqrt(5)) for m in ref]
    ts = [pc(seed[m] * T7 / math.sqrt(5)) for m in ref]
    assert ti == ["0.356%", "0.261%"] and ts == ["0.382%", "0.222%"]
    assert f"sqrt(2) x sigma_init {pc(ref['F(CHAT)'])} / {pc(ref['F(PROSE)'])}, k = 5 thresholds t(0.975, 4) x " \
           f"SD_ref / sqrt(5) = {ti[0]} / {ti[1]}; beside it sqrt(2) x sigma_seed {pc(seed['F(CHAT)'])} / " \
           f"{pc(seed['F(PROSE)'])}, thresholds {ts[0]} / {ts[1]} (t(0.975, 7))" in f
    assert f"ref_rel {100 * ref['F(CHAT)']:.5f}% and {100 * ref['F(PROSE)']:.5f}%, t(0.975, 4) {T4:.4f}, so " \
           f"{100 * ref['F(CHAT)'] * T4 / math.sqrt(5):.5f}% and {100 * ref['F(PROSE)'] * T4 / math.sqrt(5):.5f}%" in f
    sha = hashlib.sha256(open(os.path.join(L.E3D, "results_part3.json"), "rb").read()).hexdigest()
    assert f"results_part3.json sha256 {sha[:16]}..." in f and P3["F(CHAT)"][NI]["df"] == 4
    assert "\u2014" not in f and "\u2013" not in f


def flat_entry(head):
    ls = lines()
    i = [k for k, ln in enumerate(ls) if ln.startswith(head)]
    assert len(i) == 1, head
    j = next((j for j in range(i[0], len(ls)) if not ls[j].strip()), len(ls))
    return i[0], " ".join(" ".join(ls[i[0]:j]).split())


def test_the_addendum_quotes_the_whole_question_and_both_options():
    i, f = flat_entry("ADDENDUM NEW-INIT-SD ANSWER (")
    assert i > entry()[1]
    for ph in ('Question: "For the 5-seed robustness readings: some screens change how the model starts (its random '
               'starting weights). To judge them, we need a noise level to compare against. Two measurements exist: the '
               'older one from E3 Part 1, which mixes in data-order noise, and the newer purpose-built one from E3 Part 3, '
               'which isolates starting-weight noise. Which one sets the verdicts? The other is always reported beside it."',
               'Option 1, label "The E3 Part 3 one (Recommended)", description "Built for exactly this comparison, and '
               'batch 2 already uses it. Thresholds: chat 0.356%, prose 0.261%."',
               'Option 2, label "The older E3 Part 1 one", description "Matches what the original pre-registration used. '
               'Thresholds: chat 0.382%, prose 0.222%."',
               "Max's answer at 2026-10-12T19:34:53Z: \"The E3 Part 3 one (Recommended)\", option 1.",
               "(Claude to Max, 2026-10-12T16:39:13Z;", "It only adds to AMENDMENT NEW-INIT-SD ANSWER, whose lines stand "
               "unchanged", "before any robustness value is read", "Nothing in the answer entry's DECISION changes."):
        assert ph in f, ph
    assert "\u2014" not in f and "\u2013" not in f
    _, _, ans = entry()                 # the committed answer entry, its lines unchanged
    assert '"Which one sets the verdicts? The other is always reported beside it." The rest of the question\'s text ' \
           "and its other option are not in the record this step was given, so they are not quoted here." in ans


def test_the_open_choices_are_decided_as_built():
    i, f = flat_entry("ROBUSTNESS READING CHOICES DECIDED (")
    assert i > flat_entry("ROBUSTNESS READING CODE (")[0]
    for ph in ("2026-11-30, decided by Claude, the parent session of the robustness reading-code fixer round, before any "
               "robustness value is read", "It changes no code.", "each the conservative reading as built",
               "(1) S001's Holm p on t(4)", "(2) \"underpowered\" on a re-read when the sigma_init SD is larger on F(CHAT) "
               "or on F(PROSE).", "(3) The k = 3 reading labels S001 at sigma_init, sigma_seed reported beside it.",
               "(4) A missing or unscored run is read at the seeds present and labelled \"seeds missing [...]\"",
               "(5) A re-read at k = 5 or k = 3 is labelled \"noise check failed (pooled SIA)\"",
               "(6) AGREE compares the verdict or label alone", "(7) The BASE replay label on the k = 5 C7 and onset "
               "readings only, not on k = 3 or C6.", "(8) The k = 3 thresholds and delta scale with BASE's mean over seeds "
               "103 to 105.", "Reported to Max in plain words. He may overrule any of them before the reading"):
        assert ph in f, ph
    assert "\u2014" not in f and "\u2013" not in f
    # what each says is what the code does: (1) t(4) for S001's Holm p, (2) F(CHAT) or F(PROSE), (5) the labels
    assert RL.DECIDED == ("CHAT", "PROSE") and RL.FAILED_POOLED == "noise check failed (pooled SIA)"


def test_init_noise_is_sqrt2_sigma_init_at_df_4():
    for m in AL.METRICS.values():
        rel, df = AL.sd_ref("new init", m, 1.0, P3N, U)
        assert rel == pytest.approx(P3[m][NI]["ref_rel"]) and df == 4
        assert AL.sd_ref("SIA", m, 1.0, P3N, U)[0] == pytest.approx(U * P1[m]["SD_d_rel"])


def vals_of(d: dict, prose: dict | None = None, base=1.0, cls=None) -> dict:
    """{key: (class, arm, BASE)} with CHAT d per seed from d[key] (a list over SEEDS5), PROSE from prose or 0."""
    out = {}
    for k, ds in d.items():
        pr = (prose or {}).get(k, [0.0] * 5)
        b = {s: {m: base for m in AL.METRICS} for s in RL.SEEDS5}
        a = {s: {"CHAT": base + ds[i], "PROSE": base + pr[i], "cccc": base + pr[i], "gutenberg": base + pr[i],
                 "wikimedia": base + pr[i]} for i, s in enumerate(RL.SEEDS5)}
        out[k] = ((cls or {}).get(k) or RL.CONTRASTS[k][0], a, b)
    return out


def test_s001_labels_at_sigma_init_and_sigma_seed_is_beside():
    x = 0.0037                    # between the sigma_init threshold 0.00356 and the sigma_seed one 0.00382 (BASE 1.0)
    r = RL.read_set(vals_of({"S001.nogate": [x] * 5}), RL.SEEDS5, P1, P3N, U, holm=True)
    c = r["contrasts"]["S001.nogate"]
    assert c["readings"]["CHAT"]["thr"] == pytest.approx(T4 * P3["F(CHAT)"][NI]["ref_rel"] / math.sqrt(5))
    assert c["readings"]["CHAT"]["df"] == 4 and c["readings"]["CHAT"]["label"] == "WORSE" and c["verdict"] == "REJECT"
    b = c["beside_sigma_seed"]
    assert b["verdict"] == "TIE" and b["readings"]["CHAT"]["df"] == 7
    assert b["readings"]["CHAT"]["thr"] == pytest.approx(T7 * math.sqrt(2) * P1["F(CHAT)"]["sigma_seed_rel"] / math.sqrt(5))
    p = c["readings"]["CHAT"]["p_two_sided"]
    assert p == pytest.approx(2 * (1 - AL.t_cdf(x / c["readings"]["CHAT"]["sd_ref"] * math.sqrt(5), 4)))
    assert c["sd_source"] == "sqrt(2) x sigma_init (E3 Part 3, df 4)"
    sp = b["readings"]["CHAT"]       # the reading beside keeps its p (on t(7), the sigma_seed SD's df)
    assert sp["p_two_sided"] == pytest.approx(2 * (1 - AL.t_cdf(x / sp["sd_ref"] * math.sqrt(5), 7)))
    r3 = RL.read_set(vals_of({"S001.nogate": [x] * 5}), RL.SEEDS3, P1, P3N, U, holm=False)["contrasts"]["S001.nogate"]
    assert r3["readings"]["CHAT"]["thr"] == pytest.approx(T4 * P3["F(CHAT)"][NI]["ref_rel"] / math.sqrt(3))
    assert r3["readings"]["CHAT"]["k"] == 3 and r3["beside_sigma_seed"]["readings"]["CHAT"]["df"] == 7


def test_sia_and_same_init_thresholds_at_k5_and_k3():
    v = vals_of({"S004.canonac": [-0.012] * 5, "S003.adamw": [0.02] * 5}, base=1.15)
    for seeds, k in ((RL.SEEDS5, 5), (RL.SEEDS3, 3)):
        r = RL.read_set(v, seeds, P1, P3N, U, holm=False)["contrasts"]
        assert r["S004.canonac"]["readings"]["CHAT"]["thr"] == pytest.approx(
            T7 * U * P1["F(CHAT)"]["SD_d_rel"] * 1.15 / math.sqrt(k))
        assert r["S003.adamw"]["readings"]["CHAT"]["thr"] == pytest.approx(T7 * P1["F(CHAT)"]["SD_d_rel"] * 1.15 / math.sqrt(k))
        assert r["S004.canonac"]["verdict"] == "NOMINATE" and r["S003.adamw"]["verdict"] == "REJECT"
        assert (r["S004.canonac"]["sd_source"], r["S003.adamw"]["sd_source"]) == ("SIA (E3 Part 1, df 7)",
                                                                                  "same init (E3 Part 1, df 7)")
        assert r["S004.canonac"]["readings"]["CHAT"]["delta"] == pytest.approx(0.0115)


def test_every_seed_clause_holds_over_all_five():
    r = RL.read_set(vals_of({"S004.canonac": [-0.012, -0.012, -0.012, -0.012, 0.0005]}), RL.SEEDS5, P1, P3N, U, True)
    c = r["contrasts"]["S004.canonac"]
    assert c["readings"]["CHAT"]["dbar"] < -c["readings"]["CHAT"]["thr"] and c["readings"]["CHAT"]["label"] != "BETTER"
    r3 = RL.read_set(vals_of({"S004.canonac": [0.0005, 0.0005, -0.012, -0.012, -0.012]}), RL.SEEDS3, P1, P3N, U, False)
    assert r3["contrasts"]["S004.canonac"]["verdict"] == "NOMINATE"      # 101 and 102 are not in the k = 3 reading
    assert r3["contrasts"]["S004.canonac"]["readings"]["CHAT"]["d"] == pytest.approx([-0.012] * 3)


def test_same_init_check_at_df_4_and_its_reread():
    ok = RL.read_set(vals_of({"S003.adamw": [0.02] * 5}), RL.SEEDS5, P1, P3N, U, False)
    chk = ok["same_init_checks"]["S003.adamw"]["CHAT"]
    assert chk["df"] == 4 and chk["limit_rel"] == pytest.approx(P1["F(CHAT)"]["SD_d_rel"] * 1.5401078725840163)
    assert ok["contrasts"]["S003.adamw"]["class"] == "same init"
    r = RL.read_set(vals_of({"S003.adamw": [0.01, 0.02, 0.03, 0.01, 0.03]}), RL.SEEDS5, P1, P3N, U, False)
    c = r["contrasts"]["S003.adamw"]
    assert not r["same_init_checks"]["S003.adamw"]["CHAT"]["ok"]
    assert c["class"] == "new init" and c["class_registered"] == "same init"
    assert c["labels"][:2] == [RL.FAILED_SAME, "underpowered"]       # sigma_init 0.287% > SD_d 0.242% on F(CHAT)
    assert c["readings"]["CHAT"]["df"] == 4 and c["reread_sd_larger"]["CHAT"]
    assert c["beside_sigma_seed"]["readings"]["CHAT"]["df"] == 7
    assert c["at_registered_sd"]["readings"]["CHAT"]["sd_ref"] == pytest.approx(P1["F(CHAT)"]["SD_d_rel"])
    # the SD the re-read replaced is the registered one (SD_d), not the re-read's own sigma_init
    assert c["sd_ref_registered"] == {m: x["sd_ref"] for m, x in c["at_registered_sd"]["readings"].items()}
    assert c["sd_ref_registered"]["CHAT"] == pytest.approx(P1["F(CHAT)"]["SD_d_rel"]) != c["readings"]["CHAT"]["sd_ref"]
    assert c["sd_source"] == "sqrt(2) x sigma_init (E3 Part 3, df 4)"
    r3 = RL.read_set(vals_of({"S003.adamw": [0.0, 0.0, 0.01, 0.02, 0.03]}), RL.SEEDS3, P1, P3N, U, False)
    assert r3["same_init_checks"]["S003.adamw"]["CHAT"]["df"] == 2


SIA7 = ["S002.novres", "S002.noqknorm", "S002.nonormscale", "S004.canonac", "S005.forget", "S006.mtp", "S007.smear"]


def test_pooled_sia_check_at_df_28_rereads_every_sia_arm():
    quiet = {k: [0.0] * 5 for k in SIA7}
    r = RL.read_set(vals_of(quiet), RL.SEEDS5, P1, P3N, U, True)
    pc = r["pooled_sia_check"]["CHAT"]
    assert pc["df"] == 28 and pc["arms"] == 7 and pc["ok"]
    assert pc["limit_rel"] == pytest.approx(U * P1["F(CHAT)"]["SD_d_rel"] * 1.2150417122679273)
    loud = dict(quiet, **{"S007.smear": [-0.02, 0.02, -0.02, 0.02, 0.0]})
    r = RL.read_set(vals_of(loud), RL.SEEDS5, P1, P3N, U, True)
    assert not r["pooled_sia_check"]["CHAT"]["ok"]
    for k in SIA7:
        c = r["contrasts"][k]
        assert c["class"] == "new init" and c["class_registered"] == "SIA" and RL.FAILED_POOLED in c["labels"]
        # sigma_init is SMALLER than u x SD_d on F(CHAT) (0.287% < 0.328%) and larger on F(PROSE) (0.210% > 0.198%)
        assert c["reread_sd_larger"] == {"CHAT": False, "PROSE": True} and "underpowered" in c["labels"]
        assert c["at_registered_sd"]["readings"]["CHAT"]["sd_ref"] == pytest.approx(U * P1["F(CHAT)"]["SD_d_rel"])
    small = {m: dict(n, SD_d_rel=n["SD_d_rel"] * 10) for m, n in P1.items()}     # every re-read SD smaller
    r = RL.read_set(vals_of({k: [0.0, 0.2, -0.2, 0.0, 0.0] for k in SIA7}), RL.SEEDS5, small, P3N, U, True)
    assert all("underpowered" not in r["contrasts"][k]["labels"] for k in SIA7)
    assert all(RL.FAILED_POOLED in r["contrasts"][k]["labels"] for k in SIA7)
    r3 = RL.read_set(vals_of(quiet), RL.SEEDS3, P1, P3N, U, False)
    assert r3["pooled_sia_check"]["CHAT"]["df"] == 14 and r3["holm_family"] == []
    assert all(c["holm"] is None for c in r3["contrasts"].values())


def test_holm_over_the_nine_at_k5():
    d = {k: [0.0] * 5 for k in RL.CONTRASTS}
    d.update({"S006.mtp": [0.017] * 5, "S004.canonac": [-0.012] * 5, "S007.smear": [-0.002] * 5})
    r = RL.read_set(vals_of(d), RL.SEEDS5, P1, P3N, U, True)
    assert r["holm_family"] == sorted(RL.CONTRASTS)
    hm = {k: c["holm"] for k, c in r["contrasts"].items()}
    assert hm["S006.mtp"] == "holds" and hm["S004.canonac"] == "holds" and hm["S007.smear"] == "does not hold"
    ps = {k: c["readings"]["CHAT"]["p_two_sided"] for k, c in r["contrasts"].items()}
    assert {k: v == "holds" for k, v in hm.items()} == AL.holm(ps)


def test_a_missing_seed_is_labelled_and_divergence_is_never_dropped():
    v = vals_of({"S007.smear": [-0.012] * 5, "S006.mtp": [0.0] * 5})
    v["S007.smear"][1][104] = None
    v["S006.mtp"][1][105] = {"diverged": True}
    r = RL.read_set(v, RL.SEEDS5, P1, P3N, U, True)["contrasts"]
    assert r["S007.smear"]["seeds"] == [101, 102, 103, 105] and "seeds missing [104]" in r["S007.smear"]["labels"]
    assert r["S007.smear"]["seeds_missing"] == [104]
    assert "UNSTABLE" in r["S006.mtp"]["labels"] and r["S006.mtp"]["verdict"] == "INCONCLUSIVE"
    assert r["S006.mtp"]["readings"]["CHAT"]["d"][-1] == AL.INF


def test_a_missing_seed_survives_a_failed_noise_check_reread():
    v = vals_of({"S003.adamw": [0.0, 0.04, 0.0, 0.03, 0.04]})
    v["S003.adamw"][1][104] = None
    r = RL.read_set(v, RL.SEEDS5, P1, P3N, U, False)
    c = r["contrasts"]["S003.adamw"]
    assert not r["same_init_checks"]["S003.adamw"]["CHAT"]["ok"] and c["class_registered"] == "same init"
    assert RL.FAILED_SAME in c["labels"] and "seeds missing [104]" in c["labels"] and c["seeds_missing"] == [104]
    assert c["seeds"] == [101, 102, 103, 105]


def test_agree_and_disagree_said_plainly_both_ways():
    a = RL.verdict_agree("NOMINATE", "TIE", "k = 5")
    assert a["agree"] == "DISAGREE" and a["says"] == "k = 2 NOMINATE not confirmed at k = 5 (reads TIE)"
    assert "20 to 30M confirmation" in a["would_change"] and "Max decides" in a["would_change"]
    b = RL.verdict_agree("TIE", "NOMINATE", "k = 3")
    assert b["agree"] == "DISAGREE" and b["says"] == "nominated only at k = 3 (k = 2 TIE)"
    assert RL.verdict_agree("REJECT", "TIE", "k = 5")["says"] == "k = 2 REJECT not confirmed at k = 5 (reads TIE)"
    assert RL.verdict_agree("TIE", "INCONCLUSIVE", "k = 3")["would_change"] == (
        "no 20 to 30M confirmation is queued at either reading; the wording of the verdict, if Max decides")
    assert RL.label_agree("UNRESOLVED", "EARLIER", "x", "what")["would_change"] == "what"
    assert RL.label_agree("LOWER", "LOWER", "x", "what")["would_change"] is None
    assert RL.verdict_agree("TIE", "INCONCLUSIVE", "k = 5")["says"] == "k = 2 TIE not confirmed at k = 5 (reads INCONCLUSIVE)"
    assert RL.verdict_agree("REJECT", "REJECT", "k = 5") == {"agree": "AGREE", "says": "REJECT at k = 2 and at k = 5",
                                                             "would_change": None}
    assert RL.label_agree("UNRESOLVED", "EARLIER", "S006.mtp onset")["agree"] == "DISAGREE"
    assert RL.label_agree("LOWER", "LOWER", "x")["agree"] == "AGREE"
    assert RL.label_agree("LOWER", "LOWER", "S005.forget HD_asst") == {
        "agree": "AGREE", "says": "S005.forget HD_asst: LOWER at k = 2 and at k = 5", "would_change": None}
    assert RL.label_agree("UNRESOLVED", "EARLIER", "S006.mtp onset")["says"] == "S006.mtp onset: UNRESOLVED at k = 2, EARLIER at k = 5"


def test_a_reject_not_confirmed_says_the_bet_it_ended_may_reopen():
    pre = "whether the bet this REJECT ended is reopened: "
    post = "; the k = 2 REJECT stands and reopening the bet is Max's decision"
    form = {"S002.novres": "S002 novres's REJECT: value residual stays in the baseline; no 30M arm removing it alone is "
                           "queued under row 19 (STAGE 1 VERDICTS)",
            "S003.adamw": "S003's REJECT: row 19's 30M check drops its AdamW arm, and a later optimizer flip at larger "
                          "size is not looked for (STAGE 1 VERDICTS)",
            "S006.mtp": "S006's REJECT: P-105 failed at 5M in this form (one t+2 head, weight decaying with the LR), "
                        "never \"P-105 failed\" (STAGE 2 VERDICTS)"}
    assert set(form) == {k for k, c in S2V["contrasts"].items() if c["verdict"] == "REJECT"}
    for k, f in form.items():
        for kx in ("TIE", "INCONCLUSIVE", "GUARD-FAIL"):
            a = RL.verdict_agree("REJECT", kx, "k = 5", k)
            assert a == {"agree": "DISAGREE", "says": f"k = 2 REJECT not confirmed at k = 5 (reads {kx})",
                         "would_change": pre + f + post}
        assert RL.verdict_agree("REJECT", "NOMINATE", "k = 3", k)["says"] == "nominated only at k = 3 (k = 2 REJECT)"
    flat = " ".join(" ".join(lines()).split())            # each form is quoted from the registered record
    for ph in ("value residual stays in the baseline; no 30M arm removing it alone is queued under row 19",
               "row 19's 30M check drops its AdamW arm", "A later optimizer flip at larger size is then not looked for",
               "failed at 5M in this form (one t+2 head, weight decaying with the LR)\", never \"P-105 failed\"",
               "(an NTP-to-MTP curriculum, two aux heads, 20M)", "FLAGGED for lower HD_asst"):
        assert ph in flat, ph
    assert RL.verdict_agree("REJECT", "TIE", "k = 5")["would_change"] == pre + "the bet its k = 2 REJECT ended" + post
    assert RL.c6_decided("HD_asst", "S005.forget") == ("at k = 2 this label fed S005's FLAG (BETTER on CHAT with LOWER HD_asst) on S005's NOMINATE; the "
                  "S005's FLAG line says whether the FLAG moves; reported to Max")
    assert RL.c6_decided("HD_user", "S005.forget") == RL.c6_decided("HD_asst", "S004.canonac") == RL.C6_DECIDED
    assert RL.ONSET_DECIDED["S007.smear"] == (
        "at k = 2 this onset (S007's Q2) gave no reason to take S007's TIE to 20M (Q2 and, after the lock, Tier 0 decide "
        "that); whether this reading gives one is Max's decision")
    k2on = json.load(open(os.path.join(L.HERE, "stage2_verdicts.json")))["onsets"]["contrasts"]
    assert {k: k2on[k]["label"] for k in RL.ONSET_KEYS} == {k: "UNRESOLVED" for k in RL.ONSET_KEYS}


def test_contrasts_are_the_recorded_picks_and_the_robust_runs():
    assert S2V["picks"]["S003"]["C"]["lrs"]["pick"] == [0.003, 2.0]
    for k, (cls, a, b) in RL.CONTRASTS.items():
        sid, arm = k.split(".")
        assert cls == L.SCREENS[sid]["cls"] and k in S2V["contrasts"]
        if sid != "S003":
            assert a == f"{sid.lower()}_{arm}_g{L.num(S2V['picks'][k]['pick'])}" + "_s{}"
        assert b == ("s005_base_s{}" if sid == "S005" else "base_s{}")
    new = {f.format(s) for s in RL.NEW_SEEDS for (_, a, b) in RL.CONTRASTS.values() for f in (a, b)} - \
        {f"base_s{s}" for s in RL.NEW_SEEDS}
    assert new | {f"s006_mtp_g1_s{s}" for s in RL.NEW_SEEDS} == set(RB_NEW)
    assert sorted(R.ROBUST_C6) == sorted(new) and len(R.ROBUST_C6) == 30
    assert sorted(R.ROBUST_RUNS) == sorted(RB_NEW) and len(R.ROBUST_RUNS) == 33
    assert RL.SHARED == tuple(k for k in RL.CONTRASTS if k != "S005.forget")


# ---- a fixture run tree: every run the reading opens, made-up values; the committed k = 2 records and E3 noise ----
BASE_ON = {101: 612, 102: 459, 103: 459, 104: 612, 105: 459}       # sigma_seed 83.802 steps
THR_SIA5 = T7 * U * P1["F(CHAT)"]["SD_d_rel"] / math.sqrt(5)       # relative k = 5 SIA threshold on F(CHAT)
# S002 noqknorm between the threshold at the fixture BASE's mean (1.15) and at E3 arm A's (1.1467): TIE at the BASE level,
# NOMINATE at E3's (the BASE level label differs from the verdict); S002 nonormscale BETTER at k = 5 by less than
# BASE-REPLAY's D(CHAT) moves it (sensitive at k = 5) and EQUAL at k = 3 (stable there)
D_E3 = -THR_SIA5 * (1.15 + P1["F(CHAT)"]["mean_a"]) / 2
D_CHAT = {"S001.nogate": [0.0005] * 5, "S002.novres": [0.01] * 5, "S002.noqknorm": [D_E3] * 5,
          "S002.nonormscale": [-0.0041] * 5, "S003.adamw": [0.02] * 5, "S004.canonac": [-0.012] * 5,
          "S005.forget": [-0.012, -0.012, 0.001, 0.001, 0.001], "S006.mtp": [0.017] * 5, "S007.smear": [-0.006] * 5}
D_PROSE = {"S004.canonac": [-0.01] * 5, "S006.mtp": [0.02] * 5}
ARM_ON = {"S004.canonac": -153, "S006.mtp": -153, "S007.smear": 0, "S005.forget": -153}
CODE_OLD = {"harness/model.py": "c0de"}
CODE_NEW = {"harness/model.py": "c0de2"}


def ck_of(name):
    """A run's made-up final checkpoint sha256 (the bytes of its name), in its C6 JSON and in final_sha256.txt."""
    return hashlib.sha256(name.encode()).hexdigest()


def put(runs, name, chat, prose, ind, hd_a, onset, code, sink=0.5, hd_u=None):
    write_run(runs, name, chat, prose, src=prose)
    grid = sorted(A.IND_GRID)
    with open(os.path.join(runs, name, "diag.jsonl"), "w") as f:
        for s in grid:
            f.write(json.dumps({"step": s, "ind": (ind if s >= onset else 0.0)}) + "\n")
    if code is None:
        return
    d = os.path.join(runs, name, "c6")
    os.makedirs(d, exist_ok=True)
    meta = {"checkpoint_sha256": ck_of(name), "code_sha256": code}
    role = lambda h: {"HD": h, "HD_none": 2 * h, "own": 1.0, "foreign": 1.0 + h, "none": 1.0 + 2 * h}  # noqa: E731
    hd = {"sets": {"oasst2": {"bpb": chat, "hd": {"by_role": {"assistant": role(hd_a), "user": role(hd_a / 2 if hd_u is None else hd_u)},
                                                  "by_turn": {}, "windows": 9, "kept": 5}}}}
    for job, res in (("ind", {"ind": ind}), ("hd", hd), ("attn", {"sink": [[sink, sink]] * 2, "gate_mean": None})):
        json.dump({**meta, "result": res}, open(os.path.join(d, f"{job}.json"), "w"))
    if name.startswith("s007_smear"):
        a = 0.2 if name.endswith("_s105") else 0.01           # near its init at four seeds of five, not at 105
        json.dump({**meta, "result": {"smear_alpha": [{"alpha": [a, a]}]}}, open(os.path.join(d, "modules.json"), "w"))


def tree(tmp, old_code_on=(), code_new=None, g1_on=-153):
    runs = str(tmp)
    new_code = CODE_NEW if code_new is None else code_new
    for s in RL.SEEDS5:
        i = s - 101
        for b in (f"base_s{s}", f"s005_base_s{s}"):
            put(runs, b, 1.15, 1.38, 8.0, 0.10, BASE_ON[s], new_code if b in R.ROBUST_C6 else CODE_OLD)
        for k, (_, a, _) in RL.CONTRASTS.items():
            n = a.format(s)
            code = CODE_OLD if (s < 103 or n in old_code_on) else new_code
            ind = 8.0 + (5.0 if k == "S004.canonac" else 0.0)
            hd = 0.05 if k == "S005.forget" else 0.10
            on = BASE_ON[s] + ARM_ON.get(k, 0)
            put(runs, n, 1.15 + D_CHAT[k][i], 1.38 + D_PROSE.get(k, [0.0] * 5)[i], ind, hd, on, code,
                sink=0.4 if k == "S001.nogate" else 0.5, hd_u=0.05)      # HD_user as BASE's: S005 LOWER on HD_asst only
        put(runs, f"s006_mtp_g1_s{s}", 1.16, 1.39, 8.0, 0.1, BASE_ON[s] + g1_on, None)    # IND-only: no C6 JSON
    names = [n for n in os.listdir(runs)]
    rec_old = {"ckpt_sha256": {n: ck_of(n) for n in names if n not in R.ROBUST_C6}, "code_sha256": CODE_OLD,
               "commit": "old0000"}
    rec_new = {"ckpt_sha256": {n: ck_of(n) for n in sorted(R.ROBUST_RUNS)}, "code_sha256": new_code, "commit": "new0000",
               "no_final": {}}
    return runs, rec_old, rec_new


# ---- the queue code records: a fixture git repo for the code paths, and a copy-back directory (queue log, lists) ----
CODE_FILES = {"harness/train.py": "train\n", "harness/data/readme.md": "not listed by the queue\n",
              "data_prep/bpb.py": "bpb\n", "tokenizer/v0/tok_v0_8k.json": "{}\n", "corpus/oodh.py": "oodh\n",
              "experiments/screens/x.py": "outside the code paths\n",
              "experiments/screens/plans/robustness_k5.txt": "train base_s103\n",
              **{p: f"e2 {i}\n" for i, p in enumerate(R.CODE_E2)}}
LISTED = sorted(p for p in CODE_FILES if not p.endswith(".md"))          # what code_hashes_screens would list
T_START, T_LIST = "2026-10-12 08:00:05", "20261012_080003"


def gitc(repo, *a):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=fixture", "-c", "init.defaultBranch=main",
                           "-C", str(repo), *a], check=True, capture_output=True, text=True, env=env).stdout


def code_repo(root):
    """A git repo holding CODE_FILES (commit one) and a second commit that changes harness/train.py; the registered
    (rev, n, digest) of commit one computed here with git ls-tree, independently of robust_read."""
    repo = root / "code"
    repo.mkdir()
    gitc(repo, "init", "-q")
    for p, t in CODE_FILES.items():
        os.makedirs(repo / os.path.dirname(p), exist_ok=True)
        (repo / p).write_text(t)
    gitc(repo, "add", "-A")
    gitc(repo, "commit", "-q", "-m", "one")
    one = gitc(repo, "rev-parse", "HEAD").strip()
    (repo / "harness/train.py").write_text("train, changed\n")
    gitc(repo, "commit", "-q", "-am", "two")
    two = gitc(repo, "rev-parse", "HEAD").strip()
    rows = gitc(repo, "ls-tree", "-r", one, "--", "harness", "data_prep", "tokenizer", "corpus", *R.CODE_E2).splitlines()
    txt = "".join(f"{p} {b}\n" for p, b in sorted((ln.split("\t")[1], ln.split()[2]) for ln in rows))
    return str(repo), one, two, (one, len(rows), hashlib.sha256(txt.encode()).hexdigest())


def rehash(copy):
    """queue_sha256.txt over queue_screens.txt and every code list, as robust_copyback.sh records writes it (after a
    test edits either, so the edit is read by the rule it tests)."""
    ps = ["queue_screens.txt"] + [f"code_lists/{n}" for n in sorted(os.listdir(os.path.join(copy, "code_lists")))]
    open(os.path.join(copy, "queue_sha256.txt"), "w").write(
        "".join(f"{hashlib.sha256(open(os.path.join(copy, p), 'rb').read()).hexdigest()}  {p}\n" for p in ps))


def queue_copy(root, commit, runs=None, plan="robustness_k5.txt", lists=None, clones=None, extra_log="", no_final=None,
               finals=None):
    """The copy-back's records phase: queue_screens.txt (an earlier stage2_replay session, then the robustness
    session), code_lists/ (the list the robustness session wrote, sha256 of each listed file), state.txt, an empty
    rc12.txt, final_sha256.txt (each of the 33 robustness runs with a final: ck_of, or finals[run]), no_final.txt (no_final
    {run: state}) and queue_sha256.txt."""
    d = root / "copy"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d / "code_lists")
    runs = R.ROBUST_RUNS if runs is None else runs
    log = ["2026-10-10 20:00:00 queue start: exp SCREENS, plan stage2_replay.txt (sha256 0123456789abcdef), code commit "
           + "2" * 40, "2026-10-10 20:00:02 train base_s101_rep1.yaml --require-committed", "2026-10-10 23:51:19 MARK x",
           f"{T_START} queue start: exp SCREENS, plan {plan} (sha256 0123456789abcdef), code commit {commit}"]
    log += [f"2026-10-12 08:{1 + i // 60:02d}:{i % 60:02d} train {r}.yaml --require-committed" for i, r in enumerate(runs)]
    (d / "queue_screens.txt").write_text("\n".join(log) + "\n" + extra_log)
    lists = {T_LIST: {p: hashlib.sha256(CODE_FILES[p].encode()).hexdigest() for p in LISTED}} if lists is None else lists
    for stamp, hs in lists.items():
        (d / "code_lists" / f"code_sha256_{stamp}.txt").write_text("".join(f"{h}  {p}\n" for p, h in hs.items()))
    clones = [commit] if clones is None else clones
    (d / "state.txt").write_text("queue log tail:\nx\nrobust waiter log tail:\ny\nrobust clones:\n"
                                 + "".join(f"qcode/{c[:12]}/ {c}\n" for c in clones))
    (d / "rc12.txt").write_text("")
    no_final = no_final or {}
    (d / "final_sha256.txt").write_text("".join(f"{(finals or {}).get(n, ck_of(n))}  {n}/{R.FINAL}\n"
                                                for n in R.ROBUST_RUNS if n not in no_final))
    (d / "no_final.txt").write_text("".join(f"{n} {st}\n" for n, st in no_final.items()))
    rehash(str(d))
    return str(d)


def rec_for(copy, commit, code=None):
    """The record "record" writes for this copy (its final_sha256.txt and no_final.txt) naming commit."""
    return {"commit": commit[:7], "code_sha256": CODE_NEW if code is None else code,
            "ckpt_sha256": R.parse_finals(open(os.path.join(copy, "final_sha256.txt")).read()),
            "no_final": R.parse_no_final(open(os.path.join(copy, "no_final.txt")).read())}


def run_files(runs, copy):
    """files_sha256.txt as robust_copyback.sh runs writes it for this run tree (the runs phase)."""
    fs = []
    for r in R.READ_RUNS:
        fs += [f"{r}/{f}" for f in R.VALUE_FILES if os.path.exists(os.path.join(runs, r, f))]
        fs += sorted(f"{r}/c6/{os.path.basename(x)}" for x in glob.glob(os.path.join(runs, r, "c6", "*.json")))
    open(os.path.join(copy, "files_sha256.txt"), "w").write(
        "".join(f"{hashlib.sha256(open(os.path.join(runs, p), 'rb').read()).hexdigest()}  {p}\n" for p in fs))


@pytest.fixture(scope="module")
def coderepo(tmp_path_factory):
    return code_repo(tmp_path_factory.mktemp("code"))


@pytest.fixture(scope="module")
def fixture_read(tmp_path_factory, coderepo):
    root = tmp_path_factory.mktemp("rb")
    runs, rec_old, rec_new = tree(root / "runs")
    repo, one, _, want = coderepo
    rec_new["commit"] = one[:7]
    copy = queue_copy(root, one)
    run_files(runs, copy)
    real = R.pinned
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(R, "pinned", lambda p: rec_old if p == R.C6REC else real(p))
        return R.read(runs, rec_new, copy, repo=repo, want=want), runs, rec_old, rec_new, copy, repo, want


def test_end_to_end_verdicts_k5_and_k3(fixture_read):
    res = fixture_read[0]
    k5, k3 = res["verdicts"]["k5"]["contrasts"], res["verdicts"]["k3"]["contrasts"]
    want5 = {"S001.nogate": "TIE", "S002.novres": "REJECT", "S002.noqknorm": "TIE", "S002.nonormscale": "NOMINATE",
             "S003.adamw": "REJECT", "S004.canonac": "NOMINATE", "S005.forget": "TIE", "S006.mtp": "REJECT",
             "S007.smear": "NOMINATE"}
    assert {k: c["verdict"] for k, c in k5.items()} == want5
    assert {k: c["verdict"] for k, c in k3.items()} == dict(want5, **{"S002.nonormscale": "TIE"})
    # the BASE level label: at E3 arm A's mean (1.1467, below the fixture BASE's 1.15) S002 noqknorm's dbar passes the
    # scaled threshold, so the label differs from the verdict; every other arm keeps its verdict there
    assert k5["S002.noqknorm"]["readings"]["CHAT"]["label"] == "EQUAL"
    assert {k: c["verdict_at_e3_mean"] for k, c in k5.items()} == dict(want5, **{"S002.noqknorm": "NOMINATE"})
    # at k = 3 too (the BASE level label "on every contrast"): noqknorm's dbar is under the k = 3 threshold at both means
    assert {k: c["verdict_at_e3_mean"] for k, c in k3.items()} == dict(want5, **{"S002.nonormscale": "TIE"})
    assert all(c["verdict_at_e3_mean"] == S2.at_e3_mean(c, P1) for c in list(k5.values()) + list(k3.values()))
    assert k5["S005.forget"]["readings"]["CHAT"]["d"] == pytest.approx(D_CHAT["S005.forget"])
    assert k3["S005.forget"]["readings"]["CHAT"]["d"] == pytest.approx([0.001] * 3)
    assert all(c["seeds"] == list(RL.SEEDS5) for c in k5.values()) and all(c["seeds"] == [103, 104, 105] for c in k3.values())
    assert res["verdicts"]["k5"]["pooled_sia_check"]["CHAT"]["df"] == 28 and res["verdicts"]["k5"]["pooled_sia_check"]["CHAT"]["ok"]
    assert k5["S003.adamw"]["noise_check"]["CHAT"]["df"] == 4
    assert k5["S001.nogate"]["readings"]["CHAT"]["df"] == 4 and k5["S001.nogate"]["beside_sigma_seed"]["verdict"] == "TIE"
    assert k5["S004.canonac"]["holm"] == "holds" and k3["S004.canonac"]["holm"] is None
    assert k5["S004.canonac"]["verdict_at_e3_mean"] == "NOMINATE"
    t = res["table"]["verdicts"]
    assert t["S004.canonac"]["at_k5"]["agree"] == "AGREE" and t["S006.mtp"]["at_k3"]["agree"] == "AGREE"
    assert t["S005.forget"]["at_k5"]["says"] == "k = 2 NOMINATE not confirmed at k = 5 (reads TIE)"
    assert t["S007.smear"]["at_k5"]["says"] == "nominated only at k = 5 (k = 2 TIE)"
    assert t["S007.smear"]["at_k3"]["says"] == "nominated only at k = 3 (k = 2 TIE)"
    assert {k for k, r in t.items() if r["at_k5"]["agree"] == "DISAGREE"} == {"S005.forget", "S007.smear",
                                                                             "S002.nonormscale"}
    fl = res["table"]["flags_to_max"]
    assert any(f.startswith("S007.smear: nominated only at k = 3 (k = 2 TIE); a 20 to 30M") for f in fl)
    assert any(f.startswith("S005.forget: k = 2 NOMINATE not confirmed at k = 5 (reads TIE); the 20 to 30M") for f in fl)


def test_end_to_end_onsets_at_k5(fixture_read):
    on = fixture_read[0]["onsets"]
    assert on["sigma"]["sigma_seed"] == pytest.approx(83.80155129829042) and on["sigma"]["df"] == 4
    c = on["contrasts"]
    assert c["S004.canonac"]["thr"] == pytest.approx(147.15368599083035) and c["S004.canonac"]["k"] == 5
    assert c["S004.canonac"]["runs"] == [f"s004_canonac_g1_s{s}" for s in RL.SEEDS5]
    assert c["S006.mtp"]["runs"] == [f"s006_mtp_g1_s{s}" for s in RL.SEEDS5]
    assert {k: x["label"] for k, x in c.items()} == {"S004.canonac": "EARLIER", "S006.mtp": "EARLIER",
                                                     "S007.smear": "UNRESOLVED"}
    assert on["holm_family"] == list(RL.ONSET_KEYS)
    assert on["s006_trigger"]["k5_earlier"] and not on["s006_trigger"]["fires"] and "flag to Max" in on["s006_trigger"]["flag"]
    sd = on["s005_descriptive"]             # arm minus its own BASE: one interval earlier at every seed
    assert sd["dbar"] == -153 and sd["d"] == [-153] * 5 and (sd["earlier"], sd["later"], sd["same"]) == (5, 0, 0)
    tb = fixture_read[0]["table"]
    assert tb["onsets"]["S006.mtp"]["says"] == "S006.mtp onset: UNRESOLVED at k = 2, EARLIER at k = 5"
    assert on["s006_trigger"]["flag"] in tb["flags_to_max"]
    fl = tb["flags_to_max"]
    assert ("S004.canonac onset: UNRESOLVED at k = 2, EARLIER at k = 5; at k = 2 this onset was reported beside S004's "
            "verdict and changed no verdict (AMENDMENT BASE-DIAG, ONSET RULE; S004's ONSET READING), so no registered "
            "consequence moves; reported to Max") in fl
    assert ("S006.mtp onset: UNRESOLVED at k = 2, EARLIER at k = 5; at k = 2 this onset (S006's Q2) decided its FOLLOW-UP "
            "TRIGGER and its ledger wording: only EARLIER pre-registers the three arms (the NTP-to-MTP curriculum, two aux "
            "heads, 20M) and makes the row \"earlier induction at a loss cost at 5M\"; the trigger reads the registered "
            "k = 2 onset, so neither moves on this reading alone; Max decides") in fl
    assert not any(f.startswith("S007.smear onset") for f in fl)


def test_end_to_end_c6_at_k5_with_two_code_records(fixture_read):
    res, runs, rec_old, rec_new = fixture_read[:4]
    c6 = res["c6"]
    assert all(x["ok"] for x in c6["checks"].values()) and len(c6["checks"]) == 5 + 5 + 45
    assert c6["records"] == {"robust group": rec_new["commit"], "other runs": "old0000"}
    ind, hd = c6["metrics"]["IND"], c6["metrics"]["HD_asst"]
    assert ind["contrasts"]["S004.canonac"]["label"] == "HIGHER" and ind["contrasts"]["S004.canonac"]["k"] == 5
    assert ind["noise_checks"]["pooled_sia"]["df"] == 28 and ind["noise_checks"]["S003.adamw"]["df"] == 4
    assert hd["contrasts"]["S005.forget"]["label"] == "LOWER" and len(hd["holm_family"]) == 9
    assert c6["s005_flag"] == {"chat_label": "EQUAL", "hd_asst_label": "LOWER", "flagged": False}
    assert c6["metrics"]["HD_user"]["contrasts"]["S005.forget"]["label"] == "UNRESOLVED"     # the flag reads HD_asst
    assert res["table"]["s005_flag"]["says"] == "S005's FLAG: flagged at k = 2, not flagged at k = 5"
    for m in ("HDn_asst", "HDn_user"):                     # HD_none: descriptive beside the rule, every contrast
        assert set(c6["metrics"][m]["contrasts"]) == set(RL.CONTRASTS) and "label" not in c6["metrics"][m]["contrasts"]["S004.canonac"]
        assert c6["metrics"][m]["part4d_noise"] is not None
    hn = c6["metrics"]["HDn_asst"]["contrasts"]["S005.forget"]          # arm minus BASE: HD_none 0.10 against 0.20
    assert hn["dbar"] == pytest.approx(-0.10) and (hn["lower"], hn["higher"], hn["same"]) == (5, 0, 0)
    assert hn["arm"][103] == pytest.approx(0.10) and hn["base"][103] == pytest.approx(0.20)
    fl = res["table"]["flags_to_max"]
    assert ("S005's FLAG: flagged at k = 2, not flagged at k = 5; at k = 2 the FLAG marked S005's NOMINATE (P-020 a 5M "
            "loss candidate, FLAGGED for lower HD_asst; its behaviour test PLAN 3d at 30M; nothing adopted, STAGE 2 "
            "VERDICTS); whether the flag is carried is Max's decision") in fl
    assert ("S004.canonac IND: UNRESOLVED at k = 2, HIGHER at k = 5; at k = 2 this label was report-only and changed no "
            "verdict (AMENDMENT C6-DIAG, READING RULE), so no registered consequence moves; reported to Max") in fl
    assert res["table"]["c6"]["HD_asst S005.forget"]["would_change"] is None
    sp = c6["reported"]["s001_sink_paired"]
    assert sorted(sp["gate_on_minus_off_per_seed"]) == list(RL.SEEDS5)
    assert sp["seeds_positive_per_layer"] == [list(RL.SEEDS5)] * 2 and sp["seeds_negative_per_layer"] == [[], []]
    assert res["table"]["c6"]["HD_asst S005.forget"]["agree"] == "AGREE"
    ni = c6["reported"]["near_init"]["S007.smear"]
    assert sorted(ni["per_seed"]) == list(RL.SEEDS5) and ni["fires"] is False and ni["per_seed"][105] == 0.2
    assert res["table"]["c6"]["IND S004.canonac"]["says"] == "S004.canonac IND: UNRESOLVED at k = 2, HIGHER at k = 5"


def test_a_reject_not_confirmed_reaches_max_with_its_bet(fixture_read):
    import copy
    res = fixture_read[0]
    v = copy.deepcopy(res["verdicts"])
    v["k5"]["contrasts"]["S003.adamw"]["verdict"] = "TIE"
    v["k3"]["contrasts"]["S006.mtp"]["verdict"] = "INCONCLUSIVE"
    k2, c6k2 = json.load(open(R.STAGE2)), json.load(open(R.C6K2))
    fl = R.table(k2, c6k2, v, res["onsets"], res["c6"], res["base_replay"], {})["flags_to_max"]
    assert ("S003.adamw: k = 2 REJECT not confirmed at k = 5 (reads TIE); whether the bet this REJECT ended is reopened: "
            "S003's REJECT: row 19's 30M check drops its AdamW arm, and a later optimizer flip at larger size is not "
            "looked for (STAGE 1 VERDICTS); the k = 2 REJECT stands and reopening the bet is Max's decision") in fl
    assert ("S006.mtp: k = 2 REJECT not confirmed at k = 3 (reads INCONCLUSIVE); whether the bet this REJECT ended is "
            "reopened: S006's REJECT: P-105 failed at 5M in this form (one t+2 head, weight decaying with the LR), never "
            "\"P-105 failed\" (STAGE 2 VERDICTS); the k = 2 REJECT stands and reopening the bet is Max's decision") in fl


def test_an_s005_hd_asst_disagreement_reaches_max_as_the_flag_input(fixture_read):
    import copy
    res = fixture_read[0]
    c6 = copy.deepcopy(res["c6"])
    c6["metrics"]["HD_asst"]["contrasts"]["S005.forget"]["label"] = "UNRESOLVED"
    k2, c6k2 = json.load(open(R.STAGE2)), json.load(open(R.C6K2))
    t = R.table(k2, c6k2, res["verdicts"], res["onsets"], c6, res["base_replay"], {})
    assert t["c6"]["HD_asst S005.forget"]["would_change"] == RL.C6_S005_HD != RL.C6_DECIDED
    assert ("S005.forget HD_asst: LOWER at k = 2, UNRESOLVED at k = 5; at k = 2 this label fed S005's FLAG (BETTER on "
            "CHAT with LOWER HD_asst) on S005's NOMINATE; the S005's FLAG line says whether the FLAG moves; reported to "
            "Max") in t["flags_to_max"]
    assert not [f for f in res["table"]["flags_to_max"] if f.startswith("S005.forget HD_asst")]      # AGREE as read


def test_c6_checks_hold_each_run_to_its_own_record(tmp_path, monkeypatch):
    runs, rec_old, rec_new = tree(tmp_path / "runs", old_code_on=("s004_canonac_g1_s104",))
    monkeypatch.setattr(R, "pinned", lambda p, real=R.pinned: rec_old if p == R.C6REC else real(p))
    repo, one, _, want = code_repo(tmp_path)
    rec_new["commit"] = one[:7]
    copy = queue_copy(tmp_path, one)
    run_files(runs, copy)
    c6 = R.read(runs, rec_new, copy, repo=repo, want=want)["c6"]
    bad = [n for n, x in c6["checks"].items() if not x["ok"]]
    assert bad == ["s004_canonac_g1_s104"] and "code_sha256" in c6["checks"][bad[0]]["why"][0]
    assert c6["metrics"]["IND"]["contrasts"]["S004.canonac"]["reading"] == "descriptive"
    copy = queue_copy(tmp_path, one, finals={"s007_smear_g1_s103": "0" * 64})       # the PC's final is not the C6 JSONs'
    run_files(runs, copy)
    rec_new["ckpt_sha256"]["s007_smear_g1_s103"] = "0" * 64
    c6 = R.read(runs, rec_new, copy, repo=repo, want=want)["c6"]
    assert not c6["checks"]["s007_smear_g1_s103"]["ok"] and c6["checks"]["base_s103"]["ok"]


def test_end_to_end_base_replay_at_k5(fixture_read):
    rp = fixture_read[0]["base_replay"]
    committed = json.load(open(R.REPLAY))
    assert rp["D"]["CHAT"] == committed["readings"]["CHAT"]["D"]["value"] and rp["D_onset"] == committed["D_onset"]
    assert rp["labels"]["S005.forget"] == "not applicable"
    assert {k for k, v in rp["labels"].items() if v.startswith("BASE replay: ")} == set(RL.SHARED)
    assert rp["labels"]["S004.canonac"] == "BASE replay: stable"
    # nonormscale: BETTER at k = 5 by less than D(CHAT) moves it, so the k = 5 label is sensitive (at k = 3 it is EQUAL)
    assert rp["labels"]["S002.nonormscale"] == "BASE replay: sensitive (TIE at the replay level)"
    assert committed["D_onset"] < 0 and rp["onset_labels"] == {     # BASE moved by D_onset: every d_s by +76.5 steps
        "S004.canonac": "BASE replay: sensitive (UNRESOLVED at the replay level)",
        "S006.mtp": "BASE replay: sensitive (UNRESOLVED at the replay level)", "S007.smear": "BASE replay: stable"}
    tb = fixture_read[0]["table"]
    assert tb["verdicts"]["S002.nonormscale"]["replay_k5"] == rp["labels"]["S002.nonormscale"]
    assert tb["onsets"]["S004.canonac"]["replay_k5"] == rp["onset_labels"]["S004.canonac"]


def test_replay_relabel_moves_every_one_of_the_five_seeds():
    import basereplay as B
    v = RL.read_set(vals_of({"S007.smear": [-0.0042] * 5}, base=1.15), RL.SEEDS5, P1, P3N, U, True)
    c = v["contrasts"]["S007.smear"]
    assert c["verdict"] == "NOMINATE"
    dm = {k: 0.0 for k in B.KEYS}
    assert R.replay_part(v, {"contrasts": {}}, {"readings": {k: {"D": {"value": 0.0}} for k in B.KEYS},
                                               "D_onset": 0})["labels"]["S007.smear"] == "BASE replay: stable"
    dm["CHAT"] = -0.0005                         # BASE replay ran lower: every d_s moves by +0.0005 at all five seeds
    got = R.replay_part(v, {"contrasts": {}}, {"readings": {k: {"D": {"value": dm[k]}} for k in B.KEYS}, "D_onset": 0})
    assert got["labels"]["S007.smear"].startswith("BASE replay: sensitive")


GOLDEN = os.path.join(HERE, "golden_robust_table.txt")       # text() of fixture_read, each row read by hand once
TRIGGER_FLAG = ("S006 reads EARLIER at k = 5: a flag to Max; the FOLLOW-UP TRIGGER reads the registered k = 2 onset "
                "and does not fire on this alone")


def flags_in(txt):
    """The FLAGS TO MAX block of text() with each wrapped flag joined back into one line."""
    block = txt.split("\nFLAGS TO MAX\n", 1)[1]
    return [x[2:] for x in re.sub(r"\n {4}(?=\S)", " ", block).splitlines()]


@pytest.fixture(scope="module")
def variant_read(tmp_path_factory, coderepo):
    """fixture_read's tree with: s003_adamw_e3_r2_s101 unscored (no bpb.jsonl: a seed missing at k = 5 only);
    s007_smear_g1_s104 with a GAP marker and no final checkpoint or C6 JSON (no_final.txt "GAP": missing at k = 5 and
    at k = 3); s001_nogate_g1_s103's SINK equal to its BASE's (a zero paired difference at one seed); s005_base_s104 with
    no diag.jsonl (no S005 BASE onset at 104); S006's g 1 onsets one interval LATER than BASE at every seed."""
    root = tmp_path_factory.mktemp("variant")
    runs, rec_old, rec_new = tree(root / "runs", g1_on=153)
    os.remove(os.path.join(runs, "s003_adamw_e3_r2_s101", "bpb.jsonl"))
    gap = os.path.join(runs, "s007_smear_g1_s104")
    open(os.path.join(gap, "GAP"), "w").close()
    shutil.rmtree(os.path.join(gap, "c6"))
    att = os.path.join(runs, "s001_nogate_g1_s103", "c6", "attn.json")
    a = json.load(open(att))
    a["result"]["sink"] = [[0.5, 0.5]] * 2
    json.dump(a, open(att, "w"))
    os.remove(os.path.join(runs, "s005_base_s104", "diag.jsonl"))
    repo, one, _, want = coderepo
    nf = {"s007_smear_g1_s104": "GAP"}
    copy = queue_copy(root, one, no_final=nf)
    run_files(runs, copy)
    rec_new = dict(rec_for(copy, one), code_sha256=rec_new["code_sha256"])
    assert "s007_smear_g1_s104" not in rec_new["ckpt_sha256"] and rec_new["no_final"] == nf
    real = R.pinned
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(R, "pinned", lambda p: rec_old if p == R.C6REC else real(p))
        return R.read(runs, rec_new, copy, repo=repo, want=want), runs


def test_the_text_table_is_the_golden(fixture_read):
    t = fixture_read[0]["table"]
    txt = R.text(t)
    assert txt == open(GOLDEN).read()
    assert max(len(x) for x in txt.splitlines()) <= R.WIDTH == 150
    assert flags_in(txt) == t["flags_to_max"] and len(t["flags_to_max"]) == 15       # every flag, whole, in order
    assert R.text(dict(t, flags_to_max=[])).endswith("\nRUNS WITH NO FINAL CHECKPOINT: none\nFLAGS TO MAX: none\n")


def test_table_cells_come_from_their_own_blocks(fixture_read, variant_read):
    c6k2 = json.load(open(R.C6K2))
    for res in (fixture_read[0], variant_read[0]):
        v, t = res["verdicts"], res["table"]
        for k, r in t["verdicts"].items():
            c5, c3 = v["k5"]["contrasts"][k], v["k3"]["contrasts"][k]
            assert (r["k5"], r["k5_labels"], r["k5_holm"]) == (c5["verdict"], c5["labels"], c5["holm"])
            assert (r["k3"], r["k3_labels"]) == (c3["verdict"], c3["labels"])
            assert r["replay_k5"] == res["base_replay"]["labels"][k]
            assert r["at_k3"] == RL.verdict_agree(r["k2"], c3["verdict"], "k = 3", k)
        for mk, r in t["c6"].items():
            m, k = mk.split(" ")
            b = res["c6"]["metrics"][m]["contrasts"][k]
            assert (r["k5"], r["k5_labels"], r["k5_holm"]) == (b.get("label") or b["reading"], b.get("labels", []),
                                                              b.get("holm"))
    # the k = 2 C6 labels and Holm differ from the k = 5 ones here, so a cell read from the k = 2 block would show
    t = fixture_read[0]["table"]
    assert t["c6"]["HD_asst S002.novres"]["k5_labels"] == [] != c6k2["metrics"]["HD_asst"]["contrasts"]["S002.novres"]["labels"]
    assert t["c6"]["HD_asst S001.nogate"]["k5_holm"] == "does not hold" != c6k2["metrics"]["HD_asst"]["contrasts"]["S001.nogate"]["holm"]
    n = t["verdicts"]["S002.nonormscale"]        # k = 3 and k = 5 differ in verdict
    assert (n["k2"], n["k5"], n["at_k5"]["agree"], n["k3"], n["at_k3"]["agree"]) == ("TIE", "NOMINATE", "DISAGREE",
                                                                                    "TIE", "AGREE")
    vt = variant_read[0]["table"]["verdicts"]    # k = 3 and k = 5 differ in labels
    assert vt["S003.adamw"]["k5_labels"] == ["seeds missing [101]"] and vt["S003.adamw"]["k3_labels"] == []
    assert vt["S007.smear"]["k5_labels"] == ["seeds missing [104]"] == vt["S007.smear"]["k3_labels"]


def test_labels_and_runs_with_no_final_are_printed(variant_read):
    res = variant_read[0]
    t, txt = res["table"], R.text(res["table"])
    lines = txt.splitlines()
    i = next(j for j, x in enumerate(lines) if x.startswith("S003.adamw "))
    assert lines[i + 1:i + 3] == ["    k = 5 labels: seeds missing [101]", "    k = 3 labels: none"]
    i = next(j for j, x in enumerate(lines) if x.startswith("S007.smear "))
    assert lines[i + 1:i + 3] == ["    k = 5 labels: seeds missing [104]", "    k = 3 labels: seeds missing [104]"]
    assert res["code_records"]["no_final"] == t["no_final"] == {"s007_smear_g1_s104": "GAP"}
    assert "RUNS WITH NO FINAL CHECKPOINT\n  s007_smear_g1_s104: GAP\nFLAGS TO MAX\n" in txt
    how = {"state": "GAP", "c7": "seed 104 is missing from S007.smear", "onset": "has no onset of it (missing)",
           "c6": "reads no value of it"}
    assert t["no_final_read"] == {"s007_smear_g1_s104": how}
    assert t["flags_to_max"][0] == ("s007_smear_g1_s104: no final checkpoint on the PC (GAP). C7: seed 104 is missing from "
                                    "S007.smear. Onset rule: has no onset of it (missing). C6: reads no value of it.")
    # the account is the reading's own blocks: a check that passed would be reported as read
    seen = R.no_final_read(variant_read[1], {"s007_smear_g1_s104": "GAP"}, res["verdicts"], res["onsets"],
                           {"s007_smear_g1_s104": {"ok": True}})
    assert seen == {"s007_smear_g1_s104": dict(how, c6="reads it")}
    blk = {"contrasts": {"S007.smear": {"seeds_missing": [104], "dropped_base_diverged": [], "readings": {}}}}
    both = R.no_final_read(variant_read[1], {"s007_smear_g1_s104": "GAP"}, {"k5": dict(blk, k=5), "k3": dict(blk, k=3)},
                           res["onsets"], {})
    assert both["s007_smear_g1_s104"] == dict(how, c6="does not read this run", c7="seed 104 is missing from S007.smear; at "
                                              "k = 5 and k = 3 S007.smear has fewer than 2 seeds left and reads no seed")
    assert R.no_final_flag("x_s103", {"state": "none", "c7": "A", "onset": "B", "c6": "C"}) == (
        "x_s103: no final checkpoint on the PC (none). C7: A. Onset rule: B. C6: C.")
    assert flags_in(txt) == t["flags_to_max"] and max(len(x) for x in lines) <= 150
    c6 = res["c6"]
    assert not c6["checks"]["s007_smear_g1_s104"]["ok"] and c6["metrics"]["IND"]["contrasts"]["S007.smear"]["reading"] == "descriptive"
    assert t["c6"]["IND S007.smear"]["k5"] == "descriptive"
    import copy                                     # a C6 row's k = 5 labels are printed beside its Holm
    tl = copy.deepcopy(t)
    tl["c6"]["IND S004.canonac"]["k5_labels"] = [RL.FAILED_POOLED, "underpowered"]
    assert ("  IND S004.canonac            UNRESOLVED  HIGHER      DISAGREE  holds          noise check failed (pooled SIA); "
            "underpowered\n") in R.text(tl)


def test_the_s006_trigger_flag_is_pinned_and_only_earlier_raises_it(fixture_read, variant_read, tmp_path):
    assert fixture_read[0]["onsets"]["s006_trigger"] == {"k5_earlier": True, "fires": False, "flag": TRIGGER_FLAG}
    later = variant_read[0]["onsets"]
    assert later["contrasts"]["S006.mtp"]["label"] == "LATER"
    assert later["s006_trigger"] == {"k5_earlier": False, "fires": False, "flag": None}
    assert not [f for f in variant_read[0]["table"]["flags_to_max"] if "S006 reads" in f]
    on = R.onset_part(tree(tmp_path / "runs", g1_on=0)[0])
    assert on["contrasts"]["S006.mtp"]["label"] == "UNRESOLVED"
    assert on["s006_trigger"] == {"k5_earlier": False, "fires": False, "flag": None}


def test_s005_onset_and_the_reported_c6_readings(fixture_read, variant_read):
    sd = variant_read[0]["onsets"]["s005_descriptive"]        # no S005 BASE onset at 104: read at the four others
    assert sd["d"] == [-153] * 4 and sd["dbar"] == -153 and sd["earlier"] == 4
    assert sd["arm_onset_half"] == {s: BASE_ON[s] - 153 for s in RL.SEEDS5}
    assert sd["base_onset_half"] == {**{s: BASE_ON[s] for s in RL.SEEDS5}, 104: None}
    assert sd["states"][104][0] == "ok" != sd["states"][104][1] and sd["states"][101] == ["ok", "ok"]
    sp = variant_read[0]["c6"]["reported"]["s001_sink_paired"]       # zero difference at 103: neither sign
    assert sp["gate_on_minus_off_per_seed"][103] == [0.0, 0.0]
    assert sp["seeds_positive_per_layer"] == [[101, 102, 104, 105]] * 2 and sp["seeds_negative_per_layer"] == [[], []]
    p4 = json.load(open(R.PART4D))
    sr = fixture_read[0]["c6"]["scorer_replay"]
    assert sr == {m: p4["metrics"][m]["part1_5M"]["scorer_replay"] for m in C6.P4.METRICS}
    assert set(sr) == {"IND", "HD_asst", "HD_user", "HDn_asst", "HDn_user"} and None not in sr.values()


def test_tables_text_and_cli(fixture_read, tmp_path, monkeypatch, capsys):
    res, runs, rec_old, rec_new, copy, repo, want = fixture_read
    rn = tmp_path / "rec.json"
    rn.write_text(json.dumps(rec_new))
    real = R.pinned
    monkeypatch.setattr(R, "pinned", lambda p: rec_old if p == R.C6REC else real(p))
    monkeypatch.setattr(R, "REGISTERED", want)
    out, tab = tmp_path / "o.json", tmp_path / "t.txt"
    capsys.readouterr()
    assert R.main(["read", "--runs", runs, "--record-robust", str(rn), "--queue-copy", copy, "--repo", repo,
                   "--out", str(out), "--tables", str(tab)]) == 0
    assert capsys.readouterr().out == ""                       # with --out, the JSON goes to the file only
    got = json.load(open(out))
    assert got["table"]["verdicts"]["S007.smear"]["k5"] == "NOMINATE" and tab.read_text() == open(GOLDEN).read()
    assert got["code_records"]["commit"] == want[0] and got["code_records"]["ok"]
    assert R.main(["read", "--runs", runs, "--record-robust", str(rn), "--queue-copy", copy, "--repo", repo]) == 0
    assert json.loads(capsys.readouterr().out)["table"] == got["table"]       # without it, to stdout


def test_the_part3_noise_is_read_only_through_its_pin(fixture_read, monkeypatch):
    res, runs, rec_old, rec_new, copy, repo, want = fixture_read
    real = R.pinned
    monkeypatch.setattr(R, "pinned", lambda p: rec_old if p == R.C6REC else real(p))
    monkeypatch.setitem(R.PINS, R.PART3, "0" * 64)
    with pytest.raises(A.Refused, match=r"results_part3.json: sha256 17b1614d0e0f2633\.\.\., want 0000000000000000"):
        R.read(runs, rec_new, copy, repo=repo, want=want)


def test_rc12_and_unpinned_inputs_are_refused(tmp_path, capsys, monkeypatch):
    runs, rec_old, rec_new = tree(tmp_path / "runs")
    repo, one, _, want = code_repo(tmp_path)
    rec_new["commit"] = one[:7]
    copy = queue_copy(tmp_path, one)
    run_files(runs, copy)
    monkeypatch.setattr(R, "REGISTERED", want)
    rn = tmp_path / "rec.json"
    rn.write_text(json.dumps(rec_new))
    q = ["--queue-copy", copy, "--repo", repo]
    open(os.path.join(runs, "s003_adamw_e3_r2_s104", "rc12_eval.jsonl"), "w").close()
    out = tmp_path / "o.json"
    assert R.main(["read", "--runs", runs, "--record-robust", str(rn), *q, "--out", str(out)]) == 3 and not out.exists()
    assert "RC-12 GUARD" in capsys.readouterr().err
    os.remove(os.path.join(runs, "s003_adamw_e3_r2_s104", "rc12_eval.jsonl"))
    os.makedirs(os.path.join(runs, "s001_nogate_g1_s1"))
    open(os.path.join(runs, "s001_nogate_g1_s1", "rc12_eval.jsonl"), "w").close()   # a run the reading never opens
    assert R.main(["read", "--runs", runs, "--record-robust", str(rn), *q, "--out", str(out)]) == 3 and not out.exists()
    assert "RC-12 GUARD" in capsys.readouterr().err
    os.remove(os.path.join(runs, "s001_nogate_g1_s1", "rc12_eval.jsonl"))
    cp = tmp_path / "stage2_verdicts.json"
    cp.write_text(open(R.STAGE2).read())
    assert R.main(["read", "--runs", runs, "--record-robust", str(rn), *q, "--stage2", str(cp), "--out", str(out)]) == 3
    assert "not a pinned input" in capsys.readouterr().err and not out.exists()
    for p, sha in R.PINS.items():
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == sha, p
    monkeypatch.setitem(R.PINS, str(cp), R.PINS[R.STAGE2])           # a pinned path whose bytes differ
    cp.write_text(open(R.STAGE2).read().replace('"TIE"', '"NOMINATE"', 1))
    assert R.main(["read", "--runs", runs, "--record-robust", str(rn), *q, "--stage2", str(cp), "--out", str(out)]) == 3
    assert "the committed record" in capsys.readouterr().err and not out.exists()


def test_code_check_passes_on_the_registered_tree(tmp_path, coderepo):
    repo, one, two, want = coderepo
    c = queue_copy(tmp_path, one)
    got = R.code_check(c, repo, rec_for(c, one), want)
    assert got["ok"] and got["commit"] == one and got["runs"] == 33 and got["code_lists"] == [f"code_sha256_{T_LIST}.txt"]
    assert got["sessions"] == [{"time": T_START, "plan": "robustness_k5.txt", "commit": one}]
    relaunch = (f"2026-10-12 11:00:00 queue start: exp SCREENS, plan robustness_k5.txt (sha256 0123456789abcdef), code "
                f"commit {one}\n2026-10-12 11:00:01 train s007_smear_g1_s105.yaml --require-committed\n")
    lists = {T_LIST: {p: hashlib.sha256(CODE_FILES[p].encode()).hexdigest() for p in LISTED}}
    lists["20261012_110000"] = dict(lists[T_LIST], **{"experiments/screens/new.py": "0" * 64})   # outside the paths
    c = queue_copy(tmp_path, one, lists=lists, extra_log=relaunch)
    got = R.code_check(c, repo, rec_for(c, one), want)
    assert got["code_lists"] == [f"code_sha256_{T_LIST}.txt", "code_sha256_20261012_110000.txt"]
    # a power cut's NUL tail glues the cut session's last line in front of the next start line (boot.d/40_screens.sh):
    # a run of NULs ends a line, so the relaunch still reads as its own session and its code list is still compared
    nul = "2026-10-12 10:58:00 train s007_smear_g1_s1" + "\x00" * 37 + relaunch.replace("\n2026", "\n\x00\x002026")
    c = queue_copy(tmp_path, one, lists=lists, extra_log=nul)
    got = R.code_check(c, repo, rec_for(c, one), want)
    assert [x["time"] for x in got["sessions"]] == [T_START, "2026-10-12 11:00:00"]
    assert got["code_lists"] == [f"code_sha256_{T_LIST}.txt", "code_sha256_20261012_110000.txt"]
    two_nul = nul.replace(one, two)
    refused(queue_copy(tmp_path, one, lists=lists, extra_log=two_nul, clones=[one, two]), repo, one, want,
            "trained from 2 commits", f"commit {two[:12]}: its code paths differ")


def refused(copy, repo, commit, want, *why):
    with pytest.raises(A.Refused) as e:
        R.code_check(copy, repo, rec_for(copy, commit), want)
    for w in why:
        assert w in str(e.value), (w, str(e.value))


def test_code_check_fails_closed(tmp_path, coderepo):
    repo, one, two, want = coderepo
    ok = {p: hashlib.sha256(CODE_FILES[p].encode()).hexdigest() for p in LISTED}
    refused(queue_copy(tmp_path, one, runs=R.ROBUST_RUNS[1:]), repo, one, want,
            f"{R.ROBUST_RUNS[0]}: no train line in the queue log")
    refused(queue_copy(tmp_path, one, plan="stage2_replay.txt"), repo, one, want, "not only by the robustness_k5.txt queue")
    other = (f"2026-10-12 12:00:00 queue start: exp SCREENS, plan stage2_replay.txt (sha256 0123456789abcdef), code commit "
             f"{one}\n2026-10-12 12:00:01 train s005_base_s104.yaml --require-committed\n")
    lists = {T_LIST: ok, "20261012_120000": ok}
    refused(queue_copy(tmp_path, one, lists=lists, extra_log=other), repo, one, want, "s005_base_s104: trained by")
    lone = "2026-10-12 07:00:00 train s003_adamw_e3_r2_s103.yaml --require-committed\n"
    c = queue_copy(tmp_path, one)
    was = open(os.path.join(c, "queue_screens.txt")).read()             # read before the file is opened for writing
    assert f"plan robustness_k5.txt (sha256 0123456789abcdef), code commit {one}" in was
    open(os.path.join(c, "queue_screens.txt"), "w").write(lone + was)
    rehash(c)
    refused(c, repo, one, want, f"queue code records (2): s003_adamw_e3_r2_s103: trained by [('robustness_k5.txt', '{one}'), "
                                "(None, None)], not only by the robustness_k5.txt queue; queue start None: no code_sha256 "
                                "list written for it")
    lists = {T_LIST: ok, "20261012_110000": ok}
    for start in (f"queue start: exp SCREENS, plan robustness_k5.txt (sha256 0123456789abcdef), code commit {two[:12]}",
                  f"queue start: exp SCREENS, plan robustness_k5.txt, code commit {two}",
                  "queue start: relaunch"):       # a start line that does not parse still ends the session before it
        rel = f"2026-10-12 11:00:00 {start}\n2026-10-12 11:00:01 train s007_smear_g1_s105.yaml --require-committed\n"
        refused(queue_copy(tmp_path, one, lists=lists, extra_log=rel, clones=[one, two]), repo, one, want,
                f"s007_smear_g1_s105: trained by [('robustness_k5.txt', '{one}'), (None, None)], not only by",
                "queue start 2026-10-12 11:00:00: the start line does not parse")
    quiet = "2026-10-12 11:00:00 queue start: relaunch\n2026-10-12 11:00:01 train base_s101_rep2.yaml\n"
    c = queue_copy(tmp_path, one, extra_log=quiet)
    assert R.code_check(c, repo, rec_for(c, one), want)["ok"]
    c = queue_copy(tmp_path, one)
    open(os.path.join(c, "queue_screens.txt"), "ab").write(b"\xff\xfe\n")
    rehash(c)
    refused(c, repo, one, want, "queue code records: ", "codec can't decode")
    rel2 = (f"2026-10-12 11:00:00 queue start: exp SCREENS, plan robustness_k5.txt (sha256 0123456789abcdef), code commit "
            f"{two}\n2026-10-12 11:00:01 train s007_smear_g1_s105.yaml --require-committed\n")
    lists = {T_LIST: ok, "20261012_110000": ok}
    refused(queue_copy(tmp_path, one, lists=lists, extra_log=rel2, clones=[one, two]), repo, one, want,
            "trained from 2 commits", f"commit {two[:12]}: its code paths differ")
    refused(queue_copy(tmp_path, two, clones=[two]), repo, two, want, f"commit {two[:12]}: its code paths differ")
    refused(queue_copy(tmp_path, one, clones=[two]), repo, one, want, f"commit {one[:12]}: not a robust clone's HEAD")
    refused(queue_copy(tmp_path, one), repo, two, want, f"the robust C6 record's commit {two[:7]} is not the queue's")
    refused(queue_copy(tmp_path, one), repo, one, (one, want[1] + 1, want[2]), "do not give the registered digest")
    refused(queue_copy(tmp_path, "3" * 40, clones=["3" * 40]), repo, "3" * 40, want, "git ls-tree")
    for stamp in ("20261012_080006", "20261012_075504"):             # after the start line, or over 300 s before it
        refused(queue_copy(tmp_path, one, lists={stamp: ok}), repo, one, want,
                f"queue start {T_START}: no code_sha256 list written for it")
    c = queue_copy(tmp_path, one, lists={"20261012_075505": ok})
    assert R.code_check(c, repo, rec_for(c, one), want)["ok"]
    bad = dict(ok, **{"harness/train.py": hashlib.sha256(b"train, changed\n").hexdigest()})
    refused(queue_copy(tmp_path, one, lists={T_LIST: bad}), repo, one, want, "harness/train.py: sha256")
    refused(queue_copy(tmp_path, one, lists={T_LIST: {p: h for p, h in ok.items() if p != "corpus/oodh.py"}}), repo, one,
            want, "corpus/oodh.py: in the registered tree, not listed")
    refused(queue_copy(tmp_path, one, lists={T_LIST: dict(ok, **{"data_prep/new.py": "0" * 64})}), repo, one, want,
            "data_prep/new.py: listed, not in the registered tree")
    assert "tokenizer/v0/tok_v0_8k.json" in ok and R.CODE_E2[0] in ok
    refused(queue_copy(tmp_path, one, lists={T_LIST: {p: h for p, h in ok.items() if p != R.CODE_E2[0]}}), repo, one, want,
            f"{R.CODE_E2[0]}: in the registered tree, not listed")
    c = queue_copy(tmp_path, one)
    open(os.path.join(c, "code_lists", f"code_sha256_{T_LIST}.txt"), "a").write("not a line\n")
    rehash(c)
    refused(c, repo, one, want, "not a sha256sum line")
    os.remove(os.path.join(c, "state.txt"))
    refused(c, repo, one, want, "queue code records: ", "No such file or directory")


def S(t, plan, c):
    return f"{t} queue start: exp SCREENS, plan {plan} (sha256 0123456789abcdef), code commit {c}"


def TRN(t, r):
    return f"{t} train {r}.yaml --require-committed"


def exact(copy, repo, rec, want, text):
    with pytest.raises(A.Refused) as e:
        R.code_check(copy, repo, rec, want)
    assert str(e.value) == text


def test_the_record_must_be_a_record_object(tmp_path, coderepo, monkeypatch, capsys):
    repo, one, two, want = coderepo
    c = queue_copy(tmp_path, one)
    ok = rec_for(c, one)
    why = "--record-robust: not a record object with commit, ckpt_sha256, code_sha256 and no_final"
    for bad in ([1], None, "x", 3, {}, dict(ok, commit=None), dict(ok, ckpt_sha256=[]), dict(ok, code_sha256=None),
                {k: v for k, v in ok.items() if k != "no_final"}, dict(ok, no_final=[])):
        exact(c, repo, bad, want, why)
    monkeypatch.setattr(R, "REGISTERED", want)
    rn = tmp_path / "rec.json"
    for txt in ("[1]", "null"):
        rn.write_text(txt)
        assert R.main(["check", "--record-robust", str(rn), "--queue-copy", c, "--repo", repo]) == 3
        assert capsys.readouterr().err == f"refused: {why}\n"
    assert R.main(["check", "--record-robust", str(tmp_path / "none.json"), "--queue-copy", c, "--repo", repo]) == 3
    assert capsys.readouterr().err.startswith("refused: --record-robust: [Errno 2] No such file")
    rn.write_text(json.dumps(ok))
    assert R.main(["check", "--record-robust", str(rn), "--queue-copy", c, "--repo", repo]) == 0
    assert capsys.readouterr().out == f"check passed: commit {one}, runs 33, sessions 1, lists compared 1, no-final runs 0 []\n"
    for args in (["check", "--record-robust", str(rn)], ["check", "--queue-copy", c],
                 ["read", "--runs", c, "--record-robust", str(rn)], ["read", "--runs", c, "--queue-copy", c]):
        with pytest.raises(SystemExit):                     # --record-robust and --queue-copy are required
            R.main(args)
    capsys.readouterr()


def test_rc12_txt_and_queue_sha256_are_checked_first(tmp_path, coderepo):
    repo, one, two, want = coderepo
    c = queue_copy(tmp_path, one)
    r = rec_for(c, one)
    open(os.path.join(c, "rc12.txt"), "w").write("s003_adamw_e3_r2_s104\nother_s1\n")
    exact(c, repo, r, want, "queue code records: rc12.txt lists run directories holding rc12_eval.jsonl (C2): "
                            "['s003_adamw_e3_r2_s104', 'other_s1']")
    os.remove(os.path.join(c, "rc12.txt"))
    refused(c, repo, one, want, "queue code records: [Errno 2] No such file or directory", "rc12.txt")
    c = queue_copy(tmp_path, one)
    os.remove(os.path.join(c, "queue_sha256.txt"))
    refused(c, repo, one, want, "queue code records: [Errno 2] No such file or directory", "queue_sha256.txt")
    lst = f"code_lists/code_sha256_{T_LIST}.txt"
    c = queue_copy(tmp_path, one)
    open(os.path.join(c, "code_lists", "code_sha256_20261012_090000.txt"), "w").write("")      # not hashed by the PC
    exact(c, repo, r, want, f"queue code records: queue_sha256.txt names ['{lst}', 'queue_screens.txt'], the copy holds "
                            f"['{lst}', 'code_lists/code_sha256_20261012_090000.txt', 'queue_screens.txt']")
    c = queue_copy(tmp_path, one)
    q = os.path.join(c, "queue_sha256.txt")
    t = open(q).read()
    open(q, "w").write(t.splitlines(True)[0])
    exact(c, repo, r, want, f"queue code records: queue_sha256.txt names ['queue_screens.txt'], the copy holds "
                            f"['{lst}', 'queue_screens.txt']")
    for bad in (t + t.splitlines(True)[0], t + "xyz\n", t.replace("  ", " ", 1)):
        open(q, "w").write(bad)
        refused(c, repo, one, want, "queue code records: queue_sha256.txt: not a sha256sum line, or a path twice")
    open(q, "w").write(t)
    open(os.path.join(c, "queue_screens.txt"), "a").write(TRN("2026-10-12 11:00:01", "s007_smear_g1_s105") + "\n")
    exact(c, repo, r, want, "queue code records: queue_screens.txt: sha256 is not queue_sha256.txt's")
    c = queue_copy(tmp_path, one)
    open(os.path.join(c, lst), "a").write("0" * 64 + "  harness/new.py\n")
    exact(c, repo, r, want, f"queue code records: {lst}: sha256 is not queue_sha256.txt's")


def test_the_record_must_agree_with_the_copy(tmp_path, coderepo):
    repo, one, two, want = coderepo
    c = queue_copy(tmp_path, one)
    r = rec_for(c, one)
    why = ("--record-robust: its ckpt_sha256 or no_final is not the copy's final_sha256.txt and no_final.txt (a stale "
           "or hand-made record)")
    ck = r["ckpt_sha256"]
    for bad in (dict(r, ckpt_sha256=dict(ck, s007_smear_g1_s105="0" * 64)),
                dict(r, ckpt_sha256={k: v for k, v in ck.items() if k != "s007_smear_g1_s105"}),
                dict(r, no_final={"s007_smear_g1_s105": "GAP"})):
        exact(c, repo, bad, want, why)
    # a copy and a record that agree but do not hold the 33 runs, each once (record itself refuses such files)
    for txt, nf, why2 in (("".join(open(os.path.join(c, "final_sha256.txt")).read().splitlines(True)[:-1]), "",
                           "missing ['s006_mtp_g1_s105'], not a robustness run [], in both []"),
                          (open(os.path.join(c, "final_sha256.txt")).read(), "base_s103 GAP\n",
                           "missing [], not a robustness run ['base_s103'], in both []"),
                          (open(os.path.join(c, "final_sha256.txt")).read(), "s007_smear_g1_s105 GAP\n",
                           "missing [], not a robustness run [], in both ['s007_smear_g1_s105']")):
        cx = queue_copy(tmp_path, one)
        open(os.path.join(cx, "final_sha256.txt"), "w").write(txt)
        open(os.path.join(cx, "no_final.txt"), "w").write(nf)
        exact(cx, repo, rec_for(cx, one), want, "--record-robust and the copy: " + why2)
    c = queue_copy(tmp_path, one)
    os.makedirs(tmp_path / "x")
    c2 = queue_copy(tmp_path / "x", one, no_final={"s007_smear_g1_s105": "GAP"})
    r2 = rec_for(c2, one)
    assert "s007_smear_g1_s105" not in r2["ckpt_sha256"] and r2["no_final"] == {"s007_smear_g1_s105": "GAP"}
    g = R.code_check(c2, repo, r2, want)
    assert g["ok"] and g["no_final"] == {"s007_smear_g1_s105": "GAP"}
    exact(c2, repo, dict(r2, no_final={"s007_smear_g1_s105": "DIVERGED"}), want, why)
    exact(c2, repo, r, want, why)
    open(os.path.join(c2, "no_final.txt"), "w").write("s007_smear_g1_s105 CRASHED\n")
    refused(c2, repo, one, want, "--no-final: not a line")


def test_the_queue_log_splits_only_where_bash_does(tmp_path, coderepo):
    repo, one, two, want = coderepo
    ok = {p: hashlib.sha256(CODE_FILES[p].encode()).hexdigest() for p in LISTED}
    L2 = {T_LIST: ok, "20261012_110000": ok}
    st = S("2026-10-12 11:00:00", "robustness_k5.txt", two)
    tail = "\n" + TRN("2026-10-12 11:00:01", "s007_smear_g1_s105") + "\n"
    k = st.index("queue start:") + 8
    unp = "queue start 2026-10-12 11:00:00: the start line does not parse"
    for sep in ("\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"):     # splitlines would split here
        refused(queue_copy(tmp_path, one, lists=L2, clones=[one, two], extra_log=st[:k] + sep + st[k:] + tail), repo,
                one, want, unp)
    for odd in (st.replace("queue start:", "queue  start:"), st.replace("00 queue", "00\tqueue"),
                st.replace("queue start:", "Queue Start:"), st.replace("queue start:", "queue start :"), st + "x"):
        refused(queue_copy(tmp_path, one, lists=L2, clones=[one, two], extra_log=odd + tail), repo, one, want, unp,
                "s007_smear_g1_s105: trained by")
    for brk in ("\x00" * 40, "\r"):       # a NUL run or a lone CR inside the start text: the rest opens a session, no time
        refused(queue_copy(tmp_path, one, lists=L2, clones=[one, two], extra_log=st[:k] + brk + st[k:] + tail), repo, one,
                want, "queue start None: the start line does not parse")
    refused(queue_copy(tmp_path, one, lists=L2, clones=[one, two], extra_log=st + "\r" + tail[1:]), repo, one, want,
            "trained from 2 commits")          # a lone CR ends a piece: the train line after it is the foreign start's
    # a clean start glued in front of a foreign one: the glued line does not parse (never read as the clean start)
    refused(queue_copy(tmp_path, one, lists={T_LIST: ok, "20261012_105958": ok}, clones=[one, two],
                       extra_log=S("2026-10-12 10:59:59", "robustness_k5.txt", one) + st + tail), repo, one, want,
            "queue start 2026-10-12 10:59:59: the start line does not parse")
    # a run whose only train line is glued after other text, or names a config in a directory, has no train line
    rest = [x for x in R.ROBUST_RUNS if x != "s007_smear_g1_s105"]
    for glued in ("2026-10-12 10:59:00 MARK x" + tail[1:], tail.replace("train s007", "train dir/s007")):
        refused(queue_copy(tmp_path, one, runs=rest, extra_log=glued), repo, one, want,
                "s007_smear_g1_s105: no train line in the queue log")
    for clean in (lambda t: t.replace("\n", "\r\n"),                                  # CRLF
                  lambda t: t.replace(f"code commit {one}\n", f"code commit {one} \n")):  # a trailing space
        c = queue_copy(tmp_path, one)
        p = os.path.join(c, "queue_screens.txt")
        t = open(p, newline="").read()
        open(p, "w", newline="").write(clean(t))
        assert open(p, newline="").read() != t
        rehash(c)
        assert R.code_check(c, repo, rec_for(c, one), want)["ok"]
    sess = RL.queue_sessions(open(os.path.join(queue_copy(tmp_path, one), "queue_screens.txt")).read())
    assert sess[1]["train_times"][:2] == ["2026-10-12 08:01:00", "2026-10-12 08:01:01"]
    assert len(sess[1]["train_times"]) == len(sess[1]["trained"]) == 33


def test_a_train_text_inside_another_line_is_refused(tmp_path, coderepo):
    repo, one, two, want = coderepo
    ok = {p: hashlib.sha256(CODE_FILES[p].encode()).hexdigest() for p in LISTED}
    L2 = {T_LIST: ok, "20261012_110000": ok}
    st = S("2026-10-12 11:00:00", "robustness_k5.txt", two)
    glued = st + TRN("2026-10-12 11:00:01", "s007_smear_g1_s105") + "\n"       # the start line's newline lost
    c = queue_copy(tmp_path, one, lists=L2, clones=[one, two], extra_log=glued)
    exact(c, repo, rec_for(c, one), want, "queue code records (1): s007_smear_g1_s105: a train text that is not a whole "
          "train line: " + glued.strip()[:100])
    two_runs = TRN("2026-10-12 10:59:00", "base_s101_rep2") + TRN("2026-10-12 10:59:01", "s007_smear_g1_s105") + "\n"
    refused(queue_copy(tmp_path, one, extra_log=two_runs), repo, one, want,
            "s007_smear_g1_s105: a train text that is not a whole train line: ")
    refused(queue_copy(tmp_path, one, extra_log=TRN("2026-10-12 10:59:01", "configs/s007_smear_g1_s105") + "\n"), repo, one,
            want, "s007_smear_g1_s105: a train text that is not a whole train line: ")
    assert "s006_mtp_g1_s105" in R.ROBUST_RUNS and "s006_mtp_g1_s105" not in R.ROBUST_C6       # a robustness run too
    g1 = TRN("2026-10-12 10:59:00", "base_s101_rep2") + TRN("2026-10-12 10:59:01", "s006_mtp_g1_s105") + "\n"
    refused(queue_copy(tmp_path, one, extra_log=g1), repo, one, want,
            "s006_mtp_g1_s105: a train text that is not a whole train line: ")
    fine = ("2026-10-12 10:59:00 queue stops at: train s007_smear_g1_s105\n2026-10-12 10:59:01 prereg refused for "
            "s007_smear_g1_s105.yaml\n" + TRN("2026-10-12 10:59:02", "s007_smear_g1_s105") + "\n")
    c = queue_copy(tmp_path, one, extra_log=fine)
    assert R.code_check(c, repo, rec_for(c, one), want)["ok"]


def test_an_unparsed_start_is_refused_with_its_whole_text(tmp_path, coderepo):
    repo, one, two, want = coderepo
    ok = {p: hashlib.sha256(CODE_FILES[p].encode()).hexdigest() for p in LISTED}
    bad = dict(ok, **{"harness/train.py": hashlib.sha256(b"train, changed\n").hexdigest()})
    rel = "2026-10-12 11:00:00 queue start: relaunch\n" + TRN("2026-10-12 11:00:01", "s007_smear_g1_s105") + "\n"
    c = queue_copy(tmp_path, one, lists={T_LIST: ok, "20261012_110000": bad}, extra_log=rel)
    exact(c, repo, rec_for(c, one), want,
          f"queue code records (2): s007_smear_g1_s105: trained by [('robustness_k5.txt', '{one}'), (None, None)], not "
          "only by the robustness_k5.txt queue; queue start 2026-10-12 11:00:00: the start line does not parse")


def test_orphan_and_shared_code_lists(tmp_path, coderepo):
    repo, one, two, want = coderepo
    ok = {p: hashlib.sha256(CODE_FILES[p].encode()).hexdigest() for p in LISTED}
    bad = dict(ok, **{"harness/train.py": hashlib.sha256(b"train, changed\n").hexdigest()})
    tail = "\n" + TRN("2026-10-12 11:00:01", "s007_smear_g1_s105") + "\n"
    # a foreign queue start whose start line the cut lost while its train line survived: its list has no start line
    for lst in (bad, ok):
        c = queue_copy(tmp_path, one, lists={T_LIST: ok, "20261012_110000": lst}, extra_log="\x00" * 80 + tail)
        exact(c, repo, rec_for(c, one), want, "queue code records (1): code_sha256_20261012_110000.txt: no queue start "
              "line for it, and s007_smear_g1_s105's train line at 2026-10-12 11:00:01 follows it")
    # at or before the train line: an orphan stamped at a robustness train line's second is refused naming that line
    c = queue_copy(tmp_path, one, lists={T_LIST: ok, "20261012_080100": ok})
    exact(c, repo, rec_for(c, one), want, f"queue code records (1): code_sha256_20261012_080100.txt: no queue start "
          f"line for it, and {R.ROBUST_RUNS[0]}'s train line at 2026-10-12 08:01:00 follows it")
    # every orphan is examined: a legitimate one in an earlier session first, then one inside the robustness session
    c = queue_copy(tmp_path, one, lists={T_LIST: ok, "20261010_200001": bad, "20261012_080110": ok})
    exact(c, repo, rec_for(c, one), want, f"queue code records (1): code_sha256_20261012_080110.txt: no queue start "
          f"line for it, and {R.ROBUST_RUNS[10]}'s train line at 2026-10-12 08:01:10 follows it")
    # S006's g 1 runs at seeds 103 to 105 are robustness runs: an orphan followed only by their train lines is refused
    assert R.ROBUST_RUNS[30:] == ["s006_mtp_g1_s103", "s006_mtp_g1_s104", "s006_mtp_g1_s105"]
    c = queue_copy(tmp_path, one, lists={T_LIST: ok, "20261012_080131": ok})
    exact(c, repo, rec_for(c, one), want, "queue code records (1): code_sha256_20261012_080131.txt: no queue start "
          "line for it, and s006_mtp_g1_s104's train line at 2026-10-12 08:01:31 follows it")
    # a train line before any start line (a session with no time) after an orphan list
    c = queue_copy(tmp_path, one, lists={T_LIST: ok, "20261012_065900": ok})
    p = os.path.join(c, "queue_screens.txt")
    was = open(p).read()                                   # read before the file is opened for writing
    open(p, "w").write(TRN("2026-10-12 07:00:00", "s003_adamw_e3_r2_s103") + "\n" + was)
    rehash(c)
    refused(c, repo, one, want, "code_sha256_20261012_065900.txt: no queue start line for it, and "
            "s003_adamw_e3_r2_s103's train line at 2026-10-12 07:00:00 follows it")
    # legitimate orphans (a queue cut within seconds of its start, before its start line reached the disk): before the
    # robustness start, after its last train line, or followed only by other runs' train lines
    for stamp in ("20261012_075600", "20261012_120000", "20261010_200001"):
        c = queue_copy(tmp_path, one, lists={T_LIST: ok, stamp: bad})
        assert R.code_check(c, repo, rec_for(c, one), want)["code_lists"] == [f"code_sha256_{T_LIST}.txt"], stamp
    # two lists before one start: the latest is its own (the earlier one is an orphan a cut left)
    c = queue_copy(tmp_path, one, lists={"20261012_075600": bad, T_LIST: ok})
    assert R.code_check(c, repo, rec_for(c, one), want)["code_lists"] == [f"code_sha256_{T_LIST}.txt"]
    # a stray name that only starts like a list is no list
    c = queue_copy(tmp_path, one)
    open(os.path.join(c, "code_lists", "code_sha256_20261012_080004.txt.bak"), "w").write(
        "".join(f"{h}  {p}\n" for p, h in bad.items()))
    rehash(c)
    assert R.code_check(c, repo, rec_for(c, one), want)["code_lists"] == [f"code_sha256_{T_LIST}.txt"]
    # one list chosen by two queue starts
    two_starts = (S("2026-10-12 11:00:00", "robustness_k5.txt", one) + "\n" + TRN("2026-10-12 11:00:01", "s007_smear_g1_s105")
                  + "\n" + S("2026-10-12 11:02:00", "robustness_k5.txt", one) + "\n"
                  + TRN("2026-10-12 11:02:01", "s007_smear_g1_s104") + "\n")
    c = queue_copy(tmp_path, one, lists={T_LIST: ok, "20261012_105959": ok}, extra_log=two_starts)
    exact(c, repo, rec_for(c, one), want, "queue code records (1): code_sha256_20261012_105959.txt: the code list of "
          "two queue starts")
    # a start line that does not parse takes a list too: one it shares with a parsed start is refused the same way
    c = queue_copy(tmp_path, one, lists={T_LIST: ok, "20261012_105959": ok}, extra_log="2026-10-12 11:00:00 queue start: "
                   "relaunch\n" + S("2026-10-12 11:00:02", "robustness_k5.txt", one) + "\n"
                   + TRN("2026-10-12 11:00:03", "s007_smear_g1_s105") + "\n")
    exact(c, repo, rec_for(c, one), want, "queue code records (1): code_sha256_20261012_105959.txt: the code list of "
          "two queue starts")
    # a path listed twice in one list, a foreign hash first or last
    for lines in ([("harness/train.py", bad["harness/train.py"])] + list(ok.items()),
                  list(ok.items()) + [("harness/train.py", bad["harness/train.py"])]):
        c = queue_copy(tmp_path, one)
        open(os.path.join(c, "code_lists", f"code_sha256_{T_LIST}.txt"), "w").write("".join(f"{h}  {p}\n" for p, h in lines))
        rehash(c)
        exact(c, repo, rec_for(c, one), want, f"queue code records (1): code_sha256_{T_LIST}.txt: harness/train.py listed "
              "twice")
    # list lines that are not sha256sum's: a 40-hex hash
    c = queue_copy(tmp_path, one)
    open(os.path.join(c, "code_lists", f"code_sha256_{T_LIST}.txt"), "w").write(
        "".join(f"{h[:40] if p == 'harness/train.py' else h}  {p}\n" for p, h in ok.items()))
    rehash(c)
    refused(c, repo, one, want, "not a sha256sum line")


def test_state_clones_reads_only_its_own_section(tmp_path, coderepo):
    repo, one, two, want = coderepo
    no = f"commit {one[:12]}: not a robust clone's HEAD in state.txt"
    for state in (f"qcode/x/ {one}\nrobust clones:\n",                                # before any section
                  f"queue log tail:\nqcode/x/ {one}\nrobust clones:\n",               # only in the log tail
                  f"queue log tail:\nsee clones\nqcode/x/ {one}\nrobust clones:\n",   # a line holding "clones"
                  f"robust clones:\nfatal: not a git repository {one}\n",             # hex inside other text
                  f"robust clones:\nqcode/a/ {two}\nlater section:\nqcode/b/ {one}\n"):  # after a later header
        c = queue_copy(tmp_path, one)
        open(os.path.join(c, "state.txt"), "w").write(state)
        refused(c, repo, one, want, no)
    c = queue_copy(tmp_path, one)
    open(os.path.join(c, "state.txt"), "w").write(f"queue log tail:\nx\nrobust clones:\nqcode/a/ {two}\nqcode/b/ {one}\n")
    assert R.code_check(c, repo, rec_for(c, one), want)["ok"]


def test_the_record_commit_is_the_queues_7_characters(tmp_path, coderepo):
    repo, one, two, want = coderepo
    c = queue_copy(tmp_path, one)
    for bad in ("", one[:5], one[:8], one):
        exact(c, repo, dict(rec_for(c, one), commit=bad), want,
              f"queue code records (1): the robust C6 record's commit {bad} is not the queue's ['{one[:7]}']")


def test_the_run_files_must_be_the_copy_backs(tmp_path, coderepo, monkeypatch):
    runs, rec_old, rec_new = tree(tmp_path / "runs")
    assert sorted(os.listdir(runs)) == sorted(R.READ_RUNS) and len(R.READ_RUNS) == 60
    import c6read as C6
    opened = {f.format(s) for s in RL.SEEDS5 for _, a, b in RL.CONTRASTS.values() for f in (a, b)} | set(C6.BASE5) | \
        {f"s006_mtp_g1_s{s}" for s in RL.SEEDS5}
    assert opened == set(R.READ_RUNS)                       # every run the reading opens is one the copy-back tars
    repo, one, two, want = coderepo
    rec_new["commit"] = one[:7]
    copy = queue_copy(tmp_path, one)
    run_files(runs, copy)
    seen = []
    monkeypatch.setattr(R, "pinned", lambda p: seen.append(p) or pytest.fail("a pinned record was opened"))
    monkeypatch.setattr(A, "final", lambda *a: pytest.fail("a value was opened"))
    fs = os.path.join(copy, "files_sha256.txt")
    t = open(fs).read()

    def no(why, *more):
        with pytest.raises(A.Refused) as e:
            R.read(runs, rec_new, copy, repo=repo, want=want)
        for w in (why,) + more:
            assert w in str(e.value), (w, str(e.value))
        assert seen == []
    os.remove(os.path.join(runs, "s007_smear_g1_s104", "bpb.jsonl"))          # a half-extracted tar
    os.remove(os.path.join(runs, "base_s103", "c6", "hd.json"))
    no("run files (2): base_s103/c6/hd.json: listed, not under --runs; s007_smear_g1_s104/bpb.jsonl: listed, not under")
    empty = tmp_path / "empty"
    os.makedirs(empty)
    with pytest.raises(A.Refused) as e:
        R.read(str(empty), rec_new, copy, repo=repo, want=want)
    assert str(e.value).startswith(f"run files ({len(t.splitlines())}): ")
    runs, _, _ = tree(tmp_path / "runs2")
    run_files(runs, copy)
    t = open(fs).read()
    open(os.path.join(runs, "base_s103", "DIVERGED"), "w").close()                 # not sent by the PC
    open(os.path.join(runs, "s001_nogate_g1_s105", "c6", "extra.json"), "w").write("{}")
    no("run files (2): base_s103/DIVERGED: under --runs, not listed; s001_nogate_g1_s105/c6/extra.json: under --runs, "
       "not listed")
    os.remove(os.path.join(runs, "base_s103", "DIVERGED"))
    os.remove(os.path.join(runs, "s001_nogate_g1_s105", "c6", "extra.json"))
    open(os.path.join(runs, "s005_base_s105", "bpb.jsonl"), "a").write("\n")
    no("run files (1): s005_base_s105/bpb.jsonl: sha256 is not files_sha256.txt's")
    run_files(runs, copy)
    t = open(fs).read()
    for line in (f"{'0' * 64}  other_s1/bpb.jsonl\n", f"{'0' * 64}  base_s103/{R.FINAL}\n", t.splitlines(True)[0],
                 f"{'0' * 64}  base_s103/c6/sub/x.json\n", "xyz\n"):
        open(fs, "w").write(t + line)
        no("files_sha256.txt: not a line of a file the copy-back tars")
    open(fs, "wb").write(b"\xff\xfe not utf-8\n")              # refused, never a traceback
    no("run files: 'utf-8' codec can't decode")
    os.remove(fs)
    no("run files: [Errno 2] No such file or directory")


def test_the_read_refuses_before_any_value_is_opened(tmp_path, monkeypatch, capsys, coderepo):
    runs, rec_old, rec_new = tree(tmp_path / "runs")
    repo, one, two, want = coderepo
    rec_new["commit"] = two[:7]
    rn = tmp_path / "rec.json"
    rn.write_text(json.dumps(rec_new))
    opened = []
    monkeypatch.setattr(A, "final", lambda *a: opened.append(a))
    monkeypatch.setattr(R, "pinned", lambda p: opened.append(p))
    monkeypatch.setattr(R, "REGISTERED", want)
    out = tmp_path / "o.json"
    assert R.main(["read", "--runs", runs, "--record-robust", str(rn), "--queue-copy", queue_copy(tmp_path, two, clones=[two]),
                   "--repo", repo, "--out", str(out)]) == 3
    assert "its code paths differ" in capsys.readouterr().err and opened == [] and not out.exists()
    rn.write_text("{not json")
    assert R.main(["read", "--runs", runs, "--record-robust", str(rn), "--queue-copy", queue_copy(tmp_path, two, clones=[two]),
                   "--repo", repo, "--out", str(out)]) == 3
    assert "refused: --record-robust: " in capsys.readouterr().err and opened == [] and not out.exists()


def test_the_registered_code_identity_is_the_launch_guards():
    import replay_lib
    import robust_lib
    assert R.REGISTERED == (robust_lib.CODE_REF, robust_lib.CODE_N, robust_lib.CODE_DIGEST)
    assert (R.CODE_DIRS, R.CODE_E2) == (replay_lib.CODE_DIRS, replay_lib.CODE_E2)
    assert [RL.listed_by_queue(p) for p in ("a/b.py", "a/b.yaml", "a/b.sh", "a/b.txt", "v0/tok_v0_8k.json", "a/b.json",
                                            "a/__pycache__/b.py", "a/b.md")] == [True] * 5 + [False] * 3
    q = open(os.path.join(L.HERE, "qlib_screens.sh")).read()        # the queue's own find, as listed_by_queue reads it
    assert ("-name '*.py' -o -name '*.yaml' -o -name '*.sh' -o -name '*.txt' -o -name 'tok_v0_8k.json'" in q
            and "grep -v __pycache__" in q)
    qs = open(os.path.join(L.HERE, "queue_screens.sh")).read()
    assert 'code_hashes_screens "$OUT/code_sha256_$(date +%Y%m%d_%H%M%S).txt"\nqlog "queue start: exp $EXP, plan ' \
           '$(basename "$PLAN") (sha256 $(sha256sum "$PLAN" | cut -c1-16)), code commit $REF"' in qs
    assert 'qlog "train $(basename "$cfg") $*"' in open(os.path.join(L.ROOT, "experiments/E2_lr_transfer/queue_lib.sh")).read()


@pytest.mark.skipif(subprocess.run(["git", "-C", L.ROOT, "cat-file", "-e", R.REGISTERED[0]], capture_output=True,
                                   env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")}).returncode != 0,
                    reason="no git checkout holding 77ab43f (a scratch copy)")
def test_the_registered_digest_is_77ab43f_by_git():
    assert R.digest(R.tree_rows(L.ROOT, R.REGISTERED[0])) == R.REGISTERED[1:]


def sums_text(skip=(), extra=()):
    return "".join(f"{hashlib.sha256(n.encode()).hexdigest()}  {n}/{R.FINAL}\n" for n in R.ROBUST_RUNS + list(extra)
                   if n not in skip)


def test_record_from_sums_and_a_commit(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    gitc(repo, "init", "-q")
    paths = sorted(json.load(open(R.C6REC))["code_sha256"])
    for i, p in enumerate(paths):
        os.makedirs(repo / os.path.dirname(p), exist_ok=True)
        (repo / p).write_text(f"file {i}\n")
    gitc(repo, "add", "-A")
    gitc(repo, "commit", "-q", "-m", "one")
    rev = gitc(repo, "rev-parse", "HEAD").strip()
    gitc(repo, "tag", "t1")
    (repo / paths[0]).write_text("changed later\n")         # the working tree is never read: git show at the commit
    s, nf = tmp_path / "sums.txt", tmp_path / "nf.txt"
    s.write_text("\n" + sums_text() + "\n")                  # blank lines are skipped
    nf.write_text("")
    rec = R.record(str(s), rev[:9], str(repo), paths, str(nf))
    assert rec["commit"] == rev[:7] and sorted(rec["ckpt_sha256"]) == sorted(R.ROBUST_RUNS) and rec["no_final"] == {}
    assert len(rec["ckpt_sha256"]) == 33 and "s006_mtp_g1_s104" in rec["ckpt_sha256"]      # the 30 C6 runs and S006's g 1
    assert rec["code_sha256"] == {p: hashlib.sha256(f"file {i}\n".encode()).hexdigest() for i, p in enumerate(paths)}
    assert rec["ckpt_sha256"]["s005_base_s104"] == hashlib.sha256(b"s005_base_s104").hexdigest()
    assert R.record(str(s), "t1", str(repo), paths, str(nf))["commit"] == rev[:7]      # the commit, never the argument
    for bad, why in ((sums_text(skip=("s007_smear_g1_s105",)), "missing ['s007_smear_g1_s105']"),
                     (sums_text(skip=("s006_mtp_g1_s105",)), "missing ['s006_mtp_g1_s105'], not a robustness run [], in"),
                     (sums_text(extra=("base_s103",)), "not a robustness run ['base_s103']"),
                     (sums_text() + sums_text().splitlines(True)[0], "twice"),
                     (sums_text().replace(R.FINAL, "latest.pt", 1), "not a sha256sum line")):
        s.write_text(bad)
        with pytest.raises(A.Refused) as e:
            R.record(str(s), rev, str(repo), paths, str(nf))
        assert why in str(e.value), (why, str(e.value))
    # a run with no final checkpoint: in no_final.txt, never in final_sha256.txt; in exactly one of them
    s.write_text(sums_text(skip=("s007_smear_g1_s105",)))
    nf.write_text("s007_smear_g1_s105 GAP\n")
    got = R.record(str(s), rev, str(repo), paths, str(nf))
    assert got["no_final"] == {"s007_smear_g1_s105": "GAP"} and "s007_smear_g1_s105" not in got["ckpt_sha256"]
    for st in R.NO_FINAL:
        nf.write_text(f"s007_smear_g1_s105 {st}\n")
        assert R.record(str(s), rev, str(repo), paths, str(nf))["no_final"] == {"s007_smear_g1_s105": st}
    for txt, why in (("s007_smear_g1_s105 CRASHED\n", "--no-final: not a line"), ("s007_smear_g1_s105\n", "--no-final: not a line"),
                     ("s007_smear_g1_s105 GAP\ns007_smear_g1_s105 GAP\n", "--no-final: s007_smear_g1_s105 twice"),
                     ("", "missing ['s007_smear_g1_s105']"),
                     ("s007_smear_g1_s105 GAP\ns007_smear_g1_s104 GAP\n", "in both ['s007_smear_g1_s104']"),
                     ("s007_smear_g1_s105 GAP\nbase_s103 GAP\n", "not a robustness run ['base_s103']")):
        nf.write_text(txt)
        with pytest.raises(A.Refused) as e:
            R.record(str(s), rev, str(repo), paths, str(nf))
        assert why in str(e.value), (why, str(e.value))
    s.write_text(sums_text())
    nf.write_text("")
    for r in ("0" * 40, rev + "x", f"{rev}:{paths[0]}"):    # no such commit; not a commit (git rev-parse --verify)
        with pytest.raises(A.Refused) as e:
            R.record(str(s), r, str(repo), paths, str(nf))
        assert "git rev-parse --verify" in str(e.value)
    out = tmp_path / "r.json"
    assert R.main(["record", "--sums", str(s), "--no-final", str(nf), "--commit", rev, "--repo", str(repo),
                   "--out", str(out)]) == 0
    assert json.load(open(out)) == rec
    assert R.main(["record", "--sums", str(tmp_path / "none.txt"), "--no-final", str(nf), "--commit", rev, "--repo",
                   str(repo), "--out", str(out)]) == 3 and "refused: record: " in capsys.readouterr().err
    with pytest.raises(SystemExit):                                # --no-final is required
        R.main(["record", "--sums", str(s), "--commit", rev, "--repo", str(repo), "--out", str(out)])


def test_record_reads_only_the_pinned_c6_record_paths(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(R, "pinned", lambda p: seen.append(p) or {"code_sha256": {"a.py": "x"}})
    monkeypatch.setattr(R, "record", lambda *a: {"paths": a[3]})
    out = tmp_path / "r.json"
    assert R.main(["record", "--sums", "s", "--no-final", "n", "--commit", "c", "--out", str(out)]) == 0
    assert seen == [R.C6REC] and json.load(open(out)) == {"paths": ["a.py"]}


@pytest.mark.skipif(not os.path.isdir(os.path.join(L.ROOT, ".git")) and not os.path.isfile(os.path.join(L.ROOT, ".git")),
                    reason="no git checkout (a scratch copy)")
def test_record_reproduces_the_committed_c6_record_code_at_its_commit(tmp_path):
    s = tmp_path / "sums.txt"
    s.write_text(sums_text())
    c = json.load(open(R.C6REC))
    nf = tmp_path / "nf.txt"
    nf.write_text("")
    rec = R.record(str(s), c["commit"], L.ROOT, sorted(c["code_sha256"]), str(nf))
    assert rec["code_sha256"] == c["code_sha256"] and rec["commit"] == c["commit"]


def test_new_files_hold_no_private_identifier_and_no_dash():
    pats = privacy.patterns()
    files = [os.path.join(L.HERE, f) for f in ("robust_read.py", "robust_read_lib.py", "robust_copyback.sh",
                                                "ROBUST_READ_STEPS.txt")] + \
        [os.path.join(HERE, f) for f in ("test_robust_read.py", "mutants_rbread.py", "test_robust_copyback.py",
                                         "golden_robust_table.txt")]
    for f in files:
        t = open(f).read()
        assert privacy.hits(t, pats) == [] and "\u2014" not in t and "\u2013" not in t, f
    assert glob.glob(os.path.join(L.HERE, "robust_readings*.json")) == []      # no reading written into the repo
