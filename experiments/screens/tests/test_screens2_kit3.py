"""SCREENS2.txt KIT RESULTS, SETTINGS AND HOURS (2026-12-02): the 5070 kit run of 2026-12-01 against its committed
copies (experiments/screens/s2cuda_out/20261201_020648/), and every number of the entry against them.
  copies     each result JSON's sha256 as copied from the PC; the PC's log rebuilt from its 24 kept lines to its sha256
  results    each RESULT line's outcome, the D lines equal to their JSON files, DONE ok, the two commits
  smokes     the entry's smoke table, row by row, from the JSON files; pass, finite and falling; S017 past its switch
  settings   S019 v8 and S020 v16 by their notes' ENGINE rules (unchanged ENGINE2), S021 m8 by RESULT E (the logged edit)
  build      the S021 g-checks and the selection plan's last three lines; screens2.py check on every committed config
  hours      HOURS' method gives back each recorded revision's figures from its recorded inputs, and the entry's
             figures from the JSON files' tok/s
  numbers    every number in the entry is one of these (no free number)
Mac CPU, no model.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s2kit_record as K  # noqa: E402
import screens2_lib as L2  # noqa: E402
import screens_lib as L  # noqa: E402

JS = K.load()
SEC = K.section()
FLAT = " ".join(SEC.split())
LOG = open(os.path.join(K.OUT, "s2cuda_log_lines.txt")).read().splitlines()
P = L.params()


RESULT = re.compile(r"^2026-12-01 \d\d:\d\d:\d\d RESULT (C bits|C2|E setting|E m8|D \S+|A|B|C) (.*)$")


def result(tag: str) -> str:
    hits = [m[2] for m in map(RESULT.match, LOG) if m and m[1] == tag]
    assert len(hits) == 1, (tag, hits)
    return hits[0]


def test_copies_are_the_pc_files():
    assert sorted(os.listdir(K.OUT)) == sorted([*K.SHA, "s2cuda_log_lines.txt"])
    for name, sha in K.SHA.items():
        assert K.sha256(os.path.join(K.OUT, name)) == sha, name
    import hashlib
    assert hashlib.sha256(K.log_text()).hexdigest() == K.LOG_SHA
    assert len(LOG) == 24 and K.WARN not in LOG and f"sha256 is {K.LOG_SHA[:16]}" in FLAT
    assert f"the log's {len(LOG)} lines other than tar's" in FLAT                       # 2026-12-03, verify finding 2


def test_result_lines():
    assert LOG[0].endswith("s2cuda start; kit planck-kit; work s2cuda_20261201_020648")
    assert any(ln.endswith(f"ref commit {K.REF}; new commit {K.NEW}") for ln in LOG)
    assert result("A") == "rc 0 (want 0) [default_parity] PASS"
    assert result("B") == "rc 1 (want 1 and a FAIL line) [default_parity] FAIL"
    assert result("C").startswith("rc 0 (want 0) 99 passed in")
    assert result("C bits").startswith("rc 0 (want 0) changed 0 nondeterministic 0 cuda-skips 0 (want 0 0 0) 46 passed, "
                                       "2 skipped in")
    assert result("C2").startswith("rc 0 (want 0) 35 passed in")
    for run, j in JS.items():
        rc, _, rest = result(f"D {run}").partition(" (want 0) ")
        assert rc == "rc 0" and json.loads(rest) == {k: j[k] for k in ("config", "pass", "mem_fit", "tok_per_s_median",
                                                                         "peak_reserved_gib")}, run
    assert result("E m8") == "arm: mem_fit finite falling = ok True True"
    assert result("E setting") == "m8 (want m8 or m4; none is a FLAG for S021)"
    assert LOG[-1].endswith(" DONE ok") and LOG[-2].endswith(" gpu.lock released")
    for phrase in ('"DONE ok"', "A rc 0", "B rc 1 with its FAIL line", "C rc 0, 99 passed", "C bits rc 0, changed 0, "
                   "nondeterministic 0, cuda-skips 0, 46 passed and 2 skipped", "C2 rc 0, 35 passed",
                   "every smoke rc 0 with pass true and mem_fit ok", '"setting m8"', "fe11516", "reference 77ab43f",
                   "02:06:52 to 02:25:48", "started 02:06:48"):
        assert phrase in FLAT, phrase
    assert "python 3.14.4 torch 2.13.0+cu130 cuda 13.0" in LOG and "python 3.14.4, torch 2.13.0+cu130, CUDA 13.0" in FLAT
    assert JS["base2m8_s101"]["torch"] == "2.13.0+cu130" and {j["cuda"] for j in JS.values()} == {"13.0"}
    assert LOG[3].startswith("2026-12-01 02:06:50") and "02:06:52 gpu.lock held" in LOG[6]
    assert LOG[-1].startswith("2026-12-01 02:25:48") and "02:06:48" in LOG[0]


def test_smoke_rows_from_the_json():
    for run, j in JS.items():
        assert K.smoke_row(run, j, K.setting_of(run, L, L2)) in SEC.splitlines(), run
        assert j["pass"] and j["rc"] == 0 and j["losses_finite"] and j["loss_falling"] and j["error"] is None, run
        assert j["label"] == "smoke (never read)" and j["total_gib"] == 11.94 and j["start"]["run"] == run
        assert j["steps"] == (3830 if run.startswith("s017") else 300)
    s17 = JS["s017_span_g1_s1"]
    assert s17["switch_reached"] and s17["switch_step"] == 3815 and s17["last_step"] == 3830
    assert s17["start"]["span_curriculum"] == {"short": 1024, "until_step": 3815}
    assert "to step 3,830 past its switch at 3,815 (switch_reached true, switch_step 3,815)" in FLAT


def test_settings_by_their_rules():
    st = {run: K.setting_of(run, L, L2) for run in JS}
    s19, s20 = [r for r in JS if r.startswith("s019")], [r for r in JS if r.startswith("s020")]
    assert {st[r] for r in s19} == {"v8"} and all(JS[r]["mem_fit"] == "ok" for r in s19)      # v8 fits: no v4
    assert L2.ENGINE2["S019.ac"] == L2.ENGINE2["S019.acd"] == "v8"
    assert {st[r] for r in s20} == {"v16"} and all(JS[r]["mem_fit"] == "ok" for r in s20)     # micro 16 fits
    assert not any(k.startswith("S020.") for k in L2.ENGINE2)
    e = JS["s021_path_g1_s1"]
    assert st["s021_path_g1_s1"] == st["base2m8_s101"] == "m8" and e["mem_fit"] == "ok" and e["loss_falling"]
    assert result("E setting").split()[0] == L2.ENGINE2["S021.path"] == "m8" and L2.has_code("S021", "path")
    assert 'LOGGED ENGINE2 EDIT (screens2_lib.py): "S021.path": "m8"' in FLAT
    assert "No ENGINE2 edit for S019" in FLAT and "S020 has no ENGINE2 entry" in FLAT
    for phrase in (f"S019 {st[s19[0]]}, both arms", f"S020 {st[s20[0]]} (BASE's varlen micro 16)",   # 2026-12-03,
                   f"S021 {st['s021_path_g1_s1']}: its notes' ENGINE"):                              # verify finding 2
        assert phrase in FLAT, phrase
    for run, gib in (("s019_acd_g1_s1", "6.07 GiB"), ("s019_ac_g1_s1", "5.04 GiB"), ("s021_path_g1_s1", "6.71 GiB")):
        assert repr(JS[run]["peak_reserved_gib"]) + " GiB" == gib and gib in FLAT


def test_build_wrote_the_s021_g_checks(capsys):
    plan = open(os.path.join(L.HERE, "plans2", "screens2_select.txt")).read().splitlines()
    train = [ln.split()[1] for ln in plan if ln.startswith("train ")]
    assert len(train) == 54 and train[-3:] == ["s021_path_g0.5_s1", "s021_path_g1_s1", "s021_path_g2_s1"]
    assert plan[-1] == "mark SCREENS2 SELECTION DONE" and plan[-5] == "train s020_kv_g2_s1"
    for g, lr in (("0.5", 0.0015), ("1", 0.003), ("2", 0.006)):
        f = L.flat(L.resolve(L2.find2(f"s021_path_g{g}_s1")[0]))
        assert (f["model.path_attn"], f["model.mlp_hidden"], f["train.doc_attn"], f["train.micro_batch"],
                f["train.grad_accum"], f["optim.lr"]) == (True, 465, "mask", 8, 2, lr)
    import screens2
    assert screens2.main(["check"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 59 and all(ln.startswith("ok  ") for ln in out)
    assert "59 of 59 ok (56 + 3)" in FLAT and "(54 runs: 18 arms x 3)" in FLAT


def test_method_gives_back_each_recorded_revision():
    txt = " ".join(open(K.SCREENS2, encoding="utf-8").read().split())
    for label, (reg, tot) in K.RECORDED.items():
        t = K.table(K.S19S20_OLD, *K.S021_OLD[label])[2]
        assert (f"{t['registered']:.1f}", f"{t['total']:.0f}") == (reg, tot), label
    for p in ("REGISTERED about 68.3 h", "about 168 h with every conditional run", "BATCH 2 REGISTERED 89.7 h 99.3 h",
              "every conditional about 222 h about 246 h", "s019_ac 0.426 h", "s019_acd 0.589 h", "s020_post 0.318 h",
              "s020_kv 0.326 h", "s020_raw 0.318 h", "S005's own BASE eager smoke, 192,092 tok/s",
              "base2m8 measured 171,784 tok/s", "measured 15,396 tok/s", "3.87 h per run"):
        assert p in txt, p
    for run, tps in [*K.T12.items(), *K.BASES.items()]:
        assert f"{run.split('_')[0] if run.startswith('base') else run} " in txt and f"{tps:,}" in txt, run


def test_hours_in_the_entry():
    for row in K.hours_rows(JS):
        assert row in SEC.splitlines(), row
    m, s021, b2m8 = K.measured(JS)
    for arm, old in K.S19S20_OLD.items():
        assert f"{arm} {m[arm]:.3f} ({'was ' if arm == 's019_ac' else ''}{old:.3f})" in FLAT, arm
    assert f"base2m8 {b2m8:.3f} ({K.h(171784):.3f})" in FLAT and f"s021_path {s021:.3f} (3.87 planning; " \
        f"{K.h(15396):.2f} at the 11-23 code)" in FLAT
    t = {r: j["tok_per_s_median"]["stage_1"] for r, j in JS.items()}
    fac = (f"s021_path x{t['base2m8_s101'] / t['s021_path_g1_s1']:.2f} of base2m8 (x{K.B0 / t['s021_path_g1_s1']:.2f} "
           f"of base2); s019_acd x{K.BASES['base2v8'] / t['s019_acd_g1_s1']:.2f} of base2v8 "
           f"(x{t['s019_ac_g1_s1'] / t['s019_acd_g1_s1']:.2f} of s019_ac); s020_kv x{K.B0 / t['s020_kv_g1_s1']:.2f} of base2")
    assert fac in FLAT
    s17 = JS["s017_span_g1_s1"]["tok_per_s_median"]
    two = K.H0 * K.B0 * (0.5 / s17["stage_1"] + 0.5 / s17["stage_2"])
    assert f"would give {two:.3f} h per run for {K.h(K.T12['s017_span']):.3f} h" in FLAT
    w, s, tt = K.table(m, s021, b2m8)
    alt = K.table(m, s021, b2m8)[2]["registered"] - K.h(K.T12["s017_span"]) * 8 + two * 8
    assert f"{alt - tt['registered']:.1f} h more registered" in FLAT
    old = K.table(K.S19S20_OLD, *K.S021_OLD["2026-11-29 planning"])
    assert (f"from about {old[2]['registered']:.1f} h to about {tt['registered']:.1f} h" in FLAT and
            f"from about {old[2]['total']:.0f} h to about {tt['total']:.0f} h" in FLAT and
            f"({old[1]['registered']:.1f} h to {s['registered']:.1f} h registered)" in FLAT)


def numbers() -> set[str]:
    """Every number the entry may print: from the JSON files, the log, the hours and these literals."""
    ok = set()
    for row in [K.smoke_row(r, j, K.setting_of(r, L, L2)) for r, j in JS.items()] + K.hours_rows(JS):
        ok |= set(re.findall(r"\d[\d,]*\.?\d*", row))
    m, s021, b2m8 = K.measured(JS)
    ok |= {f"{v:.3f}" for v in [*m.values(), *K.S19S20_OLD.values(), b2m8, K.h(171784), K.h(K.T12["s017_span"])]}
    s17 = JS["s017_span_g1_s1"]["tok_per_s_median"]
    two = K.H0 * K.B0 * (0.5 / s17["stage_1"] + 0.5 / s17["stage_2"])
    t = {r: j["tok_per_s_median"]["stage_1"] for r, j in JS.items()}
    ok |= {f"{two:.3f}", f"{s021:.3f}", "3.87", f"{K.h(15396):.2f}", "0.2", "0.31", f"{K.B0:,}", "259,722", "171,784",
           "15,396", f"{t['base2m8_s101'] / t['s021_path_g1_s1']:.2f}", f"{K.B0 / t['s021_path_g1_s1']:.2f}",
           f"{K.BASES['base2v8'] / t['s019_acd_g1_s1']:.2f}", f"{t['s019_ac_g1_s1'] / t['s019_acd_g1_s1']:.2f}",
           f"{K.B0 / t['s020_kv_g1_s1']:.2f}", "1.9", "1.05", "68.3", "168", "89.7", "222", "99.3", "246", "191",
           "77.4", "33.2", "21.3", "11.94", "3,830", "3,815", "5,461", "5,464", "2.13.0", "3.14.4", "13.0", "130",
           "59", "56", "54", "18", "24", "99", "46", "35", "300", "465", "0.5", "5M", "2.13", "3.14", "5070"}
    return ok


def test_every_number_in_the_entry_is_pinned():
    text = re.sub(r"\b[a-z]\w*_[\w.<>]*", " ", SEC)                 # run names, file names, keys
    hexes = set(re.findall(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,16}\b", text))
    assert hexes == {"fe11516", "9e24667", "77ab43f", K.LOG_SHA[:16]}, hexes
    text = re.sub(r"\b[0-9a-f]{7,16}\b", " ", text)
    assert set(re.findall(r"\b\d{4}-\d\d-\d\d\b", text)) == {"2026-12-02", "2026-12-01", "2026-11-30", "2026-11-29",
                                                             "2026-10-12", "2026-11-23", "2026-10-19"}
    assert set(re.findall(r"\b\d\d:\d\d(?::\d\d)?\b", text)) == {"02:06:52", "02:25:48", "02:06:48", "21:57", "00:09",
                                                                 "22:02"}
    text = re.sub(r"\b\d{4}-\d\d-\d\d\b|\b\d\d:\d\d(?::\d\d)?\b|\b\d\d-\d\d\b", " ", text)
    nums = re.findall(r"(?<![\w.])(\d[\d,]*\d(?:\.\d+)?|\d\.\d+)(?![\w])", text)
    big = {n for n in nums if "." in n or "," in n or len(n) >= 3}
    assert len(big) > 80 and big <= numbers(), sorted(big - numbers())


def test_step_e_m4_fallback_only_before_the_logged_edit():
    """KIT STEP E AFTER THE LOGGED EDIT (2026-12-03, verify finding 4): the kit's m4 path is dated, never live."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    sec = " ".join(txt[txt.index("KIT STEP E AFTER THE LOGGED EDIT (2026-12-03"):].split())
    head = open(os.path.join(L.HERE, "pc2", "s2cuda.sh")).read()
    assert "if the arm's mem_fit is not ok at m8, the same at m4" in " ".join(head.replace("#", " ").split())
    assert L2.ENGINE2["S021.path"] == "m8" and "m4" in L2.SETTING_FIRST["S021.path"]
    for phrase in ("applies only to a kit built from a commit before the logged ENGINE2 edit \"S021.path\": \"m8\"",
                   "\"a smoke at 'm4' would contradict it\"",
                   "\"RESULT E m4 configs refused\" and then \"setting none\"",
                   "a FLAG for S021", "--setting m4 exits 1 with that line, --setting m8 exits 0",
                   "A move to m4 now needs its own dated entry and ENGINE2 edit first"):
        assert phrase in sec, phrase
    import screens2
    src = open(screens2.__file__).read()
    assert "a smoke at {setting!r} would contradict it" in src
    assert 'say "RESULT E $st configs refused"' in head


def entry_at(title: str) -> str:
    """One entry of SCREENS2.txt: its header lines, then its indented body up to the next entry's first line (a later
    entry naming the same tests or phrases must not satisfy this one's pins)."""
    out, body = [], False
    for ln in open(K.SCREENS2, encoding="utf-8").read().split(title, 1)[1].split("\n"):
        if body and ln[:1].strip():
            break
        body = body or ln.startswith("  ")
        out.append(ln)
    return title + "\n".join(out)


def test_second_verify_entry():
    """SECOND VERIFY: THE GUARD'S MUTANTS AND THE COMMITTED PLAN (2026-12-03): its two mutation counts are the lists'
    sizes, every anchor of mutants_screens2_seq.py occurs once in its file (two did not, so the runner printed
    INVALID), the guard twins are listed, the two new tests exist, and the ENGINE2 comment names the real entry."""
    from mutants_screens2 import MUTANTS_SCREENS2
    from mutants_screens2b import MUTANTS_SCREENS2B
    from mutants_screens2c import MUTANTS_SCREENS2C
    from mutants_screens2d import MUTANTS_SCREENS2D
    from mutants_screens2_seq import MUTANTS_SEQ
    txt = open(K.SCREENS2, encoding="utf-8").read()
    sec = " ".join(entry_at("SECOND VERIFY: THE GUARD'S MUTANTS AND THE COMMITTED PLAN (2026-12-03").split())
    names = [m[0] for m in MUTANTS_SEQ]
    assert len(set(names)) == len(names) and {"g_equal_without_thr", "g_inf_not_positive"} <= set(names)
    for name, rel, old, new, _ in MUTANTS_SEQ:
        assert old != new and open(os.path.join(K.ROOT, rel)).read().count(old) == 1, name
    n2 = len(MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D)
    assert f"mutation_screens2.py {n2} of {n2} killed" in sec, n2
    assert f"mutation_screens2_seq.py on a frozen copy: {len(names)} of {len(names)} killed, none INVALID" in sec
    assert f"mutation_screens2_seq.py {len(names)} of {len(names)} killed" in sec
    seq_tests = open(os.path.join(HERE, "test_screens2_seq.py")).read()
    for t in ("test_guard_equal_needs_thr", "test_guard_diverged_seed_counts_on_the_worse_side"):
        assert f"def {t}(" in seq_tests and t in sec, t
    t = "test_committed_select_plan_is_builds_output"
    assert f"def {t}(" in open(os.path.join(HERE, "test_screens2.py")).read() and t in sec
    lib = " ".join(open(L2.__file__).read().replace("#", " ").split())
    assert "(SCREENS2 KIT RESULTS, SETTINGS AND HOURS): S021's eager smoke at m8 fit" in lib
    assert "2026-12-01 RUN" not in lib


def test_round5_entry():
    """CHANGES AFTER CRITIQUE (ROUND 5) (2026-12-03): its grades and per-finding verdicts, its counts against the mutant
    lists, every test it names (in its file), and OPEN (c) left open while a NOT CONFIRMED fix awaits a re-check."""
    from mutants_screens2 import MUTANTS_SCREENS2
    from mutants_screens2b import MUTANTS_SCREENS2B
    from mutants_screens2c import MUTANTS_SCREENS2C
    from mutants_screens2d import MUTANTS_SCREENS2D
    from mutants_screens2e import MUTANTS_SCREENS2E
    from mutants_screens2_seq import MUTANTS_SEQ
    txt = open(K.SCREENS2, encoding="utf-8").read()
    raw = entry_at("CHANGES AFTER CRITIQUE (ROUND 5) (2026-12-03")
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    verdicts = {"N1": "NOT CONFIRMED", "N2": "NOT CONFIRMED", "N3": "CONFIRMED", "N4": "CONFIRMED",
                "N5": "NOT CONFIRMED", "N6": "CONFIRMED", "N7": "CONFIRMED", "M1": "CONFIRMED", "M2": "CONFIRMED"}
    for n, v in verdicts.items():
        lead = [ln.strip() for ln in raw.splitlines() if ln.startswith(f"    {n} ")]
        assert len(lead) == 1 and lead[0].startswith(f"{n} {v}"), (n, lead)
    assert "M3 superseded by N1's rewrite" in sec
    grades = re.findall(r"FINDING (\d) \((high|medium|low)\)", sec)
    assert [g[0] for g in grades] == [str(i) for i in range(1, 8)]
    nh, nm, nl = (sum(g[1] == x for g in grades) for x in ("high", "medium", "low"))
    nn = sum(v == "NOT CONFIRMED" for v in verdicts.values())
    assert f"Verdict: {nh} HIGH, {nm} MEDIUM, {nl} LOW, {nn} NOT CONFIRMED." in sec and (nh, nm, nl, nn) == (0, 2, 5, 3)
    for i in (1, 2):
        assert re.search(rf"FINDING {i} \(medium\) .*? (FIXED|ANSWERED AND FIXED)[:.]", sec), i
    n2 = len(MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D + MUTANTS_SCREENS2E)
    assert f"mutation_screens2.py {n2} of {n2} killed" in sec, n2
    assert f"tests/mutants_screens2e.py: {len(MUTANTS_SCREENS2E)} mutants" in sec
    assert f"mutation_screens2_seq.py {len(MUTANTS_SEQ)} of {len(MUTANTS_SEQ)} killed, none INVALID" in sec
    names = [m[0] for m in MUTANTS_SCREENS2E]
    assert len(set(names)) == len(names) and {"r5_m3_look2_ignores_pool", "r5_n2_tier0_at_c1", "r5_n2_tier0_no_every_seed",
                                              "r5_n5_arm_replay_skipped", "r5_n5_ref_replay_skipped"} <= set(names)
    named = {"test_analyze2_io.py": ("test_gap_seed_is_read_without_it", "test_look2_gap_seed_is_read_without_it",
                                     "test_every_replay_is_read", "test_a_replay_at_each_look2_fingerprint",
                                     "test_arm_and_reference_replays_are_each_needed",
                                     "test_look2_holds_the_pooled_outcome_and_holm_waits_for_19",
                                     "test_look1_reads_pool_once_and_waits"),
             "test_analyze2.py": ("test_tier0_is_c7s_single_look", "test_per_arm_check_at_look_2_uses_df_9",
                                  "test_holm19_look2_note_only_when_it_does_not_hold")}
    for f, ts in named.items():
        src = open(os.path.join(HERE, f)).read()
        for t in ts:
            assert f"def {t}(" in src and t in sec, t
    assert "OPEN (c): STILL OPEN." in sec and "OPEN (c): CLOSED" not in sec and nn > 0


def test_round6_entry():
    """CHANGES AFTER CRITIQUE (ROUND 6) (2026-12-03): its grades, per-fix verdicts and dispositions, its counts against
    the mutant lists (round 6's 14 mutants among list G under their names), every test it names (in its file), the
    builder's figures it sets beside round 6's against the JSON, the three decisions left standing, and OPEN (c) left
    open while this step's fixes await an independent re-check."""
    from mutants_screens2 import MUTANTS_SCREENS2
    from mutants_screens2b import MUTANTS_SCREENS2B
    from mutants_screens2c import MUTANTS_SCREENS2C
    from mutants_screens2d import MUTANTS_SCREENS2D
    from mutants_screens2e import MUTANTS_SCREENS2E
    from mutants_screens2f import MUTANTS_SCREENS2F
    from mutants_screens2g import MUTANTS_SCREENS2G
    from mutants_screens2_seq import MUTANTS_SEQ
    import screens2_rulesim as S
    raw = entry_at("CHANGES AFTER CRITIQUE (ROUND 6) (2026-12-03")
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    for n, v in {"F1": "NOT CONFIRMED", "F2": "NOT CONFIRMED", "F3": "CONFIRMED"}.items():
        lead = [ln.strip() for ln in raw.splitlines() if ln.startswith(f"    {n} ")]
        assert len(lead) == 1 and lead[0].startswith(f"{n} {v} ("), (n, lead)
    assert "    N1 (i), N2, N3, N5, M1 CONFIRMED: " in raw
    grades = re.findall(r"^    (HIGH|MEDIUM|LOW)-(\d) ", raw, re.M)
    nh, nm, nl = (sum(g[0] == x for g in grades) for x in ("HIGH", "MEDIUM", "LOW"))
    assert [g[1] for g in grades] == ["1"] + [str(i) for i in range(1, 8)] and (nh, nm, nl) == (0, 1, 7)
    assert f"Verdict: {nh} HIGH, {nm} MEDIUM, {nl} LOW, 2 NOT CONFIRMED." in sec
    disp = {"MEDIUM-1": "REGISTERED AND FIXED: REPLAY ANCHOR", "LOW-1": "FIXED:", "LOW-2": "FIXED:", "LOW-3": "FIXED:",
            "LOW-4": "FIXED:", "LOW-5": "NOT CHANGED: open for the parent session and Max", "LOW-6": "CORRECTED HERE",
            "LOW-7": "CORRECTED HERE"}
    for g, d in disp.items():
        body = " ".join(re.split(r"\n    (?:HIGH|MEDIUM|LOW)-\d |\n  [A-Z]", raw.split(f"\n    {g} ", 1)[1])[0].split())
        assert d in body, (g, d)
    n2 = len(MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D + MUTANTS_SCREENS2E +
             MUTANTS_SCREENS2F + MUTANTS_SCREENS2G)
    assert f"mutation_screens2.py {n2} of {n2} killed, none INVALID" in sec and f"its list is now {n2} (215 before)" in sec
    assert f"tests/mutants_screens2g.py: {len(MUTANTS_SCREENS2G)} mutants" in sec
    assert f"mutation_screens2_seq.py {len(MUTANTS_SEQ)} of {len(MUTANTS_SEQ)} killed" in sec
    names = [m[0] for m in MUTANTS_SCREENS2G]
    survivors = ["r6_look2_ref_gap_ignored", "r6_look2_k1_planned", "r6_gap_replay_blocks", "r6_resolved_skips_coverage",
                 "r6_resolved_by_unlisted"]
    assert len(set(names)) == len(names) and len([n for n in names if n.startswith("r6_")]) == 14
    assert all(n in names and n in sec for n in survivors + ["r6_guard_c2_at_look2", "r6_guard_c1_both_looks"])
    named = {"test_analyze2_io.py": ("test_a_replay_is_read_against_its_anchor",
                                     "test_look2_reference_gap_and_a_look1_gap_carried",
                                     "test_a_gap_replay_and_a_resolved_one", "test_a_diverged_gap_run_reads_as_diverged",
                                     "test_a_look2_nominate_is_labelled_while_holm_waits"),
             "test_screens2_look2.py": ("test_replay_anchors_in_the_record",),
             "test_s017_q2_sampler.py": ("test_fingerprint_gate_reads_the_replay_anchor",),
             "test_analyze2.py": ("test_chat_thresholds_by_look",)}
    for f, ts in named.items():
        src = open(os.path.join(HERE, f)).read()
        for t in ts:
            assert f"def {t}(" in src and t in sec, t
    js = json.load(open(os.path.join(os.path.dirname(HERE), "screens2_rulesim.json")))
    f = S.figures(js)
    assert f"pool bound (df_eff) {f['bound']} ({f['df_eff']}) against" in sec
    ub = js["bound_unstable"]
    assert f"without S011 {ub['bound']:.4f} ({ub['df_eff']:.2f}) against" in sec
    assert f"1.5 x: {f['pool0']}, {f['pool1']}, {f['pool2']} against" in sec
    assert f"1.5 u: {f['pool7']}, {f['pool8']}, {f['pool9']} and {f['pool10']} against" in sec

    def better(truth, mode):
        for r, d in zip(js["rows"], js["rows_def"]):
            if d == {"cost": 0.0, "mu": 0.0, "rho": 0.0, "truth": truth, "unstable": False}:
                cs = r["contrasts"][mode]
                return f"{sum(c['chat'][0] for c in cs.values()) / (r['reps'] * len(cs)):.5f}"
    for truth, tag in (("SIA", "SIA"), ("SIA at u", "at u"), ("SIA x1.5", "x1.5")):
        assert f"{tag} {better(truth, 'with')}, {better(truth, 'without')} against" in sec, truth
    for d in ("4 AGREE.", "5 A MATTER OF TASTE (LOW-5).", "6 AGREE.", "NOT DECIDED HERE: round 6 overturns none of the "
              "three, and this step changes none.", "They stand as the parent session decided them; Max may overrule"):
        assert d in sec, d
    assert "REPLAY ANCHOR (registered here, 2026-12-03, before any batch 2 value;" in sec
    assert "OPEN (c): STILL OPEN." in sec and "OPEN (c): CLOSED" not in sec


def test_round7_entry():
    """CHANGES AFTER CRITIQUE (ROUND 7) (2026-12-04): its grades, per-fix verdicts (the one equivalent survivor named as
    such) and dispositions, its counts against the mutant lists (round 7's two survivors in list H under their names),
    every test it names (in its file), the parent session's decisions as Max may overrule them, and OPEN (c) left open
    while this step's analyzer fix awaits an independent re-check."""
    from mutants_screens2 import MUTANTS_SCREENS2
    from mutants_screens2b import MUTANTS_SCREENS2B
    from mutants_screens2c import MUTANTS_SCREENS2C
    from mutants_screens2d import MUTANTS_SCREENS2D
    from mutants_screens2e import MUTANTS_SCREENS2E
    from mutants_screens2f import MUTANTS_SCREENS2F
    from mutants_screens2g import MUTANTS_SCREENS2G
    from mutants_screens2h import MUTANTS_SCREENS2H
    raw = entry_at("CHANGES AFTER CRITIQUE (ROUND 7) (2026-12-04")
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    grades = re.findall(r"^    (HIGH|MEDIUM|LOW)-(\d) ", raw, re.M)
    nh, nm, nl = (sum(g[0] == x for g in grades) for x in ("HIGH", "MEDIUM", "LOW"))
    assert [g[1] for g in grades] == ["1", "1", "2", "3", "4"] and (nh, nm, nl) == (0, 1, 4)
    assert f"Its verdict: {nh} HIGH, {nm} MEDIUM, {nl} LOW, 0 NOT CONFIRMED." in sec
    for lead in ('REPLAY ANCHOR in analyze2 (anchor(), "replay_anchors", replays_ok) CONFIRMED.',
                 "screens2_reg (replay_runs, replay_targets, allowed_seed, load_look2) CONFIRMED:",
                 "The queue's look-2 gate CONFIRMED:", "F1's test CONFIRMED (", "Round 6's LOW-1 CONFIRMED (",
                 "The round 6 entry CONFIRMED:"):
        assert sum(ln.strip().startswith(lead) for ln in raw.splitlines()) == 1, lead
    assert "F2's test CONFIRMED (" in sec and "its LOW-2 CONFIRMED" in sec and "its LOW-4 CONFIRMED" in sec
    assert "NOT CONFIRMED" not in sec.replace("0 NOT CONFIRMED.", "")
    assert "r7_anchor_look2_seeds (the anchor searched at seeds 106 to 110) survives every batch 2 file and is " \
           "EQUIVALENT:" in sec
    disp = {"MEDIUM-1": "FIXED: the report", "LOW-1": "ANSWERED, NOT CHANGED: a disclosed limitation",
            "LOW-2": "FIXED: test_a_look2_nominate", "LOW-3": "CORRECTED HERE:",
            "LOW-4": "ANSWERED, NOT CHANGED: correct as coded"}
    for g, d in disp.items():
        body = " ".join(re.split(r"\n    (?:HIGH|MEDIUM|LOW)-\d |\n  [A-Z]", raw.split(f"\n    {g} ", 1)[1])[0].split())
        assert d in body, (g, d)
    n2 = len(MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D + MUTANTS_SCREENS2E +
             MUTANTS_SCREENS2F + MUTANTS_SCREENS2G + MUTANTS_SCREENS2H)
    assert f"mutation_screens2.py {n2} of {n2} killed, none INVALID" in sec
    assert f"its list is now {n2} ({n2 - len(MUTANTS_SCREENS2H)} before)" in sec
    assert f"tests/mutants_screens2h.py: {len(MUTANTS_SCREENS2H)} mutants" in sec
    names = [m[0] for m in MUTANTS_SCREENS2H]
    assert len(set(names)) == len(names)
    assert all(n in names and n in sec for n in ("r7_holm_note_every_contrast", "r7_holm_note_text"))
    named = {"test_screens2_s021.py": ("test_a_diverged_base_seed_in_the_own_base_check",),
             "test_analyze2_io.py": ("test_a_look2_nominate_is_labelled_while_holm_waits",
                                     "test_a_diverged_gap_run_reads_as_diverged",
                                     "test_a_replay_is_read_against_its_anchor"),
             "test_screens2_look2.py": ("test_replay_anchors_in_the_record",),
             "test_s017_q2_sampler.py": ("test_fingerprint_gate_reads_the_replay_anchor",),
             "test_screens2_kit3.py": ("test_round7_entry",)}
    for f, ts in named.items():
        src = open(os.path.join(HERE, f)).read()
        for t in ts:
            assert f"def {t}(" in src and t in sec, t
    for d in ('2026-11-23, verbatim "whatever you think makes the best final model."; Max may overrule any of them '
              "before the freeze)", "Decisions 4, 5 and 6 of round 5 stand as recorded",
              "Round 6's LOW-5 (alternative F, re-read PROSE only after its own check fails): NOT ADOPTED, decision 5 "
              "stands.", "0.7405 and 0.4130 against 0.7605 and 0.4396", "(0.0051 against 0.0045)",
              "at most 0.0050 of readings at SIA at u and 0.0088 at SIA x1.5): KEPT AND DISCLOSED."):
        assert d in sec, d
    assert "OPEN (c): STILL OPEN." in sec and "OPEN (c): CLOSED" not in sec


def test_round8_entry():
    """CHANGES AFTER CRITIQUE (ROUND 8) (2026-12-04): its grades (one NOT CONFIRMED), per-fix verdicts (the one
    equivalent survivor named as such) and dispositions, its counts against the mutant lists (round 8's three survivors
    in list I under their names), every test it names (in its file), the parent session's decisions as Max may
    overrule them, and OPEN (c) left open while this step's tests await an independent re-check."""
    from mutants_screens2 import MUTANTS_SCREENS2
    from mutants_screens2b import MUTANTS_SCREENS2B
    from mutants_screens2c import MUTANTS_SCREENS2C
    from mutants_screens2d import MUTANTS_SCREENS2D
    from mutants_screens2e import MUTANTS_SCREENS2E
    from mutants_screens2f import MUTANTS_SCREENS2F
    from mutants_screens2g import MUTANTS_SCREENS2G
    from mutants_screens2h import MUTANTS_SCREENS2H
    from mutants_screens2i import MUTANTS_SCREENS2I
    raw = entry_at("CHANGES AFTER CRITIQUE (ROUND 8) (2026-12-04")
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    find = "\n" + raw.split("\n  FINDINGS AND WHAT THIS STEP DID\n", 1)[1].split("\n  DECISIONS", 1)[0]
    grades = re.findall(r"^    (HIGH|MEDIUM|LOW|NOT CONFIRMED)(?:-(\d))? ", find, re.M)
    nh, nm, nl, nn = (sum(g[0] == x for g in grades) for x in ("HIGH", "MEDIUM", "LOW", "NOT CONFIRMED"))
    assert [g[1] for g in grades] == ["", "1", "2", "3", "4"] and (nh, nm, nl, nn) == (0, 0, 4, 1)
    assert f"Its verdict: {nh} HIGH, {nm} MEDIUM, {nl} LOW, {nn} NOT CONFIRMED." in sec
    for lead in ("MEDIUM-1 (7)'s code CONFIRMED, its test NOT CONFIRMED.", "LOW-2 (7)'s test CONFIRMED (",
                 "LOW-3 (7) CONFIRMED:", "The REPLAY ANCHOR, end to end, CONFIRMED:",
                 "Round 6's F1 and F2 tests CONFIRMED (",
                 "The round 7 entry CONFIRMED but for one sentence (LOW-1 below):"):
        assert sum(ln.strip().startswith(lead) for ln in raw.splitlines()) == 1, lead
    assert "LOW-1, LOW-2 and LOW-4 CONFIRMED (" in sec and "round 8 agrees" in sec
    assert "r8_ob_filter_b2_dict_EQUIV (base2's diverged seeds dropped as they are read) survives them too and is " \
           "EQUIVALENT:" in sec
    assert "the mutant bars on 4 seeds, t(CHAT) 5.66, a FLAG, and holds H1 back" in sec
    disp = {"NOT CONFIRMED": "FIXED BY TEST: test_a_diverged_base_seed_in_the_own_base_check now asserts the bar's "
                             "seeds", "LOW-1": "CORRECTED HERE: the bar is base2m8 against s005_base",
            "LOW-2": "FIXED BY TEST: test_a_look2_nominate",
            "LOW-3": "FIXED BY TEST: test_replay_anchors_in_the_record",
            "LOW-4": "ANSWERED, NOT CHANGED: a disclosed limitation"}
    for g, d in disp.items():
        body = " ".join(re.split(r"\n    (?:LOW-\d|NOT CONFIRMED) ", find.split(f"\n    {g} ", 1)[1])[0].split())
        assert d in body, (g, d)
    nc = " ".join(find.split("\n    NOT CONFIRMED ", 1)[1].split("\n    LOW-1 ", 1)[0].split())
    assert "test_the_own_base_bar_keeps_a_seed_where_only_base2_diverged is p10's case" in nc
    n2 = len(MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D + MUTANTS_SCREENS2E +
             MUTANTS_SCREENS2F + MUTANTS_SCREENS2G + MUTANTS_SCREENS2H + MUTANTS_SCREENS2I)
    assert f"mutation_screens2.py {n2} of {n2} killed, none INVALID" in sec
    assert f"its list is now {n2} ({n2 - len(MUTANTS_SCREENS2I)} before)" in sec
    assert f"tests/mutants_screens2i.py: {len(MUTANTS_SCREENS2I)} mutants" in sec
    names = [m[0] for m in MUTANTS_SCREENS2I]
    assert len(set(names)) == len(names)
    assert all(n in names and n in sec for n in ("r8_ob_gate_on_both", "r8_holm_note_reject_too", "r8_load_rp_anchor"))
    named = {"test_screens2_s021.py": ("test_a_diverged_base_seed_in_the_own_base_check",
                                       "test_the_own_base_bar_keeps_a_seed_where_only_base2_diverged"),
             "test_analyze2_io.py": ("test_a_look2_nominate_is_labelled_while_holm_waits",),
             "test_screens2_look2.py": ("test_replay_anchors_in_the_record",),
             "test_screens2_kit3.py": ("test_round8_entry",)}
    for f, ts in named.items():
        src = open(os.path.join(HERE, f)).read()
        for t in ts:
            assert f"def {t}(" in src and t in sec, t
    for d in ('2026-11-23, verbatim "whatever you think makes the best final model."; Max may overrule any of these '
              "before the freeze)", "Decisions 4, 5 and 6 of round 5 stand as recorded",
              "Round 6's LOW-5 (alternative F, re-read PROSE only after its own check fails): NOT ADOPTED; decision 5 "
              "stands.", "0.7405 and 0.4130 against 0.7605 and 0.4396", "(0.0051 against 0.0045)",
              "at most 0.0050 of readings at SIA at u and 0.0088 at SIA x1.5): KEPT and DISCLOSED."):
        assert d in sec, d
    assert "no executed file changed" in sec
    assert "OPEN (c): STILL OPEN." in sec and "OPEN (c): CLOSED" not in sec


def test_round9_entry():
    """CHANGES AFTER CRITIQUE (ROUND 9) (2026-12-04): a CLEAN round (no HIGH, MEDIUM or NOT CONFIRMED), its per-fix
    verdicts on round 8's entry and its two LOW findings' dispositions, its counts against the mutant lists (round 9's
    survivor in list J under its name), every test it names (in its file), the parent session's decisions as Max may
    overrule them, no executed file changed, and OPEN (c) CLOSED."""
    from mutants_screens2 import MUTANTS_SCREENS2
    from mutants_screens2b import MUTANTS_SCREENS2B
    from mutants_screens2c import MUTANTS_SCREENS2C
    from mutants_screens2d import MUTANTS_SCREENS2D
    from mutants_screens2e import MUTANTS_SCREENS2E
    from mutants_screens2f import MUTANTS_SCREENS2F
    from mutants_screens2g import MUTANTS_SCREENS2G
    from mutants_screens2h import MUTANTS_SCREENS2H
    from mutants_screens2i import MUTANTS_SCREENS2I
    from mutants_screens2j import MUTANTS_SCREENS2J
    raw = entry_at("CHANGES AFTER CRITIQUE (ROUND 9) (2026-12-04")
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    find = "\n" + raw.split("\n  FINDINGS AND WHAT THIS STEP DID\n", 1)[1].split("\n  DECISIONS", 1)[0]
    grades = re.findall(r"^    (HIGH|MEDIUM|LOW|NOT CONFIRMED)(?:-(\d))? ", find, re.M)
    nh, nm, nl, nn = (sum(g[0] == x for g in grades) for x in ("HIGH", "MEDIUM", "LOW", "NOT CONFIRMED"))
    assert [g[1] for g in grades] == ["1", "2"] and (nh, nm, nl, nn) == (0, 0, 2, 0)
    assert f"Its verdict, CLEAN: {nh} HIGH, {nm} MEDIUM, {nl} LOW, {nn} NOT CONFIRMED." in sec
    for lead in ("NOT CONFIRMED (8)'s tests CONFIRMED.", "LOW-2 (8)'s test CONFIRMED:", "LOW-3 (8)'s test CONFIRMED:",
                 "LOW-1 (8)'s correction CONFIRMED as true",
                 "LOW-4 (8), a disclosed limitation, CONFIRMED as disclosed",
                 "The REPLAY ANCHOR end to end (its code unchanged since a55cc6a) CONFIRMED again",
                 "The round 8 entry CONFIRMED (round 9's checks)"):
        assert sum(ln.strip().startswith(lead) for ln in raw.splitlines()) == 1, lead
    assert "a base2m8 seed that diverged or is a GAP leaves the bar (t(CHAT) 5.657, a FLAG)" in sec
    disp = {"LOW-1": "CORRECTED HERE: the OWN BASE CHECK's bar is base2m8 against s005_base",
            "LOW-2": "FIXED BY A TEST: test_a_look2_nominate_is_labelled_while_holm_waits builds a look-2 "
                     "INCONCLUSIVE"}
    for g, d in disp.items():
        body = " ".join(re.split(r"\n    LOW-\d ", find.split(f"\n    {g} ", 1)[1])[0].split())
        assert d in body, (g, d)
    low1 = " ".join(find.split("\n    LOW-1 ", 1)[1].split("\n    LOW-2 ", 1)[0].split())
    assert "gains the case base2m8_gap" in low1 and "c9_ob_gap_filled" in low1
    low2 = " ".join(find.split("\n    LOW-2 ", 1)[1].split())
    assert "r9_holm_note_not_tie_reject" in low2 and "disclosed, as it changes only that report" in low2
    n2 = len(MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D + MUTANTS_SCREENS2E +
             MUTANTS_SCREENS2F + MUTANTS_SCREENS2G + MUTANTS_SCREENS2H + MUTANTS_SCREENS2I + MUTANTS_SCREENS2J)
    assert f"mutation_screens2.py {n2} of {n2} killed, none INVALID" in sec
    assert f"its list is now {n2} ({n2 - len(MUTANTS_SCREENS2J)} before)" in sec
    assert f"tests/mutants_screens2j.py: {len(MUTANTS_SCREENS2J)} mutants" in sec
    names = [m[0] for m in MUTANTS_SCREENS2J]
    assert len(set(names)) == len(names) and sum(n.startswith("c9e_") for n in names) == len(names) - 2
    assert f"and this entry's {len(names) - 2} pins" in sec
    assert all(n in names and n in sec for n in ("r9_holm_note_not_tie_reject", "c9_ob_gap_filled"))
    named = {"test_screens2_s021.py": ("test_a_diverged_base_seed_in_the_own_base_check", "base2m8_gap"),
             "test_analyze2_io.py": ("test_a_look2_nominate_is_labelled_while_holm_waits",),
             "test_screens2_kit3.py": ("test_round9_entry",)}
    for f, ts in named.items():
        src = open(os.path.join(HERE, f)).read()
        for t in ts:
            assert (f"def {t}(" in src or f'"{t}"' in src) and t in sec, t
    for d in ('2026-11-23, verbatim "whatever you think makes the best final model."; Max may overrule each of them '
              "before the freeze)", "Round 5's decisions 4, 5 and 6 stand as recorded",
              "Round 6's LOW-5 (alternative F: PROSE re-read only once its own check fails) is NOT ADOPTED, so "
              "decision 5 stands.", "0.7405 and 0.4130 against 0.7605 and 0.4396 at a prose cost", "(0.0051 against "
              "0.0045)", 'at most 0.0050 of readings at "SIA at u", 0.0088 at "SIA x1.5") is KEPT, DISCLOSED:'):
        assert d in sec, d
    assert "(no file that the analyzer or the gate executes changed:" in sec
    assert "OPEN (c): CLOSED. Round 9 is an independent round and is CLEAN" in sec and "STILL OPEN" not in sec
    assert "reproduced independently in round 6" in sec
