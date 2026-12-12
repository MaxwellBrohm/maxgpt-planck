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
import hashlib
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
    assert all(ln.startswith("ok  ") for ln in out) and len(out) == 59 + len(added_after_fixed())
    assert {"ok  " + os.path.basename(p) for p in configs59()} <= set(out)          # the frozen 59, by name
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


# ---------------------------------------------------------------- FREEZE, FIXED and ORDER 0 MET (2026-12-05)
PRE_FREEZE_SHA = "24846f452bb275788f9a9eef9afe3e6639dd7b7aafe3b5019164d644baa28eb5"   # SCREENS2.txt at 8452203
FREEZE_SHA = "674ea62d8795afbdeb0431431ce218d6cacde3b7"   # the commit that adds the FREEZE entry
FIXED_SHA = "af07abcf9649f2d41a79f2c67931984c27eba98a"     # the commit that adds the FIXED log
MAX_Q = "yes or no on S021 and the hours"
MAX_S021 = ("what do you need from me? whatever it is if you think its good for the project then i say yes, i care "
            "about the quality over anything else.")
MAX_1204 = ("yup so keep donig what your doing, let me know if you need me for something otherwise keep giong on your "
            "own!")
MAX_Q5 = "Yes, you can sign it off (Recommended)"
DELEG = "whatever you think makes the best final model."
TREES = {"harness": "a2fc1d940c9f912a2e1fbf5ab197b0d24f85b41c", "data_prep": "307117591dcb88bea0b359fc1e7a28463399ccb0",
         "tokenizer": "f90a86b9e2d17b5ea4a365f6c2d095e84e11d3d3", "corpus": "955b979d67d347393d9272e2ecdd5e0021527247"}
FIX_FILES = {"E2 results.json sha256": "experiments/E2_lr_transfer/results.json",
             "E3 results.json sha256": "experiments/E3_seed_noise/results.json",
             "results_part3.json sha256": "experiments/E3_seed_noise/results_part3.json",
             "results_part4d.json sha256": "experiments/E3_seed_noise/results_part4d.json",
             "tokenizer/v0/tok_v0_8k.json": "tokenizer/v0/tok_v0_8k.json",
             "experiments/screens/ind_v0_8k.json": "experiments/screens/ind_v0_8k.json",
             "configs/screens_base.yaml": "experiments/screens/configs/screens_base.yaml",
             "E2 base5m.yaml": "experiments/E2_lr_transfer/configs/base5m.yaml",
             "engine.yaml": "experiments/E2_lr_transfer/configs/engine.yaml",
             "tokenizer manifest tokenizer/v0/tok_v0_manifest.json": "tokenizer/v0/tok_v0_manifest.json"}


def sha_of(rel: str) -> str:
    return hashlib.sha256(open(os.path.join(K.ROOT, rel), "rb").read()).hexdigest()


def git_tree_id(path: str) -> str:
    """git's tree id of a directory as committed, from the files (caches skipped): blob and tree objects hashed as git
    hashes them, entries in git's order, mode 100755 for an executable file."""
    ents = []
    for n in os.listdir(path):
        if n in ("__pycache__", ".pytest_cache", ".DS_Store") or n.endswith(".pyc"):
            continue
        p = os.path.join(path, n)
        if os.path.isdir(p) and not os.path.islink(p):
            ents.append((n + "/", b"40000 " + n.encode() + b"\0" + bytes.fromhex(git_tree_id(p))))
        else:
            data = open(p, "rb").read()
            mode = b"100755" if os.stat(p).st_mode & 0o100 else b"100644"
            ents.append((n, mode + b" " + n.encode() + b"\0" + hashlib.sha1(b"blob %d\0" % len(data) + data).digest()))
    body = b"".join(e for _, e in sorted(ents, key=lambda x: x[0].encode()))
    return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()


def provenance() -> dict:
    src = open(os.path.join(K.ROOT, FIX_FILES["E2 base5m.yaml"]), encoding="utf-8").read()
    return dict(re.findall(r"^  (\w+_sha256): ([0-9a-f]{64})$", src, re.M))


def configs_by_recipe() -> list[str]:
    """FIXED's recipe: base2_s10?.yaml and every S009 to S021 config but prereg.yaml, by repo-relative path."""
    import glob
    pats = ["experiments/screens/configs2/base2_s10?.yaml"] + [f"experiments/S0{n:02d}_*/configs/*.yaml"
                                                              for n in range(9, 22)]
    got = {os.path.relpath(p, K.ROOT) for pat in pats for p in glob.glob(os.path.join(K.ROOT, pat))}
    return sorted(p for p in got if os.path.basename(p) != "prereg.yaml")


def configs59() -> list[str]:
    """FIXED's 59 configs, by name (base2_s101 to base2_s105 and the 18 arms' g-checks at g 0.5, 1 and 2, seed 1), by
    repo-relative path. On the freeze commit's tree they were exactly the recipe's files; a config a later dated entry
    adds (added_after_fixed) is not one of them."""
    names = [f"experiments/screens/configs2/base2_s{s}.yaml" for s in (101, 102, 103, 104, 105)]
    names += [f"experiments/{L2.SCREENS2[s]['dir']}/configs/{s.lower()}_{a}_g{g}_s1.yaml" for s in L2.ORDER2
              for a in L2.SCREENS2[s]["arms"] for g in ("0.5", "1", "2")]
    return sorted(names)


CONFIG_LINE = re.compile(r"^      (experiments/(?:S0\d\d_\w+/configs|screens/configs2)/\S+\.yaml)$", re.M)


def listed_by(title: str) -> list[str]:
    """The configs one dated entry lists as added (one path a line, six spaces in), or [] before that entry."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    if "\n" + title not in txt:
        return []
    return sorted(CONFIG_LINE.findall(entry_at(title)))


def added_after_fixed() -> list[str]:
    """The configs the dated entries after FIXED add, as each lists them (SELECTION RESULT (2026-12-06): its 10
    extension configs; EXTENSION 1 RESULT (2026-12-06): its 150 seed-set configs; LOOK 1 RESULT (2026-12-10): its 36
    look-2 configs). A config listed twice is in it twice, so it cannot match the tree."""
    return sorted(listed_by(SEL) + listed_by(EXT1) + listed_by(LOOK1))


def test_freeze_entry():
    """FREEZE (2026-12-05): the file before it is byte for byte the file at 8452203 (append-only); Max's question and
    answers verbatim with their dates; what the answer settles, worded as it is; NOT OVERRULED and his time to
    overrule; every closed OPEN item; the freeze named by its own commit; nothing more done."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\nFREEZE (2026-12-05 ")
    assert sep and hashlib.sha256(head.encode()).hexdigest() == PRE_FREEZE_SHA
    raw = entry_at("FREEZE (2026-12-05 ")
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    m = re.match(r"FREEZE \(2026-12-05 (\d\d):(\d\d) EST, Claude; before any batch 2 value: no batch 2 run has been "
                 r"queued or run;", sec)
    assert m and (0, 45) <= (int(m[1]), int(m[2])) < (6, 0)
    assert sec.count(f'Q "{MAX_Q}" A "{MAX_S021}"') == 1
    for d in ("put to him in the session on 2026-12-02 about 23:30 EST and again on 2026-12-03 about 02:15 and 06:35 "
              "EST", "He answered on 2026-12-03 about 19:55 EST", "his words exactly as written, typos included",
              "Q quotes the request as the parent session's note of his answer records it",
              "What it settles: S021 RUNS, and the hours stand as shown.",
              "his answer is a general yes to whatever Claude judged good for the project, given after the question "
              "had been put three times, not a sentence about S021 by name.",
              "Claude's recommendation, given before his answer and unchanged, was yes to both.",
              f'his standing delegation of 2026-11-23 ("{DELEG}")', "Max's word on them: NOT OVERRULED.",
              'on 2026-12-03 about 06:20 EST with the words "You can overrule any of them before the freeze"',
              "in the session on 2026-12-05 (about 00:45 EST, by the parent session's account) together with the "
              "notice that the freeze was being committed, and no answer was awaited.", f'on 2026-12-04: "{MAX_1204}"',
              "Every one of these decisions keeps the registered rule as written.",
              "by a dated amendment recorded before the first batch 2 value it affects",
              "so this entry does not shorten his time", '"OPEN (c): CLOSED"',
              "as committed by the commit that adds this entry, named in the FIXED log below",
              "A change after this entry is a dated amendment, recorded before any run or value it affects",
              "NOT DONE BY THIS ENTRY: the FIXED log (its own entry), START MARK (2)'s ORDER 0 entry, START MARK (3)'s "
              "independent verify, the start mark; no batch 2 run is queued."):
        assert sec.count(d) == 1, d
    assert "OPEN (c): CLOSED. Round 9 is an independent round and is CLEAN" in " ".join(head.split())
    assert "Critique round 9 (CHANGES AFTER CRITIQUE (ROUND 9), 2026-12-04: CLEAN, 0 HIGH, 0 MEDIUM, 2 LOW, 0 NOT CONFIRMED)" in sec
    m_, s021, b2m8 = K.measured(JS)
    for x in (f"about {s021:.3f} h per run", "(6.71 GiB of 11.94)", "x5.88 slower per token than base2m8", "(x7.77",
              "about 77.4 h registered (56.1 h without S021)", "about 191 h with every conditional run (138.7 h",
              "S021's share 21.3 h and 52.2 h"):
        assert x in sec, x
    for n in ("6.71", "x5.88", "x7.77", "77.4", "56.1", "138.7", "21.3", "52.2", "190.9"):
        assert n in FLAT, n
    for n in ("0.3003", "0.5836%", "0.4673%", "0.7405", "0.4130", "0.7605", "0.4396", "0.0051", "0.0045", "0.0050",
              "0.0088", "0.0094", "0.0130"):
        assert n in sec and n in head, n
    assert re.search(r"\b[0-9a-f]{7,40}\b", sec.split("FROZEN.", 1)[1].split("NOT DONE", 1)[0]) is None


def test_fixed_entry():
    """FIXED, BATCH 2 PARAMETERS (2026-12-05): every hash recomputed from the files, the harness tree id from the files,
    the other three tree ids as fe11516's, the 59 configs by the recipe (count, digest, check2), the parameters from
    screens_lib, ENGINE2, the freeze commit, and the launch code defined without a hash of its own."""
    import screens2
    raw = entry_at("FIXED, BATCH 2 PARAMETERS (2026-12-05 ")
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    fz = re.search(r"FREEZE \(2026-12-05 (\d\d:\d\d) EST", open(K.SCREENS2, encoding="utf-8").read())[1]
    m = re.match(r"FIXED, BATCH 2 PARAMETERS \(2026-12-05 (\d\d:\d\d) EST, Claude;", sec)
    assert m and m[1] >= fz
    assert f"written after FREEZE ({FREEZE_SHA}), on that commit's tree)" in sec
    assert f"the tree of the freeze commit {FREEZE_SHA} for every executed path" in sec and sec.count(FREEZE_SHA) == 2
    for label, rel in FIX_FILES.items():
        assert f"{label} {sha_of(rel)}" in sec, label
    assert sha_of(FIX_FILES["E2 results.json sha256"]) == L.E2_SHA and sha_of(FIX_FILES["E3 results.json sha256"]) == L.E3_SHA
    pv = provenance()
    assert pv["tokenizer_sha256"] == sha_of("tokenizer/v0/tok_v0_8k.json")
    assert pv["tokenizer_manifest_sha256"] == sha_of("tokenizer/v0/tok_v0_manifest.json")
    for s in (f"starter_v0_8k/manifest.json sha256 {pv['shard_manifest_sha256']}",
              f"evalset_sha256 {pv['evalset_sha256']}", f"evalset_manifest_sha256 {pv['evalset_manifest_sha256']}"):
        assert s in sec, s
    assert "those three values were checked against committed copies only; checking them against the PC's files is START MARK (3)'s." in sec
    assert git_tree_id(os.path.join(K.ROOT, "harness")) == TREES["harness"]
    assert (f"harness tree {TREES['harness']}, data_prep {TREES['data_prep']}, tokenizer {TREES['tokenizer']}, corpus "
            f"{TREES['corpus']} (git rev-parse") in sec
    assert ("CHECKED at the freeze commit: all four equal fe11516's, so the kit's A and C results cover this code and "
            "the kit does not run again.") in sec
    assert P["lr5"] == (0.003, 1.0) and f"u {P['u']:.4f} (ub80_df7)" in sec and "lr5_for_screens [0.003, 1.0]" in sec
    warm = int(re.search(r"^  warmup_steps: (\d+)", open(os.path.join(K.ROOT, FIX_FILES["E2 base5m.yaml"])).read(), re.M)[1])
    assert (f"B = {L.STEPS:,} steps x {L.SLOTS:,} = {L.STEPS * L.SLOTS:,} slots; warmup {warm}, decay from "
            f"{L.STEPS - round(0.2 * L.STEPS):,} (B1)") in sec
    assert list(L2.SEEDS) == [101, 102, 103, 104, 105] and "k 5 in every class, seeds 101 to 105 (look 1)" in sec
    assert L2.ENGINE2 == {"S012.top": "v8", "S013.hc4": "v8", "S016.mos": "v8", "S019.ac": "v8", "S019.acd": "v8",
                          "S021.path": "m8"}
    assert ("for S012 top, S013 hc4, S016 mos, S019 ac and acd; m8 (mask engine, micro 8 x accum 2, own BASE base2m8) "
            "for S021 path;") in sec
    files = configs59()
    digest = hashlib.sha256("".join(sha_of(p) for p in files).encode("ascii")).hexdigest()
    assert len(files) == 59 and all(os.path.isfile(os.path.join(K.ROOT, p)) for p in files)
    every = sorted(os.path.relpath(p, K.ROOT) for p in L2.all_configs2())
    assert every == sorted(files + added_after_fixed()) and not set(files) & set(added_after_fixed())
    # FIXED's recipe reads base2_s10?.yaml only in configs2: the own-BASE seed configs a later entry adds, and the
    # look-2 configs LOOK 1 RESULT lists, are the only files of the tree outside it
    assert set(configs_by_recipe()) <= set(every) and all(re.fullmatch(
        r"experiments/screens/configs2/base2(m8|v8)_s10[1-5]\.yaml", p) or p in listed_by(LOOK1)
        for p in set(every) - set(configs_by_recipe()))
    # LOOK 1 RESULT's base2_s106 to base2_s109 match the recipe's glob; they are that entry's, never FIXED's
    assert {p for p in configs_by_recipe() if "/configs2/base2_s" in p} - set(files) <= set(listed_by(LOOK1))
    assert f"Configs: {len(files)} (base2_s101 to base2_s105 and 18 arms x 3 g-checks)" in sec
    assert f"their digest {digest}, by this recipe" in sec
    import glob
    pre = [p for n in range(9, 22) for p in glob.glob(os.path.join(K.ROOT, f"experiments/S0{n:02d}_*/configs/prereg.yaml"))]
    pre += glob.glob(os.path.join(K.ROOT, "experiments/screens/configs2/prereg.yaml"))
    assert f"{len(pre)} prereg.yaml files, not in the digest" in sec and len(pre) == 14
    assert screens2.main(["check"]) == 0
    assert ('each passing screens2.py check (59 lines "ok", rc 0, at the freeze commit\'s tree)' in sec)
    for d in ("This entry cannot name the commit the queue will run, and the start mark names it.",
              "Every later commit before the start mark changes only experiments/SCREENS2.txt (append-only) and the "
              "tests and mutant lists under experiments/screens/tests/ that pin its entries"):
        assert d in sec, d
    assert re.search(r"[0-9a-f]{8,}\.\.\.", sec) is None             # every hash written out in full


def test_fixed_on_the_whole_tree():
    """FIXED's four tree ids and its two committed manifest copies, recomputed from a whole tree (a clone, an export or
    the worktree). A mutation scratch copy holds only part of data_prep, tokenizer and corpus, so there it skips;
    test_fixed_entry pins the same values as strings and the harness tree from the files."""
    import pytest
    if not os.path.isdir(os.path.join(K.ROOT, "data_prep", "stats")):
        pytest.skip("a partial tree (mutation scratch copy)")
    sec = " ".join(entry_at("FIXED, BATCH 2 PARAMETERS (2026-12-05 ").split())
    for d, tid in TREES.items():
        assert git_tree_id(os.path.join(K.ROOT, d)) == tid and f"{d}{' tree' if d == 'harness' else ''} {tid}" in sec, d
    pv = provenance()
    assert sha_of("data_prep/stats/starter_v0_8k/manifest.json") == pv["shard_manifest_sha256"]
    ev = "data_prep/stats/evalsets_v0/manifest.json"
    assert sha_of(ev) == pv["evalset_manifest_sha256"]
    assert json.load(open(os.path.join(K.ROOT, ev)))["evalset_sha256"] == pv["evalset_sha256"]


ORDER0_CLAUSES = (
    "this file frozen after critique and committed",
    "each screen's flag code committed with its tests watched failing on mutants (CODE below)",
    "one eager smoke per flag (labelled smoke, never read: mem_fit, tok/s, leak self-test, finite falling loss)",
    "S017's switch at until_step run once on CUDA in an eager smoke",
    "the CUDA flag-off parity run (harness/default_parity.py --device cuda, the launch commit's harness against 77ab43f's, "
    "as E3 PART 3 CUDA PARITY)",
    "diag_runner.py and analyze.py extended to batch 2 and tested",
    "no E4 no-signal pause in force (B8)",
    "the FIXED log written",
    "B4 (5)'s SEQUENTIAL RULE in analyze2 and S019's and S020's code (STILL OWED, 2026-10-12)",
    "with round 2's code and Monte Carlo (STILL OWED: the PROSE guard, the pooled check across looks, LOOK-2 ENVIRONMENT)",
    "round 3's (STILL OWED: the pooled check's single complete-pool reading, Monte Carlo bound, df_eff and floor, and its "
    "Monte Carlo; the per-arm check afresh at each look; Tier 0 on seeds 101-105; the ARM REPLAYS; S017's init-isolation "
    "test; the arm names)",
    "S021's REGISTERED CHECKS recorded, its flag code committed with its tests and mutants, its eager smoke and its "
    "ENGINE2 edit logged, and its own-BASE check coded (2026-10-19, entry S021)",
    "then the start mark, recorded under START MARK (2026-10-12)")
STEP4_GATES = ("Max's sight of S021 and the freeze committed", "the FIXED log", "robustness_k5 off plans/CURRENT",
               "harness/ on main with the suites green on an export of the index",
               "boot2/45_screens2.sh installed in boot.d (pc/ owner)", "START MARK (3)'s independent verify, CONFIRMED",
               "then the start mark")


def test_order0_entry():
    """ORDER 0 MET (2026-12-05), START MARK (2): every ORDER 0 clause, quoted from the record's ORDER 0, and every PC
    PLAN step 4 gate, each with a status and its evidence; the entries it cites exist; the freeze and FIXED commits;
    the boot script's hash and size from the file; START MARK (4); the counts against the mutant lists; what it does
    not do."""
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
    from mutants_screens2k import MUTANTS_SCREENS2K
    txt = open(K.SCREENS2, encoding="utf-8").read()
    raw = entry_at("ORDER 0 MET (2026-12-05 ")
    sec = " ".join(raw.split())
    before = " ".join(txt.split("\nORDER 0 MET (2026-12-05 ", 1)[0].split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    fx = re.search(r"FIXED, BATCH 2 PARAMETERS \(2026-12-05 (\d\d:\d\d) EST", txt)[1]
    m = re.match(r"ORDER 0 MET \(2026-12-05 (\d\d:\d\d) EST, Claude; START MARK \(2\)", sec)
    assert m and m[1] >= fx
    order0 = " ".join(txt.split("\n  0 Preconditions: ", 1)[1].split("\n  1 Selection", 1)[0].split())
    step4 = " ".join(txt.split("\n    4 Gates (no GPU): ", 1)[1].split("\n    5 Launch", 1)[0].split())
    body = sec.split("ORDER 0, CLAUSE BY CLAUSE", 1)[1].split("PC PLAN STEP 4, GATE BY GATE", 1)
    items = re.findall(r'\((\d+)\) "([^"]+)": (MET|OWED)', body[0])
    assert [int(i[0]) for i in items] == list(range(1, len(ORDER0_CLAUSES) + 1))
    assert tuple(i[1] for i in items) == ORDER0_CLAUSES and all(c in order0 for c in ORDER0_CLAUSES)
    assert [i[2] for i in items] == ["MET"] * 12 + ["OWED"]
    gates = re.findall(r'"([^"]+)": (MET|OWED)', body[1].split("START MARK (4)", 1)[0])
    assert tuple(g[0] for g in gates) == STEP4_GATES and all(g in step4 for g in STEP4_GATES)
    assert [g[1] for g in gates] == ["MET"] * 5 + ["OWED"] * 2
    for t in ("BATCH 2 CODE AND SMOKES (2026-10-12)", "VERIFY FINDINGS N1", "CHANGES AFTER CRITIQUE (ROUND 4) AND THE PORT",
              "CHANGES AFTER THE PORT REVIEW", "BATCH 2 KIT FIXES", "KIT RESULTS, SETTINGS AND HOURS (2026-12-02)",
              "THE RULE'S MONTE CARLO AND THE STILL OWED LISTS", "CHANGES AFTER CRITIQUE (ROUND 9)",
              "FREEZE (2026-12-05)", "FIXED, BATCH 2 PARAMETERS (2026-12-05)"):
        assert t in sec and t.rstrip(")") in before, t
    assert re.findall(r"FREEZE \(2026-12-05\), ([0-9a-f]{7,40})", sec) == [FREEZE_SHA] * 2
    assert re.findall(r"FIXED, BATCH 2 PARAMETERS \(2026-12-05\), ([0-9a-f]{7,40})", sec) == [FIXED_SHA] * 2
    boot = os.path.join(L.HERE, "boot2", "45_screens2.sh")
    b = open(boot, "rb").read()
    assert f"sha256 {hashlib.sha256(b).hexdigest()}" in sec and f"{len(b):,} bytes, mode 755" in sec
    assert "nothing to resume" in b.decode() and "SCREENS2 never ran here, nothing to resume" in sec
    for p in ("PARENT (00:27)", "PARENT (00:28)", '"2026-10-12 17:32:46 plan finished: robustness_k5.txt"',
              "~/planck/runs/SCREENS2 does not exist"):
        assert p in sec, p
    n2 = len(MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D + MUTANTS_SCREENS2E +
             MUTANTS_SCREENS2F + MUTANTS_SCREENS2G + MUTANTS_SCREENS2H + MUTANTS_SCREENS2I + MUTANTS_SCREENS2J)
    assert f"mutation_screens2.py at 6dff451, {n2} of {n2} killed" in sec and f"{n2} of {n2} killed" in before
    n_k = len([m for m in MUTANTS_SCREENS2K if not m[0].startswith(("k_am_", "k_vf_", "k_sm_"))])   # list K as ORDER 0 MET wrote it
    assert f"tests/mutants_screens2k.py: {n_k} mutants" in sec
    assert f'"{MAX_Q5}"' in sec and f'verbatim: "{MAX_Q5}")' in before
    sm4 = sec.split(" START MARK (4) An E4 no-signal pause would be", 1)[1].split(" RUNS ", 1)[0]
    for d in ("No E4 no-signal pause is in force.", "No unresolved FLAG is in force."):
        assert d in sm4, d
    for d in ("NOT DONE BY THIS ENTRY: START MARK (3)'s independent verify (an agent that did not write this entry) and "
              "the start mark are still owed; no batch 2 run is queued.",):
        assert d in sec, d


# ---------------------------------------------------------------- AMENDMENT BEFORE THE START MARK (2026-12-05)
PRE_AMEND_SHA = "3a342fea6fc18b63221597ce23b3e8db8ba2983f3a1b979253da118757f1dd01"   # SCREENS2.txt at 520d3ea
VERIFIED_SHA = "520d3ea779fccffd5ed9fb98c1d077e8da4df226"   # the commit START MARK (3)'s verify read (FINDINGS 1)
AMEND = "AMENDMENT BEFORE THE START MARK: THE LAUNCH COMMIT AND THE BUNDLE (2026-12-05 "
PRE_MARK_PATHS = ("experiments/SCREENS2.txt", "experiments/screens/tests/")


def test_launch_amendment():
    """AMENDMENT BEFORE THE START MARK (2026-12-05): the file before it is the file at 520d3ea (append-only); the
    verify's verdict, commit and PC read times; finding 1 as it is; L and S; what the queue runs and what the mark
    carries; the superseded FIXED sentence and the corrected ORDER 0 MET sentence, each quoted from its entry; step 5's
    ref; the five launch checks against the launch and queue scripts they read; the answers to the notes; what is owed."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + AMEND)
    assert sep and hashlib.sha256(head.encode()).hexdigest() == PRE_AMEND_SHA
    raw = entry_at(AMEND)
    sec = " ".join(raw.split())
    flat_head = " ".join(head.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    o0 = re.search(r"ORDER 0 MET \(2026-12-05 (\d\d:\d\d) EST", txt)[1]
    m = re.match(re.escape(AMEND) + r"(\d\d:\d\d) EST, Claude; START MARK \(3\)'s finding answered before the start "
                 r"mark; before any batch 2 value: no batch 2 run has been queued or run; the amendment's substance is "
                 r"the parent session's, decided 2026-12-05;", sec)
    assert m and m[1] > o0
    # the verify
    for d in (f"START MARK (3)'s independent verify of {VERIFIED_SHA}",
              "on 2026-12-05 from 01:42:19 to 01:42:27 and from 01:45:40 to 01:45:41 EST): FINDINGS 1.",
              "Every ORDER 0 precondition (1) to (12) MET and (13), the start mark, correctly OWED;",
              "every PC PLAN step 4 gate MET except \"START MARK (3)'s independent verify, CONFIRMED\", NOT CONFIRMED by "
              "finding 1; START MARK (4) MET.", "no planck_screens2.bundle in planck-kit yet."):
        assert sec.count(d) == 1, d
    # finding 1
    for d in ('"The launch commit is unchecked, and the registered bundle step would launch the wrong code."',
              "the commit the start mark names does not exist until after that verify, so no verifier can make that "
              "check.", "the local branch main is 68588f4 (2026-11-03, no plans2/), so the launch refuses;",
              "read as origin's main it is 53c9ff2, whose analyze2.py differs from the freeze tree",
              "~/planck/qcode/53c9ff2cac9f already exists (Track K's clone, with its own planck_root), so "
              "launch_screens2.sh would skip the clone and run batch 2 from it;",
              "would be met by naming 53c9ff2, against LAUNCH CODE.", "The finding holds."):
        assert sec.count(d) == 1, d
    # L and S
    for d in ('L, "the launch commit": the commit the start mark entry names, which is the last commit before the mark '
              "(the commit that adds the VERIFICATION OF ORDER 0 entry).",
              'S, "the mark commit": the commit that adds the start mark entry and its pins; its only parent is L.',
              "A commit cannot name its own hash, so the mark names L, never S.",
              "The bundle's refs/heads/main is S, so the queue's log line \"code commit\" reads S.",
              f"For every executed path S's tree is the freeze commit's ({FREEZE_SHA}): git diff --name-only 674ea62 S "
              "lists only experiments/SCREENS2.txt and files under experiments/screens/tests/.",
              "WHAT THE START MARK ENTRY CARRIES. L's full sha; the output of git diff --name-only 674ea62 L, quoted, "
              "which must list only experiments/SCREENS2.txt and files under experiments/screens/tests/; and the "
              "statement that S adds only the mark entry and its pins."):
        assert sec.count(d) == 1, d
    assert FREEZE_SHA.startswith("674ea62") and sec.count(FREEZE_SHA) == 1
    # the superseded FIXED sentence and the corrected ORDER 0 MET sentence, each as its entry has it
    old_fixed = ("START MARK (3)'s verifier checks that the diff from the freeze commit to the commit the start mark "
                 "names touches only those paths")
    assert " ".join(entry_at("FIXED, BATCH 2 PARAMETERS (2026-12-05 ").split()).count(old_fixed) == 1
    assert sec.count(f'SUPERSEDED. FIXED\'s LAUNCH CODE sentence "{old_fixed}" asked for a check no verifier could '
                     "make before the mark existed.") == 1
    assert sec.count("In its place: the independent re-check confirms the diff from the freeze commit to this "
                     "amendment's own commit; the mark quotes the diff to L; the parent session checks S against L at "
                     "launch (LAUNCH CHECKS) and records the outcome in a dated entry after the launch.") == 1
    old_o0 = "the commit the start mark names must be the one the bundle carries"
    assert " ".join(entry_at("ORDER 0 MET (2026-12-05 ").split()).count(old_o0) == 1
    assert sec.count(f'Its sentence "{old_o0}" is corrected by this entry to: the bundle carries S, whose only parent '
                     "is the commit the mark names.") == 1
    # step 5's ref, as PC PLAN and launch_screens2.sh write it
    step5 = "git bundle create planck-kit/planck_screens2.bundle main"
    launch = open(os.path.join(L.HERE, "launch_screens2.sh"), encoding="utf-8").read()
    queue = open(os.path.join(L.HERE, "queue_screens2.sh"), encoding="utf-8").read()
    assert f"5 Launch: {step5};" in flat_head and step5 in launch
    for d in (f'"main" in "{step5}" is a ref named main that points at S.',
              "The working repository's own local branch named main is not used",
              "The bundle is made from a scratch bare repository whose refs/heads/main is S, after origin's main has "
              "been fast-forwarded to S by a push (S descends from 53c9ff2)."):
        assert sec.count(d) == 1, d
    # the five launch checks, in order, against the scripts they read
    lc = sec.split("LAUNCH CHECKS, each made by the parent session before the mark file ", 1)[1]
    mark = re.search(r"^wait_mark SCREENS2 (.+)$", open(os.path.join(L.HERE, "plans2", "screens2_select.txt"),
                                                         encoding="utf-8").read(), re.M)[1]
    assert lc.startswith(f"marks/{mark.replace(' ', '_')} is written on the PC, and recorded with their outputs in a "
                         "dated entry after the launch (that entry is appended to main after S and is not part of what "
                         "the queue runs):")
    checks = re.findall(r"\((i|ii|iii|iv|v)\) (.+?)(?= \((?:ii|iii|iv|v)\) |$)", lc.split(" If any of ", 1)[0])
    assert [c[0] for c in checks] == ["i", "ii", "iii", "iv", "v"]
    c = dict(checks)
    assert c["i"] == "the push moved origin's main from 53c9ff2 to S as a fast-forward;"
    assert c["ii"] == "git bundle list-heads on the shipped bundle shows refs/heads/main equal to S;"
    assert c["iii"] == "S's only parent is L;"
    assert c["iv"] == ("the two name-only diffs above, 674ea62 to L and 674ea62 to S, each listing only "
                       "experiments/SCREENS2.txt and files under experiments/screens/tests/;")
    assert c["v"].startswith("on the PC, no directory ~/planck/qcode/<first 12 hex of S> exists before the launch "
                             "(launch_screens2.sh reuses an existing clone, as the verifier found for 53c9ff2's)")
    assert 'git bundle list-heads "$B" refs/heads/main' in launch and "Q=$HOME/planck/qcode/${REF:0:12}" in launch
    assert '[ -d "$Q/.git" ] || git clone -q "$B" "$Q"' in launch
    cur = launched_plan()
    assert 'echo "code $REF in qcode/${REF:0:12}, plan $PLAN"' in launch
    assert (f'launch_screens2.log reads "code <S> in qcode/<first 12 hex of S>, plan {cur}" and the queue log\'s '
            '"queue start" line names "code commit <S>".') in c["v"]
    assert 'REF=$(git -C "$CODE" rev-parse HEAD' in queue and "queue start: exp $EXP, plan" in queue
    assert queue.count("code commit $REF\"") == 1
    assert lc.count("If any of (i) to (v) fails, the mark file is not written and a dated entry says why.") == 1
    # the answers to the notes, and the notice's time
    for d in ("Note 1. FREEZE's \"this step's FOR MAX summary\" is the FOR MAX summary of KIT RESULTS, SETTINGS AND "
              "HOURS (2026-12-02), as the parent session kept and revised it through round 9 outside the repository.",
              "Note 2. FREEZE (d) also rests on the SEQUENTIAL RULE in analyze2, which OPEN (d) names; it is met "
              "(ORDER 0 (9), ITEM BY ITEM).",
              "Note 3. ORDER 0 MET's harness gate said the suites ran \"on an export of this commit's index\"; they "
              "ran in a scratch clone of af07abc with the five changed files copied in (its RUNS block)",
              "Note 4. Max's sentence of 2026-12-04 is quoted by the parent session's account, like the notice;",
              "Also corrected: the notice FREEZE gives as \"about 00:45 EST\" was sent at about 00:33 EST by the parent "
              "session's account, before FREEZE's commit (00:47).",
              "Note 5. boot2/45_screens2.sh is installed on the PC from the draft, byte-equal (sha256 "
              f"{hashlib.sha256(open(os.path.join(L.HERE, 'boot2', '45_screens2.sh'), 'rb').read()).hexdigest()}); "
              "it is not added under pc/wsl/boot.d before the start,",
              "Notes 6 and 7 (one duplicated mutant name in batch 1's lists; the whole harness mutation_check not "
              "rerun since c5d422d, every anchor valid): older than this step, disclosed, nothing changed."):
        assert sec.count(d) == 1, d
    fz = " ".join(entry_at("FREEZE (2026-12-05 ").split())
    assert "this step's FOR MAX summary" in fz and "(about 00:45 EST, by the parent session's account)" in fz
    assert "scratch clone of af07abc with this commit's five changed files copied in" in " ".join(
        entry_at("ORDER 0 MET (2026-12-05 ").split())
    assert sec.count("STILL OWED: the independent re-check of this amendment") == 1
    assert sec.count("the VERIFICATION OF ORDER 0 entry; the start mark. No batch 2 run is queued.") == 1


def test_launch_amendment_diff_in_git():
    """Where the tree is a git checkout holding the freeze commit (a clone, the worktree): the freeze commit is an
    ancestor of HEAD (so 53c9ff2, its merge's parent, is one too) and of S, the mark commit (LAUNCH RECORD), and S of
    HEAD; every path that differs from 674ea62 at S is this file or under experiments/screens/tests/ (the amendment's
    own commit, then L and S), and this file is among them. After S (SELECTION RESULT (2026-12-06)), committed or
    not, a path may also be a batch 2 config or a plans2/*.txt plan, each only ADDED, or plans2/CURRENT2, only
    MODIFIED: no executed file of S changes. By OTHER TRACKS' PATHS ON MAIN (2026-12-10) a row after S may also be
    one whose every path is another track's listed path (other_track_ok), and by REGISTRY LINES OF BATCH 2
    (2026-12-12) a MODIFIED row of models/registry.jsonl or models/MODELS.md (registry_row_ok). Skips in an export or
    a mutation scratch copy."""
    import subprocess
    import pytest
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*a):
        return subprocess.run(["git", "-C", K.ROOT, *a], capture_output=True, text=True, env=env)
    top = git("rev-parse", "--show-toplevel")
    if top.returncode or os.path.realpath(top.stdout.strip()) != os.path.realpath(K.ROOT) or \
            git("cat-file", "-e", FREEZE_SHA + "^{commit}").returncode:
        pytest.skip("no repository with the freeze commit at this tree")
    assert git("merge-base", "--is-ancestor", FREEZE_SHA, "HEAD").returncode == 0
    s = mark_commit()
    assert git("merge-base", "--is-ancestor", FREEZE_SHA, s).returncode == 0
    assert git("merge-base", "--is-ancestor", s, "HEAD").returncode == 0
    r = git("diff", "--name-only", FREEZE_SHA, s)
    assert r.returncode == 0
    paths = r.stdout.split()
    assert "experiments/SCREENS2.txt" in paths
    bad = [p for p in paths if not (p == PRE_MARK_PATHS[0] or p.startswith(PRE_MARK_PATHS[1]))]
    assert bad == [], bad
    for args in (("diff", "--name-status", s, "HEAD"), ("diff", "--name-status", s)):
        r = git(*args)
        assert r.returncode == 0
        rows = [ln.split("\t") for ln in r.stdout.splitlines()]
        bad = [x for x in rows if not after_mark_ok(*x)]
        assert bad == [], (args, bad)


# ---------------------------------------------------------------- VERIFICATION OF ORDER 0 (START MARK (3)) (2026-12-05)
PRE_VERIFY_SHA = "35268f03c6710c4efbe921a2fbcdcd3ad24aec2df1e7f13b90de1da6238fc0a3"   # SCREENS2.txt at 5fafd62
AMENDED_SHA = "5fafd621e5752e3b66c72878b25a42299c80f35f"   # the amendment's commit, verifier 2's (CONFIRMED)
VERIFY = "VERIFICATION OF ORDER 0 (START MARK (3)) (2026-12-05 "


def test_verification_entry():
    """VERIFICATION OF ORDER 0 (START MARK (3)) (2026-12-05): the file before it is the file at 5fafd62 (append-only);
    both verifiers' commits, verdicts and PC read times; precondition by precondition; the FIXED values against the
    FIXED log; the counts; every mutant it names exists in a list; finding 1 closed by the amendment; each note's
    disposition; CONFIRMED."""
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
    from mutants_screens2k import MUTANTS_SCREENS2K
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + VERIFY)
    assert sep and hashlib.sha256(head.encode()).hexdigest() == PRE_VERIFY_SHA
    raw = entry_at(VERIFY)
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    am = re.search(re.escape(AMEND) + r"(\d\d:\d\d) EST", txt)[1]
    m = re.match(re.escape(VERIFY) + r"(\d\d:\d\d) EST, Claude; recorded from the reports of two independent "
                 r"verifiers, neither the recorder of FREEZE, FIXED or ORDER 0 MET nor the parent session; before any "
                 r"batch 2 value: no batch 2 run has been queued or run;", sec)
    assert m and m[1] > am
    # who and on which commits
    for d in (f"at {VERIFIED_SHA} (ORDER 0 MET's commit)",
              "on 2026-12-05 between 01:42:19 and 01:42:27 and between 01:45:40 and 01:45:41 EST: FINDINGS 1.",
              f"amendment, at {AMENDED_SHA} (AMENDMENT BEFORE THE START MARK, 2026-12-05)",
              "on 2026-12-05 from 02:54:52 to 02:55:00 EST: CONFIRMED, NOTES 4."):
        assert sec.count(d) == 1, d
    assert AMEND.split(" (")[0] in head and f"independent verify of {VERIFIED_SHA}" in " ".join(head.split())
    # precondition by precondition
    v1 = sec.split("VERIFIER 1, PRECONDITION BY PRECONDITION", 1)[1].split("VERIFIER 1, FIXED RECOMPUTED", 1)[0]
    items = re.findall(r" \((\d+)\) [^:]+: (MET|correctly OWED)", v1)
    assert [int(i[0]) for i in items] == list(range(1, 14))
    assert [i[1] for i in items] == ["MET"] * 12 + ["correctly OWED"]
    gates = re.findall(r"(sight and freeze|FIXED log|robustness_k5 off plans/CURRENT|harness on main, suites green|"
                       r"boot2 installed) (MET)", v1)
    assert [g[0] for g in gates] == ["sight and freeze", "FIXED log", "robustness_k5 off plans/CURRENT",
                                     "harness on main, suites green", "boot2 installed"]
    assert v1.count("START MARK (3)'s verify NOT CONFIRMED, by finding 1.") == 1 and "START MARK (4): MET" in v1
    assert f"FREEZE at {FREEZE_SHA[:7]} (00:47:42)" in v1 and f"sight and freeze MET ({FREEZE_SHA[:7]})" in v1
    assert f"FIXED log MET ({FIXED_SHA[:7]})" in v1
    # the FIXED values against the FIXED log
    fixed = " ".join(entry_at("FIXED, BATCH 2 PARAMETERS (2026-12-05 ").split())
    fx = sec.split("VERIFIER 1, FIXED RECOMPUTED.", 1)[1].split("VERIFIER 1, PC STATE", 1)[0]
    for k, v in TREES.items():
        assert f"{k} {v}" in fx and v in fixed, k
    dg = re.search(r"by its own glob ([0-9a-f]{64}), 14 prereg.yaml files", fx)[1]
    assert f"their digest {dg}, by this recipe" in fixed
    assert "7630 x 32768 = 250,019,840 slots" in fx and L.STEPS * L.SLOTS == 250_019_840 and L.STEPS == 7630
    assert "screens2.py check 59 ok, rc 0" in fx
    # counts
    for d in ("01:40 to 01:48, 210 passed, 4 skipped", "02:02, 23 passed", "01:49, 19 passed",
              "batch 1's anchors 1,074 mutants, 0 bad, batch 2's 399 + seq 22, 0 bad", "22 of 22 killed",
              "harness mutants 4 of 4 as expected", "1,275 passed, 168 skipped", "1,295 passed, 148 skipped",
              "test_screens2_kit3.py 20 passed, 1 skipped (the git test)", "(1,074; 445 + seq 22)",
              "12 amendment mutants, 12 of 12 killed", "every FLAG line of the record, 38,"):
        assert sec.count(d) == 1, d
    # every screens mutant it names exists in a list; the harness ones in harness/mutants*.py
    names = {x[0] for x in MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D +
             MUTANTS_SCREENS2E + MUTANTS_SCREENS2F + MUTANTS_SCREENS2G + MUTANTS_SCREENS2H + MUTANTS_SCREENS2I +
             MUTANTS_SCREENS2J + MUTANTS_SCREENS2K}
    import glob
    hsrc = "".join(open(p, encoding="utf-8").read() for p in glob.glob(os.path.join(K.ROOT, "harness", "mutants*.py")))
    for n in ("a_extends_always", "l_s019_acd_alone", "k3_engine2_s020_v8", "g_guard_raised", "z_pool_interim",
              "rs_closed_pool_reopened", "q_no_fingerprint", "fp_gate_any_fingerprint", "r5_n5_arm_replay_skipped",
              "a_s021_runs", "z_own_base_ignored", "l_setting_first_off"):
        assert n in names and len(re.findall(rf"(?<!\w){n}(?!\w)", sec)) == 1, n
    for n in ("d_reads_next", "post_before_norm", "v_reads_next", "path_rope_still_applied"):
        assert f'mut("{n}"' in hsrc and len(re.findall(rf"(?<!\w){n}(?!\w)", sec)) == 1, n
    # finding 1 and how it closed
    for d in ("answered by the AMENDMENT BEFORE THE START MARK (5fafd62): L, the launch commit, is the commit that "
              "adds this entry; S, the mark commit, adds the start mark and its pins with L its only parent; the "
              "bundle's refs/heads/main is S;", "Verifier 2 then repeated the check of that item and CONFIRMED it."):
        assert sec.count(d) == 1, d
    # the notes
    nb = sec.split("NOTES, EACH WITH ITS DISPOSITION", 1)[1].split("CHECKED BY THIS STEP", 1)[0]
    assert re.findall(r"Verifier 2, note (\d)", nb) == ["1", "2", "3", "4"]
    for d in ("Verifier 1, notes 1 to 7: answered by the AMENDMENT BEFORE THE START MARK",
              "106-110): not a finding.", "C4's flag-off equivalence holds trivially, since S changes no executed file.",
              "notice was sent at 00:31:34 EST (05:31:34Z), not \"about 00:33\"; it still preceded FREEZE's commit "
              "(00:47:42).", "closed by this entry, which quotes verifier 1's counts and runs above.",
              "check (iii) requires S's only parent to be L, so a split would stop the launch.",
              "No note reopens a precondition."):
        assert nb.count(d) == 1, d
    assert "about 00:33 EST by the parent session's account" in " ".join(entry_at(AMEND).split())
    # verdict
    assert sec.count("VERDICT: CONFIRMED. Every ORDER 0 precondition (1) to (12) MET; every PC PLAN step 4 gate MET, "
                     "START MARK (3)'s verify included; START MARK (4) MET; (13), the start mark, follows, naming the "
                     "commit that adds this entry (L).") == 1
    assert "NOT CONFIRMED" not in sec.split("VERDICT:", 1)[1]


# ---------------------------------------------------------------- BATCH 2 START MARK (2026-12-05)
PRE_MARK_SHA = "62342d8d19e2c410218699d45edb047e293e37236e7f1740d59ea2a4cf8e93a1"   # SCREENS2.txt at L
MARK = "BATCH 2 START MARK (2026-12-05, "
LAUNCH_SHA = "cf7cf541ac561322abebdde8e9ac022fdfd2052b"   # L, the commit that adds VERIFICATION OF ORDER 0


def test_start_mark():
    """BATCH 2 START MARK (2026-12-05), START MARK (2026-10-12)'s mark: the file before it is the file at L
    (append-only); no clock time in the entry; Max's Q5 answer on one line, as START MARK has it; L's full sha and its
    quoted name-only diff from the freeze commit, every path the record or a test; the five entries it names, each with
    its time and commit as the record has them; START MARK (1) to (4), each HOLDS with its pointer; the mark commit S;
    the launch checks; what the mark permits, against the plan; the retraction rule."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + MARK)
    assert sep and hashlib.sha256(head.encode()).hexdigest() == PRE_MARK_SHA
    raw = entry_at(MARK)
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    assert re.search(r"\b\d\d:\d\d\b", raw.split("\n  ", 1)[0]) is None          # the header carries no clock time
    assert sec.startswith(MARK + "recorded by Claude under START MARK (2026-10-12), on Max's Q5 answer; the commit "
                          "that adds this entry carries the time; nothing is pushed, bundled or launched by this "
                          "entry, and no batch 2 run has been queued or run)")
    # Max's answer, on one line, equal to START MARK's
    assert f'\n    "{MAX_Q5}". START MARK lets Claude record this mark itself' in raw
    assert f'verbatim: "{MAX_Q5}")' in head and sec.count(MAX_Q5) == 1
    # L and its diff
    vt = re.search(re.escape(VERIFY) + r"(\d\d:\d\d) EST", head)[1]
    m = re.search(r"L = ([0-9a-f]{40}), the commit that adds VERIFICATION OF ORDER 0 \(START MARK \(3\)\) \(2026-12-05 "
                  r"(\d\d:\d\d) EST\)\. git diff --name-only 674ea62 L, its whole output:", sec)
    assert m and m[1] == LAUNCH_SHA and m[2] == vt and sec.count(m[1]) == 1
    listed = re.findall(r"^      (\S+)$", raw.split("its whole output:\n", 1)[1].split("\n    Every path", 1)[0], re.M)
    assert listed and listed == sorted(listed) and listed[0] == PRE_MARK_PATHS[0]
    assert all(p == PRE_MARK_PATHS[0] or p.startswith(PRE_MARK_PATHS[1]) for p in listed), listed
    assert len(listed) == len(raw.split("its whole output:\n", 1)[1].split("\n    Every path", 1)[0].splitlines())
    # the entries it names, with their times and commits
    times = {t: re.search(re.escape(t) + r" \(2026-12-05 (\d\d:\d\d) EST", head)[1]
             for t in ("FREEZE", "FIXED, BATCH 2 PARAMETERS", "ORDER 0 MET", AMEND.split(" (")[0])}
    for t, sha in (("FREEZE", FREEZE_SHA), ("FIXED, BATCH 2 PARAMETERS", FIXED_SHA), ("ORDER 0 MET", VERIFIED_SHA),
                   (AMEND.split(" (")[0], AMENDED_SHA)):
        assert sec.count(f"{t} (2026-12-05 {times[t]} EST), {sha};") == 1, t
    assert sec.count(f"VERIFICATION OF ORDER 0 (START MARK (3)) (2026-12-05 {vt} EST), L.") == 1
    # START MARK (1) to (4)
    four = sec.split("START MARK (1) TO (4), EACH WITH ITS POINTER", 1)[1].split(" THE MARK COMMIT.", 1)[0]
    heads = ("(1) frozen, OPEN (a) to (d) closed, committed,", "(2) every ORDER 0 precondition met and logged",
             "(3) an independent agent's check against the committed tree and the PC,",
             "(4) no E4 no-signal pause and no unresolved FLAG in force:")
    pos = [four.find(" " + h) for h in heads]
    assert -1 not in pos and pos == sorted(pos) and four.count(": HOLDS.") == 4
    for i, p in enumerate(pos):
        item = four[p:pos[i + 1] if i < 3 else len(four)]
        assert item.count(": HOLDS.") == 1 and "OWED" not in item and "NOT" not in item, heads[i]
    assert "VERDICT: CONFIRMED." in " ".join(entry_at(VERIFY).split())
    for d in ("FREEZE, 674ea62; CHANGES AFTER CRITIQUE (ROUND 9), 6dff451, CLEAN with \"OPEN (c): CLOSED\";",
              "ORDER 0 MET, 520d3ea: (1) to (12) MET, each with its evidence; (13) is this entry.",
              "VERIFICATION OF ORDER 0 (START MARK (3)), L: CONFIRMED;",
              "the amendment (5fafd62) answered it, and the repeated check CONFIRMED it.",
              "ORDER 0 MET's START MARK (4) block;", "no later entry raises a FLAG."):
        assert four.count(d) == 1, d
    assert "\"OPEN (c): CLOSED\"" in head and "ORDER 0 MET's START MARK (4) block;" in sec
    # the mark commit and the launch checks
    for d in ("The commit that adds this entry (S) has L as its only parent and adds only this entry and its pins "
              "(test_screens2_kit3.py's test_start_mark; mutants_screens2k.py k_sm_*).",
              "The bundle's refs/heads/main is S, so the queue runs S, whose executed tree is L's and the freeze "
              "commit's.", "say \"the launch commit\", L and S are the same executed tree.",
              "If any of them fails, no mark file is written and a dated entry says why."):
        assert sec.count(d) == 1, d
    plan = open(os.path.join(L.HERE, "plans2", "screens2_select.txt"), encoding="utf-8").read().splitlines()
    plan = [x for x in plan if x.strip() and not x.startswith("#")]
    wm = re.match(r"^wait_mark SCREENS2 (.+)$", plan[0])[1]
    assert sec.count(f"launch checks (i) to (v) before it writes marks/{wm.replace(' ', '_')} on the PC, and records "
                     "them with their outputs in a dated entry after the launch.") == 1
    assert "LAUNCH CHECKS, each made by the parent session before the mark file" in " ".join(entry_at(AMEND).split())
    # what the mark permits
    cur = launched_plan()
    ntrain = sum(1 for x in plan if x.startswith("train "))
    assert plan[-1] == "mark SCREENS2 SELECTION DONE" and ntrain == len(plan) - 2
    assert sec.count(f"The queue's ORDER 1, selection at seed 1: plans2/CURRENT2 {cur}, whose first line waits for "
                     f"{wm}, then its {ntrain} train lines (every arm's g-check in the registry's order, S009 to "
                     f"S021) and the {plan[-1]}. Nothing else: ORDER 2's seed sets follow their own rules.") == 1
    assert sec.endswith("A mark recorded in error is never edited or deleted: a dated entry retracts it and the queue "
                        "stops after the run in progress (START MARK (2026-10-12)).")


def test_start_mark_in_git():
    """Where the tree is a git checkout holding L: the file at L is the file before the mark (so the sha the mark
    names is the commit it describes), L is HEAD or HEAD's only parent, and git diff --name-only 674ea62 L is exactly
    the list the mark quotes. Skips in an export or a mutation scratch copy."""
    import subprocess
    import pytest
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*a):
        return subprocess.run(["git", "-C", K.ROOT, *a], capture_output=True, text=True, env=env)
    raw = entry_at(MARK)
    lsha = re.search(r"L = ([0-9a-f]{40}),", " ".join(raw.split()))[1]
    top = git("rev-parse", "--show-toplevel")
    if top.returncode or os.path.realpath(top.stdout.strip()) != os.path.realpath(K.ROOT) or \
            git("cat-file", "-e", lsha + "^{commit}").returncode:
        pytest.skip("no repository with L at this tree")
    at_l = subprocess.run(["git", "-C", K.ROOT, "show", f"{lsha}:experiments/SCREENS2.txt"], capture_output=True,
                          env=env).stdout
    assert hashlib.sha256(at_l).hexdigest() == PRE_MARK_SHA
    s = mark_commit()
    assert git("rev-list", "--parents", "-n1", s).stdout.split() == [s, lsha]          # S's only parent is L
    assert git("merge-base", "--is-ancestor", s, "HEAD").returncode == 0
    listed = re.findall(r"^      (\S+)$", raw.split("its whole output:\n", 1)[1].split("\n    Every path", 1)[0], re.M)
    assert git("diff", "--name-only", FREEZE_SHA, lsha).stdout.split() == listed


# ---------------------------------------------------------------- LAUNCH RECORD (2026-12-05) and SELECTION RESULT (2026-12-06)
PRE_LAUNCH_SHA = "21026ce2624a2f7d9704b4f62af47a67505068a7776f6297cf37af04e0818161"   # SCREENS2.txt at S
LAUNCH = "LAUNCH RECORD (2026-12-05 "
PRE_SEL_SHA = "0e32499b0f95205a5fd97838718e66151233eae0bbf94b53581d9d17935944bf"      # SCREENS2.txt at 7c6b06a
SEL = "SELECTION RESULT (2026-12-06 "
POST_MARK_CONFIG = re.compile(r"^experiments/(screens/configs2|S0(09|1\d|2[01])_[a-z0-9_]+/configs)/[^/]+\.yaml$")


EXT1 = "EXTENSION 1 RESULT (2026-12-06 "
LOOK1 = "LOOK 1 RESULT (2026-12-10 "
LOOK2_REC = "experiments/screens/look2_extends.json"


def plans_of(title: str) -> list[str]:
    """The plans2 plans one dated entry adds, by name, or [] before that entry."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    if "\n" + title not in txt:
        return []
    return re.findall(r"^  PLAN experiments/screens/plans2/(\w+)\.txt \(written by", entry_at(title), re.M)


def later_plans() -> list[str]:
    """The plans2 plans the entries after SELECTION RESULT add, in order (EXTENSION 1 RESULT: screens2_seeds; LOOK 1
    RESULT: screens2_look2)."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    if "\n" + EXT1 not in txt:
        return []
    return re.findall(r"^  PLAN experiments/screens/plans2/(\w+)\.txt \(written by", entry_at(EXT1), re.M) + \
        plans_of(LOOK1)


def look2_rec_listed() -> bool:
    """LOOK 1 RESULT names the extension record it adds (screens2_reg.LOOK2_FILE) with its sha256."""
    return "\n" + LOOK1 in open(K.SCREENS2, encoding="utf-8").read() and \
        "THE EXTENSION RECORD. " + LOOK2_REC + " (screens2_reg.LOOK2_FILE" in " ".join(entry_at(LOOK1).split())


def mark_commit() -> str:
    """S, the mark commit, as the LAUNCH RECORD writes it out in full."""
    return re.search(r"THE MARK COMMIT\. S = ([0-9a-f]{40}), committed", " ".join(entry_at(LAUNCH).split()))[1]


def launched_plan() -> str:
    """The plan the queue launched at S: SELECTION RESULT quotes the queue's start line with the plan's name and its
    sha256's first 16 hex, which must be plans2/<plan>.txt's, and S in full."""
    sec = " ".join(entry_at(SEL).split())
    m = re.search(r'"2026-12-05 03:40:01 queue start: exp SCREENS2, plan (\w+)\.txt \(sha256 ([0-9a-f]{16})\), code '
                  r'commit ([0-9a-f]{40})" \(S\);', sec)
    assert m and m[3] == mark_commit()
    path = os.path.join(L.HERE, "plans2", m[1] + ".txt")
    assert hashlib.sha256(open(path, "rb").read()).hexdigest()[:16] == m[2]
    return m[1]


def post_mark_ok(status: str, path: str, *rest) -> bool:
    """A path that may differ from S after the mark: the record, a test, an ADDED batch 2 config or plans2 plan, the
    MODIFIED plans2/CURRENT2."""
    if rest:
        return False
    if path == PRE_MARK_PATHS[0] or path.startswith(PRE_MARK_PATHS[1]):
        return True
    if status == "A" and path == LOOK2_REC:
        return look2_rec_listed()
    if status == "A":
        return bool(POST_MARK_CONFIG.match(path)) or re.fullmatch(r"experiments/screens/plans2/\w+\.txt", path) is not None
    return status == "M" and path == "experiments/screens/plans2/CURRENT2"


OTHER_TRACK_PREFIXES = ("experiments/K/", "rc12/", "oodh/", "prereg/")     # OTHER TRACKS' PATHS ON MAIN (2026-12-10)
OTHER_TRACK_FILES = ("README.md", "LOCK_COMMIT", "docs/EXPERIMENTS.md", "research/NOVELTY_2026-10.md")


def other_track_ok(status: str, path: str, *rest) -> bool:
    """OTHER TRACKS' PATHS ON MAIN (2026-12-10): a row of other tracks' paths after the mark, every path of it (a
    rename row has two) one of the listed files or under one of the listed directory prefixes."""
    paths = (path,) + rest
    return all(p in OTHER_TRACK_FILES or any(p.startswith(q) for q in OTHER_TRACK_PREFIXES) for p in paths)


REG2E = "REGISTRY LINES OF BATCH 2 (2026-12-12 "                          # its THE PATHS lets two models/ paths in
REGISTRY_FILES = ("models/registry.jsonl", "models/MODELS.md")


def registry_listed() -> bool:
    """REGISTRY LINES OF BATCH 2 (2026-12-12) is in the file and its THE PATHS names exactly REGISTRY_FILES."""
    if "\n" + REG2E not in open(K.SCREENS2, encoding="utf-8").read():
        return False
    m = re.search(r"THE PATHS\. This entry lets two paths off the batch 2 pin reach main: (\S+) \([^)]*\) and (\S+) \(",
                  " ".join(entry_at(REG2E).split()))
    return bool(m) and (m[1], m[2]) == REGISTRY_FILES


def registry_row_ok(status: str, path: str, *rest) -> bool:
    """REGISTRY LINES OF BATCH 2 (2026-12-12), THE PIN: a MODIFIED row of one of the two paths its THE PATHS names,
    once that entry is in the file; no other row under models/ (an A, D, R or C row of either, any other path)."""
    return not rest and status == "M" and path in REGISTRY_FILES and registry_listed()


def after_mark_ok(*row) -> bool:
    """A row of "git diff --name-status S HEAD" (or of the worktree against S) the pin allows: post_mark_ok's rule, or
    a row of other tracks' listed paths, or (REGISTRY LINES OF BATCH 2, 2026-12-12) a MODIFIED row of one of the two
    registry paths (registry_row_ok)."""
    if registry_row_ok(*row):
        return True
    return post_mark_ok(*row) or other_track_ok(*row)


def test_launch_record():
    """LAUNCH RECORD (2026-12-05), owed with the next recorded entry: the file before it is the file at S
    (append-only); S in full, its commit time and the push; the five launch checks (i) to (v) in order, each with its
    outcome, and "All five passed."; the bundle; the times in order, and the queue's own lines as SELECTION RESULT
    quotes them from the PC's log (the start, the seen mark, the first run); no value read, no rule changed."""
    import s2select2_record as REC
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + LAUNCH)
    assert sep and hashlib.sha256(head.encode()).hexdigest() == PRE_LAUNCH_SHA
    raw = entry_at(LAUNCH)
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    assert sec.startswith(LAUNCH + "03:42 EST, Claude, the parent session; after the launch, as AMENDMENT BEFORE THE "
                          "START MARK asks; this entry is appended to main after the mark commit, so it is no part of "
                          "what the queue runs)")
    s = mark_commit()
    assert sec.count(s) == 1 and f"qcode/{s[:12]}, plan screens2_select" in sec
    assert f"S = {s}, committed 2026-12-05 03:39:03 EST by applying the patch" in sec
    assert "(test_screens2_kit3.py on the patched tree: 24 passed)" in sec
    checks = re.findall(r" \((i|ii|iii|iv|v)\) ", sec.split("THE LAUNCH CHECKS", 1)[1].split("All five passed.", 1)[0])
    assert checks == ["i", "ii", "iii", "iv", "v"] and sec.count("All five passed.") == 1
    for d in ('the push of S to origin\'s main was accepted as the fast-forward "53c9ff2..538e598" at 03:39:23 EST;',
              "A first attempt at 03:39:12 failed on a shell quoting error in the parent's own command before it "
              "reached the remote; nothing changed.",
              "Its sha256 is fa38413e6a3098a7868089070110907b5e7609001ae8c435a9139e9c7088752a (41,496,318 bytes), "
              "equal on both machines.",
              "(iii) git rev-list --parents -n1 S printed S and L and nothing else: L is S's only parent.",
              "from L to S it printed the record, mutants_screens2k.py and test_screens2_kit3.py.",
              "At 03:39:45 EST, before the launch:", "The launch was made at 03:39:57.",
              "Written on the PC at 03:40:13 EST, after the five checks and after the mark entry's commit and push.",
              "No value of any batch 2 run has been read.",
              "NOT DONE BY THIS ENTRY: no reading and no result. Its own pin test is owed with the next recorded "
              "entry."):
        assert sec.count(d) == 1, d
    assert s.startswith("538e598")
    # the times, in order, and the queue's own lines (SELECTION RESULT's quotes of the PC's log)
    q = re.search(r'the queue log read "2026-12-05 (\d\d:\d\d:\d\d) queue start: exp SCREENS2, plan '
                  r'screens2_select\.txt \(sha256 ([0-9a-f]{16})\), code commit" and S in full;', sec)
    seen = re.search(r"had seen the mark at (\d\d:\d\d:\d\d) and started ORDER 1's first run, (\S+), at "
                     r"(\d\d:\d\d:\d\d)\.", sec)
    assert q and seen and q[2] == hashlib.sha256(open(os.path.join(L.HERE, "plans2", "screens2_select.txt"),
                                                      "rb").read()).hexdigest()[:16]
    assert "2026-12-05 " + q[1] == REC.QSTART and "2026-12-05 " + seen[1] == REC.QSEEN
    assert (seen[2], "2026-12-05 " + seen[3]) == (REC.RUNS[0][0], REC.RUNS[0][3])
    order = ["03:39:03", "03:39:12", "03:39:23", "03:39:45", "03:39:57", q[1], "03:40:13", seen[1], seen[3], "03:41:23"]
    assert order == sorted(order) and all(t in sec for t in order)
    assert launched_plan() == "screens2_select" and f'"{REC.QSTART} queue start' in " ".join(entry_at(SEL).split())
    assert sec.count("NO RULE CHANGES.") == 1 and "nothing in this entry changes a rule." in sec


def test_launch_record_in_git():
    """Where the tree is a git checkout holding S: its commit time is the LAUNCH RECORD's, its only parent is L (the
    mark's), and the file at S is the file before the LAUNCH RECORD. Skips in an export or a mutation scratch copy."""
    import subprocess
    import pytest
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*a):
        return subprocess.run(["git", "-C", K.ROOT, *a], capture_output=True, text=True, env=env)
    s = mark_commit()
    top = git("rev-parse", "--show-toplevel")
    if top.returncode or os.path.realpath(top.stdout.strip()) != os.path.realpath(K.ROOT) or \
            git("cat-file", "-e", s + "^{commit}").returncode:
        pytest.skip("no repository with S at this tree")
    assert git("show", "-s", "--format=%ci", s).stdout.strip() == "2026-12-05 03:39:03 -0500"
    assert git("rev-list", "--parents", "-n1", s).stdout.split() == [s, LAUNCH_SHA]
    at_s = subprocess.run(["git", "-C", K.ROOT, "show", f"{s}:experiments/SCREENS2.txt"], capture_output=True,
                          env=env).stdout
    assert hashlib.sha256(at_s).hexdigest() == PRE_LAUNCH_SHA


def test_selection_result(tmp_path):
    """SELECTION RESULT (2026-12-06): the file before it is the file at 7c6b06a (append-only); the queue's lines and
    the copies' counts; the hours table, totals and lock waits recomputed from the recorded queue times
    (s2select2_record.py) in the plan's order; the readings table and every pick through analyze2.picks on a fixture
    tree that holds only the two C3 readings per run; the guard, the tie rule, the decided and edge lists; the
    extension configs (each the edge g-check's config but for name, out_dir and LRs at g x LR5, check2 clean, its
    sha256 in the entry); the plan line by line and its sha256; CURRENT2; no seed plan while a pick is undecided;
    the expected hours; every figure with 3 or more decimals is one of these; no verdict word."""
    import analyze2
    import s2select2_lib as SL
    import s2select2_record as REC
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + SEL)
    assert sep and hashlib.sha256(head.encode()).hexdigest() == PRE_SEL_SHA
    raw = entry_at(SEL)
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    m = re.match(re.escape(SEL) + r"(\d\d:\d\d) EST, Claude; ORDER 1's reading for B3's picks, recorded before any seed "
                 r"of batch 2; Mac CPU, no GPU, no model;", sec)
    assert m and REC.QEND[11:16] <= m[1] < "12:00"
    assert sec.count("Selection runs at seed 1: read for C3 picks only, never as verdicts (B3 as C3, E3 change 3).") == 1
    # the queue and the copies
    s = mark_commit()
    sel = open(os.path.join(L.HERE, "plans2", "screens2_select.txt"), encoding="utf-8").read().splitlines()
    names = [x.split()[1] for x in sel if x.startswith("train ")]
    assert [r[0] for r in REC.RUNS] == names and len(names) == 54 == len(REC.VALUES) == len(REC.TPS)
    assert sel[-1] == "mark SCREENS2 SELECTION DONE" and sel[1] == "wait_mark SCREENS2 SCREENS2 PRECONDITIONS OK"
    for d in (f'"{REC.QSTART} queue start: exp SCREENS2, plan screens2_select.txt (sha256 5085bb660c2f094e), code '
              f'commit {s}" (S);', f'"seen SCREENS2: SCREENS2 PRECONDITIONS OK" at {REC.QSEEN[11:]};',
              f"the first run, {names[0]}, trained from {REC.RUNS[0][3][11:]};",
              f'"{REC.QEND} MARK SCREENS2 SELECTION DONE" and "{REC.QEND} plan finished: screens2_select.txt", '
              f"{(SL.ts(REC.QEND) - SL.ts(REC.QSTART)).total_seconds() / 3600:.3f} h of wall clock",
              f"The log's {3 + 7 * len(names) + 2} lines are the start, the wait, the seen line, for each of the "
              f"{len(names)} runs", "653 files, no checkpoint.", "653 OK", "The code list's 767 sha256s equal the files "
              f"of the mark commit S ({s})", f"status.jsonl: {len(names)} lines, one per run, each \"done and scored\".",
              "marks/SCREENS2_PRECONDITIONS_OK and marks/SCREENS2_SELECTION_DONE are on the PC",
              "e9f4fe8f1954336679b4b7479ac00955508256ef53b668af31ee43067af90d31",
              "log.jsonl 763 records, the last at step 7,630", "bpb.jsonl 39 lines", "diag.jsonl 50 IND readings",
              "(7,344 and 7,497)"):
        assert sec.count(d) == 1, d
    t = [SL.ts(x) for r in REC.RUNS for x in r[1:]]
    assert t == sorted(t) and SL.ts(REC.QSEEN) <= t[0] and t[-1] <= SL.ts(REC.QEND)
    # hours and lock waits
    hs = SL.hours()
    for ln in SL.hours_lines():
        assert ln in raw.splitlines(), ln
    lock, trn = sum(h[0] for h in hs.values()), sum(h[1] for h in hs.values())
    assert f"Total {lock:.3f} GPU hours held for the 54 g-checks ({trn:.3f} h training, {lock - trn:.3f} h scoring" in sec
    by: dict = {}
    for n, h in hs.items():
        by[n.split("_")[0].upper()] = by.get(n.split("_")[0].upper(), 0.0) + h[0]
    assert "By screen (lock h): " + ", ".join(f"{k} {v:.3f}" for k, v in by.items()) + "." in sec
    s21 = [hs[f"s021_path_g{g}_s1"][0] for g in ("0.5", "1", "2")]
    assert f"S021 path held the lock {min(s21):.3f} to {max(s21):.3f} h a run against FREEZE's planning figure of " \
           "about 2.408 h." in sec and "about 2.408 h per run" in " ".join(entry_at("FREEZE (2026-12-05 ").split())
    waits = {n: h[3] for n, h in hs.items()}
    one = [n for n, w in waits.items() if w == 1]
    assert set(waits.values()) == {0, 1} and f"(0 s for {len(names) - len(one)} runs, 1 s for {one[0]} and {one[1]})" \
        in sec and len(one) == 2
    # the picks, from the readings alone
    pk = analyze2.picks(SL.fixture(str(tmp_path)))
    assert list(pk) == [f"{a}.{b}" for a, b in SL.arms()] and len(pk) == 18
    for ln in SL.readings_lines(pk):
        assert ln in raw.splitlines(), ln
    assert all(r["ready"] and not r["guard_moved"] and r["extensions_used"] == 0 and r["pick"] == r["argmin"]
               for r in pk.values())
    lab = lambda k: k.replace(".", " ")                                          # noqa: E731
    dec = [lab(k) for k, r in pk.items() if r["decided"]]
    high = [lab(k) for k, r in pk.items() if not r["decided"] and r["at_edge"] == "high"]
    low = [lab(k) for k, r in pk.items() if not r["decided"] and r["at_edge"] == "low"]
    assert all(pk[k.replace(" ", ".")]["pick"] == 1.0 for k in dec) and len(dec) + len(high) + len(low) == 18
    assert f"each at g 1: {', '.join(dec)} ({len(dec)} arms)." in sec
    assert f"the high edge g 2, extend_with [4.0]: {', '.join(high)} ({len(high)} arms);" in sec
    assert f"the low edge g 0.5, extend_with [0.25]: {', '.join(low)} ({len(low)} arm)." in sec
    guard = [(s_, a, SL.prose_over(s_, a, pk[f"{s_}.{a}"]["pick"])) for s_, a in SL.arms()]
    assert all(g < 1.0 for *_, g in guard)
    assert "in %: " + "; ".join(f"{s_} {a} {g:.3f}" for s_, a, g in guard) + ". A pick at 0.000 is also" in sec
    c4 = {k: {g: round(REC.VALUES[SL.run(*k.split("."), g)][0], 4) for g in (0.5, 1, 2)} for k in pk}
    assert all(list(c4[k].values()).count(c4[k][pk[k]["argmin"]]) == 1 for k in pk)          # no tie at the argmin
    for k, lo_, hi_ in (("S010.relu2", 2, 1), ("S021.path", 2, 1)):
        assert round(c4[k][hi_] - c4[k][lo_], 4) == 0.0001 and pk[k]["argmin"] == 2.0
        assert f"{lab(k)} g {lo_} {c4[k][lo_]:.4f} against g {hi_} {c4[k][hi_]:.4f}" in sec
    # the extension configs and the plan
    ext = SL.extension_runs(pk)
    assert len(ext) == len(high) + len(low) == 10
    plan_p = os.path.join(L.HERE, "plans2", SL.EXT_PLAN + ".txt")
    plan = open(plan_p, encoding="utf-8").read().splitlines()
    assert plan[0] == ("# SCREENS2 ORDER 1: B3 extensions at seed 1 (edge picks, SELECTION RESULT); the seed sets wait "
                       "for every pick (screens2.py). train = screens check, preflight, train, score")
    assert plan[1:] == [f"wait_mark SCREENS2 {sel[-1][5:]}"] + [f"train {r}" for r in ext] + [f"mark {SL.EXT_MARK}"]
    assert f"sha256 {hashlib.sha256(open(plan_p, 'rb').read()).hexdigest()}, its {len(plan)} lines:" in sec
    body = raw.split("lines:\n", 1)[1].split("\n    Its wait line", 1)[0].splitlines()
    assert [x.strip() for x in body] == [plan[0][:plan[0].index(" (screens2.py)")], "(screens2.py). train = screens "
                                         "check, preflight, train, score   [one line in the file]"] + plan[1:]
    cur = [x.strip() for x in open(os.path.join(L.HERE, "plans2", "CURRENT2"), encoding="utf-8")
           if x.strip() and not x.startswith("#")]
    com = " ".join(x[2:].strip() for x in open(os.path.join(L.HERE, "plans2", "CURRENT2"), encoding="utf-8")
                   if x.startswith("#"))
    later = later_plans()                              # the plans the entries after this one add, by name
    assert cur == [later[-1] if later else SL.EXT_PLAN] and f"waits for {sel[-1][5:].replace(' ', '_')} and stops " \
        f"at {SL.EXT_MARK.replace(' ', '_')}" in com
    assert sorted(os.listdir(os.path.join(L.HERE, "plans2"))) == sorted(
        ["CURRENT2", SL.EXT_PLAN + ".txt", "screens2_select.txt"] + [x + ".txt" for x in later])  # no seed plan here
    listed = listed_by(SEL)
    assert len(listed) == 10 and not set(listed) & set(listed_by(EXT1))
    for r in ext:
        (k,) = [k for k in pk if pk[k]["extend_with"] and SL.run(*k.split("."), pk[k]["extend_with"][0]) == r]
        sid, a = k.split(".")
        (p,) = L2.find2(r)
        rel = os.path.relpath(p, K.ROOT)
        assert rel in listed and f"{rel} sha256 {hashlib.sha256(open(p, 'rb').read()).hexdigest()}" in sec
        assert L2.check2(p, P) == []
        edge = L.flat(L.resolve(L2.find2(SL.run(sid, a, pk[k]["pick"]))[0]))
        mine = L.flat(L.resolve(p))
        g = pk[k]["extend_with"][0]
        assert g == (pk[k]["pick"] * 2 if pk[k]["at_edge"] == "high" else pk[k]["pick"] / 2)
        assert L.diff(mine, edge) == {"name", "out_dir", *L.LRK} and mine["seed"] == 1
        assert all(abs(mine[x] - v) < 1e-12 for x, v in L.lrs(*P["lr5"], g).items())
        assert open(p).readline() == f"# SCREENS2 {sid} arm {a}, g {L.num(g)} x LR5, seed 1 (screens2.py)\n"
    assert "screens2.py check: 10 ok on the plan's runs; 69 ok over every batch 2 config (the 59 of FIXED and these " \
           "10), rc 0." in sec and len(L2.all_configs2()) == 69 + len(listed_by(EXT1)) + len(listed_by(LOOK1))
    assert "New files: 11 (the 10 configs and the plan); changed: plans2/CURRENT2" in sec
    # the expected hours
    eh = SL.ext_hours(pk)
    assert list(eh) == ext
    assert ", ".join(f"{r} {v:.3f}" for r, v in eh.items()) + f". About {sum(eh.values()):.2f} h of lock time in all " \
        f"({eh['s021_path_g4_s1']:.2f} h of it S021's)." in sec
    # every figure with 3 or more decimals is one of the above
    ok = {f"{x:.3f}" for h in hs.values() for x in h[:2]} | {f"{lock:.3f}", f"{trn:.3f}", f"{lock - trn:.3f}"}
    ok |= {f"{v:.3f}" for v in by.values()} | {f"{g:.3f}" for *_, g in guard} | {f"{v:.3f}" for v in eh.values()}
    ok |= {f"{(SL.ts(REC.QEND) - SL.ts(REC.QSTART)).total_seconds() / 3600:.3f}", "2.408", "0.012", "0.00075"}
    ok |= {L.num(pk[k]["extend_with"][0] / 2) for k in pk if pk[k]["at_edge"] == "low"}        # a second extension
    ok |= {f"{v:.5f}" for c in REC.VALUES.values() for v in c} | {f"{v:.4f}" for c in c4.values() for v in c.values()}
    nums = set(re.findall(r"(?<![\w.])\d+\.\d{3,}(?![\w.])", sec))
    assert nums <= ok, sorted(nums - ok)
    # what it does not do
    for w in ("NOMINATE", "REJECT", "BETTER", "WORSE", "INCONCLUSIVE", "GUARD-FAIL"):
        assert w not in sec, w
    for d in ("NOT DONE BY THIS ENTRY: no verdict and no comparison of any arm with BASE (no base2 run exists yet) or "
              "of one screen with another;", "the next launch is the parent session's, after an independent check of "
              "this entry.", "so no seed set is written: screens2.py seeds needs every arm's pick (\"seeds: every arm "
              "needs its pick first\") and was not run.", 'C3: "one more factor-2 point beyond an edge pick, at most 2 '
              '(E2\'s extension rule)"; B3: "at most 2 extensions".', "None is C3's pick, its 1% PROSE guard or its "
              "tie rule, so no reading or pick above depends on them."):
        assert sec.count(d) == 1, d
    import screens2
    assert 'sys.exit(f"seeds: every arm needs its pick first' in open(screens2.__file__, encoding="utf-8").read()


# ---------------------------------------------------------------- EXTENSION 1 RESULT (2026-12-06)
PRE_EXT1_SHA = "3f54f431e16efaef59e1ca326efc47690accc58055a8606d89368363e2b6c7f5"     # SCREENS2.txt at 0483e13
EXT1_N = "0483e135336895e3a833b261eb12a32d955655d2"                                   # SELECTION RESULT's commit


def test_extension1_result(tmp_path):
    """EXTENSION 1 RESULT (2026-12-06): the file before it is the file at 0483e13 (append-only); the launch facts of
    the parent's checks; the queue's lines, the copies' counts and the marks; the hours table beside SELECTION
    RESULT's expected hours, recomputed from the recorded queue times (s2ext1_record.py); every pick through
    analyze2.picks on a fixture of the 64 runs' two C3 readings, and again by C3's text; the 8 decided arms as
    SELECTION RESULT read them; the guard, the tie rule, the decided lists; the seeds plan line by line as
    screens2.seeds2 must write it from the picks, with the extension's mark as its wait; its 150 configs by name, each
    listed here and each by its rule; CURRENT2 and the plans2 files; the expected hours; every figure with 3 or more
    decimals is one of these; no verdict word."""
    import statistics
    import analyze2
    import s2ext1_lib as XL
    import s2ext1_record as REC2
    import s2select2_lib as SL
    import s2select2_record as REC1
    import screens2
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + EXT1)
    assert sep and hashlib.sha256(head.encode()).hexdigest() == PRE_EXT1_SHA
    raw = entry_at(EXT1)
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    m = re.match(re.escape(EXT1) + r"(\d\d:\d\d) EST, Claude; ORDER 1's B3 extension runs read for the picks, "
                 r"recorded before any seed of batch 2; Mac CPU, no GPU, no model;", sec)
    assert m and REC2.MARK[11:16] <= m[1] <= "23:59"
    assert sec.count("Extension runs at seed 1: read for C3 picks only, never as verdicts (B3 as C3, E3 change 3).") == 1
    # the launch, as the parent's checks file gives it
    plan_e_p = os.path.join(L.HERE, "plans2", SL.EXT_PLAN + ".txt")
    plan_e = open(plan_e_p, encoding="utf-8").read().splitlines()
    n = re.search(r"N = ([0-9a-f]{40}), the SELECTION RESULT commit; S = the mark commit\):", sec)
    assert n and n[1] == EXT1_N and sec.count(EXT1_N) == 2
    assert REC2.START == (f"2026-12-06 09:04:35 queue start: exp SCREENS2, plan {SL.EXT_PLAN}.txt (sha256 "
                          f"{hashlib.sha256(open(plan_e_p, 'rb').read()).hexdigest()[:16]}), code commit {EXT1_N}")
    for d in ("Origin's main read 7c6b06a before it; the push of N to origin's main was a fast-forward at 09:04:06 EST, "
              "and origin's main read N after it.", "git bundle list-heads printed N and refs/heads/main on the Mac "
              "and again on the PC after the copy; its sha256 e2631df4eaac413a2566dc414badf926d9bf676adcc2e77edf05d3709"
              "2564825, equal on both machines.", "(iii) S is an ancestor of N. git diff --name-status S N printed 19 "
              "paths: ADDED the 10 extension configs, plans2/screens2_ext1.txt, mutants_screens2l.py, s2select2_lib.py "
              "and s2select2_record.py; MODIFIED the record, plans2/CURRENT2, mutants_screens2k.py, "
              "mutation_screens2.py and test_screens2_kit3.py; nothing else. No .py or .sh under experiments/screens "
              "outside tests/ changed since S.", f"ids at N: {TREES['harness']}, {TREES['data_prep']}, "
              f"{TREES['tokenizer']}, {TREES['corpus']} (FIXED's). CURRENT2 at N: {SL.EXT_PLAN}.",
              "no qcode clone named by N's first 12 hex digits;", "the marks SCREENS2_PRECONDITIONS_OK and "
              "SCREENS2_SELECTION_DONE and no other;", f'the queue log\'s last line "{REC1.QEND} plan finished: '
              'screens2_select.txt";', "no stop file and no queue process; the GPU at 1,951 MiB and 6 %.",
              f'the launch log read "code N in qcode/{EXT1_N[:12]}, plan {SL.EXT_PLAN}" with N written out in full; '
              "the clone's HEAD was N;", f"the first train line came at {REC2.RUNS[0][3][11:]}, and at 09:04:59 that "
              "run was training (step 130)."):
        assert sec.count(d) == 1, d
    order = ["09:04:01", "09:04:06", "09:04:22", "09:04:32", "09:04:33", REC2.START[11:19], REC2.RUNS[0][3][11:],
             "09:04:59", "09:05:00"]
    assert order == sorted(order) and all(t in sec for t in order) and REC2.RUNS[0][3][11:] == "09:04:39"
    # the queue, the copies, the marks
    names = [x.split()[1] for x in plan_e if x.startswith("train ")]
    assert [r[0] for r in REC2.RUNS] == names and len(names) == 10 == len(REC2.VALUES) == len(REC2.TPS)
    assert plan_e[1] == "wait_mark SCREENS2 " + REC2.SEEN.split(" seen SCREENS2: ", 1)[1]
    assert plan_e[-1] == "mark " + REC2.MARK.split(" MARK ", 1)[1] and REC2.MARK[:19] == REC2.FINISH[:19]
    assert REC2.FINISH[19:] == f" plan finished: {SL.EXT_PLAN}.txt" and REC2.SEEN[:19] == REC2.START[:19]
    t = [SL.ts(x) for r in REC2.RUNS for x in r[1:]]
    assert t == sorted(t) and SL.ts(REC2.SEEN[:19]) <= t[0] and t[-1] <= SL.ts(REC2.MARK[:19])
    assert SL.ts(REC1.QEND) <= SL.ts(REC2.START[:19])
    old_q, new_q = 3 + 7 * len(REC1.RUNS) + 2, 2 + 7 * len(names) + 2
    assert (old_q, new_q, len(REC1.RUNS)) == (383, 74, 54)
    wall = (SL.ts(REC2.MARK[:19]) - SL.ts(REC2.START[:19])).total_seconds() / 3600
    for d in (f'QUEUE. "{REC2.START}" (N); "seen SCREENS2: SCREENS2 SELECTION DONE" at {REC2.SEEN[11:19]}; the first '
              f"run, {names[0]}, trained from {REC2.RUNS[0][3][11:]}; \"{REC2.MARK}\" and \"{REC2.FINISH}\", "
              f"{wall:.3f} h of wall clock from the queue start.", f"The log's {new_q} new lines ({old_q + 1} to "
              f"{old_q + new_q}) are the start, the seen line, for each of the {len(names)} runs in the plan's order",
              "(0 s for all 10), so no run waited for the lock.", f"queue_screens2.txt ({old_q + new_q} lines), "
              f"status.jsonl ({len(REC1.RUNS) + len(names)} lines)", f"status.jsonl: {len(names)} new lines "
              f"({len(REC1.RUNS) + 1} to {len(REC1.RUNS) + len(names)}), one per run in the plan's order, each "
              '"done and scored".', "775 files, no checkpoint.", "775 OK", "28572d178b9a3349466345078f494c558982e3727"
              "b4cc610fabb40c5792cad83, the PC's.", "Against SELECTION RESULT's copy (653 files): none missing; 651 "
              "byte-equal;", f"(their first {old_q} and {len(REC1.RUNS)} lines are the earlier copies byte for byte); "
              "122 new (the 10 runs' 120, the new code list, the new mark).", "098dd8b796f573d0a8df3dcfc3bb4e8c0088f78e"
              "32f7ad1dd5d5b74fc6d451a0", "6123080e1a4439976ee51d8270ba0d7dce62ae9afeaaec527b7dcfe22d686669",
              "The new code list's 781 sha256s equal the files of N", "marks/SCREENS2_PRECONDITIONS_OK, "
              "marks/SCREENS2_SELECTION_DONE and marks/SCREENS2_EXTENSION_1_DONE are on the PC",
              "log.jsonl 763 records, the last at step 7,630", "bpb.jsonl 39 lines", "diag.jsonl 50 IND readings",
              "(7,344 and 7,497)", "The same checks on the 54 earlier copies passed again. Every item was clean, so "
              "the picks below were computed."):
        assert sec.count(d) == 1, d
    assert 653 - 2 == 651 and 653 + 122 == 775 and 122 == 12 * len(names) + 2
    assert "653 files, no checkpoint." in " ".join(entry_at(SEL).split())
    # hours, against SELECTION RESULT's expected hours
    pk1 = analyze2.picks(SL.fixture(str(tmp_path / "sel")))
    eh = SL.ext_hours(pk1)
    assert list(eh) == names == SL.extension_runs(pk1)
    for ln in XL.hours_lines(eh):
        assert ln in raw.splitlines(), ln
    hs = XL.hours()
    assert all(h[3] == 0 for h in hs.values())
    lock, trn = sum(h[0] for h in hs.values()), sum(h[1] for h in hs.values())
    assert (f"Total {lock:.3f} GPU hours held for the 10 extension runs ({trn:.3f} h training, {lock - trn:.3f} h "
            f"scoring and gaps) against {sum(eh.values()):.2f} h expected.") in sec
    slow = [x for x in names if hs[x][0] - eh[x] > 0.03]
    med = {x: statistics.median(REC1.TPS[x.rsplit("_g", 1)[0] + f"_g{g}_s1"] for g in ("0.5", "1", "2")) for x in slow}
    pct = [100 * (1 - hs[x][2] / med[x]) for x in slow]
    assert (f"{len(slow)} runs held the lock {min(hs[x][0] - eh[x] for x in slow):.3f} to "
            f"{max(hs[x][0] - eh[x] for x in slow):.3f} h longer than expected ({', '.join(slow)}): their tok/s were "
            f"{min(pct):.0f}% to {max(pct):.0f}% below the median of their arms' g-checks") in sec
    assert (f"The other {10 - len(slow)} were within {max(abs(hs[x][0] - eh[x]) for x in names if x not in slow):.3f}"
            " h. A run past its estimate is reported, never a reason to cut (ORDER).") in sec and len(slow) == 5
    # the picks, from the readings alone
    root = XL.fixture(str(tmp_path / "all"))
    for x, v in XL.VALUES.items():                                               # the fixture holds the readings
        got = {r["set"]: r["bpb"] for r in map(json.loads, open(os.path.join(root, x, "bpb.jsonl")))}
        assert (got["CHAT"], got["PROSE"]) == v and len(os.listdir(os.path.join(root, x))) == 1, x
    assert sorted(os.listdir(root)) == sorted(XL.VALUES) and len(XL.VALUES) == 64
    pk = analyze2.picks(root)
    assert list(pk) == list(pk1) == [f"{a}.{b}" for a, b in SL.arms()] and len(pk) == 18
    picks = analyze2.decided(pk)
    lab = lambda k: k.replace(".", " ")                                          # noqa: E731
    for k, r in pk.items():
        if pk1[k]["decided"]:
            assert r == pk1[k] and r["pick"] == 1.0, k                           # SELECTION RESULT's 8, unchanged
        else:
            assert r["axis"] == sorted(pk1[k]["axis"] + pk1[k]["extend_with"]) and r["extensions_used"] == 1, k
            assert r["pick"] == r["argmin"] == pk1[k]["pick"] and r["at_edge"] is None and r["extend_with"] == [], k
            assert r["decided"] and not r["guard_moved"] and r["ready"], k
    for ln in XL.readings_lines(pk):
        assert ln in raw.splitlines(), ln
    ex = [k for k in pk if not pk1[k]["decided"]]
    cmp_ = []
    for k in ex:
        s_, a = k.split(".")
        c, x, p = XL.chat4(s_, a), pk1[k]["extend_with"][0], pk[k]["pick"]
        assert c[x] > c[p]
        cmp_.append(f"{lab(k)} g {L.num(x)} {c[x]:.4f} against g {L.num(p)} {c[p]:.4f}")
    assert ("no longer an edge of the longer axis: " + "; ".join(cmp_) + ". analyze2: at_edge None, extend_with [], "
            "extensions_used 1, decided True, for all 10.") in sec and len(ex) == 10
    dec8 = [lab(k) for k in pk if pk1[k]["decided"]]
    assert ("THE 8 ARMS DECIDED BY SELECTION RESULT are unchanged: " + ", ".join(dec8) + " read the same 24 "
            "readings") in sec and all(REC1.VALUES[SL.run(*k.split(), g)] == XL.VALUES[SL.run(*k.split(), g)]
                                       for k in dec8 for g in (0.5, 1, 2))
    guard = [(s_, a, XL.prose_over(s_, a, picks[f"{s_}.{a}"])) for s_, a in SL.arms()]
    assert all(g < 1.0 for *_, g in guard)
    assert all(abs(g - SL.prose_over(s_, a, picks[f"{s_}.{a}"])) < 1e-12 for s_, a, g in guard)
    assert ("best, in %: " + "; ".join(f"{s_} {a} {g:.3f}" for s_, a, g in guard) + ". No extension point is its "
            "axis's PROSE best") in sec
    c4 = {k: XL.chat4(*k.split(".")) for k in pk}
    assert all(list(c4[k].values()).count(c4[k][pk[k]["argmin"]]) == 1 for k in pk)          # no tie at the argmin
    gaps = sorted((round(min(v for g, v in c4[k].items() if g != pk[k]["argmin"]) - c4[k][pk[k]["argmin"]], 4), k)
                  for k in pk)
    assert [k for d_, k in gaps if d_ == 0.0001] == ["S010.relu2", "S021.path"] and gaps[2][0] > 0.0001
    assert ("The closest are still one unit apart: S010 relu2 g 2 1.1456 against g 1 1.1457, and S021 path g 2 "
            "1.1318 against g 1 1.1319.") in sec
    by = {g: [lab(k) for k in pk if picks[k] == g] for g in (2.0, 0.5, 1.0)}
    assert (f"g 2, extensions_used 1: {', '.join(by[2.0])} ({len(by[2.0])} arms); g 0.5, extensions_used 1: "
            f"{', '.join(by[0.5])} ({len(by[0.5])} arm); g 1, extensions_used 0: {', '.join(by[1.0])} "
            f"({len(by[1.0])} arms). No pick is again at an edge, so no arm takes its second extension") in sec
    assert ('"an arm whose pick is again at the edge (g 4; S012 top g 0.25) gets its second and last extension"'
            in sec) and "gets its second and last extension (g 8; g 0.125)" in " ".join(entry_at(SEL).split())
    for k in pk:                                                                 # C3's text, once more
        s_, a = k.split(".")
        xs, vals = XL.axis(s_, a), {g: XL.VALUES[SL.run(s_, a, g)] for g in XL.axis(s_, a)}
        arg = min(xs, key=lambda g: (round(vals[g][0], 4), g))
        assert vals[arg][1] / min(v[1] for v in vals.values()) - 1 <= 0.01 and arg not in (xs[0], xs[-1])
        assert arg == picks[k] and len(xs) == 3 + pk[k]["extensions_used"]
    # the seeds plan
    pick_args = " ".join(f"{k}={L.num(v)}" for k, v in picks.items())
    assert f'Run here: screens2.py seeds --wait "SCREENS2 EXTENSION 1 DONE" --pick {pick_args}.' in sec
    assert 'print(seeds2(picks, p, a.wait or "SCREENS2 SELECTION DONE"))' in open(screens2.__file__,
                                                                                   encoding="utf-8").read()
    plan_p = os.path.join(L.HERE, "plans2", XL.SEEDS_PLAN + ".txt")
    plan = open(plan_p, encoding="utf-8").read().splitlines()
    runs = XL.seeds_runs(picks)
    assert plan == ["# SCREENS2 seed sets, seed-major (ORDER 2) (screens2.py). train = screens check, preflight, train, "
                    "score", f"wait_mark SCREENS2 {plan_e[-1][5:]}"] + [f"train {r}" for r in runs] + \
        [f"mark {XL.SEEDS_MARK}"]
    assert plan[1] == "wait_mark SCREENS2 SCREENS2 EXTENSION 1 DONE" and len(set(runs)) == len(runs) == 155
    ind = [r for r in runs if "_g1_" in r and picks[next(k for k in picks if r.startswith(SL.run(*k.split("."), 1)
                                                                                         [:-len("g1_s1")]))] != 1.0]
    bases = [r for r in runs if r.startswith("base2")]
    assert (len(bases), len(runs) - len(bases) - len(ind), len(ind)) == (15, 90, 50)
    assert sorted({r.rsplit("_s", 1)[0] for r in bases}) == ["base2", "base2m8", "base2v8"]
    assert (f"sha256 {hashlib.sha256(open(plan_p, 'rb').read()).hexdigest()}, {len(plan)} lines: the header, the wait "
            f"line, {len(runs)} train lines and the mark.") in sec
    assert ("By kind: 15 BASE runs (5 each of base2, base2m8 and base2v8), 90 arm runs at the picks and 50 IND-only "
            "runs. Its first 12 and last 3 lines:") in sec
    body = raw.split("Its first 12 and last 3 lines:\n", 1)[1].split("\n  Its wait line", 1)[0].splitlines()
    assert [x.strip() for x in body] == plan[:12] + ["..."] + plan[-3:] and all(x[:7] == "      " + x[6] for x in body)
    assert "Both marks are on the PC (07:24:05 and 14:57:22)" in sec and REC2.MARK[11:19] == "14:57:22"
    assert REC1.QEND[11:] == "07:24:05"
    cur = [x.strip() for x in open(os.path.join(L.HERE, "plans2", "CURRENT2"), encoding="utf-8")
           if x.strip() and not x.startswith("#")]
    com = " ".join(x[2:].strip() for x in open(os.path.join(L.HERE, "plans2", "CURRENT2"), encoding="utf-8")
                   if x.startswith("#"))
    assert later_plans() == [XL.SEEDS_PLAN] + plans_of(LOOK1) and cur == later_plans()[-1:]
    assert (f"{XL.SEEDS_PLAN} (ORDER 2's seed sets, seed-major, 101 to 105, SCREENS2.txt EXTENSION 1 RESULT") in com
    assert f"waits for {plan[1].split(' ', 2)[2].replace(' ', '_')} and stops at {XL.SEEDS_MARK.replace(' ', '_')}" in com
    assert sorted(os.listdir(os.path.join(L.HERE, "plans2"))) == sorted(["CURRENT2", SL.EXT_PLAN + ".txt",
                                                                           XL.SEEDS_PLAN + ".txt", "screens2_select.txt"]
                                                                          + [x + ".txt" for x in plans_of(LOOK1)])
    # the configs: each plan run has one config; FIXED's base2_s10x, the rest new and listed here, each by its rule
    listed = listed_by(EXT1)
    rel = {r: os.path.relpath(L2.find2(r)[0], K.ROOT) for r in runs if len(L2.find2(r)) == 1}
    assert len(rel) == len(runs)
    assert listed == sorted(v for r, v in rel.items() if not re.fullmatch(r"base2_s10[1-5]", r)) and len(listed) == 150
    assert sorted(v for r, v in rel.items() if re.fullmatch(r"base2_s10[1-5]", r)) == [p for p in configs59()
                                                                                        if "base2_s" in p]
    for r in runs:
        path = os.path.join(K.ROOT, rel[r])
        assert L2.check2(path, P) == [], r
        mine = L.flat(L.resolve(path))
        seed = int(r.rsplit("_s", 1)[1])
        assert mine["seed"] == seed and mine["name"] == r
        if r.startswith("base2_s"):
            continue
        if r.startswith("base2"):
            st = r[len("base2"):].split("_")[0]
            assert L.diff(mine, L.flat(L.resolve(L2.find2(f"base2_s{seed}")[0]))) == {"name", "out_dir",
                                                                                     *L2.SETTINGS[st]}, r
            assert open(path).readline() == (f"# SCREENS2 BASE own, setting {st} (B1: batch 1's BASE key for key), "
                                             f"LR5, seed {seed} (screens2.py)\n")
            continue
        g1 = r.rsplit("_s", 1)[0] + "_s1"
        assert L.diff(mine, L.flat(L.resolve(L2.find2(g1)[0]))) == {"name", "out_dir", "seed"}, r
        sid, a, g = r.split("_")[0].upper(), r.split("_")[1], r.rsplit("_g", 1)[1].split("_")[0]
        note = ": g 1 IND-only run (B6 matched LR)" if r in ind else ": screen seed at the g pick"
        assert open(path).readline() == f"# SCREENS2 {sid} arm {a}, g {g} x LR5, seed {seed}{note} (screens2.py)\n"
        assert (r in ind) == (g == "1" and picks[f"{sid}.{a}"] != 1.0) and (r in ind or float(g) == picks[f"{sid}.{a}"])
    digest = hashlib.sha256("".join(hashlib.sha256(open(os.path.join(K.ROOT, p), "rb").read()).hexdigest()
                                    for p in listed).encode("ascii")).hexdigest()
    assert f"by FIXED's recipe (sha256s in path order, joined, sha256): {digest}." in sec
    n_then = len(L2.all_configs2()) - len(listed_by(LOOK1))      # the configs the tree held at this entry
    assert (f"screens2.py check: {len(runs)} ok on the plan's runs; {n_then} ok over every batch 2 "
            f"config (FIXED's 59, SELECTION RESULT's 10 and these {len(listed)}), rc 0.") in sec
    assert n_then == 59 + 10 + 150 == 219
    assert (f"New files: {len(listed) + 1} (these configs and the plan); changed: plans2/CURRENT2, besides this record "
            "and its tests.") in sec
    # the expected hours
    for d in ("base2 (v16)       251,838", "base2v8 (v8)      270,703", "base2m8_s101     m8   190,729"):
        assert txt.count(d) == 1, d
    assert (XL.BASE_TPS["base2"], XL.BASE_TPS["base2v8"], XL.BASE_TPS["base2m8"]) == (251_838, 270_703, 190_729)
    # the correction before the push: overhead() averages over the measured runs less S021's, 60, not 63
    ah, ovr = XL.all_hours(), XL.overhead_runs()
    s21r = sorted(n for n in ah if n.split("_")[0] == "s021")
    assert len(ah) == 64 and s21r == [SL.run("S021", "path", g) for g in (0.5, 1.0, 2.0, 4.0)]
    assert sorted(ovr) == sorted(set(ah) - set(s21r)) and len(ovr) == len(set(ovr)) == 60
    assert XL.overhead() == statistics.mean(ah[n][0] - ah[n][1] for n in ah if n not in s21r)
    doc = " ".join(XL.overhead.__doc__.split())
    assert f"of the {len(ovr)} measured runs other than S021's (overhead_runs())." in doc
    sh = XL.seed_hours(picks)
    assert list(sh) == runs
    tot, bas, inh = sum(sh.values()), sum(sh[r] for r in bases), sum(sh[r] for r in ind)
    s21 = sum(v for r, v in sh.items() if r.startswith("s021_"))
    assert (f"than S021's, {XL.overhead():.3f} h): about {tot:.2f} h of lock time, {tot / 5:.2f} h per seed set "
            f"({bas:.2f} h of BASE runs, {tot - bas - inh:.2f} h of arm runs at the picks, {inh:.2f} h of IND-only "
            f"runs; {s21:.2f} h of it S021's).") in sec
    # the correction block, CORRECTION BEFORE THE PUSH
    assert "base2m8 190,729, plus the mean lock time beyond training of the 63 measured runs other than S021's, " in sec
    corr = raw.split("\n  CORRECTION BEFORE THE PUSH (", 1)[1]
    assert raw.count("\n  CORRECTION BEFORE THE PUSH (") == 1 and "\n  " not in corr.replace("\n    ", "")
    cm = re.match(r"2026-12-06 (\d\d:\d\d) EST, Claude\)\. ", corr)
    assert cm and m[1] < "16:33" < cm[1] <= "23:59"
    corr = " ".join(corr.split())
    for d in ('HOURS EXPECTED above says "the mean lock time beyond training of the 63 measured runs other than '
              'S021\'s". The count 63 is false; the independent check of c30c5ba2e5b7eac0ed5b94b76f2ded7924bbe2ae '
              'found it and this step recounted it from the recorded queue times:',
              f"the mean is over {len(ovr)} runs, the {len(ah)} measured runs (SELECTION RESULT's {len(REC1.RUNS)} "
              f"g-checks and the {len(REC2.RUNS)} extension runs) less S021 path's {len(s21r)} (g 0.5, 1, 2 and 4). "
              f"The mean, {XL.overhead():.3f} h, and every total above were computed over those {len(ovr)} and stand.",
              'The file is append-only (FREEZE: "this file is append-only"), so that line stays as written and is '
              "corrected here, though c30c5ba was not pushed. No pick, plan, config or CURRENT2 changed.",
              f"The docstring of overhead() in tests/s2ext1_lib.py now says {len(ovr)}, overhead_runs() names the "
              f"{len(ovr)},"):
        assert corr.count(d) == 1, d
    assert "(this file is append-only)" in txt.split("\n" + EXT1, 1)[0]
    # every figure with 3 or more decimals is one of the above
    ok = {f"{x:.3f}" for h in hs.values() for x in h[:2]} | {f"{v:.3f}" for v in eh.values()}
    ok |= {f"{lock:.3f}", f"{trn:.3f}", f"{lock - trn:.3f}", f"{wall:.3f}", f"{XL.overhead():.3f}"}
    ok |= {f"{min(hs[x][0] - eh[x] for x in slow):.3f}", f"{max(hs[x][0] - eh[x] for x in slow):.3f}"}
    ok |= {f"{max(abs(hs[x][0] - eh[x]) for x in names if x not in slow):.3f}"} | {f"{g:.3f}" for *_, g in guard}
    ok |= {f"{v:.5f}" for c in XL.VALUES.values() for v in c} | {f"{v:.4f}" for c in c4.values() for v in c.values()}
    nums = set(re.findall(r"(?<![\w.])\d+\.\d{3,}(?![\w.])", sec))
    assert nums <= ok, sorted(nums - ok)
    # what it does not do
    for w in ("NOMINATE", "REJECT", "BETTER", "WORSE", "INCONCLUSIVE", "GUARD-FAIL"):
        assert w not in sec, w
    for d in ("NOT DONE BY THIS ENTRY: no verdict and no comparison of any arm with BASE (no base2 run exists yet) or "
              "of one screen with another;", "the next launch is the parent session's, after an independent check of "
              "this entry.", "None is C3's pick, its 1% PROSE guard or its tie rule, so no reading or pick above "
              "depends on them.", "nothing launched, queued, marked or pushed)"):
        assert sec.count(d) == 1, d


PRE_LOOK1_SHA = "6534376fbb5a7ac1e74f46bd1b482fd469ab6840418258cbeccd594276ef790e"     # SCREENS2.txt at dbbd078
LOOK1_N = "cd660b6401f67af6060ed6afa5b0b5f0de528b19"     # EXTENSION 1 RESULT's commit with its correction, launched
LOOK1_HEAD = "4b3b36a6ed847e3468fb813c0f041ad9417297be"  # LOOK 1 RESULT's first commit (unpushed), its first text
LOOK1_FIX1 = "e2838fb3d7de1c338218ba987780f1c27fd9d10f"  # the first pass of its correction (unpushed), in place
# SCREENS2.txt at LOOK1_HEAD: its length and sha256
LOOK1_HEAD_TEXT = (378097, "197df339bb6fb5b89428bf4f729f1116379d13003617a50a0ea662e5056590db")


def test_look1_result(tmp_path):
    """LOOK 1 RESULT (2026-12-10): the file before it is the file at dbbd078 (append-only); the launch facts of the
    parent's checks; the queue's lines, events, counts and marks from the recorded facts (s2look1_record.py); the
    hours table beside EXTENSION 1 RESULT's expected hours; look 1 through analyze2.look1 on a fixture of the five
    final readings of the 105 runs it reads and batch 1's ten (B1's gate, S021's OWN BASE CHECK, the pooled SIA check,
    every contrast's readings, verdict and labels as the entry prints them); the extending contrasts and the
    extension record as analyze2 writes it; the look-2 plan line by line as screens2.py look2 must write it; its 36
    configs by name and by their rules; CURRENT2 and the plans2 files; the hours expected; the five rule decisions in
    force; what the entry does not do."""
    import analyze2
    import s2ext1_lib as XL
    import s2look1_lib as LL
    import s2look1_record as REC3
    import screens2_reg as R
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + LOOK1)
    assert sep and hashlib.sha256(head.encode()).hexdigest() == PRE_LOOK1_SHA
    raw = entry_at(LOOK1)
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    m = re.match(re.escape(LOOK1) + r"(\d\d:\d\d) EST, Claude; ORDER 2's seed sets read by B4 \(5\)'s SEQUENTIAL "
                 r"RULE at look 1, with B1's REPLAY GATE, S021's OWN BASE CHECK, B4 \(3\)'s checks and B7, recorded "
                 r"before any look-2 run; Mac CPU, no GPU, no model;", sec)
    assert m and REC3.MARK[11:16] < m[1] <= "23:59" and m[1] == raw.split(" EST", 1)[0][-5:]
    assert sec.count("nothing launched, queued, marked or pushed)") == 1
    # the launch, as the parent's checks file gives it
    plan_s_p = os.path.join(L.HERE, "plans2", XL.SEEDS_PLAN + ".txt")
    n = re.search(r"N = ([0-9a-f]{40}), EXTENSION 1 RESULT's commit with its correction; S = the mark commit\):", sec)
    assert n and n[1] == LOOK1_N and sec.count(LOOK1_N) == 2
    assert REC3.START == (f"2026-12-06 19:44:52 queue start: exp SCREENS2, plan {XL.SEEDS_PLAN}.txt (sha256 "
                          f"{hashlib.sha256(open(plan_s_p, 'rb').read()).hexdigest()[:16]}), code commit {LOOK1_N}")
    assert REC3.SEEN == "2026-12-06 19:44:52 seen SCREENS2: SCREENS2 EXTENSION 1 DONE"
    for d in ("Origin's main read 0483e135336895e3a833b261eb12a32d955655d2 before the push, an ancestor of N; the push "
              "at 19:44:37 EST was a fast-forward, and origin's main read N after it.",
              "git diff --name-status S N printed 173 paths, 168 ADDED and 5 MODIFIED: ADDED the 160 configs of "
              "SELECTION RESULT and EXTENSION 1 RESULT,", "No .py or .sh under experiments/screens outside tests/ "
              "changed since S.", f"at N: {TREES['harness']}, {TREES['data_prep']}, {TREES['tokenizer']}, "
              f"{TREES['corpus']} (FIXED's). CURRENT2 at N: {XL.SEEDS_PLAN}.",
              "its sha256 cdd2a46d06460160c3eefb6082cc367c954f58e708aecc5e76fde05295a5f2fe, equal on both machines.",
              "(iv) The PC before the launch (19:44:43 EST): no qcode clone named by N's first 12 hex digits;",
              "the queue log's last line \"2026-12-06 14:57:22 plan finished: screens2_ext1.txt\"",
              "(v) The launch at 19:44:48 EST.", "\"code N in qcode/cd660b6401f6, plan screens2_seeds\"",
              "the first train line came at 19:44:56, and at 19:45:15 base2_s101 was training (step 110)."):
        assert sec.count(d) == 1, d
    assert LOOK1_N[:12] == "cd660b6401f6" and len(listed_by(SEL)) + len(listed_by(EXT1)) == 160
    # the copies and the queue, from the recorded facts
    runs = [x for x, _ in REC3.RUNS]
    holds = [h for _, hs in REC3.RUNS for h in hs]
    picks = {k: float(v) for k, v in R.load_look2()["picks"].items()}
    assert runs == XL.seeds_runs(picks) and len(runs) == len(set(runs)) == 155 and len(holds) == 157
    two = [x for x, hs in REC3.RUNS if len(hs) > 1]
    assert two == ["s021_path_g1_s101", "s016_mos_g1_s104"]
    ws = LL.waits()
    assert (ws.count(0.0), ws.count(1.0), len(ws)) == (151, 6, 157)
    assert ("151 \"gpu.lock held\" lines came in the same second as their \"waiting for gpu.lock\", 6 one second after, "
            "so no run waited for the lock.") in sec
    gaps = [x for x, (t, o) in REC3.STATUS.items() if o == "gap"]
    assert gaps == ["s021_path_g1_s101"] and sum(o == "done and scored" for t, o in REC3.STATUS.values()) == 154
    assert "154 \"done and scored\" and one \"gap\", s021_path_g1_s101 (2026-12-07T12:17:18)." in sec
    assert REC3.STATUS["s021_path_g1_s101"][0] == "2026-12-07T12:17:18"
    for e in REC3.EVENTS:
        assert e[20:].split(" (a power cut")[0] in sec and e[11:16] in sec, e
    assert sum("boot resume" in e for e in REC3.EVENTS) == 3 and sum(" GAP " in e for e in REC3.EVENTS) == 1
    assert REC3.MARK == "2026-12-10 01:44:15 MARK SCREENS2 SEEDS DONE"
    assert REC3.FINISH == "2026-12-10 01:44:15 plan finished: screens2_seeds.txt"
    wall = (LL.ts(REC3.MARK[5:19]) - LL.ts(REC3.START[5:19])).total_seconds() / 3600
    assert f"\"2026-12-10 01:44:15 MARK SCREENS2 SEEDS DONE\" and \"2026-12-10 01:44:15 plan finished: " \
           f"screens2_seeds.txt\", {wall:.3f} h of wall clock from the queue start." in sec
    for d in ("2,640 files, no checkpoint.", "2,640 OK, and the tar's sha256 "
              "3f458d70392491e11f97c8a002fcf250e616fd6b58c46f13d0a2861bdc22146d, the PC's.",
              "Against EXTENSION 1 RESULT's copy (775 files): none missing; 773 byte-equal;",
              "(their first 457 and 64 lines are the earlier copies byte for byte); 1,865 new (the 155 runs' 1,860 "
              "files, four code lists, the new mark).", "(sha256 f99de7eca737b3c182768d7120370c35102516073a31d41a5adddf0c103292e9), "
              "and their 935 sha256s equal the files of N,",
              "robust_runs.tar sha256 c75d544189a8801e6b994761304bad6a534637f15d299961c7ad6c84a97f316d",
              "The log's 1,275 new lines (458 to 1,732):", "172 skip lines", "157 \"waiting for gpu.lock\", \"gpu.lock "
              "held\" and train lines (155 runs, two of them twice); 154 \"done <run> rc 0\" lines and 462 score lines",
              "status.jsonl: 155 new lines (65 to 219)"):
        assert sec.count(d) == 1, d
    assert 457 + 1275 == 1732 and 64 + 155 == 219 and 154 * 3 == 462 and 1860 + 4 + 1 == 1865 and 775 - 2 == 773
    assert 154 * 12 + 11 + 1 == 1860 and 775 + 1865 == 2640
    # batch 1's ten runs: seven committed copies equal the recorded readings
    for rel, name in [(f"experiments/{d}/out/base_s{s}", f"base_s{s}") for d in ("S001_attn_gate", "S007_smeared_key")
                      for s in (101, 102)] + [(f"experiments/screens/base_out/base_s{s}", f"base_s{s}")
                                              for s in (103, 104, 105)] + \
            [(f"experiments/S005_forget_gate/out/s005_base_s{s}", f"s005_base_s{s}") for s in (101, 102)]:
        got = {}
        for ln in open(os.path.join(K.ROOT, rel, "bpb.jsonl"), encoding="utf-8"):
            r = json.loads(ln)
            if r["ckpt"].startswith("final_") and r["split"] == "all" and r["set"] in LL.SETS:
                got[r["set"]] = r["bpb"]
        assert tuple(got[x] for x in LL.SETS) == REC3.VALUES1[name], rel
    assert sorted(REC3.VALUES1) == sorted([f"base_s{s}" for s in range(101, 106)] +
                                          [f"s005_base_s{s}" for s in range(101, 106)])
    # the hours
    hs, ex = LL.hours(), LL.expected()
    assert list(ex) == runs and list(hs) == runs
    body = raw.split("* a run a cut hit):\n", 1)[1].split("\n  Total ", 1)[0].splitlines()
    assert body == LL.hours_lines(ex)
    lock, trn = sum(h[0] for h in hs.values()), sum(h[1] for h in hs.values())
    kind = {x: "base" if x.startswith("base2") else "ind" if ("_g1_" in x and picks[next(
        k for k in picks if x.startswith(k.split(".")[0].lower() + "_" + k.split(".")[1] + "_g"))] != 1.0) else "arm"
        for x in runs}
    tot = {k: (sum(hs[x][0] for x in runs if kind[x] == k), sum(ex[x] for x in runs if kind[x] == k))
           for k in ("base", "arm", "ind")}
    s21 = (sum(hs[x][0] for x in runs if x.startswith("s021")), sum(ex[x] for x in runs if x.startswith("s021")))
    assert [sum(kind[x] == k for x in runs) for k in ("base", "arm", "ind")] == [15, 90, 50]
    assert (f"Total {lock:.3f} GPU hours held for the 155 runs ({trn:.3f} h training, {lock - trn:.3f} h scoring and "
            f"gaps; lower bounds for the two runs a cut hit) against {sum(ex.values()):.3f} h expected: BASE runs "
            f"{tot['base'][0]:.2f} h ({tot['base'][1]:.2f} h expected), arm runs at the picks {tot['arm'][0]:.2f} h "
            f"({tot['arm'][1]:.2f} h), IND-only runs {tot['ind'][0]:.2f} h ({tot['ind'][1]:.2f} h; the GAP run's "
            f"{hs['s021_path_g1_s101'][0]:.3f} h against {ex['s021_path_g1_s101']:.3f} h for a whole run); S021's "
            f"{s21[0]:.2f} h ({s21[1]:.2f} h).") in sec
    # look 1 through the registered tool on a fixture of the readings it reads
    root, root1 = LL.fixture(str(tmp_path / "r"), str(tmp_path / "r1"))
    pk = analyze2.decided(analyze2.picks(XL.fixture(str(tmp_path / "p"))))
    assert pk == picks
    read = set(REC3.VALUES)
    assert read == {x for x in runs if kind[x] != "ind"} and len(read) == 105
    out = LL.look1(root, root1, pk)
    assert out["waiting"] == {} and not out.get("flag") and len(out["contrasts"]) == 22
    assert list(out["contrasts"]) == list(R.CONTRASTS) + list(R.REPORTED)
    gl = raw.split("= 4.303): inside, no FLAG.\n", 1)[1].splitlines()[:2]
    assert gl == LL.gate_lines(out["replay_gate"]) and not out["replay_gate"]["flag"]
    ob = out["own_base_checks"]["S021 H1"]
    assert ob["applies"] and not ob["flag"] and ob["gate"]["seeds"] == [101, 102, 103, 104, 105]
    ol = raw.split("no rule (B1).\n", 1)[1].splitlines()[:2]
    assert ol == LL.gate_lines(ob["gate"])
    pc = out["pooled_sia_check"]
    assert pc["left_out"] == [] and pc["bound"]["contrasts"] == R.SIA_POOL and pc["bound"]["df"] == 48
    ch, pr = pc["outcome"]["CHAT"], pc["outcome"]["PROSE"]
    assert not ch["ok"] and pr["ok"] and ch["df_eff"] == 26 == int(pc["bound"]["df_eff"])
    assert (f"(numpy seed {pc['bound']['numpy_seed']}, {pc['bound']['reps']:,} replicates): {pc['bound']['bound']:.4f}; "
            f"df_eff {pc['bound']['df_eff']:.2f}, used as {ch['df_eff']}. F(CHAT): pooled SD {100 * ch['sd_rel']:.4f}% "
            f"against the limit {ch['bound']:.4f} x u x SD_d = {100 * ch['limit_rel']:.4f}%: FAILED. F(PROSE): "
            f"{100 * pr['sd_rel']:.4f}% against {100 * pr['limit_rel']:.4f}%: passed.") in sec
    body = raw.split("never pooled or extended):\n", 1)[1].split("\n  VERDICTS (B7's family):", 1)[0].splitlines()
    assert body == LL.contrast_lines(out)
    fam = {c: r for c, r in out["contrasts"].items() if r["family"]}
    by = {v: [c for c, r in fam.items() if r["verdict"] == v] for v in ("NOMINATE", "REJECT", "TIE", "INCONCLUSIVE")}
    assert by == {"NOMINATE": ["S013 dwa", "S013 hc4", "S015", "S018 D2", "S019 E2", "S020 V1", "S021 H1"],
                  "REJECT": ["S012", "S016", "S018 D1", "S020 V2"], "TIE": ["S011", "S014", "S017", "S020 V3"],
                  "INCONCLUSIVE": ["S009", "S010", "S018 D3", "S019 E1"]} and sum(map(len, by.values())) == 19
    assert ("VERDICTS (B7's family): NOMINATE S013 dwa, S013 hc4, S015, S018 D2, S019 E2, S020 V1, S021 H1 (7); REJECT "
            "S012, S016, S018 D1, S020 V2 (4); TIE S011, S014, S017, S020 V3 (4); INCONCLUSIVE S009, S010, S018 D3, "
            "S019 E1 (4), each of which extends") in sec and "GUARD-FAIL none." in sec
    assert out["extends"] == by["INCONCLUSIVE"] and all(not r["gap_seeds"] for r in out["contrasts"].values())
    rep = {c: r["verdict"] for c, r in out["contrasts"].items() if not r["family"]}
    assert ("Reported, no rule: S019 replication " + rep["S019 replication"] + ", S020 replication "
            + rep["S020 replication"] + ", S020 site " + rep["S020 site"] + ".") in sec
    rr = {c: r["reread_from"] for c, r in fam.items() if r.get("reread_from") not in (None, r["verdict"])}
    assert rr == {"S009": "TIE", "S010": "TIE", "S018 D3": "GUARD-FAIL", "S019 E1": "NOMINATE"}
    assert ("Read at the class SD, four of these verdicts were different before the re-read: S009 and S010 TIE, "
            "S018 D3 GUARD-FAIL and S019 E1 NOMINATE; the registered verdict is the re-read one above.") in sec
    own_ch = [c for c, r in out["contrasts"].items() if not r["noise_check"]["CHAT"]["ok"]]
    own_pr = [c for c, r in out["contrasts"].items() if not r["noise_check"]["PROSE"]["ok"]]
    assert own_ch == ["S009", "S010", "S015", "S018 D1", "S018 D3", "S019 E1", "S020 V2", "S021 H1",
                      "S019 replication", "S020 replication"] and own_pr == ["S018 D3", "S021 H1"]
    worse_pr = [c for c, r in out["contrasts"].items() if r["readings"]["PROSE"]["label"] == "WORSE"]
    assert all(out["contrasts"][c]["readings"]["CHAT"]["label"] == "WORSE" for c in worse_pr)
    assert all(r["readings"]["PROSE"]["df"] == 4 and abs(r["readings"]["PROSE"]["sd_rel"] - 0.002101849956814214) < 1e-15
               for c, r in out["contrasts"].items() if r["labels"] and c not in own_pr)
    # (3) and decision 5 stand as LOOK1_HEAD wrote them (the file is append-only), false for the two contrasts whose own
    # F(PROSE) check failed (B4 (3) reads those at their observed SDs); CORRECTION BEFORE THE PUSH says so by name and
    # THE CORRECTION MADE APPEND-ONLY says what of that block is no longer so
    ni = [c for c in own_ch if out["contrasts"][c]["class"] == "new init" and c not in own_pr]
    assert ni == [c for c in own_ch if out["contrasts"][c]["family"] and out["contrasts"][c]["class"] != "SIA"
                  and out["contrasts"][c]["noise_check"]["PROSE"]["ok"]] and len(ni) == 4
    assert all(r["readings"]["PROSE"]["df"] == 4 and r["readings"]["PROSE"]["sd_rel"] == r["noise_check"]["PROSE"][
        "sd_rel"] > 0.002101849956814214 for c, r in out["contrasts"].items() if c in own_pr) and len(own_pr) == 2
    sdp = [f"{100 * out['contrasts'][c]['readings']['PROSE']['sd_rel']:.4f}%" for c in own_pr]
    nis = ", ".join(ni[:-1]) + " and " + ni[-1]
    body3 = raw.split("\n  CORRECTION BEFORE THE PUSH (", 1)[0]
    t3 = body3.split("EVERY DECISION THE RULE MADE", 1)[1].split("\n    (3) ", 1)[1].split("\n    (4) ", 1)[0]
    assert " ".join(t3.split()) == (
        "Decision 5 (below): F(PROSE) is read at the new-init SD after any failed check, its own or another metric's: "
        "for every SIA family contrast and the two reported replications, and for the new-init contrasts whose CHAT "
        "check failed (there the class SD is the new-init SD already).")
    sec3 = " ".join(body3.split())
    assert sec3.count("decision 5 (the PROSE guard keeps the re-read at the new-init SD after any failed check) set "
                      "F(PROSE)'s SD in the readings named in (3) above; round 6's LOW-5") == 1
    corr, sep, made = raw.split("\n  CORRECTION BEFORE THE PUSH (", 1)[1].partition(
        "\n  THE CORRECTION MADE APPEND-ONLY (")
    assert raw.count("\n  CORRECTION BEFORE THE PUSH (") == 1
    assert raw.count("\n  THE CORRECTION MADE APPEND-ONLY (") == 1
    assert sep and "\n  " not in corr.replace("\n    ", "") and "\n  " not in made.replace("\n    ", "")
    cm = re.match(r"2026-12-10 (\d\d:\d\d) EST, Claude\)\. ", corr)
    assert cm and "05:27" < cm[1] <= "23:59" and "FINAL 2026-12-10 04:46 to 05:27 EST," in sec3
    corr = " ".join(corr.split())
    for d in ("EVERY DECISION THE RULE MADE (3) said \"Decision 5 (below): F(PROSE) is read at the new-init SD after "
              "any failed check, its own or another metric's: ... and for the new-init contrasts whose CHAT check "
              "failed\", and THE FIVE RULE DECISIONS said that decision 5 \"set F(PROSE)'s SD in the readings named "
              f"in (3) above\". Both are false for {own_pr[0]} and {own_pr[1]}. The independent check of {LOOK1_HEAD} "
              "found it,", "an own F(PROSE) failure re-reads at the LARGER of the new-init SD and the observed SD, "
              "never at the new-init SD.", "What is true: (3) applies where no own F(PROSE) check failed: every SIA "
              f"family contrast, the two reported replications, and {nis}. The F(PROSE) of {own_pr[0]} and "
              f"{own_pr[1]} is B4 (3)'s re-read at their observed SDs, {sdp[0]} and {sdp[1]} at df 4. Decision 5 set "
              "no SD in those two readings.", f"{LOOK1_HEAD[:7]} was not pushed, so the two passages are corrected in "
              f"place above, and {LOOK1_HEAD[:7]} keeps the first text in git history; the append-only check holds "
              "against the pushed file (dbbd078's text is a byte prefix of this one)", "No number, verdict, plan, "
              "config, CURRENT2 or look2_extends.json changed:", "the test already left S018 D3 and S021 H1 out of "
              "its new-init PROSE assertion."):
        assert corr.count(d) == 1, d
    for d in (f"(3) applies where no own F(PROSE) check failed: every SIA family contrast, the two reported "
              f"replications, and {nis}.", f"The F(PROSE) of {own_pr[0]} and {own_pr[1]} is B4 (3)'s re-read at their "
              f"observed SDs, {sdp[0]} and {sdp[1]} at df 4.", "Decision 5 set no SD in those two readings."):
        assert sec.count(d) == 1, d
    mm = re.match(r"2026-12-10 (\d\d:\d\d) EST, Claude\)\. ", made)
    made = " ".join(made.split())
    ext1 = " ".join(entry_at(EXT1).split())
    q1 = "so that line stays as written and is corrected here, though c30c5ba was not pushed"
    assert mm and cm[1] < mm[1] <= "23:59" and ext1.count(q1) == 1
    for d in (f"The block above was written for commit {LOOK1_FIX1}, which also corrected EVERY DECISION THE RULE MADE "
              "(3) and THE FIVE RULE DECISIONS' decision 5 sentence in place.", "This file is append-only even for a "
              f"commit that was not pushed (EXTENSION 1 RESULT's CORRECTION BEFORE THE PUSH: \"{q1}\"), so this "
              f"commit restores both passages byte for byte to their text at {LOOK1_HEAD}: SCREENS2.txt at "
              f"{LOOK1_HEAD[:7]} is a byte prefix of this file, and the two passages above stand false as written for "
              f"{own_pr[0]} and {own_pr[1]}.", f"{LOOK1_FIX1[:7]} and {LOOK1_HEAD[:7]} keep both texts in git "
              "history.", "The block above says what the two passages say, why that is false and what is true, and "
              "that stands; of it, these are no longer so: \"the two passages are corrected in place above\" (they "
              "are not; the block is the correction), \"where EXTENSION 1 RESULT's correction left its line as "
              "written\" (this entry now does as that one did), and \"test_look1_result now asserts the corrected "
              "(3), the decision 5 sentence and this block\" (it now asserts", "Its RUNS line records runs on "
              f"{LOOK1_FIX1[:7]}'s text, with the passages corrected in place.", "No number, verdict, plan, config, "
              "CURRENT2 or look2_extends.json changed.", "This commit's runs are recorded in OTHER TRACKS' PATHS ON "
              "MAIN below."):
        assert made.count(d) == 1, d
    osz = {c: r.get("own_size") for c, r in fam.items() if r.get("final")}
    for c, w in osz.items():
        if w:
            assert f"\"{w}\"" in sec, (c, w)
    # the extension record: what analyze2 --look2-out writes, its entry filled in with this entry's name
    lk = json.load(open(os.path.join(K.ROOT, LOOK2_REC), encoding="utf-8"))
    assert lk == {"extends": out["extends"], "picks": out["picks"], "engine2": out["engine2"],
                  "replay_anchors": out["replay_anchors"], "entry": LL.ENTRY}
    assert open(os.path.join(K.ROOT, LOOK2_REC), encoding="utf-8").read() == json.dumps(lk, indent=1, sort_keys=True) + "\n"
    assert LL.ENTRY == LOOK1[:-1] + ")" and R.load_look2() == lk and look2_rec_listed()
    assert post_mark_ok("A", LOOK2_REC) and not post_mark_ok("M", LOOK2_REC)
    assert not post_mark_ok("A", "experiments/screens/look2_other.json")
    assert all(k == v for k, v in lk["replay_anchors"].items())
    assert (f"sha256 {hashlib.sha256(open(os.path.join(K.ROOT, LOOK2_REC), 'rb').read()).hexdigest()}.") in sec
    # the plan
    plan_p = os.path.join(L.HERE, "plans2", LL.LOOK2_PLAN + ".txt")
    plan = open(plan_p, encoding="utf-8").read().splitlines()
    pr_ = LL.plan_runs(lk)
    assert plan == [f"# SCREENS2 look 2 ({LL.ENTRY}): replays, then seeds 106-110 (ORDER 3) (screens2.py). train = "
                    "screens check, preflight, train, score", "wait_mark SCREENS2 " + REC3.MARK[25:]] + \
        [f"train {x}" for x in pr_] + [f"mark {LL.LOOK2_MARK}"]
    assert plan[1] == "wait_mark SCREENS2 SCREENS2 SEEDS DONE" and len(pr_) == len(set(pr_)) == 36
    reps = [x for x in pr_ if "_rp" in x]
    assert reps == ["base2_s101_rp1", "s009_qkshare_g1_s101_rp1", "s010_relu2_g2_s101_rp1", "s018_smear7_g2_s101_rp1",
                    "s019_acd_g1_s101_rp1", "s019_ac_g1_s101_rp1"] and pr_[:6] == reps
    l2 = pr_[6:]
    assert [int(x.rsplit("_s", 1)[1]) for x in l2] == sorted(int(x.rsplit("_s", 1)[1]) for x in l2)
    assert sum(x.startswith(("base2_", "s019_ac_")) for x in l2) == 10 and len(l2) == 30
    assert (f"sha256 {hashlib.sha256(open(plan_p, 'rb').read()).hexdigest()}, {len(plan)} lines: the header, the wait "
            f"line, {len(pr_)} train lines and the mark.") in sec
    body = raw.split("and last 3 lines:\n", 1)[1].split("\n  Its wait line", 1)[0].splitlines()
    assert [x.strip() for x in body] == [plan[0][:plan[0].index(" (screens2.py)")], "(screens2.py). train = screens "
                                         "check, preflight, train, score   [one line in the file]"] + plan[1:12] + \
        ["..."] + plan[-3:]
    assert "Its wait line's mark is on the PC (2026-12-10 01:44:15)" in sec
    cur = [x.strip() for x in open(os.path.join(L.HERE, "plans2", "CURRENT2"), encoding="utf-8")
           if x.strip() and not x.startswith("#")]
    com = " ".join(x[2:].strip() for x in open(os.path.join(L.HERE, "plans2", "CURRENT2"), encoding="utf-8")
                   if x.startswith("#"))
    assert cur == [LL.LOOK2_PLAN] == plans_of(LOOK1) == later_plans()[-1:]
    assert (f"{LL.LOOK2_PLAN} (ORDER 3's look 2, SCREENS2.txt LOOK 1 RESULT: the replays of LOOK-2 ENVIRONMENT and "
            "ARM REPLAYS, then seeds 106-110, seed-major, for the four contrasts look 1 extended) waits for "
            "SCREENS2_SEEDS_DONE and stops at SCREENS2_LOOK2_DONE") in com
    assert sorted(os.listdir(os.path.join(L.HERE, "plans2"))) == sorted(
        ["CURRENT2", "screens2_select.txt", "screens2_ext1.txt", XL.SEEDS_PLAN + ".txt", LL.LOOK2_PLAN + ".txt"])
    # the configs: each plan run has one config, listed here, each by its rule
    listed = listed_by(LOOK1)
    rel = {x: os.path.relpath(L2.find2(x)[0], K.ROOT) for x in pr_ if len(L2.find2(x)) == 1}
    assert len(rel) == len(pr_) and listed == sorted(rel.values()) and len(listed) == 36
    assert not set(listed) & (set(listed_by(SEL)) | set(listed_by(EXT1)) | set(configs59()))
    for x in pr_:
        path = os.path.join(K.ROOT, rel[x])
        assert L2.check2(path, P) == [], x
        mine = L.flat(L.resolve(path))
        assert mine["name"] == x
        first = open(path).readline()
        if "_rp" in x:
            src = x.rsplit("_rp", 1)[0]
            assert L.diff(mine, L.flat(L.resolve(L2.find2(src)[0]))) == {"name", "out_dir"}, x
            assert first == open(L2.find2(src)[0]).readline()[:-1] + "; replay 1 (SCREENS2 LOOK-2 ENVIRONMENT)\n"
            continue
        seed = int(x.rsplit("_s", 1)[1])
        assert seed in R.SEEDS_L2 and mine["seed"] == seed
        g1 = "base2_s101" if x.startswith("base2") else x.rsplit("_s", 1)[0] + "_s1"
        assert L.diff(mine, L.flat(L.resolve(L2.find2(g1)[0]))) == {"name", "out_dir", "seed"}, x
    digest = hashlib.sha256("".join(hashlib.sha256(open(os.path.join(K.ROOT, p), "rb").read()).hexdigest()
                                    for p in listed).encode("ascii")).hexdigest()
    assert f"by FIXED's recipe (sha256s in path order, joined, sha256): {digest}." in sec
    assert len(L2.all_configs2()) == 59 + 10 + 150 + 36 == 255
    assert (f"screens2.py check: {len(pr_)} ok on the plan's runs; {len(L2.all_configs2())} ok over every batch 2 "
            f"config (FIXED's 59, SELECTION RESULT's 10, EXTENSION 1 RESULT's 150 and these {len(listed)}), rc 0. New "
            f"files: {len(listed) + 2} (these configs, the plan and the extension record);") in sec
    # the hours expected
    h2 = LL.look2_hours(lk)
    t2, r2 = sum(h2.values()), sum(v for k, v in h2.items() if "_rp" in k)
    assert list(h2) == pr_ and f"about {t2:.2f} h of lock time, {r2:.2f} h for the 6 replays and {(t2 - r2) / 5:.2f} " \
                               f"h per seed (s019_acd at {max(h2.values()):.3f} h a run the longest)." in sec
    assert max(h2, key=h2.get).startswith("s019_acd")
    # the GAP and the resume, the speed states, the five decisions, the verifier's notes, what is not done
    for d in ("\"a GAP run ends its seed\", \"a GAP seed leaves the contrast as a diverged BASE seed does\", \"No GAP run "
              "is rerun\"", "No bpb contrast uses this run, so every contrast below reads its five seeds",
              "DEVIATION 1 (3): \"the cut is the run's one crash, and the run resumes once\".",
              "Tokens-per-second differences between a seed run and its seed-1 twin are machine state; tok/s enters "
              "no reading, and no result below depends on speed.",
              "Max's word on them: NOT OVERRULED\") and no amendment overruling any of them is in the record, so each "
              "is in force as recorded.", "round 6's LOW-5 (alternative F, re-read PROSE only after its own check "
              "fails) is NOT ADOPTED, so decision 5 is the rule read;", "No reading under another rule was computed.",
              "Note 1 (\"every total above were computed over those 60\" is broader than it should be): agreed, and "
              "the totals stand.", "Note 2 (the RUNS line records a run on the text before that line was written): "
              "agreed.", "no Holm reading is recorded here.", "NOT DONE BY THIS ENTRY: no comparison the record does "
              "not register", "the next launch is the parent session's, after an independent check of this entry."):
        assert sec.count(d) == 1, d
    assert "(this file is append-only)" in head
    assert all(x not in raw for x in ("\u2013", "\u2014"))
    # SCREENS2.txt at LOOK1_HEAD, (3) and the decision 5 sentence as written, is this file's prefix byte for byte
    first = txt.encode().split(b"\n  CORRECTION BEFORE THE PUSH (2026-12-10 ", 1)[0] + b"\n"
    assert (len(first), hashlib.sha256(first).hexdigest()) == LOOK1_HEAD_TEXT


# ---------------------------------------------------------------- OTHER TRACKS' PATHS ON MAIN (2026-12-10)
OTHER = "OTHER TRACKS' PATHS ON MAIN (2026-12-10 "
# SCREENS2.txt before this entry: LOOK 1 RESULT with its two blocks
PRE_OTHER_SHA = "bc05e2de6cbbe3ed1c0bf9306b3ff267b86b61e37681ee05754db3ef1a920609"
OT_MERGES = ("45968f6732f37c4ec34e40ea47b7671544309828", "dbbd0785445104d92c88b0db0683d32965b69dce")


def test_other_tracks_paths():
    """OTHER TRACKS' PATHS ON MAIN (2026-12-10), the parent session's decision: the file before it is LOOK 1 RESULT
    with its two blocks (append-only); the list it records is the list other_track_ok reads; each listed path is
    allowed after the mark, and a path under each frozen tree, an existing config or plan, a .py under
    experiments/screens outside tests/, a rename between a listed and an unlisted path and look-alike paths are still
    refused; the recipe's directories lie apart from the list; oodh/ holds no __init__.py (fact (a)); the facts, the
    merges, the rows and what stays forbidden. Runs without git (test_launch_amendment_diff_in_git reads the rows)."""
    import fnmatch
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + OTHER)
    assert sep and hashlib.sha256(head.encode()).hexdigest() == PRE_OTHER_SHA
    raw = entry_at(OTHER)
    sec = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    m = re.match(re.escape(OTHER) + r"(\d\d:\d\d) EST, decided by Claude, the parent session; recorded by Claude in "
                 r"the correction step after LOOK 1 RESULT's independent check, before the look-2 launch;", sec)
    made = re.match(r"2026-12-10 (\d\d:\d\d) EST",
                    entry_at(LOOK1).split("\n  THE CORRECTION MADE APPEND-ONLY (", 1)[1])
    assert m and made and made[1] <= m[1] <= "23:59" and "nothing launched, queued, marked or pushed)" in sec
    # each listed path is allowed, as the merges' rows show it (the rename's two paths both listed)
    for row in (("A", "experiments/K/code/k1read.py"), ("M", "experiments/K/K1.txt"), ("M", "rc12/LOCK_FOR_MAX.md"),
                ("A", "rc12/lock/x.md"), ("M", "oodh/gate.py"), ("D", "prereg/x.txt"),
                ("R061", "prereg/RC-12.draft.txt", "prereg/RC-12.md"), ("M", "README.md"), ("A", "LOCK_COMMIT"),
                ("M", "docs/EXPERIMENTS.md"), ("A", "research/NOVELTY_2026-10.md")):
        assert other_track_ok(*row) and after_mark_ok(*row) and not post_mark_ok(*row), row
    # still refused: the frozen trees, an existing config and plan, executed code, a half-listed rename, look-alikes
    cfg = "experiments/S009_qk_share8/configs/s009_qkshare_g1_s101.yaml"
    plan = "experiments/screens/plans2/screens2_select.txt"
    assert os.path.isfile(os.path.join(K.ROOT, cfg)) and os.path.isfile(os.path.join(K.ROOT, plan))
    for row in (("M", "harness/train.py"), ("A", "harness/rc12/x.py"), ("M", "data_prep/prep_common.py"),
                ("A", "data_prep/oodh/x.py"), ("M", "tokenizer/spec.py"), ("M", "corpus/oodh.py"),
                ("A", "corpus/prereg/x.py"), ("M", cfg), ("D", cfg), ("M", plan), ("D", plan),
                ("M", "experiments/screens/analyze2.py"), ("A", "experiments/screens/rc12/x.py"),
                ("R100", "rc12/x.py", "harness/x.py"), ("R100", "harness/x.py", "rc12/x.py"),
                ("R090", "experiments/K/a.py", "experiments/screens/a.py"), ("C100", "README.md", "corpus/README.md"),
                ("A", "experiments/K2x/a"), ("A", "rc12x/a"), ("A", "README.md.bak"), ("A", "docs/EXPERIMENTS.md.x"),
                ("A", "experiments/screens/README.md"), ("A", "experiments/K"), ("A", "prereg")):
        assert not other_track_ok(*row) and not after_mark_ok(*row), row
    # the list this entry records is the list other_track_ok reads
    lst = re.search(r"THE LIST: the directory prefixes (.+?), and the files (.+?)\. test_launch", sec)
    assert lst and tuple(re.split(r", | and ", lst[1])) == OTHER_TRACK_PREFIXES
    assert tuple(re.split(r", | and ", lst[2])) == OTHER_TRACK_FILES and sec.count("THE LIST: ") == 1
    # the recipe's directories lie apart from the list; fact (a)'s namespace directory
    q = open(os.path.join(L.HERE, "qlib_screens2.sh"), encoding="utf-8").read()
    dirs = q.split("code_hashes_screens2() {", 1)[1].split('find ', 1)[1].split(" \\(", 1)[0].replace("\\\n", " ")
    dirs = dirs.split()
    assert dirs == ["harness", "data_prep", "experiments/E2_lr_transfer", "experiments/screens", "experiments/S009_*",
                    "experiments/S01?_*", "experiments/S02?_*", "tokenizer", "corpus"]
    for p in OTHER_TRACK_PREFIXES + OTHER_TRACK_FILES:
        assert not any(fnmatch.fnmatch(p.rstrip("/"), d) or fnmatch.fnmatch(p, d + "/*") or (d + "/").startswith(p)
                       for d in dirs), p
    assert not os.path.exists(os.path.join(K.ROOT, "oodh", "__init__.py"))
    # the facts, the merges, the rows, the parent's first statement and what stays forbidden
    for d in ("THE DECISION (the parent session's, 2026-12-10, in its words). Main is shared by every track of the "
              "project.", "The pin is NOT loosened to \"anything outside the frozen trees\": it is extended by an "
              "explicit list, recorded here and held by the test, of the other-track paths present in the tree "
              "today.", "a later track's merge of a path not on the list needs its own dated entry.",
              "a rename row names two paths, and both must be listed.",
              f"The test has failed in every clone since {OT_MERGES[1]}:", f"(S = {mark_commit()}) holds 92 rows the "
              f"old rule refuses, all merged into main after {LOOK1_N} by two merges of other tracks, whose "
              f"first-parent diffs are exactly those rows: {OT_MERGES[0]} (Track K's K1 build, committed 2026-12-07 "
              "23:31; 31 rows, 15 ADDED and 16 MODIFIED, all under experiments/K/) and "
              f"{OT_MERGES[1]} (the RC-12 lock, committed 2026-12-09 17:00; 61 rows, 23 ADDED, 37 MODIFIED and one "
              "rename: 53 under rc12/, 3 under oodh/, the rename under prereg/, and one each for README.md, "
              "LOCK_COMMIT, docs/EXPERIMENTS.md and research/NOVELTY_2026-10.md).",
              "\"R061 prereg/RC-12.draft.txt prereg/RC-12.md\"", f"The seeds stage ran from a clone of {LOOK1_N[:7]} "
              f"made at its launch (qcode/{LOOK1_N[:12]}, 2026-12-06 19:44:48 EST), before either merge,",
              "FACT (a): no executed file of batch 2 reads a listed path.", "holds 976 files, 0 of them a listed file "
              "or under a listed prefix.", "Its .py and .sh files outside tests/ hold 134 lines naming",
              "the top-level oodh/ holds no __init__.py, so it is a namespace directory and loses to the module;",
              "(2) The qualification: harness/rc12_eval.py reads rc12/, and harness/train.py imports it only when a "
              "config sets eval.rc12", "So (a) holds while oodh/ holds no __init__.py and no batch 2 config sets "
              "eval.rc12;", "FACT (b), as the parent restated it:", "gives 976 files, 0 under a listed path, against "
              "the seeds stage's 935", "the 45 paths that differ are 41 ADDED", "\"git diff --name-status S HEAD\" "
              "holds 306 rows; post_mark_ok allows 214 and refuses 92; the 92, sorted, equal the first-parent diffs "
              f"of {OT_MERGES[0][:7]} and {OT_MERGES[1][:7]} together, and other_track_ok allows all 92.",
              "THE PARENT'S FIRST STATEMENT OF (b) WAS WRONG.", "1839a1e2358b624cd05bf68c13a62146e265320974b154e9dfdefa"
              "9b00992a5f, at 4b3b36a)", "because the fingerprint holds the commit", "WHAT STAYS FORBIDDEN. Every path "
              "not on the list stays under post_mark_ok exactly as before:", "A row with a path off the list is "
              "refused even if its other path is listed", "(experiments/K2x/a, rc12x/a, README.md.bak and "
              "docs/EXPERIMENTS.md.x are not on it)", "Nothing here changes a rule of batch 2, a number or a "
              "verdict."):
        assert sec.count(d) == 1, d
    assert all(x not in raw for x in ("\u2013", "\u2014"))


LOOK2 = "LOOK 2 RESULT (2026-12-11 "
# SCREENS2.txt at fa6dc09 (the file before this entry, OTHER TRACKS' PATHS ON MAIN its last entry): sha256 of its bytes
PRE_LOOK2_SHA = "de61294f374a1a3b85c1b43c32a4ef2573160cca333f8b549dae987ae20dca78"
LOOK2_N = "6f5480a8f99e59712ee4df4ca972b043ad2395f2"     # LOOK 1 RESULT's commit with its correction, launched
LOOK2_HEAD0 = "fa6dc090fd00b604bf6d6af46fb2586179e60bf8"  # the export the look-2 reading ran on
LOOK2_PLAN_SHA = "1ec29af6e70f054d62169665422e6c33432eadd6deee7a7eafa5cc5b27ec8250"   # LOOK 1 RESULT's plan
LOOK2_REC_SHA = "ffeb438052032c3a6f32fb43ecb530e88d895868a2c5c044645770d8f7ada51e"    # and its extension record


def notes_flat(sdir: str) -> str:
    return " ".join(open(os.path.join(K.ROOT, "experiments", sdir, "notes.txt"), encoding="utf-8").read().split())


def test_look2_result(tmp_path):
    """LOOK 2 RESULT (2026-12-11) and its three corrections. Held byte for byte: the file before the entry (its sha256
    at fa6dc09), and every line of the entry and of each correction block, by the sha256 of each block's bytes (list
    O's o_b_*). Rebuilt from analyze2's output on a fixture of the five final readings of the runs look 1 and look 2
    read (and the look-2 runs' fingerprint.json) and asserted once: the replay lines (o_x_replay), each extended
    contrast's lines (o_x_reading, o_x_verdict_d3), the 19 final verdicts with their looks (o_x_final_look) and the
    Holm lines (o_x_holm_row); and the nine statements of the second correction (o_d_* on the record: the checkpoint
    and split a d_s reads, the ten seeds of the reference's mean, the k of thr, the replay anchor's seed, the replay
    bar's sqrt(2) and its SD, the SD and df of a look-1 p in Holm, Holm's divisor, the look the pooled outcome is
    from). Asserted besides, built or as fixed text (o_x_*, o_c_*): the launch facts, the copies' counts, the queue's
    lines, waits, events, status and marks and the resumed run from the recorded facts (s2look2_record.py); the hours
    table beside LOOK 1 RESULT's expected hours; of the first correction, its header, the docstring it quotes, its
    what-is-true and new-mutants sentences and its answers to notes 1 to 4 (its other lines by its pin only); the
    plan's and the extension record's sha256; what follows, each quote found in the record or the screen's notes.txt;
    the count words of the first correction's note 2, exactly (o_d_n*); of the second correction, its header and the
    sentence it quotes; of the third, its header and the two sentences it quotes (o_e_*)."""
    import analyze2
    import analyze2_lib as A2L
    import s2ext1_lib as XL
    import s2look1_lib as LL
    import s2look2_lib as L4
    import s2look2_record as REC4
    import screens2_reg as R
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + LOOK2)
    assert sep and hashlib.sha256((head + "\n").encode()).hexdigest() == PRE_LOOK2_SHA
    raw = entry_at(LOOK2)
    sec = " ".join(raw.split())
    flat = " ".join(txt.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    assert all(x not in raw for x in ("\u2013", "\u2014"))
    m = re.match(re.escape(LOOK2) + r"(\d\d:\d\d) EST, Claude; ORDER 3's look-2 runs read by B4 \(5\)'s SEQUENTIAL "
                 r"RULE at look 2 \(k 10\), after LOOK-2 ENVIRONMENT's and the ARM REPLAYS' replays, with B4 \(3\)'s "
                 r"checks and B7's Holm over the 19; Mac CPU, no GPU, no model;", sec)
    assert m and REC4.MARK[11:16] < m[1] <= "23:59" and m[1] == raw.split(" EST", 1)[0][-5:]
    assert sec.count("nothing launched, queued, marked or pushed)") == 1
    # the launch, as the parent's checks file gives it
    lk = R.load_look2()
    plan_p = os.path.join(L.HERE, "plans2", LL.LOOK2_PLAN + ".txt")
    assert hashlib.sha256(open(plan_p, "rb").read()).hexdigest() == LOOK2_PLAN_SHA
    assert hashlib.sha256(open(os.path.join(K.ROOT, LOOK2_REC), "rb").read()).hexdigest() == LOOK2_REC_SHA
    assert LOOK2_PLAN_SHA in flat and LOOK2_REC_SHA in flat
    n = re.search(r"N = ([0-9a-f]{40}), LOOK 1 RESULT's commit with its correction; S = the mark commit\):", sec)
    assert n and n[1] == LOOK2_N and sec.count(LOOK2_N) == 2 and LOOK2_HEAD0 in sec
    assert REC4.START == (f"2026-12-10 13:27:34 queue start: exp SCREENS2, plan {LL.LOOK2_PLAN}.txt (sha256 "
                          f"{LOOK2_PLAN_SHA[:16]}), code commit {LOOK2_N}")
    assert REC4.SEEN == "2026-12-10 13:27:34 seen SCREENS2: SCREENS2 SEEDS DONE" and f'"{REC4.START}" (N);' in sec
    for d in ("Origin's main read dbbd0785445104d92c88b0db0683d32965b69dce before the push, an ancestor of N; the push "
              "at 13:27:20 EST was a fast-forward, and origin's main read N after it.",
              "git diff --name-status S N printed 306 paths, 247 ADDED, 58 MODIFIED and 1 RENAMED; the pin's rule "
              "(after_mark_ok) allowed all 306, 214 by the old rule and 92 by OTHER TRACKS' PATHS ON MAIN's list, and "
              "refused none.", "No .py or .sh under experiments/screens outside tests/ changed since S.",
              f"CURRENT2 at N: {LL.LOOK2_PLAN} (36 train lines).",
              "its sha256 b1648bb77c075a98b066ae7286dd93080fe5295c666c094a7e44fd85b8aed9ea, equal on both machines.",
              "(iv) The PC before the launch (13:27:25 EST): no qcode clone named by N's first 12 hex digits;",
              "the queue log's last line \"2026-12-10 01:44:15 plan finished: screens2_seeds.txt\"",
              "the GPU at 362 MiB and 0 %. \"ALL PRE-LAUNCH CHECKS PASSED\".", "(v) The launch at 13:27:29 EST.",
              f"\"code N in qcode/{LOOK2_N[:12]}, plan screens2_look2\"",
              "the first train line came at 13:27:37, and base2_s101_rp1 was training (step 130)."):
        assert sec.count(d) == 1, d
    # the copies
    for d in ("3,076 files, no checkpoint.", "be5fae19d9f4f6a8ae2e7e7fb8456eff59bb6aa7c82da6748b77dd62a331a576, the "
              "PC's, and every file's sha256 against the PC's list, 3,076 OK.", "The PC's line \"files 3076 runs 255\" "
              "counts the 255 run directories; the copy's top level holds 266 entries: those 255, marks/ (five marks), "
              "the eight code lists, queue_screens2.txt and status.jsonl.", "Against LOOK 1 RESULT's copy (2,640 "
              "files): none missing; 2,638 byte-equal", "(their first 1,732 and 219 lines are the earlier copies byte "
              "for byte); 436 new (the 36 look-2 runs' 433 files, two code lists, the new mark).",
              "(976 lines, sha256 091077c1f7219dea04c4263ac5438965070b5932032be265724595df48084bc0), and their 976 "
              "sha256s equal the files of N,"):
        assert sec.count(d) == 1, d
    assert 255 + 1 + 8 + 2 == 266 and 2640 - 2 == 2638 and 35 * 12 + 13 == 433 and 433 + 2 + 1 == 436
    assert 2640 + 436 == 3076 and 219 + 36 == 255 and 1732 + 294 == 2026
    # the queue, from the recorded facts
    runs = [x for x, _ in REC4.RUNS]
    holds = [h for _, hs in REC4.RUNS for h in hs]
    assert runs == LL.plan_runs(lk) and len(runs) == len(set(runs)) == 36 and len(holds) == 37
    assert [x for x, hs in REC4.RUNS if len(hs) > 1] == ["s019_ac_g1_s110"]
    ws = L4.waits()
    long_ = [w for w in ws if w > 1]
    assert (ws.count(0.0), ws.count(1.0), long_) == (31, 1, [1543.0, 1415.0, 1395.0, 1401.0, 1392.0])
    assert (f"of the 37 holds, 31 \"gpu.lock held\" lines came in the same second as their \"waiting for gpu.lock\" "
            f"and one a second after; five waited {long_[0]:,.0f} s (s019_acd_g1_s109, 23:51:54 to 00:17:37) and "
            f"{long_[1]:,.0f}, {long_[2]:,.0f}, {long_[3]:,.0f} and {long_[4]:,.0f} s (the four seed-110 arm runs, "
            f"from 01:36:29 to 04:06:45), {sum(ws) / 3600:.3f} h of the") in sec
    assert [x for x, hs in REC4.RUNS if any(h[1] != h[0] for h in hs) and max(
        (LL.ts(h[1]) - LL.ts(h[0])).total_seconds() for h in hs) > 1] == \
        ["s019_acd_g1_s109", "s009_qkshare_g1_s110", "s010_relu2_g2_s110", "s018_smear7_g2_s110", "s019_acd_g1_s110"]
    assert all(o == "done and scored" for t, o in REC4.STATUS.values()) and list(REC4.STATUS) == runs
    assert "status.jsonl: 36 new lines (220 to 255), one per run in the plan's order, every one \"done and scored\"." in sec
    assert REC4.STATUS["s019_ac_g1_s110"][0] == "2026-12-11T01:36:27" and "(01:36:27)" in sec
    for e in REC4.EVENTS:
        assert e[20:].split(" (a power cut")[0] in sec and e[11:16] in sec, e
    assert sum("boot resume" in e for e in REC4.EVENTS) == 1 and sum(" queue start:" in e for e in REC4.EVENTS) == 1
    assert REC4.MARK == "2026-12-11 04:39:54 MARK SCREENS2 LOOK2 DONE"
    assert REC4.FINISH == "2026-12-11 04:39:54 plan finished: screens2_look2.txt"
    wall = (LL.ts(REC4.MARK[5:19]) - LL.ts(REC4.START[5:19])).total_seconds() / 3600
    assert f"\"{REC4.MARK}\" and \"{REC4.MARK[:20]}plan finished: screens2_look2.txt\", {wall:.3f} h of wall clock " \
           f"from the queue start." in sec
    for d in ("The log's 294 new lines (1,733 to 2,026): 2 queue starts,", "31 skip lines", "37 \"waiting for "
              "gpu.lock\", \"gpu.lock held\" and train lines (36 runs, one of them twice); 36 \"done <run> rc 0\" lines "
              "and 108 score lines (3 per run)", "MARKS. marks/SCREENS2_PRECONDITIONS_OK, SCREENS2_SELECTION_DONE, "
              "SCREENS2_EXTENSION_1_DONE, SCREENS2_SEEDS_DONE and SCREENS2_LOOK2_DONE are on the PC"):
        assert sec.count(d) == 1, d
    assert 2 + 2 + 1 + 1 + 31 + 37 * 3 + 36 + 108 + 2 == 294
    # the resumed run and the fingerprint
    assert REC4.CRASH.startswith("2026-12-11 01:33:02 cut (") and "QRUN: 2026-12-11 01:09:30" in REC4.CRASH
    assert REC4.RESUMED_STARTS == ["steps 0->7630", "steps 7191->7630"]
    h110 = dict(REC4.RUNS)["s019_ac_g1_s110"]
    assert (h110[0][2], h110[0][4], h110[1][2], h110[1][3]) == ("12-11 01:09:31", "12-11 01:29:09", "12-11 01:33:06",
                                                              "12-11 01:34:37")
    for d in ("the run trained from 2026-12-11 01:09:31, its log.jsonl's last record before the restart at 01:29:09 "
              "(step 7,240);", "crashes.txt holds that one cut (QRUN 01:09:30); train.out's second start reads "
              "\"steps 7191->7630\", and it trained again from 01:33:06 to \"done s019_ac_g1_s110 rc 0\" at 01:34:37,",
              "(DEVIATION 1 (3), as C9): \"the cut is the run's one crash, and the run resumes once\";",
              "so S019 E1 reads its ten pairs."):
        assert sec.count(d) == 1, d
    assert "the cut is the run's one crash, and the run resumes once" in " ".join(
        open(os.path.join(K.ROOT, "experiments", "SCREENS.txt"), encoding="utf-8").read().split())
    fp = REC4.FINGERPRINT
    assert fp["commit"] == LOOK2_N and (fp["torch"], fp["cuda"], fp["cudnn"], fp["driver"]) == \
        ("2.13.0+cu130", "13.0", 92000, "610.88")
    assert f"All 36 runs' fingerprint.json read commit N, code list sha256 {fp['code_list_sha256'][:8]}..., torch " \
           f"{fp['torch']}, CUDA {fp['cuda']}, cuDNN {fp['cudnn']}, driver {fp['driver']} and the RTX 5070" in sec
    # the hours
    hs, ex = L4.hours(), LL.look2_hours(lk)
    assert list(ex) == runs and list(hs) == runs
    body = raw.split("* the run a cut hit):\n", 1)[1].split("\n  Total ", 1)[0].splitlines()
    assert body == L4.hours_lines(ex)
    lock, trn, exp = (sum(h[0] for h in hs.values()), sum(h[1] for h in hs.values()), sum(ex.values()))
    assert (f"Total {lock:.3f} GPU hours held for the 36 runs ({trn:.3f} h training, {lock - trn:.3f} h scoring and "
            f"gaps; a lower bound for the run the restart hit) against {exp:.3f} h expected; {wall:.3f} h of wall "
            f"clock from the queue start, {sum(ws) / 3600:.3f} h of it waiting on gpu.lock") in sec
    # look 1 and look 2 through analyze2 on the fixture
    root, root1 = L4.fixture(str(tmp_path / "r"), str(tmp_path / "r1"))
    pk = analyze2.decided(analyze2.picks(XL.fixture(str(tmp_path / "p"))))
    l1, l2 = L4.looks(root, root1, pk)
    ext = ["S009", "S010", "S018 D3", "S019 E1"]
    assert l1["extends"] == ext and list(l2["contrasts"]) == ext and l2["unread"] == {}
    assert {c: r["verdict"] for c, r in l2["contrasts"].items()} == {"S009": "TIE", "S010": "TIE",
                                                                     "S018 D3": "INCONCLUSIVE", "S019 E1": "TIE"}
    assert all(r["seeds"] == list(range(101, 111)) and r["gap_seeds"] == [] for r in l2["contrasts"].values())
    rp = raw.split("every look-2 run recorded:\n", 1)[1].split("\n  THE READINGS ", 1)[0].splitlines()
    assert rp == L4.replay_lines(l2) and len(rp) == 6 and all(ln.endswith(": inside") for ln in rp)
    body = raw.split("the four extended contrasts in B7's order):\n", 1)[1].split("\n  VERDICTS AT LOOK 2", 1)[0]
    assert body.splitlines() == L4.contrast_lines(l2)
    fin = raw.split("each at the look it became final at):\n", 1)[1].split("\n    The fifteen look-1 verdicts", 1)[0]
    assert fin.splitlines() == L4.final_lines(l1, l2)
    hl = raw.split("raw verdicts decide and Holm is reported beside each:\n", 1)[1].split("\n    So four hold", 1)[0]
    assert hl.splitlines() == L4.holm_lines(l1, l2)
    f = L4.finals(l1, l2)
    by = {v: [c for c, (x, _) in f.items() if x == v] for v in ("NOMINATE", "REJECT", "TIE", "INCONCLUSIVE")}
    assert (f"By verdict: 7 NOMINATE ({', '.join(by['NOMINATE'])}); 4 REJECT ({', '.join(by['REJECT'])}); 7 TIE "
            f"({', '.join(by['TIE'])}); 1 INCONCLUSIVE ({', '.join(by['INCONCLUSIVE'])}); no GUARD-FAIL.") in sec
    assert sum(map(len, by.values())) == 19 and len(f) == 19
    assert all(f[c] == (l1["contrasts"][c]["verdict"], 1) for c in R.CONTRASTS if c not in ext)
    # every statement of which SD, df and threshold a reading used, from analyze2's output on the fixture
    rd = {c: r["readings"] for c, r in l2["contrasts"].items()}
    nc = {c: r["noise_check"] for c, r in l2["contrasts"].items()}
    ni = {k: A2L.ref_sd("new init", k, *LL.e3()[0:1], LL.e3()[1], 1.0)[0] for k in ("CHAT", "PROSE")}
    p = LL.pct
    assert all(not nc[c]["CHAT"]["ok"] and rd[c]["CHAT"]["df"] == 9 and rd[c]["CHAT"]["sd_rel"] == nc[c]["CHAT"]["sd_rel"]
               for c in ext)
    own_p = [c for c in ext if not nc[c]["PROSE"]["ok"]]
    assert own_p == ["S009", "S018 D3"]
    assert all(rd[c]["PROSE"]["df"] == 9 and rd[c]["PROSE"]["sd_rel"] == nc[c]["PROSE"]["sd_rel"] for c in own_p)
    assert all(rd[c]["PROSE"]["df"] == 4 and rd[c]["PROSE"]["sd_rel"] == ni["PROSE"] for c in ("S010", "S019 E1"))
    for d in (f"On the ten d_s the own CHAT check failed in all four: S009 {p(nc['S009']['CHAT']['sd_rel'])}, S010 "
              f"{p(nc['S010']['CHAT']['sd_rel'])} and S018 D3 {p(nc['S018 D3']['CHAT']['sd_rel'])} against "
              f"{p(nc['S009']['CHAT']['limit_rel'])} (new init), S019 E1 {p(nc['S019 E1']['CHAT']['sd_rel'])} against "
              f"{p(nc['S019 E1']['CHAT']['limit_rel'])} (SIA).",
              f"The own PROSE check failed in S009 ({p(nc['S009']['PROSE']['sd_rel'])}) and S018 D3 "
              f"({p(nc['S018 D3']['PROSE']['sd_rel'])}) against {p(nc['S009']['PROSE']['limit_rel'])}, and passed in "
              f"S010 ({p(nc['S010']['PROSE']['sd_rel'])} against {p(nc['S010']['PROSE']['limit_rel'])}) and S019 E1 "
              f"({p(nc['S019 E1']['PROSE']['sd_rel'])} against {p(nc['S019 E1']['PROSE']['limit_rel'])}).",
              "So F(CHAT) of each of the four was read at its own observed SD at df 9",
              f"F(PROSE) of S009 and S018 D3 at their own observed SDs at df 9, and of S010 and S019 E1 at the new-init "
              f"{p(ni['PROSE'])} at df 4, by (3) below.",
              "Read at the class SDs, one verdict was different before the re-read: S018 D3 GUARD-FAIL;",
              f"Decision 5 set no SD in the F(PROSE) readings of S009 and S018 D3: their own F(PROSE) checks failed, "
              f"so B4 (3)'s re-read at their observed SDs ({p(rd['S009']['PROSE']['sd_rel'])} and "
              f"{p(rd['S018 D3']['PROSE']['sd_rel'])} at df 9) is the one used."):
        assert sec.count(d) == 1, d
    assert [c for c in ext if l2["contrasts"][c]["reread_from"] != l2["contrasts"][c]["verdict"]] == ["S018 D3"]
    assert l2["contrasts"]["S018 D3"]["reread_from"] == "GUARD-FAIL"
    assert sum(" ".join(x.split()) in sec for x in (
        "S010 (new init: there the new-init SD is its class SD, 0.2102% at df 4)",
        "S019 E1 (SIA: the larger of its class 0.1976% at df 7 and the new-init 0.2102% at df 4)")) == 2
    for c, v in (("S009", "TIE"), ("S010", "TIE"), ("S019 E1", "TIE")):
        x = rd[c]["CHAT"]
        assert f"{abs(x['dbar']) + x['thr']:.5f} < {x['delta']:.5f}" in sec and x["label"] == "EQUAL", c
    x, y = rd["S018 D3"]["CHAT"], rd["S018 D3"]["PROSE"]
    assert x["label"] == "UNRESOLVED" and y["label"] == "WORSE" and all(v > 0 for v in y["d"])
    assert (f"F(CHAT) UNRESOLVED (dbar {x['dbar']:+.5f} is below thr {x['thr']:.5f}, and {abs(x['dbar']) + x['thr']:.5f} "
            f"is not below {x['delta']:.5f}) with F(PROSE) WORSE (dbar {y['dbar']:+.5f} > thr {y['thr']:.5f} and all "
            f"ten d_s > 0)") in sec
    # Holm (B7) as analyze2 computes it
    hm = l2["holm"]
    hold = sorted(c for c, r in hm.items() if r["holds"])
    assert hold == ["S012", "S013 hc4", "S018 D2", "S019 E2"]
    nom_not = sorted((c for c in by["NOMINATE"] if not hm[c]["holds"]), key=lambda c: hm[c]["p"])
    assert nom_not == ["S020 V1", "S015", "S021 H1", "S013 dwa"]
    assert (f"Four NOMINATEs do not hold under Holm, {', '.join(nom_not[:-1])} and {nom_not[-1]}, and B7 says what "
            "follows: \"a NOMINATE that does not hold under Holm says so in its ledger row\"") in sec
    assert all(hm[c].get("note") == A2L.HOLM_LOOK2 for c in ext) and not any(f[c][0] == "NOMINATE" for c in ext)
    lo, hi = min(hm[c]["p"] for c in ext), max(hm[c]["p"] for c in ext)
    assert lo >= 0.0310 and f"their stagewise p, {lo:.3f} to {hi:.3f}, are above the 0.0310 floor." in sec
    assert "a NOMINATE that does not hold under Holm says so in its ledger row" in " ".join(head.split())
    # the rule decisions in force, the notes, what follows (each quote is the record's or the notes' own)
    for d in ("The five that LOOK 1 RESULT lists (FREEZE's decisions 4, 5 and 6, round 6's LOW-5, the Monte Carlo "
              "entry's CCCC-ONLY LOW) stay in force as recorded there: no amendment since overrules any.",
              "LOW-5 stays NOT ADOPTED", "Note 1 (the git test cannot see an edit to a file added after the mark",
              "Note 2 (a later merge could add oodh/__init__.py through the listed prefix oodh/): agreed;",
              "Note 3 (wording): agreed.", "Track K's three commits since N (b9e8d46, 398b646, fa6dc09) add or modify "
              "only paths under experiments/K/ (17 rows)"):
        assert sec.count(d) == 1, d
    assert l2["contrasts"]["S009"]["own_size"] == "Tier 0 decides; if not run, listed to Max"
    assert l2["contrasts"]["S010"]["own_size"] == "runs" and "S018 D3" not in [c for c in l2["contrasts"]
                                                                              if "own_size" in l2["contrasts"][c]]
    assert l2["contrasts"]["S019 E1"]["own_size"] == A2L.PROPOSES
    for o in (l2["contrasts"]["S009"]["own_size"], A2L.PROPOSES):
        assert f"OWN-SIZE row \"{o}\"" in sec
    assert all(A2L.depth("REJECT", "NOMINATE", "INCONCLUSIVE", o, i) == "NOT RESOLVED"
               for o in ("EARLIER", "LATER", "UNRESOLVED") for i in ("HIGHER", "LOWER", "EQUAL", "UNRESOLVED"))
    quotes = {"S009_qk_share8": ["the baseline keeps unshared W_q/W_k (nothing is adopted on a tie); Tier 0 after the "
                                 "lock (B8) decides whether a 20M confirmation runs"],
              "S010_relu2": ["SwiGLU stays (nothing adopted on a tie); P-172's question reads \"no loss difference "
                             "resolved at 5M\"", "the 30M half runs"],
              "S019_canon_acd": ["AC stays the 30M form (fewer parameters and less time), unless E1's Tier 0 margin "
                                 "after the lock reads ACD BETTER (B8's NOMINATE-MARGIN), which is then put to PLAN 3d",
                                 "E1 REJECT or TIE with E2 NOMINATE keeps AC by E1's line (TIE's Tier 0 exception "
                                 "included)"],
              "S018_smear_depth": ["INCONCLUSIVE or GUARD-FAIL in D1 or D3", "The 20M check runs only on HOLDS; on any "
                                   "other reading it is recorded \"not run\" and listed to Max (B7)",
                                   "the smear helps at 7 layers"],
              "S013_hyperconn": ["that form's 10-20M test runs, with Tier 0 after the lock"],
              "S015_meta_tokens": ["P-175's 30M A/B runs, with this 5M loss gain beside it"],
              "S020_smear_forms": ["a 20M candidate, as S007's NOMINATE", "the value smear costs loss beside the key "
                                   "smear at 5M", "if Q2 reads EARLIER or, after the lock, its Tier 0 margin reads "
                                   "BETTER"],
              "S021_path_attn": ["PaTH is PROPOSED to PLAN 3d's P-020 pre-registration beside stick-breaking (T001 R2's "
                                 "pick), which decides", "a proposal, not registered"],
              "S012_top_aux": ["costs loss at 5M in this form (W 2,048, weight 1, copied init)"],
              "S016_mos_head": ["MoS with tanh contexts on a tied head costs loss at 5M (K 2)"],
              "S014_role_emb": ["PLAN 3d's 30M test runs as planned"]}
    for sdir, qs in quotes.items():
        nf = notes_flat(sdir)
        for q in qs:
            assert q in nf and q in sec, (sdir, q)
    for q in ("a final INCONCLUSIVE (k 10) with Tier 0 BETTER is NOMINATE-MARGIN, as C8", "Tier 0 margins are then "
              "scored on every batch 2 final checkpoint by a post-lock addendum per screen, written before that "
              "screen's scoring", "Every final checkpoint is kept and registered in models/registry.jsonl",
              "the cut is the run's one crash", "decided once, before any SIA family verdict, and holds at both looks",
              "such a re-read is labelled underpowered (B4 (3)) and its boundaries are reported as approximate; not "
              "simulated", "each contrast's Tier 0 margin test after the lock (B8)"):
        assert q in sec and q in " ".join((head + open(os.path.join(K.ROOT, "experiments", "SCREENS.txt"),
                                                         encoding="utf-8").read()).split()), q
    for d in ("No registered tool writes a file for a next stage at this step, so none is written.",
              "NOT DONE BY THIS ENTRY: it makes no comparison the record does not register (no ranking of screens, no "
              "pooled number, no Holm over 38,", "Nothing is launched, bundled, pushed or marked; the next step that "
              "loads a model is the parent session's."):
        assert sec.count(d) == 1, d
    # LOOK 2 RESULT's CORRECTION BEFORE THE PUSH: the rest of the entry's statements of which SD, df, c, threshold,
    # bound and reference a reading used, each built from analyze2's output on the fixture (or the registered
    # functions it calls) and asserted once; then the block itself
    import analyze_lib as AL
    import screens2_seq as Q
    e3, p3 = LL.e3()
    cs = {(c, k): A2L.ref_sd(c, k, e3["noise_5M_250M"], p3, e3["quantiles"]["ub80_df7"]) for c in ("new init", "SIA")
          for k in ("CHAT", "PROSE")}
    assert all(cs[("new init", k)][0] == ni[k] for k in ni)
    cl = {c: l2["contrasts"][c]["class"] for c in ext}
    k1s = {len(l1["contrasts"][c]["seeds"]) for c in ext}
    assert k1s == {5} and all(len(l2["contrasts"][c]["seeds"]) == rd[c]["CHAT"]["k"] == 10 for c in ext)
    c2 = {df: Q.bounds(df, 5, 10)["c2"] for df in (4, 7, 9)}
    tg = {df: A2L.crit("PROSE", 2, df, 5, 10) for df in (4, 9)}
    assert all(rd[c]["CHAT"]["c"] == c2[rd[c]["CHAT"]["df"]] for c in ext)
    assert all(rd[c]["PROSE"]["c"] == tg[rd[c]["PROSE"]["df"]] for c in ext)
    assert {rd[c]["PROSE"]["df"] for c in ext} == {4, 9} and {rd[c]["CHAT"]["df"] for c in ext} == {9}
    need = {rd[c][k]["need"] for c in ext for k in ("CHAT", "PROSE")}
    assert need == {Q.sign_min(10)} and all(rd[c][k]["delta"] == rd[c][k]["base_mean"] / 100 for c in ext
                                            for k in ("CHAT", "PROSE"))
    bd = {AL.sd_bound(nc[c][k]["df"]) for c in ext for k in ("CHAT", "PROSE")}
    assert len(bd) == 1 and {nc[c][k]["df"] for c in ext for k in ("CHAT", "PROSE")} == {9}
    assert all(abs(nc[c][k]["limit_rel"] - cs[(cl[c], k)][0] * min(bd)) < 1e-15 for c in ext for k in ("CHAT", "PROSE"))
    lim = {g["gate"][k]["limit"] for c in ext for g in l2["contrasts"][c]["replays"] for k in ("CHAT", "PROSE")}
    assert lim == {AL.t_ppf(0.975, 2)}
    for d in (f"F(CHAT) at c2 = bounds(df, 5, 10) ({c2[4]:.4f} at df 4, {c2[7]:.4f} at df 7, {c2[9]:.4f} at df 9), "
              f"F(PROSE)'s guard at t(0.975, df) ({tg[4]:.4f} at df 4, {tg[9]:.4f} at df 9); BETTER needs -dbar > thr "
              f"and at least {min(need)} of the 10 d_s < 0 (sign_min(10)), WORSE dbar > thr and at least {min(need)} of "
              f"10 > 0, EQUAL |dbar| + thr < 1% of the reference's mean, else UNRESOLVED;",
              f"B4 (3)'s per-arm check runs afresh on the ten d_s (df 9, bound {min(bd):.3f}): it fails when the arm's "
              f"own SD of d_s is above its class SD x {min(bd):.3f}.",
              f"outside when |t| > t(0.975, 2) = {min(lim):.3f}."):
        assert sec.count(d) == 1, d
    # (1): the SDs S019 E1's F(CHAT) took the largest of (B4 (3)'s re-read with the pooled outcome), and the FLOOR
    pool = l1["pooled_sia_check"]["outcome"]
    sia_ext = [c for c in l1["extends"] if c in l1["pooled_sia_check"]["bound"]["contrasts"]]
    assert sia_ext == [c for c in ext if cl[c] == "SIA"] == ["S019 E1"]
    e1 = sia_ext[0]
    cand = [cs[("SIA", "CHAT")][0], cs[("new init", "CHAT")][0], pool["CHAT"]["sd_rel"], nc[e1]["CHAT"]["sd_rel"]]
    assert not pool["CHAT"]["ok"] and not nc[e1]["CHAT"]["ok"] and rd[e1]["CHAT"]["sd_rel"] == max(cand) == cand[3]
    assert all(rd[c][k]["sd_rel"] >= cs[(cl[c], k)][0] and rd[c][k]["thr"] >= A2L.crit(k, 2, cs[(cl[c], k)][1], 5, 10)
               * cs[(cl[c], k)][0] * rd[c][k]["base_mean"] / 10 ** 0.5 for c in ext for k in ("CHAT", "PROSE"))
    for d in (f"(for {e1}, the largest of the class reference {p(cand[0])}, the new-init {p(cand[1])}, the pooled "
              f"{p(cand[2])} and its own {p(cand[3])}, POOLED SIA CHECK ACROSS LOOKS, RE-READ);",
              "No re-read SD was below its class reference (the FLOOR), and no threshold was below the class "
              "reference's at look 2.",
              # (2): c2 at df 9 for every F(CHAT), each labelled underpowered
              f"That is the F(CHAT) reading of all four contrasts (c2 {c2[9]:.4f} at df 9, k1 {min(k1s)}, k2 10); each "
              f"carries the label \"underpowered\".",
              # (3): decision 5's SD, from the classes analyze2 reads
              f"S010 (new init: there the new-init SD is its class SD, {p(rd['S010']['PROSE']['sd_rel'])} at df "
              f"{rd['S010']['PROSE']['df']})",
              f"{e1} (SIA: the larger of its class {p(cs[('SIA', 'PROSE')][0])} at df {cs[('SIA', 'PROSE')][1]} and the "
              f"new-init {p(ni['PROSE'])} at df {cs[('new init', 'PROSE')][1]})",
              # (4): the pooled outcome look 1 decided, held for the one SIA family contrast that extended
              f"(4) The pooled SIA outcome: {e1}, the one SIA family contrast that extended, is read with look 1's "
              f"outcome (F(CHAT) {'passed' if pool['CHAT']['ok'] else 'failed'}, F(PROSE) "
              f"{'passed' if pool['PROSE']['ok'] else 'failed'}),",
              f"It carries \"{A2L.POOLED}\"."):
        assert sec.count(d) == 1, d
    assert all(A2L.OWN in l2["contrasts"][c]["labels"] and "underpowered" in l2["contrasts"][c]["labels"] for c in ext)
    assert cl["S010"] == "new init" and cs[("new init", "PROSE")] == (rd["S010"]["PROSE"]["sd_rel"], 4)
    assert (rd[e1]["PROSE"]["sd_rel"], rd[e1]["PROSE"]["df"]) == max(cs[("SIA", "PROSE")], cs[("new init", "PROSE")])
    assert A2L.POOLED in l2["contrasts"][e1]["labels"] and pool["PROSE"]["ok"]
    d5 = [c for c in ext if nc[c]["PROSE"]["ok"] and rd[c]["PROSE"]["sd_rel"] == ni["PROSE"]]
    assert d5 == ["S010", e1]
    # (5) and (6): no GAP, no dropped seed, no UNSTABLE; the reference runs of each pair at seeds 106 to 110
    assert all(not l2["contrasts"][c]["gap_seeds"] and not l2["contrasts"][c]["dropped_ref_diverged"] and "UNSTABLE"
               not in l2["contrasts"][c]["labels"] for c in ext)
    refs = {}
    for c in ext:
        pr = l2["contrasts"][c]["pairs"]
        stem = pr["106"][1].rsplit("_s", 1)[0]
        assert [pr[str(s)][1] for s in range(106, 111)] == [f"{stem}_s{s}" for s in range(106, 111)]
        refs.setdefault(stem, []).append(c)
    pairs_txt = ", ".join(f"{s}_s106 to {s}_s110 for " + (cs_[0] if len(cs_) == 1 else
                                                          ", ".join(cs_[:-1]) + " and " + cs_[-1])
                          for s, cs_ in refs.items())
    vt = {c: l2["contrasts"][c]["verdict"] for c in ext}
    x3 = rd["S018 D3"]["CHAT"]
    for d in ("no GAP and no dropped reference seed in any of the four; each at k1 5 and k2 10.",
              f"(6) The pairs: at each seed the arm at its pick and its reference at that seed (R.runs_of): {pairs_txt}, "
              f"the resumed s019_ac_g1_s110 among them",
              f"(SEQUENTIAL RULE, HOLM: \"P0(|T1| >= c1) + P0(|T1| < c1, |T2| >= |t2|)\", at the df in use, "
              f"{rd['S009']['CHAT']['df']} for the four);",
              f"decision 4's outcome (look 1's pooled F(CHAT) failure) is held for {e1}, decision 5 set F(PROSE)'s SD in "
              f"{d5[0]} and {d5[1]} as (3) says,",
              # VERDICTS AT LOOK 2, in the rule's words, each from the tool's readings and the pairs' reference
              f"S009 {vt['S009']}: F(CHAT) {rd['S009']['CHAT']['label']} (|dbar| + thr = "
              f"{abs(rd['S009']['CHAT']['dbar']) + rd['S009']['CHAT']['thr']:.5f} < {rd['S009']['CHAT']['delta']:.5f}, "
              f"1% of {[s for s in refs if 'S009' in refs[s]][0]}'s mean over the ten seeds) with F(PROSE) "
              f"{rd['S009']['PROSE']['label']}. S010 {vt['S010']}: F(CHAT) {rd['S010']['CHAT']['label']} (",
              f") with F(PROSE) {rd['S010']['PROSE']['label']}. S018 D3 {vt['S018 D3']}, "
              f"\"{l2['contrasts']['S018 D3']['labels'][-1]}\": F(CHAT) {x3['label']} (",
              f"{e1} {vt[e1]}: F(CHAT) {rd[e1]['CHAT']['label']} ({abs(rd[e1]['CHAT']['dbar']) + rd[e1]['CHAT']['thr']:.5f} "
              f"< {rd[e1]['CHAT']['delta']:.5f}, 1% of {[s for s in refs if e1 in refs[s]][0].replace('_g1', '')}'s mean "
              f"over the ten seeds) with F(PROSE) {rd[e1]['PROSE']['label']}. Each is final"):
        assert sec.count(d) == 1, d
    # the block itself (CORRECTION BEFORE THE PUSH, 2026-12-11): after RUNS, its time after the entry's, the commit
    # it corrects, the docstring it quotes, what is true, the new mutants, what did not change, the verifier's notes
    from mutants_screens2o import MUTANTS_SCREENS2O
    cb = re.search(r"\n  CORRECTION BEFORE THE PUSH \(2026-12-11 (\d\d:\d\d) EST, Claude\)\. The independent check of "
                   r"the commit that wrote this\n    entry, ([0-9a-f]{40}), found no false sentence, number or verdict", raw)
    assert cb and cb[1] > m[1] and cb[2] == "35eaaad513ad3634b458c0aa236b67cba1ee7c6f"
    assert raw.index("\n  RUNS  Each run alone") < cb.start() and raw.count("\n  CORRECTION BEFORE THE PUSH (") == 3
    q = "every per-contrast statement of which SD, df and threshold a reading used, the verdicts in the rule's words"
    doc = " ".join(test_look2_result.__doc__.split())
    assert q not in doc and f"its pin: test_look2_result's docstring says it " \
        f"checks \"{q}\", and ten edits to such sentences above left it green." in sec
    oc = [x[0] for x in MUTANTS_SCREENS2O if x[0].startswith("o_c_")]
    assert len(oc) == len(set(oc)) >= 10 and all(x[4] == "test_screens2_kit3.py::test_look2_result" for x in
                                                  MUTANTS_SCREENS2O if x[0] in oc)
    hold_all = sorted(hm, key=lambda c: hm[c]["p"])[:len(hold)]
    for d in ("What is true: each of those sentences is true as written (this step checked each against analyze2's "
              "output on the fixture, the class SDs it reads and screens2_seq.bounds), so no line above changes; the "
              "pin held less than it said.",
              "New mutants o_c_* in list O, each watched failing alone on its own assertion. No number, verdict, p, "
              "Holm line, plan, config, CURRENT2 or look2_extends.json changed.",
              "no change; the record registers that quadrature and calls df 9 APPROXIMATE (BOUNDARIES), and the values "
              "above are the tool's.",
              f"Its note 2: agreed. The four that hold under Holm above are held over the {len(hm)} bpb contrasts only; "
              f"B7's family after the lock is {2 * len(hm)}, with each contrast's Tier 0 test, and Holm over a larger "
              f"family never lets a contrast hold that does not hold over a part of it, so the "
              f"{ {15: 'fifteen'}[len(hm) - len(hold)]} that do not hold, the { {4: 'four'}[len(nom_not)]} NOMINATEs "
              f"among them, stand, and the { {4: 'four'}[len(hold)]} that hold wait on the Tier 0 tests (B8). Raw "
              f"verdicts decide either way.",
              "Its note 3: agreed. WHAT FOLLOWS says the ledger rows of S013 dwa, S015, S020 V1 and S021 H1 \"say they "
              "do not hold under Holm\", as if they existed; no batch 2 ledger row is written yet (NOT DONE BY THIS "
              "ENTRY), and what is true is that B7 has each of them say so when it is written.",
              f"Its note 4: agreed; the exp column is LOOK 1 RESULT's HOURS EXPECTED method run by run "
              f"(s2look1_lib.look2_hours), whose total LOOK 1 RESULT gives as about {exp:.2f} h."):
        assert sec.count(d) == 1, d
    assert hold_all == ["S019 E2", "S013 hc4", "S018 D2", "S012"] and "(38 in all, HOLM)" in sec
    assert f"about {exp:.2f} h of lock time" in " ".join(head.split()) and "no ledger row," in sec
    assert "The ledger rows of S013 dwa, S015, S020 V1 and S021 H1 say they do not hold under Holm (above)." in sec
    # SECOND CORRECTION BEFORE THE PUSH (2026-12-11): the nine statements the second check found held only as fixed
    # text, each rebuilt from analyze2's output on the fixture and asserted once (list O's o_d_*)
    import shutil
    import statistics as st
    pv = {}

    def val(run: str) -> dict:
        if run not in pv:
            pv[run] = analyze2.values(root, run)
        return pv[run]
    # LOOK 2, the checkpoint and split a d_s reads: a copy of one fixture run that also holds a rolling checkpoint's
    # rows and a second split's reads its own final rows; each d_s is the arm's minus the reference's, seed by seed
    pr9 = l2["contrasts"]["S009"]["pairs"]
    src = os.path.join(root, pr9["106"][1])
    shutil.copytree(src, str(tmp_path / "probe" / "x"))
    rows = [json.loads(x) for x in open(os.path.join(src, "bpb.jsonl"), encoding="utf-8")]
    alt = [{**r, "ckpt": "ckpt_00007497.pt", "bpb": r["bpb"] + 0.5} for r in rows]
    alt += [{**r, "split": "val", "bpb": r["bpb"] + 0.25} for r in rows]
    with open(tmp_path / "probe" / "x" / "bpb.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in alt[:len(rows)] + rows + alt[len(rows):])
    got = analyze2.values(str(tmp_path / "probe"), "x")
    assert got == val(pr9["106"][1])
    hit = [r for r in alt + rows if r["bpb"] in got.values()]
    assert len(hit) == len(got) and len({(r["ckpt"], r["split"]) for r in hit}) == 1
    seeds = sorted(map(int, pr9))
    for c in ext:
        pr = l2["contrasts"][c]["pairs"]
        assert sorted(map(int, pr)) == seeds
        for k in ("CHAT", "PROSE"):
            assert rd[c][k]["d"] == [val(pr[str(s)][0])[k] - val(pr[str(s)][1])[k] for s in seeds]
    assert sec.count(f"d_s = arm minus reference at seed s, {seeds[0]} to {seeds[-1]} (bpb, "
                     f"{hit[0]['ckpt'].split('_')[0]} checkpoint, split {hit[0]['split']});") == 1
    # LOOK 2, the seeds of the reference's mean and the k of thr = c x SD x mean / sqrt(k)
    nk = set()
    for c in ext:
        pr = l2["contrasts"][c]["pairs"]
        for k in ("CHAT", "PROSE"):
            x, rv = rd[c][k], [val(pr[str(s)][1])[k] for s in seeds]
            assert x["base_mean"] == st.fmean(rv) and x["sd_ref"] == x["sd_rel"] * x["base_mean"]
            assert abs(x["thr"] - x["c"] * x["sd_rel"] * x["base_mean"] / x["k"] ** 0.5) <= 1e-14 * x["thr"]
            nk.add((len(rv), x["k"]))
    assert len(nk) == 1
    (n_ref, kk), = nk
    assert sec.count(f"SD_ref is a share of the reference's mean over the { {10: 'ten'}[n_ref]} seeds;") == 1
    assert sec.count(f"thr = c x SD x mean / sqrt({kk});") == 1
    # LOOK-2 ENVIRONMENT AND THE ARM REPLAYS: each replay's anchor (analyze2.anchor), and t = D / (sqrt(f) SD_rep) with
    # SD_rep = E3's <name> x the anchor's reading: f and the name are found from each t, not assumed
    sfx, fac = set(), set()
    for c in ext:
        for n_ in l2["contrasts"][c]["replays"]:
            assert n_["run"] == analyze2.anchor(root, n_["run"]) and n_["replay"].startswith(n_["run"] + "_rp")
            sfx.add(n_["run"].rsplit("_s", 1)[1])
            for k in ("CHAT", "PROSE"):
                g, a_ = n_["gate"][k], val(n_["run"])[k]
                assert g["d"] == [val(n_["replay"])[k] - a_]
                rep = e3["replay"][A2L.A.METRICS[k]]
                f_ = {x: (g["d"][0] / (g["t"] * v * a_)) ** 2 for x, v in rep.items() if isinstance(v, float) and v > 0}
                ok = [(x, round(v)) for x, v in f_.items() if round(v) >= 1 and abs(v - round(v)) < 1e-9]
                assert len(ok) == 1
                fac.add(ok[0])
    assert len(sfx) == 1 and len(fac) == 1
    (sd_name, f2), = fac
    assert sec.count(f"REPLAY ANCHOR (its s{sfx.pop()}:") == 1
    assert sec.count(f"by B1's bar at k 1: t = D / (sqrt({f2}) SD_rep), SD_rep = E3's {sd_name} x the anchor's "
                     f"reading,") == 1
    # HOLM: each look-1 p is C7's two-sided t p at its reading's sd_ref and df (not the class SD's where they differ)
    l1c, off = [c for c in hm if c not in ext], []
    for c in l1c:
        x = l1["contrasts"][c]["readings"]["CHAT"]
        assert x["look"] == 1 and hm[c]["p"] == x["p_two_sided"] and x["sd_ref"] == x["sd_rel"] * x["base_mean"]

        def tp(sd, df, x=x):
            return 2 * (1 - AL.t_cdf(abs(x["dbar"]) / (sd / x["k"] ** 0.5), df))
        assert abs(tp(x["sd_ref"], x["df"]) - hm[c]["p"]) <= 1e-15
        rel, df_ = cs[(l1["contrasts"][c]["class"], "CHAT")]
        off += [c] if abs(tp(rel * x["base_mean"], df_) - hm[c]["p"]) > 1e-9 else []
    assert len(l1c) == 15 and off == [c for c in l1c if {A2L.OWN, A2L.POOLED} & set(l1["contrasts"][c]["labels"])]
    assert sec.count(f"a look-1 contrast enters with C7's p at look {x['look']} (at "
                     f"{'the SD and df in use' if off else 'the class SD and df'}, LOOK 1 RESULT's readings)") == 1
    # HOLM: the step-down threshold at each rank, found from analyze2_lib.holm19 itself
    order = sorted(hm, key=lambda c: hm[c]["p"])
    assert len(order) == 19
    for r in range(1, len(order) + 1):
        th = 0.05 / (len(order) + 1 - r)
        for y, want in ((th * (1 - 1e-9), True), (th * (1 + 1e-9), False)):
            ps = {c: (0.0 if i < r - 1 else y if i == r - 1 else 1.0) for i, c in enumerate(order)}
            assert A2L.holm19(ps)[order[r - 1]]["holds"] is want
    assert sec.count(f"step-down at 0.05 / ({len(order) + 1} - rank);") == 1
    # LOOK 2: the pooled SIA outcome look 2 reads S019 E1 with is look 1's: analyze2_lib.read on its pairs gives the
    # tool's reading with look 1's outcome, and another with that outcome's F(CHAT) flipped; look 2 runs no check
    pe = l2["contrasts"][e1]["pairs"]

    def read_e1(po):
        x = A2L.read({int(s): val(a) for s, (a, _) in pe.items()}, {int(s): val(b) for s, (_, b) in pe.items()},
                     cl[e1], e3["noise_5M_250M"], p3, e3["quantiles"]["ub80_df7"], 2, po,
                     len(l1["contrasts"][e1]["seeds"]))
        return json.loads(json.dumps([x["readings"], x["labels"]], sort_keys=True, default=str))
    flip = {**pool, "CHAT": {**pool["CHAT"], "ok": not pool["CHAT"]["ok"]}}
    assert read_e1(pool) == [rd[e1], l2["contrasts"][e1]["labels"]] != read_e1(flip)
    assert "pooled_sia_check" not in l2 and "pooled_sia_check" in l1
    lk1 = l1["contrasts"][e1]["readings"]["CHAT"]["look"]
    assert sec.count(f"The pooled SIA outcome is look {lk1}'s, held at look {rd[e1]['CHAT']['look']}.") == 1
    # the block (SECOND CORRECTION BEFORE THE PUSH, 2026-12-11): after the first, the commit it checked, the sentence
    # it names as wider than its pin, the mutants it names, the docstring it describes
    c2 = re.search(r"\n  CORRECTION BEFORE THE PUSH \(2026-12-11 (\d\d:\d\d) EST, Claude\)\. A second independent "
                   r"check, of the commit that wrote the\n    correction above \(([0-9a-f]{40})\), recomputed", raw)
    assert c2 and c2[1] > cb[1] and c2[2] == "0e4199867d625ceca09e713055f4bc222f45cbca" and c2.start() > cb.start()
    c3 = re.search(r"\n  CORRECTION BEFORE THE PUSH \(2026-12-11 (\d\d:\d\d) EST, Claude\)\. A third independent "
                   r"check, of the commit that wrote the\n    correction above \(([0-9a-f]{40})\), found no false", raw)
    assert c3 and c3[1] > c2[1] and c3[2] == "00e3ec38eac0650bc07dcbf5d8d7fb331e6c7be5" and c3.start() > c2.start()
    b2 = " ".join(raw[c2.start():c3.start()].split())
    q1 = ("every other statement above of what a reading used that it held only as fixed text or not at all")
    assert q1 in " ".join(raw[cb.start():c2.start()].split()) and f"\"{q1}\" wider than its pin:" in b2
    od = {x[0]: x for x in MUTANTS_SCREENS2O if x[0].startswith(("o_d_", "o_b_"))}
    assert all(x[4] == "test_screens2_kit3.py::test_look2_result" for x in od.values())
    on_rec = [x for x in od if x.startswith("o_d_") and od[x][1] == "experiments/SCREENS2.txt"]
    assert len(on_rec) == 9 and f"{ {9: 'nine'}[len(on_rec)]} edits of true statements" in b2
    assert [x for x in od if x.startswith("o_d_n")] == ["o_d_n15", "o_d_n4nom", "o_d_n4hold"]
    assert "(o_d_n15, o_d_n4nom, o_d_n4hold," in b2 and len([x for x in od if x.startswith("o_b_")]) == 4
    assert "o_b_*)" in doc and "(o_d_n*)" in doc and "Held byte for byte:" in doc
    assert "and the nine statements of the second correction (o_d_* on the record:" in doc
    # the block (THIRD CORRECTION BEFORE THE PUSH, 2026-12-11): the two sentences of the second it names as wider than
    # what holds them, each found there and quoted; the docstring's narrowed phrases, each found in it and in the block
    b3 = " ".join(raw[c3.start():].split())
    for q in ("The statements of LOOK 2 RESULT not rebuilt from the tool's output were checked true by two independent "
              "recomputations on 2026-12-11", "names what is rebuilt, by its mutants, says that every other line of the "
              "entry is held byte for byte, and claims no more"):
        assert b2.count(q) == 1 and b3.count(f"\"{q}\"") == 1, q
    assert "the first correction's statements" not in doc and b3.count("\"the first correction's statements\"") == 1
    d1 = ("of the first correction, its header, the docstring it quotes, its what-is-true and new-mutants sentences and "
          "its answers to notes 1 to 4")
    assert doc.count(d1 + " (its other lines by its pin only);") == 1
    assert b3.count(d1 + ", and holds its other lines by") == 1
    gm = {"the replay lines": ["o_x_replay"], "each extended contrast's lines": ["o_x_reading", "o_x_verdict_d3"],
          "the 19 final verdicts with their looks": ["o_x_final_look"], "Holm lines": ["o_x_holm_row"]}
    assert all(f"{g} ({', '.join(ms)})" in doc for g, ms in gm.items())
    ox = {x[0]: x for x in MUTANTS_SCREENS2O}
    assert all(ox[x][1] == "experiments/SCREENS2.txt" and ox[x][4] == "test_screens2_kit3.py::test_look2_result"
               for ms in gm.values() for x in ms)
    assert b3.count(f"names {', '.join(x for ms in gm.values() for x in ms)} beside those four") == 1
    # BYTE PINS (R12 (b)): the sha256 of the exact bytes of each block of the entry, in order: LOOK 2 RESULT up to its
    # first correction, the first correction (13:03), the second (18:27), the third. The record is append-only, so no recorded
    # line has a reason to change, and any edit of one turns this red whatever its sentence says. A LATER correction
    # block appended to this entry fails first at the block count above (raw.count), and any other indented line added
    # to the entry at the last pin below: the commit that appends a block adds its sha256 here (the test change that
    # comes with it), computed once that block's text is final, and that block does not state it.
    body = raw[:-1] if raw.endswith("\n") else raw
    lines = body.split("\n")
    at = [i for i, ln in enumerate(lines) if ln.startswith("  CORRECTION BEFORE THE PUSH (")]
    blocks = ["\n".join(lines[a:b]) + "\n" for a, b in zip([0] + at, at + [len(lines)])]
    assert "".join(blocks) in txt and blocks[0].startswith(LOOK2)
    pins = ("f23b55951942604223b19b460324e953535af0c043beabac8c149afb28fe1562",    # LOOK 2 RESULT, 04:56
            "8ef05db08cfb1e89ad5e66b5d21b00860b8943bd6228352612fa99c8f9844729",    # its correction, 13:03
            "53e8468d51c5af925fb52f3f0645618d6bcb655208c456d4925c2c01d2b05833",    # its second correction
            "972f7356c93c4dcbaa0f04096a2a1c17cf36f56601db1e6778779808de4a913a")    # its third correction
    assert len(blocks) == len(pins)
    assert hashlib.sha256(blocks[0].encode()).hexdigest() == pins[0]
    assert hashlib.sha256(blocks[1].encode()).hexdigest() == pins[1]
    assert hashlib.sha256(blocks[2].encode()).hexdigest() == pins[2]
    assert hashlib.sha256(blocks[3].encode()).hexdigest() == pins[3]
    # THE DOCSTRING'S FIRST AND LAST PHRASES (the fourth check's finding 2; list O's o_f_doc_*): how it begins, with the
    # count of corrections taken from the pinned blocks, and how it ends, with what it says of the second and the third
    nc = {3: "three"}[len(pins) - 1]
    assert doc.startswith(f"LOOK 2 RESULT (2026-12-11) and its {nc} corrections. Held byte for byte: the file before the")
    assert doc.endswith("exactly (o_d_n*); of the second correction, its header and the sentence it quotes; of the third, "
                        "its header and the two sentences it quotes (o_e_*).")


# ------------------------------------------------- LOOK 2 RESULT, CLOSING NOTE BEFORE THE PUSH (2026-12-12)
CLOSE2 = "LOOK 2 RESULT, CLOSING NOTE BEFORE THE PUSH (2026-12-12 "
PRE_CLOSE2_SHA = "f9bab3009ab51958736d710b28508390c2f8adf0d846dcf6709176751180fc46"   # SCREENS2.txt at 5702a9c
CLOSE2_SHA = "7412101f099d1ae1d1e9ab919b2d1e9505e7f2fd85905e23b9282eec725731fa"       # the note's own bytes


def test_look2_closing_note():
    """LOOK 2 RESULT, CLOSING NOTE BEFORE THE PUSH (2026-12-12). Held byte for byte: the file before the note (its
    sha256 at 5702a9c, o_f_prefix) and the note's own lines (o_f_note). Asserted before those pins: its header
    (o_f_header), the commit the fourth check was of (o_f_commit), the two clauses it quotes, each found once in LOOK 2 RESULT
    and once quoted in the note (o_f_q_both, o_f_q_phrases), and the three o_f_doc_* mutants it names (o_f_names)."""
    from mutants_screens2o import MUTANTS_SCREENS2O
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + CLOSE2)
    assert sep and hashlib.sha256((head + "\n").encode()).hexdigest() == PRE_CLOSE2_SHA
    raw = entry_at(CLOSE2)
    note = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines()) and "--" not in raw
    m = re.match(re.escape(CLOSE2) + r"(\d\d:\d\d) EST, decided and recorded by Claude, the parent session, after a "
                 r"fourth independent check, of the commit that wrote LOOK 2 RESULT's third correction;", note)
    assert m and "00:42" < m[1] <= "23:59"
    assert note.count("THE FOURTH CHECK, of 5702a9cf98f43c8a175ef91fc0fc8bc0a3715b89, ran 2026-12-11 23:13 to "
                      "2026-12-12 00:42 EST") == 1
    l2 = " ".join(entry_at(LOOK2).split())
    for q in ("and the other statements of LOOK 2 RESULT not rebuilt by both",
              "the docstring's new phrases (o_e_*, each failed alone)"):
        assert l2.count(q) == 1 and note.count(f"\"{q}\"") == 1, q
    of = [x for x in MUTANTS_SCREENS2O if x[0].startswith("o_f_doc_")]
    assert [x[0] for x in of] == ["o_f_doc_count", "o_f_doc_second", "o_f_doc_third"]
    assert all(x[1] == "experiments/screens/tests/test_screens2_kit3.py" and x[4].endswith("::test_look2_result")
               for x in of)
    assert note.count(f"list O's {of[0][0]}, {of[1][0]} and {of[2][0]}, each applied alone, failed") == 1
    body = raw[:-1] if raw.endswith("\n") else raw
    assert body + "\n" in txt      # the note's last newline too (o_f_lastnl): the hash below is of body + a newline
    assert hashlib.sha256((body + "\n").encode()).hexdigest() == CLOSE2_SHA


# --------------------------------------- LOOK 2 RESULT, THE CLOSING NOTE'S READ AND FINAL PASS (2026-12-12)
CLOSE2R = "LOOK 2 RESULT, THE CLOSING NOTE'S READ AND FINAL PASS (2026-12-12 "
PRE_CLOSE2R_SHA = "9e66ad8bbecffbd5842744ad4f9ff461af999ad21658233ce6c8c7c66cd91981"  # SCREENS2.txt at 3bb1414
CLOSE2R_SHA = "de3a5147b1fc293aed889b6b214df67ee704113119a52f49ccb2035daa61f966"      # the entry's own bytes


def test_look2_close_read_entry():
    """LOOK 2 RESULT, THE CLOSING NOTE'S READ AND FINAL PASS (2026-12-12). Held byte for byte: the file before the
    entry (its sha256 at 3bb1414, o_g_prefix) and the entry's own lines with their last newline (o_g_entry,
    o_g_lastnl). Asserted before those: its header (o_g_header), the commit the read was of (o_g_commit) and the
    count it corrects, found once in the closing note and once quoted here (o_g_quote)."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + CLOSE2R)
    assert sep and hashlib.sha256((head + "\n").encode()).hexdigest() == PRE_CLOSE2R_SHA
    raw = entry_at(CLOSE2R)
    ent = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines()) and "--" not in raw
    m = re.match(re.escape(CLOSE2R) + r"(\d\d:\d\d) EST, recorded by Claude, the parent session; the one independent "
                 r"read of the commit that wrote the closing note above, which that note's last line asks for;", ent)
    assert m and "01:40" < m[1] <= "23:59"
    assert ent.count("THE READ, of 3bb1414a70b8e7a2a37871d9699f3a35a415eec1, ran 2026-12-12 01:14 to 01:40 EST") == 1
    q = "Batch 2's anchors with list O: 889 + seq 22, 0 bad"
    assert " ".join(entry_at(CLOSE2).split()).count(q) == 1 and ent.count(f"\"{q}\"") == 1
    body = raw[:-1] if raw.endswith("\n") else raw
    assert body + "\n" in txt      # the entry's last newline too (o_g_lastnl)
    assert hashlib.sha256((body + "\n").encode()).hexdigest() == CLOSE2R_SHA


# ------------------------------------------------------------------ B6 C6 PASS AND DEVIATION 2 (2026-12-12)
B6E = "B6 C6 PASS AND DEVIATION 2 (2026-12-12 "
PRE_B6E_SHA = "2ee929ca0f4659660e063ba89ebe277a7142a37e5579dbf6e2ee8bb31a8550e9"      # SCREENS2.txt at 303f27e
B6E_SHA = "535aaf63e306d3b195e4655daa0c502d7c0023909cd29fa1bedb13e47ad24a8e"          # the entry's own bytes


def test_b6_pass_entry():
    """B6 C6 PASS AND DEVIATION 2 (2026-12-12). Held byte for byte: the file before the entry (its sha256 at 303f27e,
    o_h_prefix) and the entry's own lines with their last newline (o_h_entry, o_h_lastnl). Asserted before those: its
    header (o_h_header); each of its 29 code and data rows against the git blob id of that file in this tree
    (o_h_blob); the run list's sha256 against the one tests/test_diag_runner2_run.py pins (o_h_listsha)."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + B6E)
    assert sep and hashlib.sha256((head + "\n").encode()).hexdigest() == PRE_B6E_SHA
    raw = entry_at(B6E)
    ent = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    m = re.match(re.escape(B6E) + r"(\d\d:\d\d) EST, Claude; registers the one command of B6's c6 pass on every batch 2 "
                 r"final checkpoint and S016's greedy repetition rate, before either runs;", ent)
    assert m and "01:51" < m[1] <= "23:59"
    rows = re.findall(r"^      (\S+) +([0-9a-f]{40})  ([0-9a-f]{7})$", raw, re.M)
    assert len(rows) == 29 and len({r[0] for r in rows}) == 29 and "(their list is this one, 29 paths)" in ent

    def blob(rel: str) -> str:
        data = open(os.path.join(K.ROOT, rel), "rb").read()
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert [r[1] for r in rows] == [blob(r[0]) for r in rows]
    src = open(os.path.join(K.ROOT, "experiments/screens/tests/test_diag_runner2_run.py"), encoding="utf-8").read()
    sha = re.search(r'^ONLY_SHA = "([0-9a-f]{64})"', src, re.M)[1]
    assert ent.count(f"sha256 of the joined text {sha}") == 1
    body = raw[:-1] if raw.endswith("\n") else raw
    assert body + "\n" in txt      # the entry's last newline too (o_h_lastnl)
    assert hashlib.sha256((body + "\n").encode()).hexdigest() == B6E_SHA


# ------------------------------------------------- B6 C6 PASS AND DEVIATION 2, AS THEY RAN (2026-12-12)
B6R = "B6 C6 PASS AND DEVIATION 2, AS THEY RAN (2026-12-12 "
PRE_B6R_SHA = "0f86b5e2eb04f4d2415d1a1b86ba7d57ac7623f2f1e3e479496a5046ead10dd3"        # SCREENS2.txt at 84243e5
B6R_SHA = "114c55df427f86fb42cebee7351bb02a88d0902fe9a4e1b406f07f14396a79e1"            # the entry's own bytes


def test_b6_ran_entry():
    """B6 C6 PASS AND DEVIATION 2, AS THEY RAN (2026-12-12). Held byte for byte: the file before the entry (its sha256
    at 84243e5, o_i_prefix) and the entry's own lines with their last newline (o_i_entry). Asserted before those: its
    header (o_i_header); the push it records, from bdec830 to 84243e5 in full (o_i_push); the six o_h_* mutants it
    names, in list O's order (o_i_names); the c6 file count as the sum of its six job counts (o_i_count); the
    reworded list O comment it quotes, found once in mutants_screens2o.py (o_i_comment)."""
    from mutants_screens2o import MUTANTS_SCREENS2O
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + B6R)
    assert sep and hashlib.sha256((head + "\n").encode()).hexdigest() == PRE_B6R_SHA
    raw = entry_at(B6R)
    ent = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    m = re.match(re.escape(B6R) + r"(\d\d:\d\d) EST, recorded by Claude from the parent session's record of its own "
                 r"runs on the PC;", ent)
    assert m and "03:38" < m[1] <= "23:59"
    assert ent.count("from bdec8300642a3fa24e441340e2a514e39da96134 to 84243e5336603d3cb3ae37e9086ac2afdc0d749a") == 1
    oh = [x[0] for x in MUTANTS_SCREENS2O if x[0].startswith("o_h_")]
    assert len(oh) == 6 and ent.count("the six o_h_* mutants (" + ", ".join(oh) + ")") == 1
    jobs = {"modules2": 190, "ind": 190, "hd": 190, "attn": 190, "dyn2": 31, "path2": 14}
    assert ent.count(", ".join(f"{k} {v}" for k, v in jobs.items()) + f": {sum(jobs.values())} c6 files") == 1
    src = open(os.path.join(HERE, "mutants_screens2o.py"), encoding="utf-8").read()
    q = "once an entry follows, it fails on the entry's line-width assertion or its pin"
    assert src.count(q) == 1 and ent.count(f"\"{q}\"") == 1
    body = raw[:-1] if raw.endswith("\n") else raw
    assert body + "\n" in txt      # the entry's last newline too (no list mutant while an entry follows it)
    assert hashlib.sha256((body + "\n").encode()).hexdigest() == B6R_SHA


# ------------------------------------------------------------------- REGISTRY LINES OF BATCH 2 (2026-12-12)
PRE_REG2E_SHA = "832d11047d89e76310466812dd7c42cda721150bf3b7b40620c826357da4e3d2"      # SCREENS2.txt with the entry above
REG2E_SHA = "2b9c93641038ce75c89b9e15a1a03bf055c5971bc6771413c7bcc3ec59c787b9"          # the entry's own bytes


def test_reg2_entry():
    """REGISTRY LINES OF BATCH 2 (2026-12-12). Held byte for byte: the file before the entry (o_j_prefix) and the
    entry's own lines with their last newline (o_j_entry, o_j_lastnl). Asserted before those: its header (o_j_header);
    the four plans' train-line counts against the plans2 files (o_j_plans); the four roles' counts against
    models/registry.jsonl's SCREENS2 lines (o_j_roles); the lines' pin against test_reg2_lines.py's PIN_SHA256
    (o_j_pinsha); THE PATHS naming exactly REGISTRY_FILES (o_j_paths)."""
    txt = open(K.SCREENS2, encoding="utf-8").read()
    head, sep, _ = txt.partition("\n" + REG2E)
    assert sep and hashlib.sha256((head + "\n").encode()).hexdigest() == PRE_REG2E_SHA
    raw = entry_at(REG2E)
    ent = " ".join(raw.split())
    assert all(len(ln) <= 119 and ln.isascii() for ln in raw.splitlines())
    m = re.match(re.escape(REG2E) + r"(\d\d:\d\d) EST, Claude, for the parent session; B9's registration, written "
                 r"before any c6 value is read", ent)
    assert m and "03:38" < m[1] <= "23:59"
    n = {p: sum(1 for ln in open(os.path.join(L.HERE, "plans2", p + ".txt")) if ln.split()[:1] == ["train"])
         for p in ("screens2_select", "screens2_ext1", "screens2_seeds", "screens2_look2")}
    assert ent.count(f"THE LINES. {sum(n.values())}, one per \"train\" line of the four plans2 plans: "
                     + ", ".join(f"{p} {c}" for p, c in n.items()) + ".") == 1
    es = [json.loads(x) for x in open(os.path.join(K.ROOT, "models", "registry.jsonl"))
          if json.loads(x)["experiment"] == "SCREENS2"]
    rc = {r: sum(1 for e in es if e["role"] == r) for r in ("lr_search", "scored", "ind_matched_lr", "replay")}
    assert len(es) == sum(rc.values()) and ent.count("Roles: " + ", ".join(f"{r} {c}" for r, c in rc.items())) == 1
    src = open(os.path.join(HERE, "test_reg2_lines.py"), encoding="utf-8").read()
    pin = re.search(r'^PIN_SHA256 = "([0-9a-f]{64})"$', src, re.M)[1]
    assert ent.count(f"PIN_SHA256 {pin}") == 1
    assert registry_listed()
    body = raw[:-1] if raw.endswith("\n") else raw
    assert body + "\n" in txt      # the entry's last newline too (o_j_lastnl)
    assert hashlib.sha256((body + "\n").encode()).hexdigest() == REG2E_SHA


def test_registry_pin_rows(tmp_path, monkeypatch):
    """REGISTRY LINES OF BATCH 2 (2026-12-12), THE PIN: after_mark_ok allows "M models/registry.jsonl" and "M
    models/MODELS.md" (o_j_pin_rows) and no other row under models/: another models/ path (o_j_pin_other), an A row
    (o_j_pin_add) or a D row (o_j_pin_del) of either, a rename of either; and neither row while the entry is not in
    the file (o_j_pin_entry). Runs without git (test_launch_amendment_diff_in_git reads the rows)."""
    for row in (("M", "models/registry.jsonl"), ("M", "models/MODELS.md")):
        assert registry_row_ok(*row) and after_mark_ok(*row) and not post_mark_ok(*row) and not other_track_ok(*row)
    for row in (("M", "models/registry.py"), ("A", "models/r2.jsonl"), ("M", "models/tests/test_registry.py"),
                ("M", "models/registry.jsonl.bak"), ("M", "models/MODELS.md.x"), ("M", "registry.jsonl")):
        assert not registry_row_ok(*row) and not after_mark_ok(*row), row
    assert not after_mark_ok("A", "models/registry.jsonl") and not after_mark_ok("A", "models/MODELS.md")
    assert not after_mark_ok("D", "models/registry.jsonl") and not after_mark_ok("D", "models/MODELS.md")
    for row in (("R100", "models/registry.jsonl", "models/r.jsonl"), ("R100", "models/x.md", "models/MODELS.md")):
        assert not after_mark_ok(*row), row
    head, sep, _ = open(K.SCREENS2, encoding="utf-8").read().partition("\n" + REG2E)
    cut = tmp_path / "SCREENS2.txt"
    cut.write_text(head + "\n", encoding="utf-8")
    monkeypatch.setattr(K, "SCREENS2", str(cut))
    assert sep and not registry_listed() and not after_mark_ok("M", "models/registry.jsonl")
