"""Mutants for the K1 build's lane C (2026-12-04): WP3 (queue_k.sh score_k: K0-cap's sets, name and split rows'
own files, FB at the two newest rolling checkpoints), the queue's gate verb (WP6's grammar, built with WP10's plans
against a fake reader) and WP10 (kconfig.py k1's plans k1a and k1b), on mutation_k.py's runner (scratch copies of
experiments/K/code, the named test files only, KILLED = pytest exit 1, a target not occurring exactly once INVALID).
  python tests/mutation_k1c.py [--id NAME ...] [--list] [--baseline] [--why] [--log FILE]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mutation_k as MK  # noqa: E402

KC, KQ = "test_kconfig.py", "test_queue_k.py"
HEAD = ('    if [ -n "$late" ]; then     # outside the final\'s block: a restart after the final\'s mv still scores them\n'
        '        cks=$(ls "$out"/ckpt_*.pt 2>/dev/null | sort | tail -2)\n'
        '        [ "$(echo "$cks" | grep -c .)" = 2 ] || { qlog "late checkpoints missing for $name"; return 1; }\n')
BODY = ('            b=$(basename "$c" .pt)\n'
        '            [ -s "$out/k_eval_$b.jsonl" ] && continue\n'
        '            qlog "score $name/$b: $late"\n'
        '            ( cd "$KX" && $PY probes.py --ckpt "$c" --device cuda --names-out "$out/k_names_$b.jsonl.tmp" \\\n'
        '                --out "$out/k_eval_$b.jsonl.tmp" --items $(for s in $late; do echo "$DATA/evals/$s.jsonl"; done) \\\n'
        '                > /dev/null ) 2>> "$out/score.err" || { qlog "K scoring failed for $name/$b (see score.err)"; '
        'return 1; }\n'
        '            mv "$out/k_eval_$b.jsonl.tmp.summary.json" "$out/k_eval_$b.summary.json" &&\n'
        '                mv "$out/k_names_$b.jsonl.tmp" "$out/k_names_$b.jsonl" &&\n'
        '                mv "$out/k_eval_$b.jsonl.tmp" "$out/k_eval_$b.jsonl" || { qlog "K scoring of $name/$b left no file"; '
        'return 1; }\n')
LATE = HEAD + "        for c in $cks; do\n" + BODY + "        done\n    fi\n"
N1 = ('        [ -z "$nf" ] || mv "$nf" "$out/k_names.jsonl" || { qlog "K scoring wrote no k_names for $name"; '
      'return 1; }\n')
S1 = ('        [ -z "$sf" ] || mv "$sf" "$out/k_splits.jsonl" || { qlog "K scoring wrote no k_splits for $name"; '
      'return 1; }\n')
E1 = ('        mv "$out/k_eval.jsonl.tmp.summary.json" "$out/k_eval.summary.json" && mv "$out/k_eval.jsonl.tmp" '
      '"$out/k_eval.jsonl" \\\n            || { qlog "K scoring of $name left no k_eval file"; return 1; }\n')
LN = '                mv "$out/k_names_$b.jsonl.tmp" "$out/k_names_$b.jsonl" &&\n'
LE = '                mv "$out/k_eval_$b.jsonl.tmp" "$out/k_eval_$b.jsonl" || {'
FAIL1 = '1) qlog "gate $kind $run FAILED: queue stops for a person"; exit 1 ;;'
M = [
    # WP3: score_k
    ("m3_late_loop_off", "queue_k.sh", BODY, "            :\n", [KQ], "no checkpoint but the final is scored"),
    ("m3_late_tail1", "queue_k.sh", "| sort | tail -2)", "| sort | tail -1)", [KQ],
     "only the newest rolling checkpoint is scored"),
    ("m3_cap_all_sets", "queue_k.sh",
     '        k0cap_*) sets="fb_probe fb_probe_cap"; late="fb_probe fb_probe_cap" ;;     # selection only: no K-EVAL set\n',
     "", [KQ], "K0-cap scores every SPEC 9 set and no FB-PROBE-CAP, nothing late"),
    ("m3_names_off", "queue_k.sh", '${nf:+--names-out "$nf"} ', "", [KQ], "the final call writes no name rows"),
    ("m3_scored_before_late", "queue_k.sh", '    if [ -n "$late" ]; then',
     '    touch "$out/SCORED"\n    if [ -n "$late" ]; then', [KQ], "SCORED written before the late checkpoints are scored"),
    ("m3_late_rescored", "queue_k.sh", '            [ -s "$out/k_eval_$b.jsonl" ] && continue\n', "", [KQ],
     "a restart scores a late checkpoint again"),
    ("m3_late_missing_ok", "queue_k.sh", '{ qlog "late checkpoints missing for $name"; return 1; }',
     '{ qlog "late checkpoints missing for $name"; return 0; }', [KQ],
     "fewer than two rolling checkpoints go on without a stop"),
    ("m3_late_inside_final_block", "queue_k.sh", "    fi\n" + LATE, LATE + "    fi\n", [KQ],
     "the late loop inside the final's block: a restart after the final's mv never scores them"),
    ("m3_late_summary_overwrites", "queue_k.sh",
     'mv "$out/k_eval_$b.jsonl.tmp.summary.json" "$out/k_eval_$b.summary.json" &&',
     'mv "$out/k_eval_$b.jsonl.tmp.summary.json" "$out/k_eval.summary.json" &&', [KQ],
     "a late summary overwrites the final's"),
    ("m3_late_grid_only", "queue_k.sh", "        for c in $cks; do\n",
     '        for c in "$out"/ckpt_00007344.pt "$out"/ckpt_00007497.pt; do\n', [KQ],
     "the late checkpoints assumed on the grid: a paused run's off-grid pair is never scored"),
    ("m3_names_mv_after_eval", "queue_k.sh", N1 + S1 + E1, S1 + E1 + N1, [KQ],
     "k_names.jsonl moved after k_eval.jsonl: a cut between leaves the final done without names"),
    ("m3_splits_mv_after_eval", "queue_k.sh", S1 + E1, E1 + S1, [KQ], "k_splits.jsonl moved after k_eval.jsonl"),
    ("m3_names_mv_fail_ok", "queue_k.sh", '{ qlog "K scoring wrote no k_names for $name"; return 1; }', "true", [KQ],
     "a final call that wrote no names file goes on"),
    ("m3_late_rowfile_first", "queue_k.sh", LN + LE,
     '                mv "$out/k_eval_$b.jsonl.tmp" "$out/k_eval_$b.jsonl" &&\n'
     '                mv "$out/k_names_$b.jsonl.tmp" "$out/k_names_$b.jsonl" || {', [KQ],
     "the late row file moved before its names: a cut between is never scored again"),
    ("m3_late_no_cuda", "queue_k.sh", '$PY probes.py --ckpt "$c" --device cuda --names-out',
     '$PY probes.py --ckpt "$c" --names-out', [KQ], "late calls on probes.py's default device, the CPU"),
    ("m3_late_fh_only", "queue_k.sh", 'k1_*) late="fb_probe" ;;', 'k1_fh_*) late="fb_probe" ;;', [KQ],
     "only FH runs are scored at the late checkpoints; F0 and FL are not"),
    ("m3_splits_fh_only", "queue_k.sh", "case $name in k1_*) sf=", "case $name in k1_fh_*) sf=", [KQ],
     "only FH runs write split rows"),
    ("m3_late_names_over_final", "queue_k.sh", LN,
     '                cp "$out/k_names_$b.jsonl.tmp" "$out/k_names.jsonl" &&\n' + LN, [KQ],
     "a late call's name rows overwrite the final's k_names.jsonl"),
    ("m3_names_cap_k1_only", "queue_k.sh", 'case " $sets " in *" fb_probe "*) nf=$out/k_names.jsonl.tmp ;; esac',
     'case $name in k0cap_*|k1_*) nf=$out/k_names.jsonl.tmp ;; esac', [KQ],
     "a K2 to K5 run whose sets hold fb_probe writes no names"),
    ("m3_late_empty_ok", "queue_k.sh", '[ -s "$out/k_eval_$b.jsonl" ] && continue',
     '[ -e "$out/k_eval_$b.jsonl" ] && continue', [KQ], "an empty late row file counts as done"),
    ("m3_final_mv_unguarded", "queue_k.sh",
     ' \\\n            || { qlog "K scoring of $name left no k_eval file"; return 1; }', "", [KQ],
     "a failed move of the final's files falls through to SCORED"),
    # the queue's gate verb (WP6's grammar and exit codes)
    ("m6_gate_no_log", "queue_k.sh", '>> "$OUT/check/gate_$(slug "$kind $run").txt" 2>&1; rc=$?',
     '> /dev/null 2>&1; rc=$?', [KQ], "the gate reader's output kept nowhere"),
    ("m6_gate_mark_any_run", "queue_k.sh", 'if [ -e "$gm" ]; then',
     'if ls "$OUT/marks/gate_${kind}_"*passed >/dev/null 2>&1; then', [KQ],
     "a passed floor gate of one seed skips every later floor gate"),
    ("m6_gate_log_truncate", "queue_k.sh", '>> "$OUT/check/gate_', '> "$OUT/check/gate_', [KQ],
     "a rerun gate's output replaces the earlier attempt's"),
    ("m6_gate_rc_ignored", "queue_k.sh", FAIL1, '1) qlog "gate $kind $run FAILED: queue stops for a person" ;;', [KQ],
     "a failed gate lets the plan go on"),
    ("m6_mark_on_fail", "queue_k.sh", FAIL1,
     '1) touch "$gm"; qlog "gate $kind $run FAILED: queue stops for a person" ;;', [KQ],
     "a failed gate is marked passed and the plan goes on"),
    ("m6_refusal_goes_on", "queue_k.sh", '*) qlog "gate $kind $run refused (rc $rc): queue stops"; exit 1 ;;',
     '*) qlog "gate $kind $run refused (rc $rc): queue stops" ;;', [KQ], "a refused gate lets the plan go on"),
    ("m6_gate_locked", "queue_k.sh", '( cd "$KX" && $PY k1read.py gate',
     'gpu_lock; ( cd "$KX" && $PY k1read.py gate', [KQ], "a gate holds gpu.lock"),
    ("m6_readings_in_checkout", "queue_k.sh", '--data "$DATA" \\\n                      --readings "$OUT/readings.jsonl" )',
     '--data "$DATA" )', [KQ], "the gate reads and appends the reader's default readings file, not runs/K's"),
    ("m6_gate_rerun", "queue_k.sh", 'if [ -e "$gm" ]; then qlog "seen gate $kind $run"; else',
     'if false; then qlog "seen gate $kind $run"; else', [KQ], "a restart runs a passed gate again"),
    # close-out C-1 to C-4 (Amendment 1): the gate's exit codes, its stderr, the working directory, score.err
    ("c1_gate_rc3_passes", "queue_k.sh", "case $rc in 0) touch", "case $rc in 0|3) touch", [KQ],
     "a gate exiting 3 is marked passed and the plan goes on"),
    ("c1_gate_rc120_fails", "queue_k.sh", '1) qlog "gate $kind $run FAILED', '1|120) qlog "gate $kind $run FAILED',
     [KQ],
     "a gate exiting 120 is logged as a failed reading, not a refusal"),
    ("c2_gate_stderr_lost", "queue_k.sh", '.txt" 2>&1; rc=$?', '.txt" 2>/dev/null; rc=$?', [KQ],
     "the gate reader's refusal on stderr is kept nowhere"),
    ("c3_gate_no_cd", "queue_k.sh", '( cd "$KX" && $PY k1read.py gate', '( $PY k1read.py gate', [KQ],
     "the gate reader runs outside experiments/K/code"),
    ("c3_final_no_cd", "queue_k.sh", '( cd "$KX" && $PY probes.py --ckpt "$ck"', '( $PY probes.py --ckpt "$ck"', [KQ],
     "the final's probes call runs outside experiments/K/code"),
    ("c3_late_no_cd", "queue_k.sh", '( cd "$KX" && $PY probes.py --ckpt "$c"', '( $PY probes.py --ckpt "$c"', [KQ],
     "a late probes call runs outside experiments/K/code"),
    ("c4_late_err_truncates", "queue_k.sh", '2>> "$out/score.err" || { qlog "K scoring failed for $name/$b',
     '2> "$out/score.err" || { qlog "K scoring failed for $name/$b', [KQ],
     "a late call's stderr replaces score.err, losing the final call's"),
    # WP10: kconfig.py k1's plans
    ("m10_gate_missing", "kconfig.py", 'b = [f"train {first}", "gate k1b"]', 'b = [f"train {first}"]', [KC],
     "k1b without K1-b's gate"),
    ("m10_gate_cap_missing", "kconfig.py", 'plan("k1a.txt", [f"train {cap}", "gate cap", "stop"])',
     'plan("k1a.txt", [f"train {cap}", "stop"])', [KC], "k1a without K0-cap's gate"),
    ("m10_floor_after_fl", "kconfig.py",
     '            if n.startswith("k1_f0_"):\n                b.append(f"gate floor {n}")',
     '            if n.startswith("k1_fl_"):\n                b.append(f"gate floor {n.replace(\'_fl_\', \'_f0_\')}")', [KC],
     "the floor gate placed after the FL run"),
    ("m10_order", "kconfig.py", 'K1_ARMS = ("F0", "FL", "FH")', 'K1_ARMS = ("FH", "F0", "FL")', [KC],
     "FH first within a seed"),
    ("m10_pick_any_line", "kconfig.py", '            if r.get("reading") == "K0-g":\n', "            if True:\n", [KC],
     "g_K read from the last reading of any kind"),
    ("m10_queue_lacks_gate", "queue_k.sh", "        gate) read -r kind run", "        gates) read -r kind run", [KC],
     "the plans hold a verb the queue does not run"),
]


def main(argv=None) -> int:
    MK.M = M
    return MK.main(argv)


if __name__ == "__main__":
    sys.exit(main())
