#!/bin/bash
# queue_screens2.sh: run a SCREENS2 (batch 2) plan on the PC, one GPU job at a time (experiments/SCREENS2.txt ORDER,
# B9). Normally started detached by launch_screens2.sh or screens2_waiter.sh; never tied to an SSH session.
#
#   bash queue_screens2.sh --code CODE_ROOT --plan PLAN_FILE
#
# Batch 1's queue_screens.sh (not edited) with batch 2's own state, so batch 1's CURRENT, log and marks are untouched:
#   1. Outputs under ~/planck/runs/SCREENS2/: <run>/, queue_screens2.txt (this log), status.jsonl, preflight/, check/,
#      marks/ ("mark TEXT" writes marks/<TEXT, spaces as _>; "wait_mark SCREENS2 TEXT" reads it: batch 1's form, so
#      the start mark is marks/SCREENS2_PRECONDITIONS_OK), code_sha256_*.txt, queue.lock.
#   2. "train NAME" finds the config with qlib_screens2.sh cfg_for2 and runs screens2.py check on it (check2: B2,
#      the RC-12 GUARD, C1-b, the C6 hook, seeds 1 and 101..105, 106..110 and replays only as a recorded look-1
#      extension allows, the 2% rule). A refusal stops the queue.
#   3. Before a run trains: its fingerprint.json (fingerprint2.py; a resume at another fingerprint stops the queue),
#      and for a look-2 run the replay gate (fingerprint2.py gate: base2_s101's and its own s101 run's replays at this
#      fingerprint, SCORED). While it trains: gpu_sampler2.py writes gpu_others.jsonl (S017's Q2: non-lock GPU
#      processes; every run has it).
#   4. After a run, an out_dir holding rc12_eval.jsonl stops the queue (the RC-12 GUARD, the run-directory half).
#   5. The dirty check and the code hash list cover experiments/screens and batch 2's screen directories.
# Everything else is batch 1's: queue_lib.sh (PAUSE / STOP / 75 C / 25 GB guards, gpu.lock per run with flock -w 7200
# for training plus scoring, preflight.py --strict, train.py --require-committed, one resume after a crash, a
# non-finite loss = DIVERGED, never resumed) and qlib_screens.sh's durable scoring and cut counting (score_screens,
# qrun_set, qrun_clear, cut_count: SCREENS DEVIATION 1). Plan lines: train NAME | mark TEXT | wait_mark EXP TEXT |
# stop. Exit: 0 plan finished or "stop"; 1 the queue stopped (see the log); 2 usage.
set -u
EXP=SCREENS2; CODE=; PLAN=
while [ $# -gt 0 ]; do
    case $1 in
        --code) CODE=$2; shift 2;; --plan) PLAN=$2; shift 2;;
        *) echo "unknown argument $1"; exit 2;;
    esac
done
[ -n "$CODE" ] && [ -f "$PLAN" ] || { echo "usage: queue_screens2.sh --code CODE_ROOT --plan PLAN_FILE"; exit 2; }
CODE=$(cd "$CODE" && pwd); PLAN=$(cd "$(dirname "$PLAN")" && pwd)/$(basename "$PLAN")
. "$CODE/experiments/E2_lr_transfer/queue_lib.sh"
. "$CODE/experiments/screens/qlib_screens.sh"
. "$CODE/experiments/screens/qlib_screens2.sh"
SX=$CODE/experiments/screens
OUT=$P/runs/$EXP
mkdir -p "$OUT/marks" "$OUT/preflight" "$OUT/check" "$P/logs"
exec 8>"$OUT/queue.lock"
flock -n 8 || { echo "another $EXP queue is running"; exit 2; }
exec >> "$OUT/queue_screens2.txt" 2>&1
slug() { echo "$*" | tr -c 'A-Za-z0-9\n' '_'; }
status() { echo "{\"time\": \"$(date '+%FT%T')\", \"exp\": \"$EXP\", \"run\": \"$1\", \"outcome\": \"$2\"}" >> "$OUT/status.jsonl"; }
pyfield() {
    $PY -c 'import json,sys; r=json.load(open(sys.argv[1]))["runs"][0]; print(eval(sys.argv[2]))' "$1" "$2" 2>/dev/null
}

REF=$(git -C "$CODE" rev-parse HEAD 2>/dev/null) || { qlog "refusing: $CODE is not a git checkout"; exit 1; }
DIRTY=$(cd "$CODE" && git status --porcelain -- harness data_prep tokenizer corpus experiments/E2_lr_transfer \
    experiments/screens experiments/S009_* experiments/S01?_* experiments/S02?_* 2>/dev/null)
[ -z "$DIRTY" ] || { qlog "refusing: uncommitted changes in the code checkout:"; echo "$DIRTY" | head; exit 1; }
link_root
HASHES=$OUT/code_sha256_$(date +%Y%m%d_%H%M%S).txt
code_hashes_screens2 "$HASHES"
qlog "queue start: exp $EXP, plan $(basename "$PLAN") (sha256 $(sha256sum "$PLAN" | cut -c1-16)), code commit $REF"

do_train() {   # 0 = go on with the plan, 1 = the queue stops
    local name=$1 cfg out=$OUT/$1 rc heat=0 mode why
    cfg=$(cfg_for2 "$name") || { qlog "no single config for $name (cfg_for2)"; return 1; }
    if [ -e "$out/DIVERGED" ] || [ -e "$out/GAP" ] || [ -e "$out/SCORED" ]; then
        qlog "skip $name (already $(ls "$out" | grep -E '^(DIVERGED|GAP|SCORED)$' | head -1))"; return 0
    fi
    cut_count "$out"
    [ $? = 2 ] && { status "$name" gap; return 0; }
    ( cd "$SX" && $PY screens2.py check "$name" ) > "$OUT/check/$name.txt" 2>&1 || {
        qlog "screens2 check refused $name: $(grep -v '^ok' "$OUT/check/$name.txt" | head -3 | tr '\n' ' ')"; return 1; }
    mkdir -p "$out"
    fingerprint "$out" 2>> "$out/fingerprint.err"; rc=$?
    if [ $rc = 4 ]; then
        qlog "LOOK-2 ENVIRONMENT: $name's fingerprint changed since it last trained (fingerprint.err): FLAG, queue stops"
        return 1
    elif [ $rc != 0 ]; then
        qlog "fingerprint2.py failed for $name (exit $rc, fingerprint.err): queue stops"; return 1
    fi
    why=$($PY "$SX/fingerprint2.py" gate "$OUT" "$name") || { qlog "look-2 gate refused $name: $why"; return 1; }
    while :; do
        guards || return 1
        gpu_lock || return 1
        if ! $PY "$E2DIR/preflight.py" "$cfg" --code "$CODE" --strict --out "$OUT/preflight/$name.json" > /dev/null; then
            qlog "preflight refused $name: $(pyfield "$OUT/preflight/$name.json" '"; ".join(r["refusals"])')"
            gpu_unlock; return 1
        fi
        mode=$(pyfield "$OUT/preflight/$name.json" 'r["schedule"]["mode"]')
        [ "$mode" = trunk ] && { qlog "refusing $name: batch 2 has no trunk runs"; gpu_unlock; return 1; }
        qrun_set "$out" || { qlog "cannot write $name/QRUN"; gpu_unlock; return 1; }
        sampler_start "$out" "$cfg"
        train_run "$cfg" "$out" --require-committed; rc=$?
        sampler_stop "$out"
        qrun_clear "$out"
        if [ $rc = 14 ]; then
            gpu_unlock; heat=$((heat + 1))
            [ $heat -le 5 ] || { qlog "$name stopped for heat 6 times: queue stops"; return 1; }
            continue
        fi
        break
    done
    if [ -e "$out/rc12_eval.jsonl" ]; then
        qlog "RC-12 GUARD: $name wrote rc12_eval.jsonl (RC-12 scored before the lock): queue stops"
        status "$name" "rc12 guard"; gpu_unlock; return 1
    fi
    case $rc in
        0)  if score_screens "$out"; then status "$name" "done and scored"; else gpu_unlock; return 1; fi ;;
        10) status "$name" diverged ;;
        11) status "$name" gap ;;
        *)  gpu_unlock; return 1 ;;
    esac
    gpu_unlock
    return 0
}

exec 3< "$PLAN"                       # the plan on fd 3 (bash 3.2: no mapfile), so a run's stdin is never the plan
while IFS= read -r line <&3 || [ -n "$line" ]; do
    read -r cmd rest <<< "$line"
    case $cmd in
        ''|'#'*) continue ;;
        train) do_train "$rest" || { qlog "queue stops at: train $rest"; exit 1; } ;;
        mark) qlog "MARK $rest"; touch "$OUT/marks/$(slug "$rest")" ;;
        wait_mark)
            read -r ex text <<< "$rest"; said=0
            while [ ! -e "$P/runs/$ex/marks/$(slug "$text")" ]; do
                [ -e "$P/STOP" ] && { qlog "STOP while waiting for $ex: $text"; exit 1; }
                [ $said = 1 ] || qlog "waiting for $ex to record: $text"; said=1; sleep "$QWAIT"
            done
            qlog "seen $ex: $text" ;;
        stop) qlog "plan says stop"; exit 0 ;;
        *) qlog "bad plan line: $line"; exit 2 ;;
    esac
done
exec 3<&-
qlog "plan finished: $(basename "$PLAN")"
exit 0
