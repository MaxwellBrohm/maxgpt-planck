#!/bin/bash
# screens2_waiter.sh: batch 2's queue watcher (SCREENS2 ORDER; chain_waiter.sh's and robust_waiter.sh's relaunch rule).
#   bash screens2_waiter.sh CLONE PLAN          (launch_screens2.sh execs it; PLAN a name in CLONE's plans2/)
# One process: it runs CLONE's queue_screens2.sh on plans2/PLAN.txt in the foreground; when the queue ends it reads
# ~/planck/runs/SCREENS2/queue_screens2.txt after that queue's start line and decides:
#   DONE     "plan finished: PLAN.txt" (or "plan says stop"): exit 0.
#   AGAIN    "queue stops at:" right after "gpu.lock not free after 2 h" (another Planck queue held the card): the
#            queue again from the same clone and plan, at most MAXR (48) times. The queue skips scored runs and
#            train.py resumes a cut one, so nothing runs twice.
#   GIVEUP   any other end (STOP, a refusal, a FLAG, a scoring failure, heat six times, no start line): exit 1, for a
#            person (the log says why).
# A cancel file (~/planck/logs/screens2_waiter.CANCEL) or ~/planck/STOP stops it before a relaunch. One waiter at a time
# (flock on ~/planck/logs/screens2_waiter.lock, closed for the queue). A reboot kills it: the boot resume (FOR OTHER
# WORKFLOWS: a 45_screens2.sh in pc/wsl/boot.d, experiments/screens/boot2/45_screens2.sh is its tested draft) restarts a
# cut queue; run launch_screens2.sh again to watch it. S2_* variables exist for the tests only.
P=${S2_HOME:-$HOME/planck}
LOGD=$P/logs; QLOG=$P/runs/SCREENS2/queue_screens2.txt
MAXR=${S2_MAXR:-48}
TS='[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}'

say() { echo "$(date '+%F %T') $*"; }

decide() {     # decide PLAN STARTS_BEFORE: DONE, AGAIN or GIVEUP <why>, from the queue log after the newest start line
    local plan=$1 before=$2 n tail last prev
    [ -f "$QLOG" ] || { echo "GIVEUP no queue log"; return; }
    n=$(tr -d '\000' < "$QLOG" | grep -anE "^$TS queue start: exp SCREENS2, plan " | tail -1 | cut -d: -f1)
    [ -n "$n" ] && [ "$(tr -d '\000' < "$QLOG" | grep -acE "^$TS queue start: exp SCREENS2, plan ")" -gt "$before" ] || {
        echo "GIVEUP the queue logged no new start line (it refused before starting: see the launch log)"; return; }
    tail=$(tr -d '\000' < "$QLOG" | tail -n +$((n + 1)) | grep -av '^[[:space:]]*$')
    last=$(printf '%s\n' "$tail" | tail -1)
    prev=$(printf '%s\n' "$tail" | tail -2 | head -1)
    case $last in
        *" plan finished: $plan.txt"|*" plan says stop") echo "DONE [$last]"; return ;;
        *" queue stops at: "*)
            if printf '%s\n' "$prev" | grep -aqE "^$TS gpu.lock not free after 2 h$"; then echo "AGAIN [$last]"; return; fi ;;
    esac
    echo "GIVEUP [$prev] [$last]"
}

main() {
    set -u
    local Q=$1 PLAN=$2 n=0 r before
    mkdir -p "$LOGD" "$P/runs/SCREENS2"
    exec >> "$LOGD/screens2_waiter.log" 2>&1
    exec 7>> "$LOGD/screens2_waiter.lock"
    flock -n 7 || { say "another screens2_waiter holds the lock: exiting"; exit 1; }
    [ -f "$Q/experiments/screens/plans2/$PLAN.txt" ] || { say "GIVEUP: no plans2/$PLAN.txt in $Q"; exit 1; }
    say "=== screens2_waiter (pid $$): plan $PLAN from $Q"
    while :; do
        [ -e "$LOGD/screens2_waiter.CANCEL" ] && { say "GIVEUP: the cancel file exists"; exit 1; }
        [ -e "$P/STOP" ] && { say "GIVEUP: $P/STOP exists"; exit 1; }
        before=$( [ -f "$QLOG" ] && tr -d '\000' < "$QLOG" | grep -acE "^$TS queue start: exp SCREENS2, plan " || echo 0)
        bash "$Q/experiments/screens/queue_screens2.sh" --code "$Q" --plan "$Q/experiments/screens/plans2/$PLAN.txt" 7>&-
        say "queue ended, exit $?"
        r=$(decide "$PLAN" "$before")
        say "$r"
        case $r in
            DONE*) exit 0 ;;
            AGAIN*) n=$((n + 1))
                    [ "$n" -le "$MAXR" ] || { say "GIVEUP: $MAXR relaunches after 2 h gpu.lock waits"; exit 1; }
                    say "relaunch $n of $PLAN" ;;
            *) exit 1 ;;
        esac
    done
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi
