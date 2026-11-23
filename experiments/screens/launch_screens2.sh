#!/bin/bash
# launch_screens2.sh: start batch 2's queue on the PC through its watcher, detached from any SSH session (SCREENS2 ORDER;
# launch_screens.sh's steps with batch 2's own bundle, plan pointer and log). Self-contained: pcdetach.sh copies only
# this file to the PC and runs it in WSL with no arguments. From the Mac, after the commit:
#   git bundle create planck-kit/planck_screens2.bundle main   (sent with pc/mac's kit tools; its own name, never
#                                                              planck.bundle, so no other queue's kit is replaced)
#   pcdetach.sh experiments/screens/launch_screens2.sh
# It clones the bundle's main into ~/planck/qcode/<commit12> (a directory only queues use), reads
# experiments/screens/plans2/CURRENT2 there (batch 1's plans/CURRENT is never read or written), and execs that clone's
# screens2_waiter.sh, which runs queue_screens2.sh on the plan and relaunches it after a 2 h gpu.lock wait. Logs:
# ~/planck/logs/launch_screens2.log, ~/planck/logs/screens2_waiter.log, ~/planck/runs/SCREENS2/queue_screens2.txt.
# Stop: touch ~/planck/STOP (the running train.py checkpoints and exits) or ~/planck/logs/screens2_waiter.CANCEL.
exec >> "$HOME/planck/logs/launch_screens2.log" 2>&1
set -eu
XREL=experiments/screens
echo "=== launch SCREENS2 $(date '+%F %T')"
W=$(cmd.exe /c 'echo %USERNAME%' 2>/dev/null | tr -d '\r')
B=${S2_BUNDLE:-/mnt/c/Users/$W/planck-kit/planck_screens2.bundle}
[ -f "$B" ] || { echo "no planck_screens2.bundle in planck-kit"; exit 1; }
REF=$(git bundle list-heads "$B" refs/heads/main | cut -d' ' -f1)
[ -n "$REF" ] || { echo "the bundle has no main"; exit 1; }
Q=$HOME/planck/qcode/${REF:0:12}
[ -d "$Q/.git" ] || git clone -q "$B" "$Q"
git -C "$Q" checkout -q "$REF"
PLAN=$(grep -v '^#' "$Q/$XREL/plans2/CURRENT2" | head -1 | tr -d '[:space:]')
[ -f "$Q/$XREL/plans2/$PLAN.txt" ] || { echo "plans2/CURRENT2 names [$PLAN], no such plan"; exit 1; }
echo "code $REF in qcode/${REF:0:12}, plan $PLAN"
exec bash "$Q/$XREL/screens2_waiter.sh" "$Q" "$PLAN"
