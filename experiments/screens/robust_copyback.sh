#!/bin/bash
# robust_copyback.sh: the robustness copy-back (SCREENS.txt AMENDMENT SEEDS-103-105), run in WSL on the PC, in two
# phases (ROBUST_READ_STEPS.txt gives the order). Reads ~/planck/runs/SCREENS and ~/planck/qcode read only; opens no value.
#   bash robust_copyback.sh records    OUT made fresh, records only: queue_screens.txt (the queue's whole log),
#        code_lists/ (every code_sha256_*.txt the queue wrote at a start), queue_sha256.txt (sha256 of both, paths
#        relative to OUT), state.txt (queue and waiter log tails, the robust clones: each ~/planck/qcode/<commit12>/
#        holding experiments/screens/plans/robustness_k5.txt and its HEAD), rc12.txt (every run directory under
#        runs/SCREENS holding rc12_eval.jsonl), final_sha256.txt (the final checkpoint of each of the 33 robustness
#        runs that has one: the C6 robust group's 30 and s006_mtp_g1 at seeds 103 to 105) and no_final.txt ("<run>
#        <state>" for each of the 33 that has none; state DIVERGED, GAP, DIVERGED+GAP, none or absent). No value file,
#        no tar. robust_read.py record and check read these.
#   bash robust_copyback.sh runs       only after "check" passed on the Mac, and only into an OUT the records phase
#        wrote: adds robust_runs.tar (bpb.jsonl, diag.jsonl, log.jsonl, c6/*.json and any DIVERGED, GAP or
#        rc12_eval.jsonl of the 60 run directories the reading opens) and files_sha256.txt (each tarred file); changes
#        nothing else in OUT. These are the first value files.
# Anything else: a usage line, exit 2, nothing written. RUNS_ROOT and OUT may be set (default ~/planck/runs/SCREENS and
# ~/planck/robust_copy, outside every checkout: nothing is written beside this file). bash 3.2 and 5.x give the same
# files.
set -euo pipefail
usage() { echo "usage: robust_copyback.sh records|runs (ROBUST_READ_STEPS.txt)" >&2; exit 2; }
[ $# -eq 1 ] || usage
PHASE=$1
case $PHASE in records|runs) ;; *) usage ;; esac
R=${RUNS_ROOT:-$HOME/planck/runs/SCREENS}
OUT=${OUT:-$HOME/planck/robust_copy}
FINAL=final_00007630.pt
RECORDS="queue_screens.txt code_lists queue_sha256.txt state.txt rc12.txt final_sha256.txt no_final.txt"
runs=(); robust=()
for s in 101 102 103 104 105; do
  for a in base s005_base s001_nogate_g1 s002_novres_g1 s002_noqknorm_g1 s002_nonormscale_g1 s003_adamw_e3_r2 \
           s004_canonac_g1 s005_forget_g1 s006_mtp_g2 s006_mtp_g1 s007_smear_g1; do
    runs+=("${a}_s$s")
    case "$s:$a" in 10[345]:base|101:*|102:*) ;; *) robust+=("${a}_s$s") ;; esac      # the 33 the queue trained
  done
done

if [ "$PHASE" = records ]; then
  cd "$R"
  rm -rf "$OUT"; mkdir -p "$OUT/code_lists"
  : > "$OUT/rc12.txt"
  for d in */; do if [ -e "${d}rc12_eval.jsonl" ]; then echo "${d%/}" >> "$OUT/rc12.txt"; fi; done
  : > "$OUT/final_sha256.txt"; : > "$OUT/no_final.txt"
  nf=0
  for r in "${robust[@]}"; do
    if [ -f "$r/$FINAL" ]; then sha256sum "$r/$FINAL" >> "$OUT/final_sha256.txt"; continue; fi
    nf=$((nf + 1))
    if [ ! -d "$r" ]; then st=absent
    elif [ -e "$r/DIVERGED" ] && [ -e "$r/GAP" ]; then st=DIVERGED+GAP
    elif [ -e "$r/DIVERGED" ]; then st=DIVERGED
    elif [ -e "$r/GAP" ]; then st=GAP
    else st=none; fi
    echo "$r $st" >> "$OUT/no_final.txt"
  done
  cp "$R/queue_screens.txt" "$OUT/queue_screens.txt"
  nl=0
  for f in "$R"/code_sha256_*.txt; do if [ -e "$f" ]; then cp "$f" "$OUT/code_lists/"; nl=$((nl + 1)); fi; done
  ( cd "$OUT" && sha256sum queue_screens.txt && for f in code_lists/*; do if [ -e "$f" ]; then sha256sum "$f"; fi; done ) \
    > "$OUT/queue_sha256.txt"
  {
    echo "queue log tail:"; tail -n 3 "$R/queue_screens.txt" || true
    echo "robust waiter log tail:"; tail -n 3 "$HOME/planck/logs/robust_waiter.log" || true
    echo "robust clones:"; for q in "$HOME"/planck/qcode/*/; do
      if [ -f "${q}experiments/screens/plans/robustness_k5.txt" ]; then echo "$q $(git -C "$q" rev-parse HEAD)"; fi
    done
  } > "$OUT/state.txt" 2>&1
  echo "records: robust finals $((${#robust[@]} - nf)), no final $nf, rc12 dirs $(wc -l < "$OUT/rc12.txt" | tr -d ' ')," \
    "code lists $nl"
  exit 0
fi

for f in $RECORDS; do
  [ -e "$OUT/$f" ] || { echo "refused: $OUT/$f missing: run \"robust_copyback.sh records\" first" >&2; exit 1; }
done
cd "$R"
files=(); miss=0
for r in "${runs[@]}"; do
  if [ ! -d "$r" ]; then echo "MISSING $r"; miss=$((miss + 1)); continue; fi
  for f in bpb.jsonl diag.jsonl log.jsonl DIVERGED GAP rc12_eval.jsonl; do
    if [ -e "$r/$f" ]; then files+=("$r/$f"); fi
  done
  for f in "$r"/c6/*.json; do if [ -e "$f" ]; then files+=("$f"); fi; done
done
: > "$OUT/files_sha256.txt"
if [ ${#files[@]} -gt 0 ]; then
  sha256sum "${files[@]}" > "$OUT/files_sha256.txt"
  tar -cf "$OUT/robust_runs.tar" "${files[@]}"
else
  tar -cf "$OUT/robust_runs.tar" -T /dev/null
fi
echo "runs: ${#runs[@]}, missing $miss, files ${#files[@]}"
