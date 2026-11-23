# qlib_screens2.sh: batch 2's additions to E2's queue_lib.sh and batch 1's qlib_screens.sh (sourced by queue_screens2.sh
# after both; bash 3.2 compatible, so the Mac tests run it). Needs CODE. experiments/SCREENS2.txt ORDER, B9,
# SEQUENTIAL RULE (LOOK-2 ENVIRONMENT), S017's notes Q2.
#
# cfg_for2 NAME: the one config of a SCREENS2 run: experiments/screens/configs2 (batch 2's BASE runs) or a batch 2
#   screen's configs (experiments/S009_*, S01?_*, S02?_*; never a batch 1 directory). Prints the path; returns 1 (and
#   prints nothing) unless exactly one file matches.
cfg_for2() {
    local n=0 hit= f
    for f in "$CODE"/experiments/screens/configs2/"$1".yaml "$CODE"/experiments/S009_*/configs/"$1".yaml \
             "$CODE"/experiments/S01?_*/configs/"$1".yaml "$CODE"/experiments/S02?_*/configs/"$1".yaml; do
        [ -f "$f" ] || continue
        n=$((n + 1)); hit=$f
    done
    [ "$n" = 1 ] || return 1
    echo "$hit"
}

# code_hashes_screens2 DEST: E2 FIXED 2's code list plus experiments/screens and batch 2's screen directories.
code_hashes_screens2() {
    ( cd "$CODE" && find harness data_prep experiments/E2_lr_transfer experiments/screens experiments/S009_* \
        experiments/S01?_* experiments/S02?_* tokenizer corpus \( -name '*.py' -o -name '*.yaml' -o -name '*.sh' \
        -o -name '*.txt' -o -name '*.json' \) 2>/dev/null | grep -v __pycache__ | sort | xargs sha256sum ) > "$1"
}

# sampler_start OUT_DIR CFG / sampler_stop OUT_DIR: gpu_sampler2.py beside a run (S017's Q2: non-lock GPU processes);
# its output is OUT_DIR/gpu_others.jsonl. Stopping writes SAMPLER_STOP and waits for the sampler to end.
sampler_start() {
    rm -f "$1/SAMPLER_STOP"
    $PY "$SX/gpu_sampler2.py" "$1" --own "$2" --every "${SAMPLER_EVERY:-30}" --smi "$SMI" >> "$1/sampler.err" 2>&1 &
    SAMPLER_PID=$!
}
sampler_stop() {
    touch "$1/SAMPLER_STOP"
    [ -n "${SAMPLER_PID:-}" ] && wait "$SAMPLER_PID" 2>/dev/null
    SAMPLER_PID=
}

# fingerprint OUT_DIR: LOOK-2 ENVIRONMENT's fingerprint.json (fingerprint2.py); a resume at another fingerprint is a FLAG
# (exit 4: the queue stops before training).
fingerprint() {
    $PY "$SX/fingerprint2.py" write "$1" --code "$CODE" --hashes "$HASHES"
}
