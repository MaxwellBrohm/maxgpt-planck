#!/bin/bash
# s2cuda.sh: batch 2's CUDA checks on the PC (experiments/SCREENS2.txt ORDER 0 and VERIFY FINDINGS N1 (b), (c); each new
# flag's eager smoke). Started by pcdetach.sh; two tarballs and a sums file sit beside it in planck-kit, made on the Mac by
# experiments/screens/pc2/make_s2cuda_kit.sh from COMMITTED trees (git archive):
#   s2cuda_ref.tgz   77ab43f (harness, data_prep, tokenizer, corpus): the tree every batch 1 and E3 reference ran on
#   s2cuda_new.tgz   the batch 2 launch commit, the whole repo export (harness, data_prep, tokenizer, corpus, experiments)
#   s2cuda.sha256    sha256sum -c lines for both; a mismatch stops the run before the lock
# In ONE gpu.lock hold, each step logged as "RESULT <step> rc N":
#   A  flag-off parity: new/harness/default_parity.py --ref ref/harness --new new/harness --device cuda   wants PASS
#      (bf16, deterministic algorithms, 24 steps, varlen and batched: every batch 2 flag absent, as in every BASE run)
#   B  its mutant: new tree with one RNG draw added at model build on every arm (b2_offpath_init_drift)   wants FAIL
#      (rc 1 AND the "[default_parity] FAIL" line: default_parity also exits 1 on a traceback, and a crashed mutant tree
#      is no catch; 2026-11-22, port review note 4)
#   C  CUDA unit tests of the new tree: harness/test_screen2_cuda.py and test_s3_docattn.py (the real flash varlen
#      kernel on every batch 2 arm incl. S019's and S020's; the bitwise leak probes; the startup self-test; S021's bf16
#      against fp32 on the mask engine, its leak probes, varlen refused, chunked fp32 on CUDA against fp64)   wants 0
#      then, in its own process (CUBLAS_WORKSPACE_CONFIG before any cuBLAS handle), test_screen2_path_speed.py: S021's
#      faster PaTH form against the 11-21 one, BITWISE on CUDA and the CPU (2026-11-30, review nit 1). Each case runs
#      the 11-21 form twice first, so a red case says "BITS NONDETERMINISTIC" (the old form did not repeat on this GPU:
#      undecided) or "BITS CHANGED" (it repeated and the new form differs: a real change). "RESULT C bits" counts each;
#      wants rc 0 and no CUDA case skipped (a skip there means the bits were never compared on the GPU)
#   C2 test_order0_cuda.py: attn_diag's rebuild equals each module on CUDA for every testutil arm (S021 included)
#      wants 0
#   D  eager smokes (smoke2.py, labelled smoke, never read): S019 s019_ac, s019_acd and S020 s020_raw, s020_post, s020_kv
#      at g 1, seed 1, 300 steps; S017 s017_span at g 1 to step 3,830 (past its switch at 3,815: N1 (b))   wants pass
#      each (mem_fit ok, self-test, finite falling loss; for S017 the switch reached)
#   E  S021's ENGINE (its notes: the smoke decides m8 or m4, logged by an ENGINE2 edit before any S021 g-check):
#      screens2.py smoke S021.path --setting m8 writes s021_path_g1_s1 and base2m8_s101 in this scratch copy; both
#      smoked 300 steps; if the arm's mem_fit is not ok at m8, the same at m4. "RESULT E setting m8|m4|none"; none
#      (neither fits, or a non-finite or non-falling loss) is a FLAG for S021, never a cut
# Guards: ~/planck/STOP, 40 GB free on /, flock -w 7200 on ~/planck/locks/gpu.lock (a 2 h wait is logged and waited
# again, at most 12 times), then under the lock GPU above 75 C or more than 3,000 MiB in use releases it and waits 60 s,
# at most 30 times (queue_lib.sh gpu_lock's bound; 2026-11-22, port review note 5), then the run stops.
# Each step under timeout. Never touches ~/planck/runs or ~/video-editor*: the smokes run in a scratch copy whose
# planck_root holds only links to ~/planck/data. Log: ~/planck/logs/s2cuda.log; results JSON under the scratch dir's
# results/; last line "DONE ok" (A pass, B fail, C 0, every D pass) or "DONE NOT OK" (each RESULT line says which).
exec > "$HOME/planck/logs/s2cuda.log" 2>&1
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
P=$HOME/planck
PY=$P/venv/bin/python
LOCK=$P/locks/gpu.lock
W=$P/dev/s2cuda_$(date +%Y%m%d_%H%M%S)
GWAIT=${S2CUDA_GPU_WAIT_S:-60}   # the hot/busy GPU wait (tests shorten it)
say() { echo "$(date '+%F %T') $*"; }
die() { say "STOP: $*"; say "DONE NOT OK"; exit 1; }

say "s2cuda start; kit $(basename "$KIT"); work $(basename "$W")"
[ -e "$P/STOP" ] && die "~/planck/STOP present"
avail=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
[ "${avail:-0}" -ge 40 ] || die "under 40 GB free on / (${avail} GB)"
(cd "$KIT" && sha256sum -c s2cuda.sha256) || die "tarball sha256 mismatch"
mkdir -p "$W/ref" "$W/new" "$W/results" || die "mkdir"
tar -xzf "$KIT/s2cuda_ref.tgz" -C "$W/ref" || die "untar ref"
tar -xzf "$KIT/s2cuda_new.tgz" -C "$W/new" || die "untar new"
say "ref commit $(cat "$W/ref/COMMIT"); new commit $(cat "$W/new/COMMIT")"
"$PY" -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda)"
cp -a "$W/new" "$W/mut_b" || die "copy for mutant B"
"$PY" - "$W/mut_b/harness/model.py" <<'EOF' || die "mutant B"
import sys
p = sys.argv[1]
old = "        cos, sin = precompute_rope(cfg.head_dim, cfg.seq_len + cfg.meta_tokens, cfg.rope_theta)"
t = open(p).read()
if t.count(old) != 1:
    sys.exit(f"old text occurs {t.count(old)} times")
open(p, "w").write(t.replace(old, "        torch.rand(1)\n" + old))
EOF
ROOTD=$W/new/planck_root                            # the configs' ../../../planck_root: scratch, data linked
mkdir -p "$ROOTD/runs" && ln -s "$P/data" "$ROOTD/data" || die "scratch planck_root"

exec 9> "$LOCK" || die "cannot open gpu.lock"
waits=0; busy=0
while :; do
    [ -e "$P/STOP" ] && die "~/planck/STOP present"
    say "waiting for gpu.lock"
    if ! flock -w 7200 9; then
        waits=$((waits + 1)); say "gpu.lock not free after 2 h ($waits)"
        [ $waits -ge 12 ] && die "12 lock waits of 2 h"
        continue
    fi
    read -r temp used <<< "$(nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')"
    if [ "${temp:-99}" -gt 75 ] || [ "${used:-99999}" -gt 3000 ]; then
        busy=$((busy + 1)); say "gpu.lock held but GPU ${temp} C, ${used} MiB in use ($busy of 30): release, wait ${GWAIT} s"
        flock -u 9
        [ $busy -ge 30 ] && die "GPU hot or busy at 30 checks under the lock"
        sleep "$GWAIT"; continue
    fi
    say "gpu.lock held (GPU ${temp} C, ${used} MiB in use)"
    break
done

ok=1
cd "$W/new/harness" || die "cd"
timeout 3600 "$PY" default_parity.py --ref "$W/ref/harness" --new "$W/new/harness" --device cuda --work "$W/pA" \
    > "$W/results/A.txt" 2>&1; rc=$?; say "RESULT A rc $rc (want 0) $(tail -1 "$W/results/A.txt")"; [ $rc = 0 ] || ok=0
timeout 3600 "$PY" default_parity.py --ref "$W/ref/harness" --new "$W/mut_b/harness" --device cuda --work "$W/pB" \
    > "$W/results/B.txt" 2>&1; rc=$?; say "RESULT B rc $rc (want 1 and a FAIL line) $(tail -1 "$W/results/B.txt")"
[ $rc = 1 ] && grep -qx '\[default_parity\] FAIL' "$W/results/B.txt" || ok=0
timeout 5400 "$PY" -m pytest -q -p no:cacheprovider test_screen2_cuda.py test_s3_docattn.py > "$W/results/C.txt" 2>&1
rc=$?; say "RESULT C rc $rc (want 0) $(tail -1 "$W/results/C.txt")"; [ $rc = 0 ] || ok=0
timeout 1800 "$PY" -m pytest -q -p no:cacheprovider -rs test_screen2_path_speed.py > "$W/results/C_bits.txt" 2>&1
rc=$?; nch=$(grep -c '^E .*AssertionError: BITS CHANGED' "$W/results/C_bits.txt")
nnd=$(grep -c '^E .*AssertionError: BITS NONDETERMINISTIC' "$W/results/C_bits.txt")
nsk=$(grep -c 'CUDA only' "$W/results/C_bits.txt")
say "RESULT C bits rc $rc (want 0) changed $nch nondeterministic $nnd cuda-skips $nsk (want 0 0 0) $(tail -1 "$W/results/C_bits.txt")"
[ $rc = 0 ] || ok=0
[ "$nsk" = 0 ] || ok=0
timeout 3600 "$PY" -m pytest -q -p no:cacheprovider test_order0_cuda.py > "$W/results/C2.txt" 2>&1
rc=$?; say "RESULT C2 rc $rc (want 0) $(tail -1 "$W/results/C2.txt")"; [ $rc = 0 ] || ok=0
cd "$W/new/experiments/screens" || die "cd screens"
smoke() {   # smoke CONFIG_REL STEPS
    local n; n=$(basename "$1" .yaml)
    timeout 3600 "$PY" smoke2.py "$W/new/experiments/$1" --scratch "$W/new" --steps "$2" --out "$W/results/D_$n.json" \
        > "$W/results/D_$n.txt" 2>&1
    rc=$?; say "RESULT D $n rc $rc (want 0) $(tail -1 "$W/results/D_$n.txt")"; [ $rc = 0 ] || ok=0
}
for a in S019_canon_acd/configs/s019_ac_g1_s1.yaml S019_canon_acd/configs/s019_acd_g1_s1.yaml \
         S020_smear_forms/configs/s020_raw_g1_s1.yaml S020_smear_forms/configs/s020_post_g1_s1.yaml \
         S020_smear_forms/configs/s020_kv_g1_s1.yaml; do
    smoke "$a" 300
done
smoke S017_seqlen_curr/configs/s017_span_g1_s1.yaml 3830
s021=none
for st in m8 m4; do        # S021's ENGINE: the registered plan m8, then m4 only if the arm does not fit at m8
    rm -f "$W/new/experiments/S021_path_attn/configs/s021_path_g1_s1.yaml" "$W/new/experiments/screens/configs2/base2${st}_s101.yaml"
    rm -rf "$ROOTD/runs/SCREENS2/s021_path_g1_s1"   # 2026-11-22: the m8 smoke's run dir made smoke2.py refuse m4 (tests/test_s2cuda_dry.py)
    "$PY" screens2.py smoke S021.path --setting "$st" > "$W/results/E_$st.txt" 2>&1 || { say "RESULT E $st configs refused"; break; }
    okb=$ok
    smoke S021_path_attn/configs/s021_path_g1_s1.yaml 300
    mv "$W/results/D_s021_path_g1_s1.json" "$W/results/E_${st}_s021_path.json" 2>/dev/null
    smoke screens/configs2/base2${st}_s101.yaml 300
    fit=$("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['mem_fit'], d['losses_finite'], d['loss_falling'])" \
        "$W/results/E_${st}_s021_path.json" 2>/dev/null)
    say "RESULT E $st arm: mem_fit finite falling = $fit"
    if [ "$fit" = "ok True True" ]; then s021=$st; break; fi
    ok=$okb                # an m8 that does not fit is the registered path to m4, not a failed step
done
say "RESULT E setting $s021 (want m8 or m4; none is a FLAG for S021)"
[ "$s021" = none ] && ok=0
flock -u 9
say "gpu.lock released"
[ $ok = 1 ] && say "DONE ok" || say "DONE NOT OK"
