#!/bin/zsh
# make_s2cuda_kit.sh COMMIT: on the Mac, the kit s2cuda.sh needs, from COMMITTED trees only (git archive):
#   s2cuda_ref.tgz (77ab43f: harness, data_prep, tokenizer, corpus), s2cuda_new.tgz (COMMIT: harness, data_prep,
#   tokenizer, corpus and experiments), each with a COMMIT file; s2cuda.sha256; and s2cuda.sh, all
#   in OUT (a directory outside the repo). Copy the three kit files to the PC's planck-kit (as pcwsl.sh's scp does),
#   then on the Mac:  pcdetach.sh OUT/s2cuda.sh   (it copies the script beside them and runs it detached)
# Refuses a COMMIT whose tree lacks the batch 2 flags (harness/config.py without smear_value), the S019/S020 configs or
# S021's wiring (harness/path.py and its draw in model.py).
# 2026-11-22: every "<commit>:<path>" is written "${FULL}:path"; zsh reads "$FULL:h..." as its :h modifier (the dirname),
# so until then every commit was refused as having no batch 2 flags (tests/test_s2cuda_kit.py).
set -eu
COMMIT=${1:?usage: make_s2cuda_kit.sh COMMIT OUT}
OUT=${2:?usage: make_s2cuda_kit.sh COMMIT OUT}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
case $(cd "$(dirname "$OUT")" 2>/dev/null && pwd)/ in "$REPO"/*) echo "refusing: OUT is inside the repo"; exit 1;; esac
export DEVELOPER_DIR=/Library/Developer/CommandLineTools
G() { git -C "$REPO" "$@"; }
FULL=$(G rev-parse "$COMMIT^{commit}")
G show "${FULL}:harness/config.py" | grep -q smear_value || { echo "refusing: $FULL has no batch 2 flags"; exit 1; }
G cat-file -e "${FULL}:experiments/S020_smear_forms/configs/s020_kv_g1_s1.yaml" || { echo "refusing: no S020 configs"; exit 1; }
G cat-file -e "${FULL}:harness/path.py" && G show "${FULL}:harness/model.py" | grep -q "path.draw" || { echo "refusing: $FULL has no S021 PaTH wiring"; exit 1; }
REF=$(G rev-parse "77ab43f^{commit}")
T=$(mktemp -d)
mkdir -p "$T/ref" "$T/new" "$OUT"
G archive "$REF" harness data_prep tokenizer corpus | tar -x -C "$T/ref"
echo "$REF" > "$T/ref/COMMIT"
G archive "$FULL" harness data_prep tokenizer corpus experiments | tar -x -C "$T/new"
echo "$FULL" > "$T/new/COMMIT"
tar -czf "$OUT/s2cuda_ref.tgz" -C "$T/ref" .
tar -czf "$OUT/s2cuda_new.tgz" -C "$T/new" .
G show "${FULL}:experiments/screens/pc2/s2cuda.sh" > "$OUT/s2cuda.sh"   # the committed driver, never the working tree's
(cd "$OUT" && shasum -a 256 s2cuda_ref.tgz s2cuda_new.tgz > s2cuda.sha256)
rm -rf "$T"
echo "kit in $OUT for $FULL (ref $REF)"; cat "$OUT/s2cuda.sha256"
