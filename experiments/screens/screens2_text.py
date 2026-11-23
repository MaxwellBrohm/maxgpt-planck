"""The prereg.yaml text screens2.py writes into each batch 2 config directory (the harness gate: train.py refuses a run
without it). A summary only: experiments/SCREENS2.txt and the screen's notes.txt at the same commit govern, and the
text says so. Rewritten 2026-10-19 to the SEQUENTIAL RULE (SCREENS2 STILL OWED: the old text read "INCONCLUSIVE (final
at k 5, B4 (5))", t(0.975) as the only threshold and "Holm over batch 2's 13 contrasts")."""
from __future__ import annotations

PREREG = """# {sid} pre-registration for the harness gate (train.py refuses a run without it; the queue passes
# --require-committed, so it must be committed unchanged). {source}
id: {sid}
hypothesis: >-
  {hyp}
metric: >-
  F(CHAT) = data_prep/bpb.py bits per byte of the run's FINAL checkpoint on the oasst2 eval set (eval sets v0, fp32, batch 16384 tokens, all windows); guard F(PROSE) = cccc + gutenberg + wikimedia pooled (SCREENS2.txt B5, as SCREENS C5). Seed-1 runs only select an LR (B3) and are never in a paired analysis.
decision_rule: >-
  SCREENS2.txt B4 and B7 with its SEQUENTIAL RULE (as SCREENS C7, read as two looks): d_s = F_arm,s - F_ref,s at paired seeds; class by contrast (SIA u x SD_d df 7, new init sqrt(2) x sigma_init df 4; no batch 2 contrast is same init, S017 is SIA). Look 1 at seeds 101..105: F(CHAT) at thr = c1 x SD_ref / sqrt(k) (Lan-DeMets Pocock-type spending, 0.025 per direction) with every d_s on one side; F(PROSE) guard at C7's t(0.975, df) at each look; EQUAL |dbar| + thr < 1% of the reference's mean; B4 (3) per-arm noise checks at each look and, for SIA, ONE pooled check on the complete pool of look-1 residuals at a Monte Carlo bound, a failure re-read under B4 (3)'s FLOOR and labelled underpowered. A contrast INCONCLUSIVE at look 1 runs seeds 106..110 for its arm and its reference and is read once more at k 10 at c2 with 9 of 10 d_s on one side, final; every other look-1 verdict is final. NOMINATE, REJECT, TIE, GUARD-FAIL, INCONCLUSIVE; a diverged arm seed scores +inf. Holm over batch 2's 19 contrasts reported beside each (a look-2 contrast with its stagewise p); Tier 0 after the lock read once on seeds 101..105.
"""
SOURCE_ARM = ("The full pre-registration is {notes} and\n# experiments/SCREENS2.txt (B1-B9) AT THE SAME COMMIT; "
              "where this summary and those files differ, they govern.")
SOURCE_BASE = ("The full pre-registration is experiments/SCREENS2.txt (B1, with\n# B2-B9) AT THE SAME COMMIT; "
               "where this summary and that file differ, it governs.")   # one file, named once (verify D2)
HYP = {"S009": "Does sharing W_q/W_k between layer pairs, with the saving spent on SwiGLU width 552 at exactly BASE's total, change held-out chat bpb at 5M, 250M slots? (LEDGER P-110)",
       "S010": "At equal total, does a ReLU-squared MLP (hidden 732) change held-out chat bpb against SwiGLU 488 at 5M? (LEDGER P-172)",
       "S011": "Do learnable row and column multipliers on every block matrix change held-out chat bpb at 5M? (LEDGER P-173)",
       "S012": "Does TOP's listwise auxiliary loss (training-only head, W 2048, weight 1) change held-out chat bpb read from the next-token head at 5M? (LEDGER P-174)",
       "S013": "Does DenseFormer DWA (arm dwa), or dynamic hyper-connections with 4 streams (arm hc4), change held-out chat bpb at 5M? Two contrasts. (LEDGER P-112)",
       "S014": "Do role segment embeddings derived from the role tokens change held-out chat bpb at 5M? (LEDGER P-023, the 5M proxy; gates nothing)",
       "S015": "Do 128 learned meta tokens prepended to every document change held-out chat bpb at 5M? (LEDGER P-175; gates nothing)",
       "S016": "Does a 2-component mixture of softmaxes with tanh contexts over the tied head change held-out chat bpb at 5M? (LEDGER P-113)",
       "S017": "Does an attention span of 1024 for the first half of training, then 2048, on BASE's token stream change held-out chat bpb at 5M (and by how much does it cut training time)? (LEDGER P-108)",
       "S018": "With one layer fewer (7), what does the layer cost (D1 base7 vs BASE), what does the smear do at 7 layers (D2 smear7 vs base7) and does the 7-layer smeared model match BASE (D3)? (LEDGER P-024's depth half)",
       "S019": "Does Canon site D (inside the SwiGLU, on its gate and up branches) add to Canon-AC (E1 s019_acd vs s019_ac), and does Canon-ACD change held-out chat bpb against BASE (E2) at 5M? Two contrasts. (LEDGER P-148)",
       "S020": "Do two other forms of S007's smear change held-out chat bpb at 5M: the smear after QK-norm (V1 s020_post vs BASE), the value smear added to S007's key smear (V2 s020_kv vs s020_raw), and the KV form (V3 s020_kv vs BASE)? Three contrasts. (LEDGER P-024)",
       "S021": "Does PaTH attention in place of RoPE in every layer, at equal total (mlp_hidden 465), change held-out chat bpb against its own BASE at the mask engine at 5M? (LEDGER P-020, PaTH)",
       "BASE2": "Batch 2's own BASE runs (SCREENS2 B1 FRESH BASE RUNS): batch 1's BASE key for key (configs/screens_base.yaml), eager, at seeds 101..105 (106..110 for look 2), and an own BASE per engine/micro setting where an arm needs one (B4 (4))."}
