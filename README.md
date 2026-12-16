# MaxGPT-Planck

**Goal: find the smallest language model that can hold a real multi-turn conversation.**

Not "answers a question." A conversation: it remembers what you told it several turns ago, takes
corrections ("actually, his name is Pickles"), keeps track of whose dog is whose, keeps following
an instruction you gave earlier, and does not loop. Planck is named after the Planck length, the
smallest size that still means something.

<!-- Max, 2026-10-02: took all recommendations in rc12/DECISIONS_FOR_MAX.md (item 15) -->
Tiny chat models already exist: released models from 90M to 350M work as loose chat models, and
hobby and lab models trained from scratch go down to about 5M. What no one has shown is a model
under 150M passing a strict multi-turn test, and on our test's dev split none of the 13 released chat
models we scored, from 90M to 2.6B, nor the 11 smaller public chat models from 5M to 75M we added,
nor five more public chat models from 56M to 2.6B scored on Nov 30, reaches any of its bars. Planck's bet is that
conversational skill is cheap in parameters and knowledge is what is expensive, so a model can
keep facts outside its weights (in its context, in notes, in a lookup) and spend its parameters on
the skill. The result we are after is a curve, not a single model: the same recipe at 5M, 10M, 20M,
30M, 60M and 150M total parameters (and 3M if 5M passes a Level A family on dev), with most of the
effort at 30M and under, each compared against much larger models on the same test.

## Results so far (RC-12 dev split, graders as of 2026-11-03)

RC-12 is "Real Chat, 12 turns" (coined 2026-09-23): 12-turn conversations in which the model's own earlier
replies stay in the history.

Every public chat model we scored fails; two closed frontier models run the same way pass. S7 is the state score
(0 to 100) over seven state families; Level R needs its 95% CI lower bound at 40 and PERSIST at 0.40. Template
render, three sampling seeds each, every reply from the model's own history. The three extra Falcon-H1-Tiny-90M
checkpoints we also scored (all under 3) are in [`rc12/logs/regrade_cap_20261103.jsonl`](rc12/logs/regrade_cap_20261103.jsonl),
with every model scored by then under the graders before the two Nov 3 amendments; the calibration and both amendments are in
[`rc12/FRONTIER.md`](rc12/FRONTIER.md), and one conversation side by side in
[`rc12/examples`](rc12/examples/corr-014-lfm2-vs-claude-haiku.md). The five rows marked (Nov 30) are public chat
models scored on 2026-11-30 under the graders of the lock; their scores are in [`prereg/RC-12.md`](prereg/RC-12.md).

| model | S7 [95% CI] | PERSIST | Level R |
|---|---|---|---|
| Claude Sonnet 5.5 (closed, API) | **65.51** [61.95, 68.90] | 0.748 | **met** |
| Claude Haiku 5.5 (closed, API) | **55.90** [51.78, 59.86] | 0.793 | **met** |
| *bar* | *40* (CI lower bound) | *0.40* | |
| *best mix of fixed-rule shortcuts (no model)* | *36.73* | | |
| LFM2-2.6B-Exp (Nov 30) | 28.97 [24.91, 33.33] | 0.888 | not met |
| Qwen3.5-2B (Nov 30) | 25.80 [21.95, 29.87] | 0.553 | not met |
| LFM2-2.6B | 23.09 [19.21, 27.08] | 0.832 | not met |
| LFM2.5-1.2B-Instruct (Nov 30) | 18.03 [14.72, 21.56] | 0.659 | not met |
| LFM2.5-350M | 12.93 [10.02, 15.98] | 0.575 | not met |
| LFM2-1.2B | 12.24 [9.04, 15.67] | 0.432 | not met |
| LFM2-700M | 10.35 [7.95, 12.97] | 0.261 | not met |
| Qwen3-0.6B | 9.22 [6.67, 12.04] | 0.352 | not met |
| Qwen3.5-0.8B | 6.67 [4.86, 8.54] | 0.334 | not met |
| Falcon-H1-Tiny-90M-Instruct | 5.96 [4.07, 8.05] | 0.042 | not met |
| MNN-Pocket-0.3B (Nov 30) | 4.53 [2.78, 6.47] | 0.402 | not met |
| SmolLM2-360M-Instruct | 4.32 [2.61, 6.24] | 0.137 | not met |
| gemma-3-270m-it | 4.19 [2.48, 6.09] | 0.017 | not met |
| LFM2.5-230M | 3.77 [2.23, 5.52] | 0.332 | not met |
| Qwen2.5-0.5B-Instruct | 2.30 [1.06, 3.74] | 0.119 | not met |
| Vertex-0.6-15M-Instruct | 2.09 [0.87, 3.62] | 0.029 | not met |
| Swen-28M | 1.17 [0.30, 2.38] | 0.032 | not met |
| SmolLM2-135M-Instruct | 1.14 [0.15, 2.54] | 0.018 | not met |
| Loom-Weave-4 (Nov 30) | 1.00 [0.28, 1.96] | 0.044 | not met |
| minimind-3 | 0.95 [0.30, 1.79] | 0.010 | not met |
| cRia-LM-75M-Instruct | 0.75 [0.00, 1.86] | 0.038 | not met |
| Veyra2-Mango-30M-Instruct | 0.46 [0.00, 1.13] | 0.005 | not met |
| Veyra2-Mango-15M-Instruct | 0.30 [0.00, 0.89] | 0.009 | not met |
| Doge-160M-Instruct | 0.25 [0.00, 0.81] | 0.018 | not met |
| Loom-Spark-3.2 | 0.25 [0.00, 0.83] | 0.063 | not met |
| Veyra2-Blueberry-5M-Instruct | 0.25 [0.00, 0.81] | 0.032 | not met |
| Veyra2-Blueberry-10M-Instruct | 0.18 [0.00, 0.60] | 0.023 | not met |
| BananaMind-2-Mini-Chat | 0.10 [0.00, 0.60] | 0.001 | not met |
| BananaMind-2-Nano-Chat | 0.10 [0.00, 0.60] | 0.003 | not met |

Check it without a GPU (CPU only, a few minutes each, from `rc12/`):

```
python -B mutation_graders.py      # 36,293 grader fixtures and 651 mutants: every mutant must be caught
python -B validate_e2e.py          # the fake responders' gates G1-G4 and the 36.73 shortcut ceiling
python -B validate_machinery.py    # the runner, renders, truncation and stop handling (12 groups)
```

Rescore a public model from scratch (GPU): `python runner.py --responder hf:<repo id> --seeds 1,2,3
--hf-untested-ok --out <dir>`, plus the same with `--own-cf --families OWN --out <dir>_owncf`, then score both
transcripts with `score.py`. The Claude rows: `python api_run.py --model claude-haiku-5-5 --seeds 1,2,3`. The stored
transcripts of 27 public models and the two frontier models are public: [huggingface.co/datasets/MaxMillion404/rc12-dev-transcripts](https://huggingface.co/datasets/MaxMillion404/rc12-dev-transcripts).
The five models scored on Nov 30 are not in that dataset. Unpack it and `python -B dev_panel.py --root <dir>` rebuilds
the table from the stored replies, without those five rows, with no model and no GPU.

## What is new here, and what is not

<!-- Max, 2026-10-02: took all recommendations in rc12/DECISIONS_FOR_MAX.md (item 15) -->
Planck is not the first to ask how small a chat model can be (SmallTalkLLM), to train chat models
under 30M from scratch (BananaMind-2, Loom, Veyra2, Vertex, Micro Language Models, MiniMind), to
train tiny models on synthetic multi-turn dialogue (RxT, Micro Language Models), or to keep facts
outside the weights (LMLM, Co-LMLM, KLLM, Loom). Links, and what each one does and does not show,
are in [`research/REPORT.md`](research/REPORT.md) sections 2 and 2.1.

What Planck aims to add is the first measured floor for strict multi-turn state skills: the
smallest from-scratch model that passes a sealed, mutation-tested 12-turn test on its own
conversation history (corrections, binding, rule persistence, own-answer consistency, role,
loops), with several training seeds, against a panel of public models in one harness. A prior-art
search on 2026-10-02 ([`research/NOVELTY_2026-10.md`](research/NOVELTY_2026-10.md)) found no
published model under 150M passing a test like that, and no published minimum-size curve for these
skills. The test scores the bare model: every reply comes from the conversation's own history, with
no retrieval, memory store, state tracker or other help from the harness.

## Status

Every experiment, its pre-registered rule, its result and its independent audit are written up in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

- **Research and idea ledger: done (Sep 23 2026).** Start with [`research/REPORT.md`](research/REPORT.md),
  section 1; every idea is ranked in [`LEDGER.md`](LEDGER.md).
- **E001 to E006: done (E002 to E006 independently audited; E001's checks were built into the run).**
  Below 2.6B, small instruct models keep the first value after a correction (E001). A 135M model
  fine-tuned for 400 steps passed E002's rule by a wording shortcut; on E004's harder held-out test it
  failed the rule but learned an updating rule that transfers to new wording, longer distances and more
  corrections. Name-based corrections and end-of-turn stopping turned out to be missing data, not a size
  limit (E005). With E002's recipe, none of eight public base models from TinyStories-1M to Pythia-160M
  passed even the easy version of the correction test (0 of 3 seeds each); it is not read as a capacity
  limit, since only 400 steps were run and for five models the best learning rate was the lowest one tried
  (E003). Keeping three objects apart is still unsolved: changing where the latest statement sits in
  training did not restore it (INCONCLUSIVE, still below E004). Mixing human-written chat into training
  about halved the replies that open with a training template and cut the knowledge loss, though the chat
  label holds by a narrow margin (E006).
- **Calibration (E2, E3): E2 done; E3 Parts 1 to 3 and its two follow-ups done.** For Planck's own models on the starter data,
  E2's 5M learning-rate pick, 3e-3, holds at 20M within a factor of 2 (E2); E3 confirmed it against
  1.5e-3 (worse on 7 of 7 re-check seeds) but did not resolve it against 6e-3. Seed noise on held-out
  chat bits per byte is about 0.25% at 5M, so a bet aimed at a 1% difference runs 2 seeds (4 if it
  changes the data stream); varying only the data order moved results more than varying only the initial
  weights, though not by a resolved margin (E3). Ten more 5M seeds and the same weights-versus-order
  split at 20M ran on Oct 12-13 and were read on Nov 23: with the ten more seeds the 5M seed noise is
  about 0.33% (a 1% bet still runs 2 seeds), and the 20M noise is not larger than the 5M noise, so the 5M
  figures carry to 20M unchanged.
- **SCREENS batch 1, seven screens at 5M: closed (Oct 11).** Nine one-change arms (S002 tests three
  removals separately), two seeds each, decided on held-out bits per byte, where a win only nominates a
  bet for later tests at 20-30M. Canon-AC layers (-0.9% chat bits per byte) and a forget gate on
  attention (-1.2%, flagged by a pre-registered diagnostic) are nominated; removing the value residual,
  AdamW in place of NorMuon and a t+2 prediction head each made chat loss worse by about 1.5%; the other
  four changes tie. Nothing is adopted on a 5M loss result. The five-seed robustness reading ran on Oct 12
  and was read on Nov 30: 8 of the 9 verdicts agree; Canon-AC's nomination is not confirmed at five seeds,
  so its 20-30M test stays queued as exploratory. By its registration the reading changes no verdict.
- **SCREENS batch 2, thirteen screens at 5M (S009-S021): done, result public Dec 12.** Frozen on Dec 5
  before any run, then 255 runs, read at two looks (Dec 10 and Dec 11) by a pre-registered sequential rule.
  Of its 19 comparisons, 7 NOMINATE, 4 REJECT, 7 tie and 1 is INCONCLUSIVE (S018's depth claim, not
  resolved at 5M). Four hold under a Holm correction over all 19: Canon-ACD against the baseline,
  hyper-connections and the smeared key at 7 layers (NOMINATE) and the TOP auxiliary loss (REJECT); the
  other four NOMINATEs stand by their raw verdict. As in batch 1, a NOMINATE only sends a bet on to tests
  at 20-30M. Everything is in [`experiments/SCREENS2.txt`](experiments/SCREENS2.txt).
- **T001, a 2-layer recall-with-updates toy: done (Oct 11).** Plain softmax attention never learned the
  task; on the verdict seeds, every arm that learned had a previous-token path or stick-breaking
  attention. By its pre-registered picks, a gated delta-rule layer takes the must-run 30M architecture
  slot (a tie with Canon-AC, decided by the registered default) and stick-breaking attention is the
  recency-path variant for its 30M test.
- **RC-12, the 12-turn test:** built, mutation-tested and scored on dev for the public panel (13 released
  chat models from 90M to 2.6B, plus 11 smaller public chat models from 5M to 75M and three more
  Falcon-H1-Tiny-90M chat checkpoints, and five more public chat models from 56M to 2.6B scored on Nov 30). No Planck model is scored on any split. Three claims are
  pre-registered, each worded "on our panel": Level A, a strict bar on corrections, binding and loops plus
  a blind human test; Level R, a state score over seven state families whose 95% CI lower bound must reach
  40 of 100, above the 36.7 that a mix of fixed-rule shortcuts scores on dev; and the LOOKUP claim,
  reading facts from old and new tables supplied in the conversation (bar 0.60). Max changed Level R on
  Oct 4 from non-inferiority to Qwen2.5-0.5B, which scores 2.3 on those families on dev, so a 5M model
  already met the old bar mostly by not looping. No public model we scored reaches any of the three on dev: the best
  state score is 29.0 (LFM2-2.6B-Exp, scored Nov 30), then 23.1 (LFM2-2.6B; 18.2 under the graders before the two Nov 3
  amendments), the best LOOKUP 0.014 (the five models scored Nov 30 at most 0.007), and no model below 90M scores above 2.1. OOD-H
  Part 1 (150 held-out conversations with human-written user turns, 415 probes) is fixed for the lock: Max
  reviewed a 30-thread sample on Oct 10 (85 of 85 probes looked right), then re-checked the 11 threads
  that a third review had changed (11 of 11 conversations, 32 of 32 probes).
- **Frontier calibration (Nov 3, dev):** Claude models run through the same loop and graders.
  - **Before:** under the graders as they stood, Claude Haiku 5.5 scored S7 40.4 and Claude Sonnet 5.5 scored 21.9.
    Their transcripts showed two rules failing good answers: context named after the answer ("The banjo. Your nephew
    is the one with the trombone.") and long, well-formed replies cut at the 256-token cap.
  - **The rules:** Max adopted an answer-first waiver of `v3_other` and `v3_shotgun`, and a cap amendment (a cut
    reply is degenerate only if it loops).
  - **How they were checked:** 9,838 fixtures with 0 misses; 237 of 237 mutants killed; machinery 12 of 12; G1 to
    G4 pass. Every stored panel run was regraded, and each change only removed the clauses the rules target.
  - **After:** Sonnet scores 65.5 [62.0, 68.9] and Haiku 55.9 [51.8, 59.9]; both meet Level R. LFM2-2.6B moves from
    18.2 to 23.1, no panel model passes, and the shortcut ceiling stays at 36.7.
  - **More:** [rc12/FRONTIER.md](rc12/FRONTIER.md), with one conversation side by side in
    [rc12/examples](rc12/examples/corr-014-lfm2-vs-claude-haiku.md).
- **The lock: done on 2026-12-09.** It was planned for Oct 11-14 and slipped while the gaps below were closed. The
  locked pre-registration is [prereg/RC-12.md](prereg/RC-12.md); the lock commit is
  `285167f2b96e24379a6638845bb1fdbd73dd44fc` (GitHub release `rc12-lock-2026-12-09`, Software Heritage snapshot
  `swh:1:snp:c1da8704d77dbe26b9791895796a631d2194ec0d`), and the hidden split (640 conversations) is published
  encrypted in `rc12/lock/` with its hashes, gate table and seed draws. No Planck model was scored on RC-12 before
  the push. How it got there: the lock
  package (sealed-session kit, lock check, finalize step) was built and dry-run without any sealed content
  on Oct 11-13. The grader gaps the OOD-H reviews found (for example "You asked if X." was graded wrong) are
  settled in lock step A2: five fixed, two recorded as known limits (prereg s6, which also records two limits
  of the fixes themselves, found when they were reviewed). A sixth fix (A2b, Nov 19): the abstain grader failed
  the "I couldn't find it" replies Planck's pipeline teaches for an empty lookup; on the LOOKUP family's abstain
  probe, and only there, they now count (prereg s6 (x)). A seventh (A2c, Nov 19): on that probe a name from the
  other table written in lower case ("hugo") was not caught; it now is (prereg s6 (xi)). A later review of the
  sixth fix (Nov 22) closed idioms its widened forms let through ("Thursday isn't, honestly, missing from the new
  rota.") and passes a few right replies it failed; its second round (Nov 22-23) closed a few more ("Not a
  single day is missing from the new rota."); since each round opened new holes, an eighth step (A2d, Nov 23)
  replaced those rules with one that fails closed (any negation word before the cue voids it) and records the
  few right replies it fails; a review of it the same day found nine more kinds of wrong reply, and its fix round
  closed eight the same way and recorded the ninth and what two others left open. The hidden split was then
  built and encrypted in a separate session on 2026-12-04 (eight seed draws, the eighth accepted, every draw
  logged), and the lock commit was pushed on 2026-12-09 (Max approved the lock on Oct 19). `rc12/notes.txt`
  STEP 17 to 19 record the hand-off, the limits that session reported, the checks before the push and the
  outside timestamps.
- **Toolchain:** tokenizer v0 is built (its 8k cut matches a separately trained 8k; no superword tokens),
  the openly licensed starter corpus is tokenized (2.0B tokens), the core v0 corpus is built and reviewed
  (about 35.9B tokens at 8k; a second near-duplicate pass over the cleaned text leaves about 35.4B), the
  two training speed-ups (a batched optimizer step and variable-length
  attention for packed documents) are the GPU defaults, and the teacher pipeline has been through several
  dry pilots with the three candidate teachers on stand-in data; the teacher pick waits for the first real
  pilot.
- **Next:** the first RC-12 scores, which wait for models trained on the new chat data; the 30M
  architecture tests T001 picked, each under its own pre-registration; the first real teacher pilot.

## Ground rules

- **Count total parameters,** embeddings included. The non-embedding body is reported too.
- **The test comes first.** The multi-turn test (12-turn conversations, sealed held-out wording,
  mutation-tested graders) is published here before any Planck results, so nobody, including us,
  can tune the model to it after the fact.
- **One change at a time** against a well-tuned baseline, same test, several seeds. Ideas that
  fail stay in the ledger as results.
- **Open data only for the headline model:** synthetic conversations written by Apache-2.0
  open-weight models, verified by program.
- **Negative results get published too.**

## What is here

| Path | What |
|---|---|
| `docs/EXPERIMENTS.md` | The lab notebook: every experiment, its pre-registered rule, its result and its audit |
| `PLAN.md` | The project plan: phases, the size curve, machines, budget and Max's dated decisions |
| `experiments/` | One folder per experiment (E001-E006, E2, E3, the S0xx screens, T001, Track K): notes, pre-registrations, audits and results |
| `rc12/`, `prereg/RC-12.md` | The 12-turn test (generators, graders, runner, build notes, lock steps) and its pre-registration, locked 2026-12-09 |
| `oodh/` | OOD-H, the held-out set with human-written user turns: design, build code and published hashes (the items stay sealed) |
| `CORPUS.md`, `corpus/`, `tokenizer/`, `data_prep/` | Corpus design and build, Planck's tokenizer, and tokenizing and bits-per-byte scoring |
| `harness/` | Planck's from-scratch training code |
| `models/` | The model registry and the rule for keeping trained weights |
| `research/REPORT.md` | The final research report: verdict, landscape, probe results, limits map, levers, feasibility |
| `research/lanes/`, `research/followup/`, `research/brainstorm/` | Every research track, each with a `.verify.md` fact-check next to it |
| `research/diagnosis_*.md`, `research/CRITIQUE.md` | Three independent diagnoses and the adversarial review of the report |
| `research/probe/`, `research/capacity_probe/` | Code, transcripts and scores from the hands-on probes of real small models |
| `LEDGER.md` | The idea ledger |
| `tools/gemma_chat.py` | Terminal chat with Gemma 4 through LM Studio with thinking truly off (Gemma 4 is one of three candidate teachers; the pick waits for the teacher pilot) |

## Credits

MaxGPT-Planck is Max Brohm's project. Every claim in the reports carries its source. Earlier models in the family: MaxGPT-1,
2, 3 and 3.5 (the OG series), MaxGPT-Mini and MaxGPT-Ultra (the Neo series).

License: to be chosen before the first model release.
