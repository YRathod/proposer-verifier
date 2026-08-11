# Loan Specialist Certification Report — Rank-1 Arc, Instrument Correction, and Volume Test

**Date:** 2026-08-09 · **Status:** CERTIFIED (three levels of scrutiny) ·
**Models:** `scratch/models_loan/loan-r9reg-s{12345,777}` (124M, prospective
lineage, disposable) · **Primary artifact ledger:**
`data/baselines/loan_rank1_loop_verdict.json` · **Case spec:**
`case-loan-prequal.md` (this folder)

---

## 1. Headline (all numbers artifact-backed)

| Level of scrutiny | Result |
| --- | --- |
| Sealed battery v2 (outcome-gated, 27 trained-id atoms) | **SYSTEM 27/27, both seeds** |
| Virgin-surface one-shot (fresh instances, never iterated against) | **27/27 both seeds** |
| Volume test (10,000 fresh instances, KV-parity-gated scorer) | **10,000/10,000 (100.0%)**, 0.03 s/decision (~33/sec, desktop 8GB GPU) |
| Model unassisted (honesty column) | 21/23 both seeds |
| Model within gated harness | 23/23 both seeds |
| Fresh-code transfer control (all ids renamed) | 9/27 bare → ~23/27 under filters (research control, not a deployment condition) |

Harness stack, every rule content-blind and statable without reference to
any battery atom:
`grammar (engine legality) → F2 no-op filter (engine-simulated, planted-
signal gated: 0 golds masked / 3,104 provable no-ops removed) → is_goal
termination (R3) → 124M model ranking among survivors`.

## 2. The arc, chronologically

### 2.1 Baseline and the rank-1 loop (5 preregistered iterations, all killed)
Baseline twins: 52–59% top-1 on the sealed battery. Five fix→run→measure
iterations, each with pinned predictions, each killed, each minting a law:

| Iter | Fix | Outcome | Lesson banked |
| --- | --- | --- | --- |
| 1 | motif mass to the K1 bar | 14→18 (s12345) | mass lands exactly where aimed |
| 2 | HALT motif + hole fills | targets moved, neighbors churned | interference regime (→ L9) |
| 3 | frame-exact authoring | targets ↑, net ↓ | rank-1 mass ~conserved under pool growth (L9) |
| 4 | DPO vs guessed competitors | dev 100%, battery +0 | margins are competitor-specific |
| 5 | DPO vs measured competitors | +1/+1 | margin fixes don't cross registers |

### 2.2 The register discovery (R1 kill + R2-lite confirmation → L10)
A 5th trained surface ("registry") sharing the sealed docket register's
SYNTAX SHAPE but zero vocabulary (lexicon-audited) moved what five
interventions could not; seeds converged to identical scores/misses.
Law: **abstraction is purchased per-skill by variation; every axis never
varied is silently part of the key** (great-learning L10; mechanism +
erratum in `docs/insight/register-binding-abstraction.md`).

### 2.3 The instrument correction (the week's deepest finding)
An engine-truth diagnostic (2 CPU-min, run BEFORE executing the next fix)
revealed the battery builder had replayed E1-shape worlds from the pivot
frame instead of the episode start: **6 atoms carried engine-false golds —
the model had been RIGHT at 3 of its 5 "misses."** Battery v2: stage-aware
replay + mandatory outcome gate (claimed gold outcome == engine transition
outcome, 54/54 pass). v1 preserved with its indictment
(`loan_rank_battery/outcome_gate.json`).

### 2.4 The harness completion
Two content-blind rules finished the job: is_goal termination (R3;
gold-HALT ⟺ goal-state verified exactly) and the F2 no-op filter
(mask actions whose engine-simulated outcome is a provable no-op;
planted-signal gate: zero golds masked across all 54 atoms — the same
gate had earlier REJECTED a hand-compiled filter that masked 6 golds,
which is the gate working). Model judgment did the rest: 23/23 within
the stack.

### 2.5 Certification and volume
- Virgin-surface battery (fresh docket instances + seeded section
  reshuffle; surface-virgin scope declared in its manifest; one-shot
  commitment honored): 27/27 both seeds — no prompt-level adaptive
  overfit from the loop's ~8 scoring rounds.
- KV-cached scorer: parity-gated (0 rank mismatches on all 54 atoms)
  before use; 10,000 instances in 346 s. All 19 non-goal templates
  perfect at ~435–526 instances each.

## 3. Laws minted by this arc (see docs/great-learning/README.md)

- **L9** — rank-1 mass is approximately conserved under pool growth.
- **L10** — abstraction is purchased per-skill by variation.
- **M-class practice reinforced:** probe the fix's premise before
  executing the fix (the 2-minute diagnostic that caught the battery);
  planted-signal gates as the sole safety property of candidate masking;
  model/harness/system columns never merge.

## 4. Division-of-labor doctrine (the transferable design)

> The model owns statistical judgment (ordering). The harness owns
> everything provable (legality, process validity, termination). An
> error is fixed by moving it to the side that can actually fix it.

Legitimacy line for harness rules: compiled from the executable spec /
engine, statable without reference to any battery atom, certified by a
planted-signal gate per battery. Rules measured FROM misses are
laundering and are refused.

## 5. Open items (honestly listed, none blocking the banked result)

1. **r10 pool cleanup (BLOCKS further loan training):** r5/r9 entryfix
   records carry engine-false completions (authored from the defective
   v1 frames); regenerate from true S0 frames before any retrain.
2. State-level virgin battery (new episode paths) — needs generator
   extension; current virginity is surface-level, declared.
3. Parked science: abstraction-price-curve
   (`docs/hypothesis/abstraction-price-curve-hypothesis.md`),
   abstraction spectroscopy instrument.
4. Deployment caveats unchanged from the whitepaper: toy rulebook,
   synthetic applicants, no docs/OCR, decline-encoding untested —
   "auditable specialist + verifier works on a sealed demo," not
   "ready for bank underwriting."

## 6. Artifact index

- Ledger: `data/baselines/loan_rank1_loop_verdict.json` (iterations,
  certification, volume — single source of truth)
- Batteries: `data/holdout/episodes/loan_rank_battery{,_v2,_v3_virgin}/`
  (v1 carries `outcome_gate.json`; v2 `f2_noop_masks.json`,
  `r3_goal_flags.json`; v3 manifest declares scope + one-shot)
- Probes: `data/baselines/loan_rank_battery_loan{fresh,r3,r4,r5,r6,r7,R1,R2,R3rule,V2,FINAL,VIRGIN}-s*.json`,
  `loan_emission_check_*`, `loan_volume_pilot_n{500,10000}_s12345.json`
- Pools/pairs: `data/tasks/train_loan_r{3,4,5,9}.jsonl`,
  `data/pairs/train_pairs_loan_r{6,7,8}.jsonl`
- Instruments: `scripts/fable_loan_{rank_battery_v2,rank_probe,
  emission_check,filter_test,volume_pilot,topup_r*,iter_compare}.py`

*Compiled by fable, 2026-08-09. Every claim above resolves to an artifact
in the index; retractions and errata are filed beside the claims they
corrected.*
