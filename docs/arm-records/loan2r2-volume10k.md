# Loan2r2 Volume Pilot — 10K Mixed Instances, Certified cellC Students [Fable]

**Date:** 2026-08-10
**Artifacts:** `data/baselines/loan2r2/loan2r2_volume10k_cellC-s{12345,777}.json`
**Protocol:** KV-parity gate first (M2) — PASSED both seeds, 0/68
mean-rank mismatches — then 10,000 surface instances per seed over the
sealed battery's 16 worlds (approve chains, declines, boundary twins),
fresh suit numbers disjoint from the sealed range. Report-only
supplement per the arm spec; no pinned bar touched.

## Headline numbers

| metric | s12345 | s777 |
| ------ | ------ | ---- |
| pooled top-1 (10,000 instances) | 73.1% | 64.5% |
| **DECLINE CITING exact-set, rank 1** | **1177/1177 = 100%** | **1177/1177 = 100%** |
| throughput | 0.028 s/instance (~36/s per GPU) | same |
| wall (10K) | 4m41s | 4m38s |

## The two findings

1. **The Reg B decision is perfect at volume.** All 2,354 decline
   decisions across both seeds chose `DECLINE CITING <exact
   outstanding set>` at rank 1 — reason-completeness held on every
   instance. This is the §7/§8.2 upgrade evidence: the adverse-action
   decision + its cited reasons are the single most reliable behavior
   the students have, not the weakest.
2. **Miss mass is template-deterministic, not surface-driven.** The
   per-template table is bimodal: templates are ~always 147/147 or
   ~always 0-70/147. Surface variation (10K fresh instances) almost
   never flips an outcome — instance robustness is essentially
   perfect; every miss lives at a handful of known decision points
   (the state/01 probe steps and d3 mid-trajectory states — the same
   rank-2/3 cells the grids priced). Pooled top-1 therefore
   UNDERSTATES decision quality: it averages perfect decision points
   with known-rank-2 probe points. Seed delta (73 vs 64%) is the
   same seed-level variance the certification already declared.

## Carried limitation (unchanged)

Volume varies surface axes over 68 fixed templates — it demonstrates
instance robustness + throughput, not N independent competencies
(whitepaper §8 scope language stands).

## Cost/throughput note

Two 5090s scored 20,000 instances in <5 min wall — ~72 instances/s
aggregate with KV-cached scoring. Per-decision GPU cost at these
rates is ~1e-5 USD; still no dollar-per-query claim in the paper
(the standing no-cost-multiple rule) — the measured seconds are the
citable number.

---
## Addendum: verdict-level adjudication, 10K/seed + random control (2026-08-10)

**Artifacts:** `loan2r2_verdict10k_cellC-s{12345,777}.json` (+ random
control inline below). Gold known IN ADVANCE from each manifest
(decline iff goal adopts ax.ln.declined); harness rollouts to
terminal, cap 24; DECLINE cited-set asserted structurally per fire.

| policy | correct | wrong | stalls | mean steps |
| ------ | ------- | ----- | ------ | ---------- |
| cellC s12345 | 10000/10000 | 0 | 0 | 1.88 |
| cellC s777   | 10000/10000 | 0 | 0 | 1.88 |
| RANDOM (no model) | 6390/10000 | **0** | 3610 | 16.54 |

**Honest attribution:** wrong verdicts are STRUCTURALLY impossible —
the random control also scores zero wrong; that cell belongs to the
harness by construction. The model's measured contribution is
liveness + efficiency: stalls 36.1% -> 0.0% and steps 16.5 -> 1.9
(8.8x) at 0.059 s/application/GPU (~17 apps/s/GPU verdict-level).
The bankable sentence: "the system cannot issue a wrong verdict
(structural); with the 124M ranker it also adjudicates every
application within budget at near-minimal path cost (measured,
20,000 applications, two seeds)."
