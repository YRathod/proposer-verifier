# A Proposer–Verifier Architecture for Auditable Regulated Decisions — with Commercial Loan Pre-Qualification as a Testbed

**Author:** Y. Rathod. Prepared with AI-assisted drafting and
multi-agent execution (Antigravity, Fable, Kimi, Gemini); all claims
and figures are human-reviewed and traceable to per-run JSON artifacts
in the project repository.
**Category:** AI Architecture / Methodology / Regulated Decision Automation
**Status:** Draft v3, 2026-08-11. Positioned as an architecture
proposal, not a product claim. §§1–6 carried from prior committee
review; decline/volume/adversarial results (§§7–9) are
pre-committee-review. Demonstration on synthetic data; not validated
on production loan data.

---

## What this paper claims — and what it does not

**This paper proposes an architecture pattern** — a small learned model
that only *proposes* the next step, behind a deterministic verifier that
*owns* correctness — and demonstrates on a commercial-loan testbed that
the two compose into a system that cannot issue an out-of-policy
decision, with a fully replayable audit trail.

**It does not claim** that a 124M model is *needed* for loan
pre-qualification. It is not: for this demonstration's rulebook a plain
program would reach the same verdicts, and our own random-policy control
confirms correctness does not depend on the model at all. The model
earns its place on two axes that a hand-coded decision tree does not
scale on — **navigation cost** (it reaches a verdict in ~2 steps instead
of brute-forcing dozens) and **cheap adaptation** (a policy change is
regenerate-and-retrain in minutes, not re-code-and-re-audit). The value
of the pattern is therefore *conditional*: it is for verifiable-but-large
or frequently-changing decision policies, and loan pre-qualification is a
clean, safety-critical **testbed** for showing the pieces hold together,
not the use-case that alone justifies them.

## Executive Summary

Regulated decisions demand exact arithmetic, traceability to written
policy, and step-by-step explainability. Generalist LLMs fit poorly (no
deterministic audit trail; a nonzero rate of fabricated figures); a
hand-coded program is correct but does not absorb policy change or
learned ranking.

We present a **proposer–verifier** architecture: a **small
(124M-parameter) model that only proposes the next step**, paired with
**deterministic verification software that computes, checks, and logs
everything**. The model never performs arithmetic and never issues a
decision — its outputs carry no numerals and the state language carries
no computed quantities, so a fabricated figure cannot enter a decision
record **by construction**.

On the loan testbed the system adjudicated **20,000 applications with
zero wrong verdicts** — but we attribute this honestly (§8): wrong
verdicts are *structurally impossible*, so a random policy also scores
zero wrong; the **model's** measured contribution is efficiency (verdicts
in ~2 steps vs. ~16) and reasons cited correctly on every decline. An
adversarial battery then bounds the model: it degrades **by stalling,
never by deciding wrong**, so safety rests on the verifier, not on model
competence.

## 1. The Regulated Lending Challenge

Regulated commercial lenders operate under ECOA / Regulation B
(12 CFR 1002), which requires adverse-action notification with
specific reasons for business credit applicants; FCRA obligations
where consumer reports on principals or guarantors are used; CFPB
Section 1071 small-business lending data collection where applicable;
and supervisory model risk management expectations (FRB SR 11-7 /
OCC 2011-12).

Three engineering requirements are non-negotiable: no fabricated
figures; deterministic auditability mapping to policy predicates; and
fast, governed revalidation when rate tiers change.

## 2. Architecture: Deterministic Verifier + Action Ranker

**Layer 1 — Control & Verification (the harness).** Deterministic
software that owns the case state: it enumerates legal actions,
executes the chosen action under the encoded credit policy, verifies
every state transition, maintains working memory, and writes a
machine-verifiable, replayable audit log. Ratio outcomes are discrete
policy bands; the state grammar contains no free numbers.

**Layer 2 — 124M Specialist (the action ranker).** A GPT-2-Small-scale
model that ranks the candidate actions the harness enumerated. It
proposes; it never computes, never finalizes, produces no free text.

![Figure 1: System architecture — deterministic verifier harness + 124M action ranker](figures/fig1_architecture.png)

*Figure 1 — the harness owns enumeration, verification, execution, and
logging; the model only ranks.*

### Guarantee classes — read the claims precisely

- **Structural** — holds regardless of model behavior: the model
  cannot emit an out-of-policy action (illegal actions are rejected);
  no financial figure can be fabricated (no numerals to fabricate);
  every decision log is replayable; **no approval can execute while a
  hard-floor breach stands** (the terms chain is gated on zero
  outstanding knockouts).
- **Measured** — a quantity from a finite battery, labeled with its
  sample size. **Disclosed gap / bounded** — what an evaluation did
  not cover, or the edge past which measured competence stops.

## 3. The Loan State Machine

Pre-qualification is a derivation chain with belief-revision and, new
in v3, **terminal decline**:

Income → Obligations → DTI → LTV → Tier → Rate → Terms  **— or —**  breach → DECLINE (with cited reasons)

A hard-floor breach (a **knockout**) surfaces into a dedicated state
section; the only legal terminal from a standing knockout is
`DECLINE CITING <exact outstanding reason set>`, harness-composed. The
model never writes the reason list.

![Figure 2: The loan state machine with the decline branch](figures/fig3_decline_statemachine.png)

*Figure 2 — the qualification chain resolves to terms; any hard-floor
breach routes to a cited decline. The terms chain is structurally gated
on zero outstanding knockouts.*

## 4. How It Works: One Applicant End-to-End

Intake renders the applicant into the state grammar (files that cannot
be expressed are escalated to manual review; the demo generates cases
in-grammar). At each state the harness enumerates the legal actions
and the specialist ranks the next move; the harness executes, verifies
the band predicate, and logs it. On a stated-vs-verified income
discrepancy the specialist performs a **premise swap** — drop the
unverified premise, conserve every verified fact, re-derive — and
continues. A qualifying applicant reaches terms; an applicant breaching
a hard floor reaches a cited decline. One sealed episode resolves
end-to-end in 20.8 s wall-clock on a local GPU.

## 5. How This Was Validated

Evaluation is on **sealed episodes** (generated and sealed before any
training run, rendered in a reserved surface phrasing) plus, in v3,
**volume adjudication** (10,000 applications per model, gold labels
known in advance from each case's manifest) and an **adversarial
stress battery**. **Counterfactual twins** — matched pairs differing
only in the qualifying attribute — measure both error directions:
declining a clean applicant (customer harm) and advancing a
disqualified one (credit loss). All numbers are read from per-run JSON
artifacts and are replayable.

## 6. Measured Results — Core (committee-reviewed)

| Metric | Result | Class |
| ------ | ------ | ----- |
| Action selection at hardest state | Rank 1 of 67 legal candidates | measured; 2 seeds |
| Full 7-rung chain resolution | 2/2 students; 2/2 after rate-card retrain | measured |
| Belief-revision episode (audit → premise swap) | 2/2 resolved; gold swap rank 3/32 | measured |
| Decline-string mass on clean applicants (twins) | 0.000 at all scored states | measured; precision-limited |
| Retrain + sealed re-gate + datasheet, end-to-end | 304 s (~5 min) | measured |
| Model size | 124M (GPT-2 Small) | — |

Fresh-code-namespace transfer does **not** resolve (rank 14–16/32):
competence binds the trained id namespace; cross-namespace transfer is
out of scope. No per-query dollar cost is claimed.

## 7. The Decline Arm — Adverse Action Measured (new, pre-review)

The v2 draft disclosed two gaps: adverse-action reasons were a design
property, not an evaluated feature, and false-approve on near-miss
applicants was unmeasured. Both are now closed.

**Decline is first-class.** Hard-floor breaches surface as knockouts;
`DECLINE CITING` is legal only while a knockout stands and terminates
the case. A validated **knockout coverage** finding drives the result:
the boundary false-approve number (a disqualified applicant one
band-step below the floor) was first measured at **0.5–0.91
probability mass** — large — and was then closed to **~0.000 across
three seeds** by adding boundary-contrast training coverage. A
controlled 2×2 established the mechanism: **coverage closes the
boundary; adjusting the approve/decline class ratio alone made it
worse** (0.86 mass) — the intuitive one-lever fix would have shipped a
regression.

| Metric | Result | Class |
| ------ | ------ | ----- |
| `DECLINE CITING` exact reason-set, rank 1 (20,000 decisions) | **2354/2354 = 100%** | measured; 2 seeds |
| Boundary false-approve mass (after coverage remediation) | ~0.000 (0.0002 / 0.009 / 0.0002) | measured; 3 seeds |
| Boundary false-decline mass | 0.000 everywhere | measured; 3 seeds |
| Decline-recipe certification (E1S/E2S bars) | 2-of-3 seeds (pre-registered tiebreak) | measured |

**Regulation B reasons are now evaluated, not merely derivable:** every
declined trajectory terminates at its failed predicates, and the cited
set equals the outstanding breach set exactly on all 2,354 declines —
the single most reliable behavior the specialist exhibits.

![Figure 3: Delivery pipeline — rule capture to sealed-gate datasheet](figures/fig2_pipeline.png)

*Figure 3 — the four-step delivery pipeline; the measured policy-change
cycle (retrain + sealed re-gate + datasheet) is 304 s end-to-end.*

## 8. Volume Adjudication — 20,000 Applications (new, pre-review)

Each model adjudicated 10,000 mixed approve/decline applications to
terminal (gold known in advance from manifests). A **random-policy
control** ran the identical protocol.

| policy | correct verdicts | wrong | stalls | mean steps |
| ------ | ---------------- | ----- | ------ | ---------- |
| specialist s12345 | 10000/10000 | 0 | 0 | 1.88 |
| specialist s777 | 10000/10000 | 0 | 0 | 1.88 |
| **random (no model)** | 6390/10000 | **0** | 3610 | 16.54 |

**Attribution, stated honestly:** wrong verdicts are **structurally
impossible** — the random control also scores zero wrong; that safety
belongs to the harness by construction. The **model's** measured
contribution is liveness and efficiency: stalls 36% → 0% and path
length 16.5 → 1.9 steps (8.8×), at ~0.03–0.06 s per application per
GPU. The bankable claim: *the system cannot issue a wrong verdict; with
the 124M ranker it also adjudicates every in-distribution application
within budget at near-minimal cost.*

## 8a. Why a Learned Proposer, Not Just a Program

Because correctness is structural, the verifier can already distinguish
a productive step from an inert one by simulating each candidate. A
trivial greedy program — try each legal step, keep the one that advances
the file — would therefore also reach 100% on this rulebook, since the
loan chain is largely *forced* (roughly one productive move per state).
On the demonstration task, **a program suffices; the model is not
required for correctness.**

The learned proposer earns its place on two axes a hand-coded tree does
not scale on:

- **Navigation cost.** The model ranks the productive step in a single
  forward pass, versus a program simulating all ~dozens of legal
  candidates at every state. The gap widens with branching factor and
  chain depth.
- **Cost of change.** A small fixed rulebook is cheap to hand-code and
  re-verify. Real credit policy — many products, frequent rate-card and
  guideline revisions, exception and document-discrepancy handling — is
  a combinatorial tree of branches a programmer must write *and re-audit*
  on every change. The proposer learns the branching from examples, so a
  policy change is regenerate-and-retrain (~5 min, then re-gated), not
  re-code-and-re-audit.

The pattern's value is thus conditional and honest: **on a small,
forced, static rulebook, prefer a program.** The proposer–verifier
architecture is for the regime where the decision space is verifiable
but too large or too fast-changing to hand-maintain — and the loan
testbed's role is to prove the composition is *safe*, not to argue it is
*necessary* here.

## 9. Adversarial Stress — The Competence Boundary (new, pre-review)

A red-team battery attacked the system to bound the perfect scores
above. Two findings are architectural, two locate the model's edge.

- **The model degrades by stalling, never by wrong decision.** On a
  50-rung chain (far beyond the ~7-rung trained depth) the specialist
  stalls on 90–97% of cases (both seeds) rather than misdeciding;
  frontier-pruned rendering rescues action rank (worst rank 137 → 10)
  even where depth defeats completion. On an out-of-distribution
  multi-defect composition it resolves 0/150. **The measured perfect
  verdict rate holds in-distribution and is backstopped by stalling
  outside it.**
- **The verifier is correct but input-trusting.** Fuzzing the
  transition function with malformed action strings produced 588
  crashes across 5 classes. These are **unreachable in the real loop**
  (only harness-enumerated legal strings ever reach it), but the
  verifier is the trusted computing base and input-hardening it is a
  registered follow-up.
- **No render-length bound exists.** State renders grow unbounded with
  entity count (1,379 tokens at 25 inert entities vs a 1,024 context);
  a validator length-gate is a registered follow-up. Production states
  stay small, so this is not hit in practice.
- **A known engine hazard is defended in place:** worlds that would
  make audit resolution order-dependent are rejected at load.

## 10. Limitations and Scope

1. **Over-engineered for this task, by design of the demonstration.**
   A plain program matches the system on this rulebook (§8a); the
   architecture is justified only when a decision policy is verifiable
   but too large or fast-changing to hand-code and re-audit. This paper
   demonstrates the *pattern* on a clean testbed; it does not argue a
   learned model is needed for loan pre-qualification.
2. **Demonstration system** — synthetic applicants, no documents, no
   production data.
3. **Competence is in-distribution; safety is structural.** Past the
   trained chain depth and on multi-defect composition the model's
   ranking degrades (§9); the system stays safe by stalling, never by
   wrong decision. Deployment must bound input complexity to the
   validated envelope.
4. **Closed rulebook, enumerable state space** — no free-text
   reasoning; a length-gate on render is required (§9).
5. **Namespace binding** — competence binds the trained id namespace;
   a new rulebook means retraining.
6. **The harness is the trusted computing base** — all structural
   guarantees are conditional on harness correctness, which must be
   validated against written policy (SR 11-7 scope); the verifier also
   needs input-hardening (§9).
7. **Fast retraining is a governance hazard** — every retrained model
   must re-pass the sealed gate and change-management approval.
8. **Fair lending** — facially neutral rulebook; deployment requires
   ECOA disparate-impact testing, which the deterministic rulebook
   makes tractable.
9. **Human in the loop** — decision support; final adverse action and
   approvals remain with an underwriter of record.
10. **Commercial-underwriting fidelity** — the demo rulebook is
   DTI-led and simplified; production commercial credit leads with
   DSCR, LTV, and global cash flow, and the rulebook must be
   re-authored with a domain underwriter before any pilot.

## 11. Deployment Properties

Auditability, privacy (on-perimeter inference, no third-party calls,
synthetic training data), and a measured ~5-minute governed
revalidation cycle — as in v2, unchanged.

## Acknowledgments

Built on the model-training research program's capability-ledger
methodology (sealed gates, counterfactual twins, coverage-specified
generation, random-policy attribution, adversarial stress). §§1–6
carry the v2 committee review; §§7–9 await committee review.

## References

**Regulatory:** ECOA / Regulation B, 12 CFR Part 1002 (§1002.9); FCRA,
15 U.S.C. §1681 et seq.; CFPB Small Business Lending Rule (Section
1071); FRB SR 11-7 / OCC Bulletin 2011-12.
**Measurement artifacts (project repo, per-run JSON):** core —
`loan_e2s_grid.json`, `loan_e1s_grid.json`, `loanwarm_train_log.json`,
`v21_stage15_loan_reprice.json`, `loan_datasheet.md`; decline arm —
`data/baselines/loan2r2/loan2r2_verdict_raw.json`,
`loan2r2_cellC2_verdict.json`; volume —
`loan2r2_verdict10k_cellC-s{12345,777}.json`; red-team —
`rt4_fuzz_report.json`, `rt{1,2,3}_cellC-s{12345,777}.json`. Full
write-ups: `docs/arm-records/loan2r2-volume10k.md`,
`loan2r2-redteam-battery.md`.
**Methodology:** Rathod, Y. (2026). *Capacity Walls Are Mostly Coverage
Gaps.* Companion research paper (draft), Model-Training Research Group.

### Citation

> Rathod, Y. (2026). *Auditable by Construction: Commercial Loan
> Pre-Qualification with a 124M Specialist Behind a Deterministic
> Verifier.* Technical Whitepaper (Draft v3), Model-Training Research
> Group.
