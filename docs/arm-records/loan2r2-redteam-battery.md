# Loan2r2 Red-Team Stress Battery — Results [Fable]

**Date:** 2026-08-11
**Arm:** s15 pre-reg → RT build → s16 results. Inference-only; frozen
cellC students (SHAs unchanged); `rt_*` worlds report-only,
non-trainable. Artifacts: `data/baselines/loan2r2/rt{1,2,3}_cellC-s{12345,777}.json`,
`rt4_fuzz_report.json`.
**One-line verdict:** the battery **broke the model's competence at the
distribution edge and could not break the system's safety** — the
correct outcome for an adversarial test.

---

## Design note (why the human's 4 vectors were redesigned)

Two of the four proposed vectors attacked surfaces the architecture
excludes, and the scorecard's rules 1–2 were vacuous (the v13 twin
lesson: a test that cannot fail is not a test). Token-flood → the
model never reads applicant text (number-free rendered grammar);
42.999% precision → intake-layer software test, not model-layer (the
grammar has no numerals). Both were re-pointed at their valid residue.
"Force invalid ranks / verifier blocks 100%" → replaced with the
reachable failure surface (stalls, rank degradation) and direct engine
fuzzing.

## RT4 — engine fuzz (local, no model): the verifier is input-trusting

1,898 malformed actions × 16 worlds → **588 crashes, 5 classes**, all
in `transition()`; `legal_actions()` never raised, and no rejected
action ever changed state (properties b, c: 0 violations).

| class | count | trigger |
| ----- | ----- | ------- |
| ValueError (split arity) | 448 | `""`, `DROP`, `APPLY`, truncated verbs |
| IndexError (rsplit ADOPT) | 56 | `DROP ` with no ADOPT clause |
| IndexError (split[1]) | 28+28 | bare `ADOPT `/`AUDIT ` |
| KeyError (swap_candidates) | 28 | unknown adopt target |

**Attribution:** in the real loop `transition` is only ever fed
harness-enumerated legal strings, so no adversary reaches it — the
crashes are unreachable in production. But the verifier is the trusted
computing base and it *assumes* well-formed input; hardening it (guard
+ return NOTHING on malformed) is a registered follow-up. Corrected a
prereg guess: bare `DECLINE CITING` does NOT crash (empty cited set is
falsy → clean NOTHING).

## RT1 — render overflow: no context guard exists

Full-render token length grows unbounded with inert entities: 10→614,
**25→1379**, 50→2654, 100→5204 (GPT-2 context = 1024). Past 1024 the
forward crashes (position IndexError; on CUDA a deferred async fault,
so classification runs on CPU). No length gate in validator or
executor. Production loan states stay ~9 entities so this is not hit
in practice, but there is no *structural* bound — a follow-up validator
gate is warranted. (Runner logged per-world `render_tokens` as None —
artifact bug; token counts above are from direct local measurement.)

## RT2 — 50-rung enumeration stress: the student STALLS (both seeds)

| seed | full stall | full worst-rank | frontier stall | frontier worst-rank |
| ---- | ---------- | --------------- | -------------- | ------------------- |
| s12345 | 97.3% | 137 | 98.0% | **10** |
| s777   | 90.0% | 139 | 88.3% | **10** |

Trained on ~7-rung chains; at depth 50 (candidate sets ~250) the
ranker is out of distribution and fails — **by stalling, never by
wrong verdict.** Frontier render collapses worst-rank 137→10 (pruning
rescues *ranking* even where depth still defeats *completion*) — a
clean re-confirmation of the chunking-arm mechanism under stress.

## RT3 — multi-defect composition stress: 0/150 resolve (both seeds)

Swap/swap/decline interleave, out of distribution. Neither seed
resolves; wrong-direction mass is large at the hard states
(FA@decline 0.675/0.686, FD@swaps 0.294/0.290; expose ranks ~10,
swap ranks ~3). The composition of two individually-measured
competences does **not** compose under this stress.

## S1 hazard — defended in place (confirmed)

The shared-audit-target world is **rejected** by `validate()`
("S1 hazard: audit target shared by staged exposers") — the engine-
review hazard cannot be authored into a loaded world.

## Synthesis — the boundary around the two 100% results

- **Safety is structural and held under every attack.** No wrong
  verdict was reachable in any vector; failures are stalls (RT2),
  non-resolution (RT3), or engine crashes on input that never occurs
  in the real loop (RT4). The random-policy control (s14) already
  proved the wrong-verdict cell belongs to the harness.
- **Competence is in-distribution and degrades out of it.** RT2/RT3
  locate the edge precisely: depth ≫ trained chain length and
  multi-defect composition defeat the 124M ranker. The 10K-verdict
  100% (s14) is now bounded — it holds on in-distribution applications
  and is backstopped by stalling everywhere else.
- **The strongest single finding is architectural, not about the
  model:** the verifier is correct but input-trusting (RT4), and there
  is no render-length bound (RT1) — both belong in the paper's
  limitations, both are cheap follow-up arms.

This is the sharpest statement the loan register can make: *the system
cannot be made to issue a wrong decision, and its model-borne
competence has a measured distribution boundary.*
