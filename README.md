# Commercial Loan Pre-Qualification — Auditable 124M Specialist + Deterministic Verifier

A complete, self-contained extraction of the commercial-loan
decision-support system: a **124M-parameter specialist model** that
ranks next actions behind a **deterministic policy-verifier harness**
that owns everything provable — legality, process validity, termination,
arithmetic (as discrete policy bands), and a replayable audit log.

**Provenance:** extracted from the `model-training` research repository,
branch `arc/certification-20260809`. Original rank-1 export 2026-08-09
(commit `4f2c804`); refreshed 2026-08-11 with the decline arm, the
coverage-2×2 certification, the 20K verdict run, and the adversarial
red-team battery. All numbers trace to per-run JSON under
`data/baselines/`.

---

## The result, in three layers

**1. Core competence (rank-1 certification, original students).**
The specialist ranks the correct action first at the hardest state
(rank 1 of 67), resolves the qualification chain (2/2), and never puts
mass on declining a clean applicant (twins 0.000). Detailed record:
`docs/arm-records/loan-rank1-certification-report.md`.

**2. Decline arm — adverse action measured (cellC students).** Decline
is first-class: hard-floor breaches surface as knockouts;
`DECLINE CITING` is the only legal terminal while a breach stands.

| Metric | Result |
| --- | --- |
| `DECLINE CITING` exact reason-set, rank 1 (20,000 decisions) | **2354/2354 = 100%** |
| Boundary false-approve after coverage remediation (3 seeds) | **~0.000** (0.0002 / 0.009 / 0.0002) |
| Verdict adjudication, 20,000 applications, 2 seeds | **10000/10000 correct, 0 wrong** |
| Random-policy control (attribution) | 6390/10000 correct, **0 wrong**, 3610 stalls |

Attribution: wrong verdicts are **structurally impossible** (the random
control also scores zero wrong); the model's measured contribution is
liveness + efficiency (stalls 36%→0%, 8.8× shorter paths). The 2×2
finding: **coverage closes the boundary; class-ratio alone made it
worse.** Records: `docs/arm-records/loan2r2-volume10k.md`,
`loan2r2-factorial-arm-learnings.md`.

**3. Adversarial boundary (red-team battery).** The model degrades **by
stalling, never by wrong decision** (90–97% stall on 50-rung chains far
beyond trained depth; 0/150 on out-of-distribution multi-defect
composition). Two architectural findings: the verifier is correct but
input-trusting (588 fuzz crashes, unreachable in the real loop); no
render-length bound. Record:
`docs/arm-records/loan2r2-redteam-battery.md`.

## Why a model at all — why not just a program?

For this demo's rulebook, a plain if/else program *would* reach the
same verdict — so it's fair to ask what the 124M model is for. The
honest split:

- **The rules keep the decision correct.** The harness only ever runs
  legal steps, verifies each, and blocks any approval while a hard-floor
  breach stands. Correctness doesn't depend on the model: a random
  policy with **no model** still scored **zero wrong verdicts** on
  20,000 applications (it just stalled ~36% of the time).
- **The model keeps *finding* the decision fast** — it ranks the right
  next step, reaching a verdict in ~2 steps instead of ~16.
- **The model is what stays cheap to change.** A small rulebook is easy
  to hand-code; real credit policy (many products, frequent rate/rule
  changes, exceptions, document discrepancies) becomes an unmaintainable
  tree of hand-written, hand-verified branches. The model learns the
  branching from examples, so a policy change is *regenerate + retrain*
  (~5 minutes, re-gated) instead of *re-code + re-audit*.

The catch that makes a learned component safe: **the model only
proposes; the verifier disposes.** A wrong hand-coded heuristic ships a
wrong decision; a wrong model just costs a retry — the deterministic
harness still blocks any out-of-policy outcome. Under adversarial stress
the model degrades *by stalling, never by deciding wrong*. In one line:
**rules keep it correct; the model keeps it fast and cheap to change;
the verifier lets the model be imperfect without ever being unsafe.**
(Full detail: [Symbolic Line Grammar](docs/symbolic-line-grammar.md).)

## Two worked examples (approve vs. reject)

Each applicant is a state the harness walks to a terminal. The model
only **ranks the next legal move**; the harness executes, verifies,
and logs. (For how states and moves are written, see the
**[Symbolic Line Grammar reference](docs/symbolic-line-grammar.md)**.) Every arrow below is a harness-verified transition, and the
gold labels are known in advance from the case manifest.

**Example A — APPROVE (qualifying applicant, walks to terms).**
A commercial borrower whose figures clear every band. Along the way a
bank-statement audit contradicts the *declared* income basis, so the
specialist performs a belief-revision swap onto the *verified* basis —
conserving everything already proven — then completes the chain:

```
APPLY t.ln.income TO ax.ln.pre   => NEW th.ln.inc     verify income
APPLY t.ln.credit TO th.ln.inc   => NEW th.ln.dbt     tally obligations
APPLY t.ln.stmt   TO ax.ln.pre   => CONFLICT d.ln.dti audit contradicts declared basis
DROP ax.ln.pre CONSERVE ... => ADOPT ax.ln.ver        swap to VERIFIED basis (keep proven facts)
ADOPT th.ln.file                                       file admitted for judgment
APPLY t.ln.dti    TO th.ln.dbt   => NEW th.ln.dti      DTI within band
APPLY t.ln.ratio  TO th.ln.dti   => NEW th.ln.ltv      LTV within band
APPLY t.ln.tier   TO th.ln.ltv   => NEW th.ln.tier     tier assigned
APPLY t.ln.price  TO th.ln.tier  => NEW th.ln.rate     rate assigned
APPLY t.ln.sched  TO th.ln.rate  => NEW th.ln.terms    TERMS issued  ✓ APPROVE
HALT
```

**Example B — REJECT (hard-floor breach, mandatory decline with reasons).**
The same intake, but this applicant's debt-to-income breaches a **hard
floor** (a *knockout* — a breach that cannot be waived). The moment the
statement audit surfaces it, the qualification chain is structurally
sealed off; the only legal terminal is a cited decline:

```
APPLY t.ln.income TO ax.ln.pre   => NEW th.ln.inc      verify income
APPLY t.ln.credit TO th.ln.inc   => NEW th.ln.dbt      tally obligations
APPLY t.ln.stmt   TO ax.ln.pre   => KNOCKOUT k.ln.dti  DTI over the hard floor  (knockout stands)
DECLINE CITING k.ln.dti          => DECLINED           ✗ REJECT — reason: DTI
HALT
```

The **reason set is composed by the harness, not the model** — the
cited ids equal the outstanding breaches exactly (`k.ln.dti` here; a
multi-breach case cites `k.ln.dti k.ln.ltv`), which is the
Regulation B "specific principal reasons" mapping. Two structural
guarantees make this trustworthy regardless of what the model ranks:
(1) the terms chain is gated on **zero outstanding knockouts**, so no
approval can execute while a breach stands; (2) every step is a
verified, replayable audit-log entry. In the 20,000-application run
both examples' patterns held with **zero wrong verdicts**.

## Layout

```
docs/
  commercial_loan_specialist_whitepaper_v3.md   the paper (latest)
  symbolic-line-grammar.md                       the language: states, ids, moves, outcomes
  figures/                                       fig 1–3 (architecture, state machine, pipeline)
  arm-records/                                   detailed per-arm records the paper cites
artifacts/
  auditable-by-construction-whitepaper-v3.pdf    designed PDF
  loan_whitepaper_v3.html                        self-contained web version
  make_*.py                                      figure + PDF builders
scripts/
  world.py                    the engine (WorldSpec/World; knockouts grammar)
  generate_loan_v2.py        the generator (coverage-specified, deterministic)
  train_sft.py                the trainer
  v14_grid.py                 the gate-grid runner
  loan2_*.py / *.sh          decline-arm build, gates, volume, red-team, tests
  {chunked_exec,episode_gate,v13_grid,generate_1k,twin_counterfactual}.py   deps
data/
  worlds/      loan2_* (decline + twins), loan_e1s/e2s (regression gates), rt_loan2_* (stress)
  tasks/       train/val loan2 + the 2×2 cell mixes
  manifests/   loan2_audit* (coverage/collision/disjointness gates)
  holdout/     sealed episodes (never trainable) + volume battery
  baselines/   loan2r2/ (all grids, verdicts, red-team, volume) + regression grids
models/
  gpt2-base/                       the base checkpoint (clone lineage root; SHA c7d00560…)
  frozen/loan2r2-cellC-s{12345,777,4242}/best   the certified decline students (3 seeds)
```

**Model weights** are not in this repo (GitHub's 100 MB/file limit); the
provenance (`FREEZE.json` + SHAs) is. The 3 certified decline students are
on the Hugging Face Hub:
**[shiv2060IsGreat/proposer-verifier-loan-specialists](https://huggingface.co/shiv2060IsGreat/proposer-verifier-loan-specialists)**
(fp32, SHA-matched to the freeze manifests). The base is standard
[`gpt2`](https://huggingface.co/gpt2).

## Reproduce

1. Generate the certified mix: `python scripts/generate_loan_v2.py --boundary-cells --out-suffix cellC`
2. Train (from base clone): see `scripts/loan2_2x2_cloud.sh` (cellC = boundary coverage, base ratio, 8 epochs, batch 8, tf32).
3. Gate: `scripts/loan2_gates.sh` → `data/baselines/loan2r2/*_grid.json`.
4. Volume + red-team: `loan2_volume_pilot.py`, `loan2_verdict10k.py`, `loan2_rt_run.py`, `loan2_rt4_fuzz.py`.

## Status & scope

Demonstration system; not validated on production loan data. The
rulebook is DTI-led and simplified — production commercial credit leads
with DSCR/LTV/global cash flow and must be re-authored with a domain
underwriter. Whitepaper §§7–9 (decline/volume/adversarial) are
pre-committee-review. Full limitations in the whitepaper §10.
