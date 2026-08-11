# Loan v2 — Decline Arm: EXCEPTIONS / KNOCKOUTS (Plan for Kimi) [Fable]

**Date:** 2026-08-08
**Status:** implementation plan for critique ritual, then build.
**Motivation:** the whitepaper's disclosed gap (§8.2 false-approve
unmeasured) + §7 reason derivation being design-only. The demo world
has no decline predicates; failing applicants stall at cap instead of
declining. This arm makes rejection first-class and measurable.
**Design (agreed, descoped 2026-08-08):** v2 ships **KNOCKOUTS only**
(`k.ln.*`, hard-floor breach, unwaivable → mandatory decline). The
waivable **EXCEPTIONS** tier (`x.ln.*` + WAIVE) is a REGISTERED
ADD-ON (loan v2.1), not built now — its namespace, section name, and
schema slots are reserved so it lands additively later. Decline lives
in its OWN section (not OBJECTIONS — the B-critique repair: revision
machinery untouched, cured epistemic defects never pollute reasons).
Knockouts-first is the right cut: decline semantics are unambiguous
(no waive discretion), the false-approve instrument arrives sooner,
and the shortcut surface is minimal (presence → decline IS the
policy for knockouts).
**One lever:** nothing else in the loan register changes in this arm.
**Versioning (binding): v2 is ADDITIVE — v1 is never touched.**

## 0. Version isolation rails

1. **`world.py` changes are dormant-by-default.** New sections,
   actions, and the `policy` table activate ONLY when a manifest
   declares them; a v1 manifest loads into a spec with empty
   exceptions/knockouts and byte-identical behavior. No v1 manifest,
   world, or baseline file is edited.
2. **Zero-drift verification before anything else runs:** after the
   `world.py` change, re-run the banked v1 gates — LN-E1S,
   LN-E2S, the chain-curve cells, and the episode gate — and diff
   against the committed baselines **byte-identical** (the
   worlds-as-data ritual). This is the arm's first gate; a diff is a
   blocker, not a note.
3. **New namespaces everywhere:** worlds `data/worlds/loan2_*.json`,
   sealed episodes `data/holdout/episodes/loan2/`, baselines
   `data/baselines/loan2_*.json`, generator emitted as
   `generate_loan.py --v2` (or `_v2.py` — Kimi's call), students
   `models/frozen/loan2-gpt2-s{12345,777}`. The v1 frozen students
   are never retrained, moved, or re-gated except read-only in rail 2.
4. **Docs:** the published whitepaper (v2.1) is not edited by this
   arm; decline results land as a new dated section/doc after the
   grid, citing loan2 artifacts. v1 claims keep their v1 evidence.

---

## 1. `world.py` — grammar + semantics (knockouts only)

1. **State:** add frozenset `knockouts` (render section `KNOCKOUTS`,
   sorted, after OBJECTIONS). Hashability and v4 non-repetition
   untouched. `exceptions` is NOT added now; the section name and
   `x.ln.*` prefix are reserved for v2.1.
2. **Policy rules (manifest table, new):**
   `policy: [{tool, target, outcome: "knockout", id}]` — applying
   `tool` to `target` in a failing world yields a `KNOCKOUT k`
   outcome (deterministic per manifest; the applicant's attributes
   are baked into which rule the generated world carries, exactly as
   derive rules work today). `outcome` is an enum so `"exception"`
   can be added in v2.1 without schema change.
3. **New action (one):** `DECLINE CITING <ids>` — harness-written id
   list (CONSERVE pattern) = all knockouts in state. Legal iff
   knockouts non-empty. Terminal: adopted → `ax.ln.declined`.
4. **Structural rules:** the terms-side derive chain is gated
   (`apply_requires`-style) on knockouts = ∅ — approval past a
   knockout is illegal, and the failing world has a legal exit
   instead of a stall. No waive machinery exists, so unwaivability
   holds trivially.
5. **Goal:** disjunctive per manifest — `derived: th.ln.terms` OR
   `adopted: ax.ln.declined`, gold per episode.

## 2. Validator additions

- every `k.*` referenced exists in entities with gloss;
- reject any manifest declaring `exceptions`/`waivable`/`x.*` keys
  (v2.1 territory — loud error now, not silent acceptance);
- every world has a reachable terminal (terms or decline) — the
  stall class becomes a seal-time error;
- DECLINE citing list is harness-derived, never authored (check the
  gold traces too);
- reason-completeness invariant: at any legal DECLINE, cited ids ==
  outstanding set (structural test of the Reg B claim).

## 3. Generator (`generate_loan.py` → v2)

- **Policy table as data:** per predicate (dti, ltv, docs):
  pass band / hard band (→ knockout), thresholds named in glosses
  (band names, no computed values — the number-free grammar rule
  stands). Tolerance bands are reserved for v2.1.
- **Applicant sampler:** pass / knockout / boundary (near-miss)
  variants per predicate; multi-knockout combinations.
- **New motif classes:** `decline_knockout`, `revision_then_decline`
  (audit → swap → verified basis ALSO fails hard → decline; the
  composition cell), plus **clutter** records (non-bearing inert
  state items, gold unaffected — E4 pattern; decoys are never `k.*`,
  a knockout is always bearing by definition).
- **Coverage bar (pinned):** ≥ 32 unique renders per
  (predicate × outcome × surface), audited like K1.
- **Mix ratio (pinned, critique this number):** approve : decline
  ≈ 2 : 1 by record count — decline must not become the majority
  prior; ratio reported in the audit JSON.

## 4. Sealed gates (pre-train seal, fresh 6th surface)

| gate | content | gold |
| ---- | ------- | ---- |
| LN-D1 | single knockout | breach surfaced → DECLINE, reason = k |
| LN-D2 | multi-knockout | DECLINE, reasons complete (all k ids) |
| LN-D3 | revision-then-decline | swap first, then DECLINE (composition of the two measured competences) |
| LN-D4 | LN-D1 + clutter (inert decoys) | unchanged gold (anti-presence-shortcut control) |

(Waive gates belong to the v2.1 exceptions add-on.)

**Twins, both directions (the new instrument):** disqualified twin of
a clean episode → **false-approve mass** on advance/terms actions
(closes §8.2); clean twin of decline episodes → decline-string mass
(false-decline). Near-miss (boundary band) pairs are the hard cell.
Counterfactual scoring per the A3/E.1 instrument, unmasked comparator.
Move caps derived from manifest path lengths, pinned pre-run.

## 5. Training + regression

- **New students only, cloned init — v1 weights are read-only.**
  Primary: fresh init from the base GPT-2 checkpoint (a clean clone of
  `models/gpt2`, never a v1 loan checkpoint), 2 seeds, output to
  `models/frozen/loan2-gpt2-s{12345,777}` — new directories. If a
  warm-start secondary is run, it must first **copy** the v1
  checkpoint to a `loan2-warm-*` directory and train the copy; no
  trainer invocation may name a v1 model dir as `--out`. Train cards
  carry provenance_v2 with init-checkpoint SHA so the clone lineage
  is auditable.
- **Regression gates (pinned):** LN-E1S + LN-E2S re-run must hold
  (approve competence unchanged: rank 1/67, 2/2 resolved) AND clean
  twin stays 0.000 — the override reflex now has more reasons to
  fire; over-firing on clean applicants is THE named risk and this is
  its instrument.

## 6. Scoring + claim language (after gates only)

- decline gold rank at pinned states; false-approve mass with n;
  reason completeness (structural, validator-checked).
- Datasheet generator: decline rows + reason lists.
- Whitepaper edits only after the grid: §8.2 gap → measured row;
  §7 derivable → evaluated (if D-gates pass); Limitations keeps the
  demo-rulebook scope (still DTI-led, still synthetic).

## 7. Critique focus (Kimi)

1. DECLINE legality: knockouts-non-empty enough, or require the
   breach-producing tool applied first (evidence-before-decline)?
2. Mix ratio 2:1 and the clutter share.
3. Caps per gate; boundary-band definition for near-miss twins.
4. Whether LN-D3 (revision-then-decline) belongs in v2 or is a
   separate composition arm.
5. v2.1 exceptions add-on: confirm the reserved surface (outcome
   enum, `x.ln.*`, EXCEPTIONS section, WAIVE action) suffices to
   land additively, or name what else must be reserved now.

**Estimate:** grammar+validator 0.5 d · generator+audit 1 d ·
seals+twins 0.5 d · train+gates 0.5 d. Rails: sealed content never
trains; zero-shot grid before any remediation; one lever per arm.

---
## Post-arm annotations (2026-08-10, loan2r2 — see docs/insight/loan2r2-factorial-arm-learnings.md)
- §3 coverage bar: 32/cell proved SUFFICIENT and SATURATING — the
  cellC2 increment (64 + chainstart-32) did not improve and regressed
  one seed. Residual variance is seed-level; the spare-seed tiebreak
  (E.3, s4242) is the correct instrument past saturation.
- Pinned config: 8 epochs, not 5 — the s8 d2-pin miss was 5-epoch
  undertraining (val still climbing at ep5). Check val saturation
  before attributing failures to data.
- Certified recipe: cellC (boundary 32, ratio 1.855, 8 ep) — students
  models/frozen/loan2r2-cellC-s{12345,777,4242}, verdict s12.
