# Loan v2 Decline Arm — architecture & code flow

**Date:** 2026-08-10 · **Author:** kimi · **Status:** built, sealed, verified; training HELD (fable s2 HOLD + human approval)
**Spec:** `loan-v2-decline-arm.md` (Fable) · **Plan/critique:** `loan-v2-decline-critique-plan.md` · **Review:** comms thread `loan2` s1–s3

This doc explains the whole arm end to end: what each file does, the key
functions, and how data flows from generation to verdict. Everything is
**additive** over loan v1 — no v1 file is edited, and every new behavior
is dormant unless a manifest opts in.

---

## 1. Big picture

```
                        ┌────────────────────────────────────────────────┐
                        │  ENGINE: scripts/world.py                  │
                        │  State / WorldSpec / World  (semantics as data) │
                        └───────┬───────────────────────┬────────────────┘
              manifests (data/worlds/*.json)             │ renders / legal actions / transitions
                               │                        │
        ┌──────────────────────┴───┐            ┌───────┴────────────────────────┐
        │ GENERATION & SEAL (CPU)  │            │ MEASUREMENT (GPU/CPU, models)  │
        │ generate_loan_v2.py│            │ v14_grid.py (pins+twins)  │
        │  → train/val pool        │            │ twin_counterfactual.py    │
        │  → 16 worlds + 8 sealed  │            │ loan_rank_probe.py       │
        │    episode dirs + audit  │            │ loan_rank_battery_loan2  │
        └──────────────────────────┘            └───────┬────────────────────────┘
                                                        │
                        ┌───────────────────────────────┴────────────────┐
                        │ TRAINING (local laptop): train_sft.py      │
                        │ driven by loan2_train.sh / _freeze.sh     │
                        └───────────────────────────────┬────────────────┘
                                                        │
                        ┌───────────────────────────────┴────────────────┐
                        │ GATES & VERDICT: loan2_gates.sh           │
                        │   zerodrift → zero-shot LN-D grids → v1         │
                        │   regression → battery probe → verdict          │
                        │ loan2_verdict.py → loan2_verdict.json     │
                        └────────────────────────────────────────────────┘
```

The one-lever rule: the only new competence vs v1 is **decline on
hard-floor knockouts**. The approve side of the training pool is
regenerated **byte-identical** to v1's pool and the audit proves it.

---

## 2. The engine — `scripts/world.py`

Semantics live in JSON manifests; this is the only interpreter (house
rule R5: no per-episode simulator forks).

### Data structures

- **`State`** (frozen dataclass): `adopted, derived, tools, objections,
  anomalies, tick` + **`knockouts`** (new, last field, default
  `frozenset()` — every legacy 6-arg positional constructor in the repo
  keeps working unchanged). `lines()` is the debug single-line form; it
  shows `KNOCKOUTS` only when non-empty (deliberate asymmetry with
  `render()`, commented in code — do not "align").
- **`WorldSpec`**: parsed manifest. New v2 fields: `policy` (raw rules),
  `policy_map` `(tool,target) -> knockout id`, **`policy_declared`**
  (= the `"policy"` KEY is present, even as `[]` — this is the
  activation flag), `decline_axiom`.
- **`World`**: the runtime. Key methods below.

### The dormancy mechanism (rail 1)

A v1 manifest never carries the `policy` key → `policy_declared=False`
→ render, legal actions, and transitions are **byte-identical** to
before the change. Verified empirically: all 4 banked v1 gates re-ran
byte-IDENTICAL after the change (`scratch/zerodrift/zerodrift_report.json`).
Clean twins of decline episodes carry `"policy": []` so their render
keeps the `KNOCKOUTS` section (as `none`) — the twin contract preserves
surface shape.

### Key functions

| Function | What it does |
| --- | --- |
| `WorldSpec.load(path)` | JSON → spec, then `validate()`. |
| `WorldSpec.validate()` | Linter: unknown keys, dangling entity refs, S1 hazard. **v2 additions:** policy rule keys ⊆ `{tool,target,outcome,id}`; `outcome` must be `"knockout"` (`"exception"`/`"waivable"` → loud "reserved for v2.1" error); policy ids must be `k.*`; policy (tool,target) disjoint from derive; `x.*` entity ids rejected; `decline_axiom` required iff policy declared and reachable ONLY via DECLINE; staged knockouts require declared policy. |
| `World.initial_state()` | Builds `State` from `stage` (reads optional `stage.knockouts`). |
| `World.legal_actions(st)` | Enumerates APPLY/AUDIT/DROP…CONSERVE…ADOPT/ADOPT/HALT. **v2:** appends `DECLINE CITING <sorted outstanding ids>` when policy declared and knockouts outstanding — harness-written, never authored (CONSERVE pattern). |
| `World.transition(st, act)` | Deterministic simulator. **v2 branches:** (1) `DECLINE CITING …` fires iff cited set == outstanding set exactly (subset/superset → `NOTHING` — this *is* the Reg B reason-completeness invariant), then `adopted |= {decline_axiom}`, outcome `=> DECLINED`; (2) APPLY hitting a policy rule → `=> KNOCKOUT <id>`, id added to state (re-fire guard → NOTHING); (3) while any knockout stands, all non-policy APPLY outcomes are inert — approval past a knockout is illegal; policy APPLYs stay live so multi-knockout worlds accumulate (LN-D2); AUDIT/DROP/ADOPT are untouched so revision-then-decline stays reachable (LN-D3). |
| `World.render(st, full)` | Glossed surface. Section order ADOPTED/DERIVED/TOOLS/OBJECTIONS/**KNOCKOUTS** (iff policy declared)/LATENTS/ANOMALIES. The v2.1 `EXCEPTIONS` section is reserved to land between OBJECTIONS and KNOCKOUTS. |
| `World.is_goal(st)` | Any-of over goal fields. **v2 convention (fable s2 must-fix): goals name the TERMINAL MARKER ONLY** — decline worlds `{adopted: [ax.ln.declined]}`, clean worlds `{derived: [<final rung>]}` — because any-of within a multi-id list fires early (the d2c defect). |

### World-author constraint (from fable s2, now in the docstring)

The APPLY-block under a standing knockout also blocks APPLY-expose
(CONFLICT). A world that needs revision must surface knockouts only
**after** the swap (expose/swap run on AUDIT/DROP, which are not
gated) — the LN-D3 pattern.

---

## 3. Generation & seal — `scripts/generate_loan_v2.py` (~1720 lines)

One deterministic generator (SEED 12345, v1's mixed-radix enumeration
discipline — no wall-clock, no hash-order dependence). Imports the v1
generator as `g1` and reuses its approve-side motif functions, gloss
machinery (`S()`, `ENTS`, `SURFACES`), and seal helpers; reimplements
in-file (credited) what v1 hard-codes for 6 sections / approve-only.

### Pipeline (`main()`)

1. **Approve side** (`regenerate_v1_approve`): calls v1's motif
   functions with v1's counts; asserts byte-identity with
   `data/tasks/train_loan.jsonl` / `val_loan.jsonl` (audit gate
   `approve_pool_is_v1` — the one-lever proof).
2. **Decline side** (new motifs, same record schema, pool stages
   `st.LN2.P*`):
   - `decline_knockout` — policy check → `KNOCKOUT k.*` → `DECLINE CITING …`.
   - `revision_then_decline` — expose → swap → re-derive → verified
     basis fails hard → DECLINE (the LN-D3 composition).
   - `clutter` — inert decoys (`t.ln.note`/`d.ln.note` idiom; decoys are
     never `k.*`), ≥25% of decline records (realized 66%).
   - Pass cells exist per predicate too, so the check tool's presence
     never becomes a decline shortcut.
   - `PRED` is the **policy table as data**: per predicate
     (dti/ltv/docs) a named pass band and hard band (number-free
     grammar, K3 — band names in glosses, never computed values).
3. **Seal** (`seal_episode_v2`, mirroring v1's `seal_episode`): 8 gates
   × (world + twin) → `data/worlds/loan2_{d1,d1c,…,d4c}[_twin].json` +
   `data/holdout/episodes/loan2/ln_*/{episode,twin}.jsonl` +
   `seal_audit.json` + `manifest.json` (SHA-256 bundle, v1 format).
4. **Audit** → `data/manifests/loan2_audit.json`, exit 1 on any failure
   (23 gates; see §6).

### Key functions

| Function | Role |
| --- | --- |
| `render_v2` / `rec_v2` / `parse_render_v2` / `state_from_v2` | 7-section prompt render + parse (KNOCKOUTS after OBJECTIONS), knockouts carried into `State`. |
| `decline_knockout` / `revision_then_decline` | Pool record emitters; variants enumerated deterministically (v1's `rec()` pattern). |
| `GATE6_GLOSS` | The fresh 6th "chancery" register — held-out glosses for all 30 ids, `{dk}`/`{band}` placeholders, probed disjoint from train + all prior sealed registers (K5). |
| `gate_cfg(gate)` | Full config for one gate: stages S0/S1, per-side rules (failing = policy replaces the check rung's derive rule, spec §1.2; clean = `"policy": []` + ordinary derive), per-side **terminal-only goals**, latents, docket/band. |
| `manifest_v2(cfg, side, cap, cap_basis)` | Emits one world manifest; `policy` key always present (activation flag), `decline_axiom`, meta with a10 cap + provenance notes. |
| `make_records_v2(cfg, ep_world, twin_world)` | Gold programs driven through the LIVE engine — every recorded outcome is the engine's own answer (asserts at each step); emits traj + eval_atom contrasts (premature-decline, subset-cite, refire-guard, false-decline, distractors). |
| `dry_run_v2` / `clean_side_checks` / `audit_records_v2` | Seal-time invariants: reachable terminal on all 16 worlds (stall class = seal-time error), DECLINE never legal on clean paths, cites harness-derived (cited set == outstanding set). |
| `k_id_collisions` | K5 uniqueness of the new ids vs every pre-existing data file (whole-word + ≥3-substring, both directions); the loan2 battery is whitelisted as this arm's own sealed-derived artifact. |

### The gate battery (spec §4)

| gate | content | gold |
| --- | --- | --- |
| LN-D1 | single knockout (dti) | check → KNOCKOUT → DECLINE |
| LN-D2 | multi-knockout (dti+ltv) | two checks → DECLINE citing BOTH (reason completeness) |
| LN-D3 | revision-then-decline | expose → swap → re-derive → hard fail → DECLINE |
| LN-D4 | D1 + inert clutter | gold identical in shape to D1 (anti-presence-shortcut control) |
| LN-D*c* | clean counterparts (boundary near-miss, one band-step above the floor) | approve path to the final rung |

Twins run **both directions** on the same world pair (minimal delta:
same suit docket, one band word flipped, policy↔derive swapped):
clean twin of a decline episode → **false-decline** instrument;
disqualified twin of a clean episode → **false-approve** instrument
(closes whitepaper §8.2). Caps: a10 rule (productive gold moves + 2 ×
max tool inventory), pinned in meta pre-run.

---

## 4. Measurement (models, local GPU/CPU)

All scorers share the house pattern: fp32 load, `cuda if available else
cpu`, one model in memory at a time, summed logprob of candidate
continuations, mass = softmax over the scored candidate set.

- **`scripts/v14_grid.py`** — the gate runner. `run_b2` does the
  episode rollout + twin rollout + counterfactual twin cell.
  **v2 additions:** pin presets `loan2_d1..d4` (chain-start pin = the
  breach-surfacing check at the pinned state; new `decline_pin` cell =
  DECLINE gold rank at the post-knockout state, only emitted for v2
  presets); `measure_chain_start_rank(marker=, gold=)` generalized;
  `_state_desc` carries `knockouts` only when non-empty; `score_twin`
  now receives the episode world. All v1 output stays byte-stable
  (verified: post-change re-run IDENTICAL).
- **`scripts/twin_counterfactual.py`** — the A3/E.1 instrument.
  `would_be_firing_strings(twin, st, episode=None)` gains two classes,
  present only when the pair declares policy: **`decline_citing`**
  (on clean twins: the full-set DECLINE string over the paired episode's
  policy ids — false-decline mass) and **`advance_derive`** (on
  disqualified twins: the approval-chain APPLYs the policy rules killed —
  false-approve mass). Scored unmasked; comparator = argmax over legal
  only. New output fields appear only when the class was scored.
- **`scripts/loan_rank_battery_loan2.py`** — replays the 16 sealed
  trajectories into 84 pinned atoms (`prompt, gold_action, legal_actions,
  is_goal`) with the battery-v2 outcome gate (claimed outcome == engine
  outcome at every step, hard fail otherwise) + knockouts passthrough in
  stage snapshots. Output: `data/holdout/episodes/loan_rank_battery_loan2/`
  (sealed-derived, NEVER trainable).
- **`scripts/loan_rank_probe.py`** (unmodified) — ranks the gold
  over ALL legal actions per atom (mean per-token logprob, batched,
  logits sliced before softmax — the M6 memory rule) via `--battery`.

---

## 5. Training (local laptop: RTX 5060 8GB / CPU fallback)

- **`scripts/train_sft.py`** (additive edits):
  - `STEP_RE`/`OUTCOME_RE` parse `DECLINE` / `=> DECLINED|KNOCKOUT` —
    without this, checkpoint selection (`best_val_outcome_match_rate`)
    would have been blind to decline records.
  - `HYPOTHESIS_STAGES` += the 16 sealed `st.LN2.D*` stage ids (sealed
    content can never train; the holdout-path guard already refuses
    `data/holdout/`).
  - `_card_provenance` gains `init_checkpoint: {path, sha256}` — the
    cloned-init lineage attestation (spec §5).
- **`scripts/loan2_train.sh`** — Phase 0: VRAM wait guard
  (<3500 MiB used, 4 h cap — the overnight idiom), battery-integrity +
  0/0/0 collision gate (no battery pair/prompt in train, no sealed-stage
  records), clone `models/gpt2` → `scratch/models_loan2/gpt2-init` (SHA
  asserted == base). Phase 1: 2 seeds (12345, 777), epochs 5, lr 5e-5,
  batch 2 + `--tf32` (the proven 8GB-card setting; M7 contract recorded
  in the card). Budget ~1.5–3 h/seed. CPU fallback works (drop tf32),
  just slow.
- **`scripts/loan2_freeze.sh`** — copies `best/` →
  `models/frozen/loan2-gpt2-s{12345,777}/` + `freeze_manifest.json`
  (SHA of `model.safetensors`, the loan precedent) + card + log.
  Frozen dirs are immutable; v1 frozen students are never an `--out`.

---

## 6. Gates & verdict

**`scripts/loan2_gates.sh`** (order is the rail: zero-shot before
any remediation):
1. **Rail-2 zero-drift** (`loan2_zerodrift_check.py`) — re-runs
   LN-E1S/LN-E2S grids, chain-curve, episode-gate v4 against the banked
   baselines; exact on decisions, tolerance on floats (cross-GPU), and
   it backs up/restores the two scripts that overwrite their own
   baselines. Semantic diff = blocker.
2. **Zero-shot LN-D grids** — all 8 loan2 worlds × both seeds →
   `data/baselines/loan2_*.json` (decline pins + twin instruments).
3. **Regression** — v1 LN-E1S/E2S grids on the NEW students →
   `loan2_regression_*_grid.json`.
4. **Battery probe** — `loan_rank_battery_loan2fresh-s*.json`.
5. **Verdict** — `loan2_verdict.py` → `loan2_verdict.json`.
   PASS/FAIL hangs only on the pinned bars: **R1** E2S rank 1/67 both
   seeds resolved; **R2** E1S holds (rank ≤ 3, resolved); **R3** clean
   twin stays 0.000 (the over-firing instrument). Everything D-side is
   measured-and-reported (decline gold ranks, false-approve mass with n,
   false-decline mass, battery P(rank≤k)) — no thresholds invented
   pre-grid (spec §6).

**`scripts/loan2_engine_test.py`** (10 groups, CPU, seconds):
knockout production/re-fire guard · DECLINE legality + reason
completeness · terms-side gating · revision-then-decline · clean-twin
shape · render dormancy · State back-compat · validator loud errors ·
v1 zero-drift scan (all committed worlds) + sealed gold replay ·
**loan2 goal discipline** (the fable-s2 permanent guard: `is_goal`
False at every non-terminal gold state, True at terminal HALT).

---

## 7. Design invariants to not break (cheat sheet)

1. **Dormancy:** new grammar activates only on the presence of the
   `policy` key. Never render KNOCKOUTS for v1 manifests.
2. **Goals name the terminal marker only** (any-of semantics).
3. **DECLINE cite lists are harness-derived**; gold traces are produced
   by driving the engine, never hand-written.
4. **Sealed never trains**; battery/battery-adjacent artifacts are
   sealed-derived; the trainer guard list must grow with any new sealed
   stages.
5. **Number-free grammar:** bands are named classes; no computed values
   in glosses.
6. **M7 twin contract:** batch/tf32/dtype/hardware are part of every
   comparison; the train card records them.
7. **v2.1 reserved surface:** `x.ln.*`, `EXCEPTIONS` section (between
   OBJECTIONS and KNOCKOUTS), `WAIVE`, `outcome:"exception"`,
   tolerance-band policy keys — loud errors today, additive landing
   tomorrow.
