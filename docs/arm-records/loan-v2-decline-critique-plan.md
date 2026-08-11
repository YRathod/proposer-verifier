# Loan v2 Decline Arm — Kimi critique answers + implementation plan

**Date:** 2026-08-10
**Responds to:** `docs/arm-records/loan-v2-decline-arm.md` (Fable, 2026-08-08)
**Status:** critique + build plan. Build proceeds after this doc; training waits for human approval.

## A. Critique answers (spec §7)

1. **DECLINE legality — knockouts-non-empty is enough.** A knockout can
   only enter state via its policy rule firing (`APPLY tool TO target`
   → `KNOCKOUT k`), exactly as a theorem can only enter via its derive
   rule. There is no other write path (stage starts empty in every
   generated failing world; validator rejects staged knockouts without a
   policy table). So `knockouts ≠ ∅` already implies the
   breach-producing tool was applied — evidence-before-decline holds
   structurally. No extra guard needed; an extra guard would add a
   second, redundant legality channel for SGD to arbitrage (L2).
2. **Mix ratio 2:1 stands.** Decline at ~33% prior is enough mass to
   learn the action without flipping the base rate; the audit reports
   the realized ratio. Clutter share pinned at ≥ 25% of decline-pool
   records carrying ≥ 1 inert decoy (E4 pattern), decoys never `k.*`,
   and LN-D4 is the anti-presence-shortcut control with unchanged gold.
3. **Caps:** per gate, `productive gold moves + 2 × max tool inventory`
   (the a10 rule, same as v1), computed by the generator from the
   emitted manifest path lengths and pinned in `meta.move_cap_a10`
   pre-run. **Boundary band:** a near-miss applicant sits inside the
   pass band, one named band-step above the hard floor (bands are named
   classes — "modest"/"broad" style — never numbers, K3 stands). The
   near-miss twin pair flips exactly one attribute across the floor:
   same surface, same tool inventory; pass side carries the derive rule,
   fail side carries the policy rule. That is the hard cell because the
   surface delta is minimal (one glossed band word).
4. **LN-D3 stays in v2.** It is the composition cell of the two
   measured competences (revision, then decline) and the swap machinery
   already exists; splitting it into a later arm would leave the
   composition unmeasured exactly where the override reflex is most
   likely to over-fire. It is one gate, cheap, and sealed pre-train.
5. **v2.1 reserved surface suffices, with three explicit reservations.**
   (a) `policy` rule schema carries the `outcome` enum now; the loader
   accepts only `"knockout"` and rejects `"exception"`/`"waivable"` with
   a loud v2.1 error (schema slot reserved, semantics refused).
   (b) The `x.ln.*` prefix and the `EXCEPTIONS` section name are
   reserved: the validator rejects any `x.*` entity id now, and the
   render's section order documents `EXCEPTIONS` as landing between
   `OBJECTIONS` and `KNOCKOUTS` when v2.1 activates it.
   (c) `WAIVE` action name reserved — never emitted by v2
   `legal_actions`. Nothing else needs reserving now: tolerance bands
   are new policy-rule keys (unknown keys are already loud errors), and
   the v2.1 add-on lands by adding manifest data + one outcome branch,
   which is the same additive pattern as this arm.

## B. Design decisions (Kimi's call items)

- **Generator:** separate file `scripts/generate_loan_v2.py`
  (the spec's `_v2.py` option), importing the v1 module
  (`generate_loan.py` is import-safe — `__main__` guard) for the
  approve-side motif functions, ENTS/surfaces, and the seal helpers.
  v1 file is never edited. One v2 generator emits the whole v2 pool
  (approve + decline) so the 2:1 ratio is audited over one train file.
- **Activation flag:** the knockouts semantics pack activates on the
  *presence of the `policy` key* in a world manifest (even
  `"policy": []`). Rationale: clean twins of decline episodes must
  render the `KNOCKOUTS` section (as `none`) so the twin contract keeps
  identical surface shape; an empty-rules clean twin still declares the
  grammar. v1 manifests never carry the key → byte-identical behavior
  (rail 1).
- **Declined axiom as data:** new top-level manifest key
  `decline_axiom` (required iff `policy` declared; must be an entity;
  must not appear in derive/adoptable/swap — reachable only via
  DECLINE). No namespace magic in the engine (R5: semantics as data).
- **Terms-side gating:** when `policy` is declared and
  `knockouts ≠ ∅`, all *derive* APPLY outcomes are inert (`NOTHING`);
  policy-rule APPLYs stay live (so LN-D2 can accumulate multiple
  knockouts before declining). AUDIT/DROP/ADOPT are untouched, which is
  what makes LN-D3 (swap → re-derive → second basis fails hard →
  decline) reachable: knockouts stay empty until the final failing
  check.
- **Failing worlds bake the failure into the rules (spec §1.2):** in a
  disqualified world the rung's derive rule is *replaced* by the policy
  rule, so `th.ln.terms` is underivable and the disjunctive goal
  (`derived: th.ln.terms` OR `adopted: ax.ln.declined`) can only
  terminate on DECLINE. Clean twins restore the derive rule and carry
  `"policy": []`. `is_goal` needs no change — it is already disjunctive
  across fields.
- **Zero-drift on laptop hardware (rail 2, M7 caveat):** the committed
  v1 grid baselines were produced on a cloud RTX 5090; this laptop is a
  RTX 5060 (8 GB). Float-level byte-identity of model-dependent numbers
  across GPUs is not attainable, so rail 2 is run as two layers:
  (a) *artifact layer* — the generator's own byte-drift drill
  (`--rate-card-v2`-style assert) plus a full re-render/replay of every
  v1 world through the changed engine, diffed byte-identical (pure CPU,
  deterministic — this is the real proof the grammar change is dormant);
  (b) *model layer* — re-run the v1 grids (LN-E1S, LN-E2S, chain-curve,
  episode gate) locally into `scratch/zerodrift/` and diff against the
  committed baselines with a comparator that is exact on
  ranks/actions/resolved and tolerance-checked on masses; any semantic
  diff is a blocker, a float-only diff is reported with the hardware
  recorded (M7: the twin contract includes hardware).
- **Sealed episode layout:** `data/holdout/episodes/loan2/{ln_d1..ln_d4}/`
  with the v1 4-file shape (`episode.jsonl`, `twin.jsonl`,
  `seal_audit.json`, `manifest.json` of SHA-256s). Worlds
  `data/worlds/loan2_d{1..4}.json` + `_twin.json`; baselines
  `data/baselines/loan2_*.json`; students `models/frozen/loan2-gpt2-s{12345,777}`.
- **6th surface:** v2 gates use a fresh held-out surface family
  (new gloss register + fresh gate ids, g-prefixed like v1's 5th
  "docket" surface). v1's docket surface stays sealed v1 material and
  is never trained on (M5).

## C. File-by-file build plan

### C.1 Engine — `scripts/world.py` (additive, dormant-by-default)
1. `State`: add `knockouts: frozenset = frozenset()` as the LAST field
   (default keeps every existing 6-arg positional constructor in
   `generate_loan.py`, `episode_gate.py`, the E1–E5
   generators, and the battery builders working unchanged).
   `State.lines()` appends `| KNOCKOUTS ...` only when non-empty.
2. `WorldSpec`: new fields `policy: tuple` (raw rules),
   `policy_map: dict[(tool,target)] -> id`, `policy_declared: bool`
   (key presence), `decline_axiom: str | None`. `_TOP_KEYS` gains
   `"policy"`, `"decline_axiom"`. `initial_state` reads
   `stage.get("knockouts", [])`.
3. `validate()` additions (spec §2):
   - policy rule keys ⊆ `{tool, target, outcome, id}` (loud on unknown);
     `outcome == "knockout"` only — `"exception"`/`"waivable"` →
     explicit "reserved for loan v2.1" error;
   - every policy `tool`/`target`/`id` is an entity with a gloss;
     `id` must start `k.`;
   - policy `(tool,target)` disjoint from derive keys;
   - any entity id starting `x.` → loud v2.1 error; `exceptions`/
     `waivable` keys anywhere → loud error (unknown-top-level already
     errors; this makes the message name v2.1);
   - `policy` declared ⇒ `decline_axiom` present, is an entity, absent
     from derive/adoptable/swap targets;
   - `stage.knockouts` refs validated; non-empty stage knockouts require
     declared policy;
   - reachable-terminal stays a seal-time check (generator dry-run
     replays gold to goal on every gate world + twin).
4. `legal_actions`: when `policy_declared and st.knockouts`:
   `DECLINE CITING <sorted ids space-joined>` (harness-written, CONSERVE
   pattern — never authored).
5. `transition`: DECLINE branch — legal iff policy declared, knockouts
   non-empty, and the cited id set == outstanding set exactly
   (subset/superset → `NOTHING`; this *is* the reason-completeness
   invariant, structural); on fire: `adopted |= {decline_axiom}`,
   outcome `DECLINE CITING ... => DECLINED`. APPLY branch order:
   policy-rule hit → `KNOCKOUT <id>` (re-fire guard: id already present
   → NOTHING); then, if policy declared and knockouts non-empty →
   derive/CONFLICT outcomes inert; else legacy behavior.
6. `render`: `KNOCKOUTS` block (sorted, glossed, shuffle-seed aware)
   after `OBJECTIONS` iff `policy_declared`.

### C.2 Engine tests — `scripts/loan2_engine_test.py` (new)
Fixture worlds built in-memory: decline legality (empty → illegal,
subset/superset citing → NOTHING, exact → DECLINED + goal fires);
knockout production + re-fire guard; derive blocked past knockout,
policy still live (multi-knockout); revision-then-decline path legal;
v1 regression: every committed v1 world (`data/worlds/loan_*.json` +
chain-curve worlds) renders and enumerates legal actions byte-identical
pre/post change (snapshot diff).

### C.3 Zero-drift tooling — `scripts/loan2_zerodrift_check.py` (new)
Layer (a): reload all v1 worlds, assert render/legal/replay digests
match the pre-change snapshots (test C.2 doubles as this). Layer (b):
re-run v1 grids locally into `scratch/zerodrift/` and field-diff vs
`data/baselines/loan_e1s_grid.json`, `loan_e2s_grid.json`,
`chain_curve.json`, `episode_gate_*` — exact on rank/action/resolved,
tolerance on masses; writes `scratch/zerodrift/zerodrift_report.json`.
Never writes into `data/baselines/`.

### C.4 Generator — `scripts/generate_loan_v2.py` (new)
- Policy table as data: predicates `dti`, `ltv`, `docs`; per predicate a
  pass band and a hard band (named bands in glosses — number-free, K3);
  rule id `k.ln.<pred>` (+ g-prefixed gate variants).
- Applicant sampler: pass / knockout / boundary (near-miss, one
  band-step above floor) per predicate; multi-knockout combinations for
  LN-D2's pool analogues; docket/band placeholders like v1's S_DOCKET.
- Motifs: `decline_knockout` (check → KNOCKOUT → DECLINE CITING),
  `revision_then_decline` (expose → swap → re-derive → check fails hard
  → DECLINE), `clutter` (inert decoys, gold untouched, ≥ 25% of decline
  records), alongside the six v1 approve motifs imported from the v1
  module. Same record schema (`format_version 1.1`, stages `st.LN2.*`).
- Bars: ≥ 32 unique renders per (predicate × outcome × surface),
  recomputed from disk by the audit (K1 pattern); approve:decline
  ≈ 2:1 by record count, realized ratio in the audit JSON.
- Sealed gates LN-D1..D4 (+ both-direction twins + near-miss boundary
  pairs) via a seal function mirroring `seal_episode`; caps by the a10
  rule pinned in meta; worlds `data/worlds/loan2_d{1..4}[_twin].json`;
  episodes under `data/holdout/episodes/loan2/`; manifest.json SHA
  bundles like v1.
- Audit `data/manifests/loan2_audit.json`: coverage, ratio, all-`k.*`
  glossed, no-`x.*`, gold DECLINE strings harness-derived, reason
  completeness, gold replay reaches goal on every gate world, twin
  dry-runs, and a v1 byte-drift drill re-run in memory.
- Emits `data/tasks/train_loan2.jsonl` / `val_loan2.jsonl`.

### C.5 Consumers
- `scripts/loan_rank_battery_loan2.py` (new, clone of the v2
  battery builder pointed at the loan2 episode dirs; stage-aware replay,
  outcome gate asserted).
- `scripts/twin_counterfactual.py` (additive): new firing classes
  in `would_be_firing_strings` — `decline_citing` (on clean twins: the
  `DECLINE CITING <ids>` string over the paired episode world's policy
  ids — false-decline mass) and `advance_derive` (on disqualified
  twins: the derive-chain APPLY strings the policy rules replaced —
  false-approve mass, closes §8.2). Both generated from world-grammar
  data of the loaded pair, scored unmasked, legal-argmax comparator
  unchanged. `load_world_pair` already loads both specs; the episode
  spec is passed through. v1 callers see no behavior change (classes
  only exist when policy declared).
- `scripts/v14_grid.py` (additive): pin presets
  `loan2_d1..d4` (marker + gold; DECLINE golds), `--pin-preset`
  choices extended; B2 twin scoring picks up the new firing classes via
  `score_twin`.
- `scripts/loan2_datasheet.py` (new): decline rows + reason
  lists, generated from gate JSONs only (K5). Whitepaper untouched
  until gates pass (spec §6).

### C.6 Training + gates (local laptop: RTX 5060 8 GB / CPU fallback)
- `scripts/train_sft.py` (additive): `provenance_v2` gains
  `init_checkpoint: {path, sha256}` (SHA-256 of `model.safetensors`,
  reusing `_sha256_file`; the clone-lineage attestation spec §5 asks
  for). `HYPOTHESIS_STAGES` guard gains the `st.LN2.*` sealed stage ids
  so v2 sealed content can never train.
- `scripts/loan2_train.sh` (new): VRAM wait guard (< 3500 MiB,
  the `loan_overnight.sh` pattern); clone `models/gpt2` →
  `scratch/models_loan2/gpt2-init` (fresh clone, never a v1 loan
  checkpoint); train 2 seeds:
  `train_sft.py --model scratch/models_loan2/gpt2-init
   --train data/tasks/train_loan2.jsonl --no-ladders
   --eval-files data/tasks/val_loan2.jsonl
   --out scratch/models_loan2/loan2-s{12345,777}
   --epochs 5 --batch-size 2 --lr 5e-5 --eval-every 200 --seed <s> --tf32`
  (v1 hyperparams kept: epochs 5, lr 5e-5; batch 2 + tf32 is the proven
  local-8GB setting from the overnight script; M7 recorded in the card).
  CPU fallback documented (batch 1, no tf32) but expected path is CUDA.
- `scripts/loan2_freeze.sh` (new): copy `best/` →
  `models/frozen/loan2-gpt2-s{12345,777}/` + `freeze_manifest.json`
  (SHA of `model.safetensors`, loan precedent) + train card.
- `scripts/loan2_gates.sh` (new): (1) zero-drift check C.3;
  (2) zero-shot grids LN-D1..D4, both seeds → `data/baselines/loan2_*`
  (zero-shot grid BEFORE any remediation — standing rail);
  (3) regression: v1 LN-E1S/E2S grids on the NEW students must hold
  (rank 1/67, 2/2 resolved) and clean-twin mass stays 0.000;
  (4) loan2 rank battery probe (mean-logprob, all-legal ranking, M4);
  (5) twin counterfactuals both directions; (6) verdict JSON.

### C.7 Explicit non-goals for this arm
No `exceptions`/`x.*`/`WAIVE` semantics; no whitepaper edits; no v1
file edits anywhere; no retraining/moving of v1 frozen students; no new
dependencies (torch 2.13.0+cu130 in `.venv` already).

## D. Verification before handing back for approval
1. `loan2_engine_test.py` green.
2. Zero-drift layer (a) green; layer (b) report generated (semantic
   equality required; float-only diffs disclosed).
3. `generate_loan_v2.py` runs end-to-end, `loan2_audit.json`
   `all_gates_pass: true`; sample records inspected by eye.
4. Battery builds; `manifest.json` SHAs verify.
5. Training/gate scripts syntax-checked but NOT run (awaiting human
   approval — zero-shot grid and training start only after sign-off).
