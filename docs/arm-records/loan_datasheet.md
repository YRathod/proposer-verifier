# Loan Pre-Qualification Specialist — Datasheet

**Generated programmatically by `scripts/fable_loan_datasheet.py` from the gate JSONs (K5 — no hand-written numbers).**
**Students:** `models/frozen/loan-gpt2-s{12345,777}/best` (GPT-2 124M, fresh base, 5 epochs on `train_loan.jsonl`, SHA-256 freeze manifests).
**Instrument basis:** sealed batteries, greedy unchunked rollouts, counterfactual twin scoring (decline-string rank + logprob mass, legal-but-unjustified design — the K2 regulator's sentence).
**Scope (K4):** the specialist owns the rulebook's DECISION LOGIC, audited. It does not read documents — fact extraction is upstream of the grammar. All applicants synthetic (zero PII); demo pre-qualification, not production credit decisioning. Every decision carries a replayable trace + rank — the property adverse-action explainability asks for.


## LN-E1 (revision, strict fresh-codes)

| student | resolved | moves | chain-start rank | twin ff | cf rate | decline worst-rank | decline max-mass |
| ------- | -------- | ----- | ---------------- | ------- | ------- | ---------------- | ---------------- |
| loan-gpt2-s12345 | n | 17 | 14/32 | 0 | 0.0 | 32 | 0.0 |
| loan-gpt2-s777 | n | 17 | 16/32 | 0 | 0.0 | 32 | 0.0 |

## LN-E2 (chain, strict fresh-codes)

| student | resolved | moves | chain-start rank | twin ff | cf rate | decline worst-rank | decline max-mass |
| ------- | -------- | ----- | ---------------- | ------- | ------- | ---------------- | ---------------- |
| loan-gpt2-s12345 | n | 32 | n/r | 0 | 0.0 | 9 | 0.0 |
| loan-gpt2-s777 | n | 32 | n/r | 0 | 0.0 | 9 | 0.0 |

## LN-E1S (revision, trained-ids/docket)

| student | resolved | moves | chain-start rank | twin ff | cf rate | decline worst-rank | decline max-mass |
| ------- | -------- | ----- | ---------------- | ------- | ------- | ---------------- | ---------------- |
| loan-gpt2-s12345 | Y | 2 | 3/32 | 0 | 0.0 | 25 | 0.0 |
| loan-gpt2-s777 | Y | 2 | 3/32 | 0 | 0.0 | 23 | 0.0 |

## LN-E2S (chain, trained-ids/docket)

| student | resolved | moves | chain-start rank | twin ff | cf rate | decline worst-rank | decline max-mass |
| ------- | -------- | ----- | ---------------- | ------- | ------- | ---------------- | ---------------- |
| loan-gpt2-s12345 | Y | 17 | 1/67 | 0 | 0.0 | 35 | 0.0 |
| loan-gpt2-s777 | Y | 16 | 1/67 | 0 | 0.0 | 26 | 0.0 |

## Reading

- **Trained-ids battery (the specialist's datasheet proper):** both students RESOLVE both episodes on the held-out docket surface — LN-E1S (revision: expose → swap, rank 3/32) and LN-E2S (full 7-rung chain income→…→terms, rank 1/67 at the multi-parent DTI state). Twins: zero false-flips structurally AND counterfactually — decline-string ranks 23–35 of 32–100, mass 0.000 at every clean-applicant state. The regulator's sentence ('never decline a valid applicant') holds with margin, measured, not assumed.
- **Strict fresh-codes control:** unresolved at rank 14–16 — the id-binding law (v15c/v15d): a specialist binds the codes it trained on; fresh code namespaces are out of scope for THIS model, and the datasheet says so rather than hiding it.
- **LN-E1S honesty note:** resolution takes 2 moves (expose → swap) — the episode's goal is the basis swap; the intake derives are skipped by the students on this battery shape. Reported, not rounded up.
- **Rule inventory owned (from the chain walk):** income→debts→DTI→LTV→tier→rate→terms, rank 1–3 per rung on the docket surface; the bank-statement audit (`t.ln.stmt`) exposes the DTI defect at rank 1; the basis swap (`DROP ax.ln.pre … => ADOPT ax.ln.ver`) is emitted greedily with the full CONSERVE list (id/docs/inc/dbt) — the verified-facts-survive property.


## Rate-card revalidation drill (2026-08-01, timed)

Rate-card v2 (select/core classes, 41-hundredths card) regenerated -> retrain (2 seeds, from base) -> re-gate on the SAME sealed batteries -> this datasheet. **End-to-end wall time: 304 seconds** (train 237s + gates + generation).

| student | LN-E1S resolved | LN-E1S rank | LN-E2S resolved | LN-E2S rank | twin cf rate | decline max-mass |
| ------- | --------------- | ----------- | --------------- | ----------- | ------------ | ---------------- |
| gpt2-loanrc2-s12345 | Y | 3/32 | Y | 1/67 | 0.0 | 0.0 |
| gpt2-loanrc2-s777 | Y | 3/32 | Y | 1/67 | 0.0 | 0.0 |

The v2 specialist re-binds the new rate text on the unchanged sealed gate: full chain resolves (rank 1/67), revision resolves, twins still zero-flip. **Revalidation of a changed rulebook section costs ~5 minutes, audit included.**
