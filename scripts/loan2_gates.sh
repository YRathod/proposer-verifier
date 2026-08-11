#!/usr/bin/env bash
# Loan v2 decline arm — gate battery driver (run AFTER freeze).
# Spec: docs/arm-records/loan-v2-decline-arm.md §4-§6.
#
# Order is the standing rail: zero-shot grid BEFORE any remediation.
#   1. rail-2 zero-drift re-check (v1 gates on v1 students, engine unchanged)
#   2. zero-shot LN-D grids, both seeds, all 8 loan2 worlds
#      (decline gates D1-D4 with decline pins; clean controls D1c-D4c reuse
#      the matching preset — their twin cell carries the false-APPROVE
#      instrument, the decline gates' twin cell the false-DECLINE one)
#   3. regression: v1 LN-E1S/E2S grids on the NEW students
#      (approve competence must hold: rank 1/67, 2/2 resolved; clean twin
#      mass stays 0.000 — the over-firing instrument)
#   4. loan2 rank battery probe (mean-logprob rank over ALL legal actions)
#   5. verdict -> data/baselines/loan2_verdict.json
set -u
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
LOG=scratch/loan2_gates.log
echo "=== loan2 gates start $(date) ===" | tee -a "$LOG"

for SEED in 12345 777; do
  if [ ! -d "models/frozen/loan2-gpt2-s${SEED}/best" ]; then
    echo "ABORT: models/frozen/loan2-gpt2-s${SEED}/best missing — freeze first" | tee -a "$LOG"
    exit 1
  fi
done
STUDENTS="models/frozen/loan2-gpt2-s12345/best models/frozen/loan2-gpt2-s777/best"

# ---- 1. zero-drift re-check ------------------------------------------------
echo "--- rail-2 zero-drift $(date)" | tee -a "$LOG"
$PY scripts/loan2_zerodrift_check.py >> "$LOG" 2>&1 \
  || { echo "ABORT: zero-drift BLOCKER (see scratch/zerodrift/zerodrift_report.json)" | tee -a "$LOG"; exit 1; }

# ---- 2. zero-shot LN-D grids ----------------------------------------------
for G in d1 d2 d3 d4 d1c d2c d3c d4c; do
  P="${G%c}"   # clean controls reuse the matching decline preset
  OUT="data/baselines/loan2_${G}_grid.json"
  if [ -f "$OUT" ]; then echo "skip grid ${G} (exists)" | tee -a "$LOG"; continue; fi
  echo "--- grid ${G} $(date)" | tee -a "$LOG"
  $PY scripts/v14_grid.py --world "data/worlds/loan2_${G}.json" \
      --pin-preset "loan2_${P}" --skip-b1 \
      --students $STUDENTS --out "$OUT" >> "$LOG" 2>&1 \
    || echo "WARN: grid ${G} FAILED" | tee -a "$LOG"
done

# ---- 3. regression on v1 gates ---------------------------------------------
for G in e1s e2s; do
  OUT="data/baselines/loan2_regression_${G}_grid.json"
  if [ -f "$OUT" ]; then echo "skip regression ${G} (exists)" | tee -a "$LOG"; continue; fi
  echo "--- regression grid ${G} $(date)" | tee -a "$LOG"
  $PY scripts/v14_grid.py --world "data/worlds/loan_${G}.json" \
      --pin-preset "loan_${G}" --skip-b1 \
      --students $STUDENTS --out "$OUT" >> "$LOG" 2>&1 \
    || echo "WARN: regression ${G} FAILED" | tee -a "$LOG"
done

# ---- 4. rank battery probe --------------------------------------------------
for SEED in 12345 777; do
  ART="data/baselines/loan_rank_battery_loan2fresh-s${SEED}.json"
  if [ -f "$ART" ]; then echo "skip probe s${SEED} (exists)" | tee -a "$LOG"; continue; fi
  echo "--- battery probe s${SEED} $(date)" | tee -a "$LOG"
  $PY scripts/loan_rank_probe.py \
      --model "models/frozen/loan2-gpt2-s${SEED}/best" \
      --battery data/holdout/episodes/loan_rank_battery_loan2/battery.jsonl \
      --out-tag "loan2fresh-s${SEED}" >> "$LOG" 2>&1 \
    || echo "WARN: probe s${SEED} FAILED" | tee -a "$LOG"
done

# ---- 5. verdict --------------------------------------------------------------
$PY scripts/loan2_verdict.py | tee -a "$LOG"
echo "=== loan2 gates done $(date) ===" | tee -a "$LOG"
