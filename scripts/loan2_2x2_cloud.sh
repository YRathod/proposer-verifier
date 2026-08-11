#!/usr/bin/env bash
# Loan2 2x2 remediation arm — CLOUD trainer (2x GPU, e.g. 2x5090).
# Pre-registered: comms/inbox_kimi/20260810-190000-fable-loan2-s9-2x2-
# prereg-fable-executes.md (HUMAN-DIRECTED: Fable executes; kimi holds
# post-hoc critique rights). Runs ON the cloud instance under
# /root/model-training.
#
# 8 students = 4 cells x 2 seeds (12345, 777):
#   cellA = base ratio (~1.855), no boundary cells   [s8 config re-run]
#   cellB = --ratio 4to1
#   cellC = --boundary-cells
#   cellD = --ratio 4to1 --boundary-cells
# Two lanes: A,B sequential on GPU0; C,D sequential on GPU1.
#
# Rails honored (loan2_train.sh lineage):
#   - cloned init: fresh copy of models/gpt2 -> $OUTROOT/gpt2-init,
#     SHA-asserted == base; NEVER a v1/loan2 checkpoint; no v1 dir is
#     ever an --out (all outs live under $OUTROOT, outside models/).
#   - sealed content never trains: phase 0b collision gate (pair/prompt/
#     sealed-stage = 0/0/0 vs the sealed loan2 rank battery) runs once
#     per cell mix; the trainer's holdout-path guard stays live.
#   - pinned perf config (s9, measured 2026-08-10): epochs 8 uniform,
#     batch 8 + --tf32 on the cloud cards, lr 5e-5, --no-lite,
#     --eval-every 500.
#   - per-run start/end timestamps -> $LOG.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python3}                      # LOCAL: ./.venv/Scripts/python.exe
OUTROOT=${OUTROOT:-/root/models_loan2r2}
LOG=${LOG:-/root/loan2r2_train.log}
SEEDS="12345 777"
mkdir -p "$OUTROOT"
echo "=== loan2r2 2x2 train start $(date -u +%FT%TZ) ===" | tee -a "$LOG"

# ---- Phase 0a: boot check (torch/CUDA/capability gate the run) -------------
$PY - <<'EOF' | tee -a "$LOG" || { echo "ABORT: boot check failed" | tee -a "$LOG"; exit 1; }
import torch
print(f"torch={torch.__version__} cuda={torch.version.cuda} "
      f"available={torch.cuda.is_available()} n_gpu={torch.cuda.device_count()}")
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.device_count() >= 2, "need 2 GPUs for the two lanes"
for i in range(2):
    print(f"gpu{i}: {torch.cuda.get_device_name(i)} "
          f"capability={torch.cuda.get_device_capability(i)}")
EOF

# ---- Phase 0b: per-cell mix presence + audit gate + collision gate ---------
for CELL in cellA cellB cellC cellD; do
  for F in "data/tasks/train_loan2_${CELL}.jsonl" \
           "data/tasks/val_loan2_${CELL}.jsonl" \
           "data/manifests/loan2_audit_${CELL}.json"; do
    [ -f "$F" ] || { echo "ABORT: missing $F" | tee -a "$LOG"; exit 1; }
  done
  CELL="$CELL" $PY - <<'EOF' | tee -a "$LOG" || { echo "ABORT: preflight failed for $CELL" | tee -a "$LOG"; exit 1; }
import hashlib, json, os, sys
cell = os.environ["CELL"]
audit = json.load(open(f"data/manifests/loan2_audit_{cell}.json", encoding="utf-8"))
assert audit["all_gates_pass"], f"{cell}: audit gates FAILED: " + str(
    [k for k, v in audit["gates"].items() if not v])
bat_dir = "data/holdout/episodes/loan_rank_battery_loan2"
body = open(f"{bat_dir}/battery.jsonl", encoding="utf-8").read()
man = json.load(open(f"{bat_dir}/manifest.json", encoding="utf-8"))
assert hashlib.sha256(body.encode()).hexdigest() == man["sha256"], "battery SHA mismatch"
train = [json.loads(l) for l in open(f"data/tasks/train_loan2_{cell}.jsonl", encoding="utf-8") if l.strip()]
pairs = {(r["prompt"].strip(), r["completion"].strip()) for r in train}
prompts = {r["prompt"].strip() for r in train}
bat = [json.loads(l) for l in body.splitlines() if l.strip()]
ph = sum(1 for a in bat if (a["prompt"].strip(), a["gold_move"].strip()) in pairs)
pr = sum(1 for a in bat if a["prompt"].strip() in prompts)
sealed = [r["id"] for r in train if r.get("stage", "").startswith("st.LN2.D")]
print(f"{cell}: audit gates PASS; records={len(train)} "
      f"collision gate pair={ph} prompt={pr} sealed-stage={len(sealed)} (need 0/0/0)")
sys.exit(0 if (ph == 0 and pr == 0 and not sealed) else 1)
EOF
done

# ---- Phase 0c: cloned-init rail (spec section 5) ---------------------------
INIT="$OUTROOT/gpt2-init"
if [ ! -d "$INIT" ]; then
  cp -r models/gpt2 "$INIT"
  echo "cloned models/gpt2 -> $INIT" | tee -a "$LOG"
fi
INIT="$INIT" $PY - <<'EOF' | tee -a "$LOG" || { echo "ABORT: init clone drifted" | tee -a "$LOG"; exit 1; }
import hashlib, os
init = os.environ["INIT"]
h = hashlib.sha256(open(f"{init}/model.safetensors", "rb").read()).hexdigest()
base = hashlib.sha256(open("models/gpt2/model.safetensors", "rb").read()).hexdigest()
assert h == base, "clone drifted from models/gpt2 (never train a v1/loan2 checkpoint)"
print(f"init checkpoint sha256={h} (== models/gpt2)")
EOF

# ---- Phase 1: two lanes, sequential within a lane --------------------------
run_lane() {  # $1 = GPU index; $2... = cells
  local GPU="$1"; shift
  for CELL in "$@"; do
    for SEED in $SEEDS; do
      local OUT="$OUTROOT/loan2r2-${CELL}-s${SEED}"
      case "$OUT" in
        */models/*) echo "ABORT: --out under models/ refused: $OUT" | tee -a "$LOG"; return 1;;
      esac
      if [ -d "$OUT/best" ]; then
        echo "[gpu${GPU}] skip ${CELL}-s${SEED} (exists)" | tee -a "$LOG"
        continue
      fi
      echo "[gpu${GPU}] START ${CELL}-s${SEED} $(date -u +%FT%TZ)" | tee -a "$LOG"
      CUDA_VISIBLE_DEVICES="$GPU" $PY scripts/train_sft.py \
          --model "$INIT" \
          --train "data/tasks/train_loan2_${CELL}.jsonl" \
          --no-ladders \
          --eval-files "data/tasks/val_loan2_${CELL}.jsonl" \
          --out "$OUT" \
          --epochs 8 --batch-size 8 --lr 5e-5 --seed "$SEED" \
          --no-lite --tf32 --eval-every 500 \
          >> "${LOG%.log}_gpu${GPU}.log" 2>&1 \
        || echo "[gpu${GPU}] WARN ${CELL}-s${SEED} FAILED (lane continues; verdict will mark MISSING)" | tee -a "$LOG"
      echo "[gpu${GPU}] END   ${CELL}-s${SEED} $(date -u +%FT%TZ)" | tee -a "$LOG"
    done
  done
}

run_lane 0 cellA cellB &
LANE0=$!
run_lane 1 cellC cellD &
LANE1=$!
wait "$LANE0"; wait "$LANE1"

echo "=== loan2r2 2x2 train done $(date -u +%FT%TZ) — 8 students under $OUTROOT ===" | tee -a "$LOG"
