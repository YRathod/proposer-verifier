#!/usr/bin/env bash
# Loan v2 decline arm — train the loan2 students LOCALLY (laptop GPU/CPU).
# Spec: docs/arm-records/loan-v2-decline-arm.md §5.
#
# Rails honored:
#   - cloned init: fresh copy of models/gpt2 -> scratch/models_loan2/gpt2-init;
#     NEVER a v1 loan checkpoint; no v1 model dir is ever an --out
#     (v1 frozen students are read-only).
#   - sealed content never trains: trainer guard refuses st.LN2.D* stages
#     and any data/holdout path; 0b below re-asserts 0 collisions vs the
#     sealed loan2 battery (the overnight L1 gate).
#   - local hardware contract (M7): batch 2 + --tf32 is the proven 8GB-card
#     setting (fable_loan_overnight.sh); epochs 5 + lr 5e-5 kept from the
#     v1 loan recipe; the card records tf32/batch/gpu + init-checkpoint SHA.
#   - CPU fallback: works (fp32 124M), just slow; drop --tf32 with TF32=0.
#
# Runtime budget: ~2330 train records x 5 epochs at batch 2 — expect
# ~1.5-3 h/seed on the RTX 5060 laptop card. Checkpoints land in
# scratch/models_loan2/ (disposable until frozen by loan2_freeze.sh).
set -u
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
LOG=scratch/loan2_train.log
mkdir -p scratch/models_loan2
TF32=${TF32:-1}
echo "=== loan2 train start $(date) ===" | tee -a "$LOG"

# ---- Phase 0: preflight ----------------------------------------------------
# 0a. VRAM wait (need ~4GB free on the 8GB card); timeout 4h then abort.
#     Skip when CUDA is absent (CPU run).
if command -v nvidia-smi >/dev/null 2>&1; then
  for i in $(seq 1 48); do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$USED" -lt 3500 ]; then echo "GPU free (used=${USED}MiB)" | tee -a "$LOG"; break; fi
    echo "GPU busy (used=${USED}MiB), waiting 5m ($i/48)" | tee -a "$LOG"
    sleep 300
    if [ "$i" -eq 48 ]; then echo "ABORT: GPU never freed" | tee -a "$LOG"; exit 1; fi
  done
else
  echo "no nvidia-smi — CPU run (slow path)" | tee -a "$LOG"
fi

# 0b. collision gate + battery integrity (must be 0/0; hard abort otherwise)
$PY - <<'EOF' || { echo "ABORT: preflight gate failed" | tee -a scratch/loan2_train.log; exit 1; }
import hashlib, json, sys
from pathlib import Path
bat_dir = Path("data/holdout/episodes/loan_rank_battery_loan2")
body = (bat_dir / "battery.jsonl").read_text(encoding="utf-8")
man = json.loads((bat_dir / "manifest.json").read_text(encoding="utf-8"))
assert hashlib.sha256(body.encode()).hexdigest() == man["sha256"], "battery SHA mismatch"
train = [json.loads(l) for l in open("data/tasks/train_loan2.jsonl", encoding="utf-8") if l.strip()]
pairs = {(r["prompt"].strip(), r["completion"].strip()) for r in train}
prompts = {r["prompt"].strip() for r in train}
bat = [json.loads(l) for l in body.splitlines() if l.strip()]
ph = sum(1 for a in bat if (a["prompt"].strip(), a["gold_move"].strip()) in pairs)
pr = sum(1 for a in bat if a["prompt"].strip() in prompts)
sealed = [r["id"] for r in train if r.get("stage", "").startswith("st.LN2.D")]
print(f"collision gate: pair={ph} prompt={pr} sealed-stage-records={len(sealed)} (need 0/0/0)")
sys.exit(0 if (ph == 0 and pr == 0 and not sealed) else 1)
EOF

# 0c. cloned init (spec §5): fresh copy of the base checkpoint, never a v1
# loan checkpoint. Refuse to re-clone over an existing copy.
INIT=scratch/models_loan2/gpt2-init
if [ ! -d "$INIT" ]; then
  cp -r models/gpt2 "$INIT"
  echo "cloned models/gpt2 -> $INIT" | tee -a "$LOG"
fi
$PY - <<'EOF' | tee -a "$LOG"
import hashlib
h = hashlib.sha256(open("scratch/models_loan2/gpt2-init/model.safetensors", "rb").read()).hexdigest()
base = hashlib.sha256(open("models/gpt2/model.safetensors", "rb").read()).hexdigest()
assert h == base, "clone drifted from models/gpt2"
print(f"init checkpoint sha256={h} (== models/gpt2)")
EOF

# ---- Phase 1: train both seeds (skip if best/ exists) ----------------------
for SEED in 12345 777; do
  OUT="scratch/models_loan2/loan2-s${SEED}"
  if [ -d "$OUT/best" ]; then echo "skip train s${SEED} (exists)" | tee -a "$LOG"; continue; fi
  echo "--- train s${SEED} $(date)" | tee -a "$LOG"
  EXTRA=""
  if [ "$TF32" = "1" ]; then EXTRA="--tf32"; fi
  $PY scripts/train_sft.py \
      --model "$INIT" \
      --train data/tasks/train_loan2.jsonl \
      --no-ladders \
      --eval-files data/tasks/val_loan2.jsonl \
      --out "$OUT" \
      --epochs 5 --batch-size 2 --lr 5e-5 --seed "$SEED" \
      --no-lite --eval-every 200 $EXTRA >> "$LOG" 2>&1 \
    || echo "WARN: train s${SEED} FAILED (continuing; verdict will mark MISSING)" | tee -a "$LOG"
done

echo "=== loan2 train done $(date) — run scripts/loan2_freeze.sh next ===" | tee -a "$LOG"
