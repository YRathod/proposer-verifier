#!/usr/bin/env bash
# Loan v2 decline arm — freeze the trained loan2 students into
# models/frozen/loan2-gpt2-s{12345,777}/ (the loan precedent:
# best/ + freeze_manifest.json + train_card.json + train_log.jsonl).
# Refuses to overwrite an existing frozen student; refuses a run whose
# best/ checkpoint is missing.
set -u
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe

for SEED in 12345 777; do
  SRC="scratch/models_loan2/loan2-s${SEED}"
  DST="models/frozen/loan2-gpt2-s${SEED}"
  if [ -d "$DST" ]; then echo "skip freeze s${SEED} ($DST exists — frozen students are immutable)"; continue; fi
  if [ ! -d "$SRC/best" ]; then echo "skip freeze s${SEED} (no $SRC/best — train first)"; continue; fi
  mkdir -p "$DST"
  cp -r "$SRC/best" "$DST/best"
  [ -f "$SRC/train_card.json" ] && cp "$SRC/train_card.json" "$DST/train_card.json"
  [ -f "$SRC/train_log.jsonl" ] && cp "$SRC/train_log.jsonl" "$DST/train_log.jsonl"
  SEED="$SEED" SRC="$SRC" DST="$DST" $PY - <<'EOF'
import hashlib, json, os, datetime
src, dst, seed = os.environ["SRC"], os.environ["DST"], os.environ["SEED"]
h = hashlib.sha256(open(f"{dst}/best/model.safetensors", "rb").read()).hexdigest()
man = {"frozen_from": f"loan2-s{seed} (scratch/models_loan2)",
       "sha256": h,
       "frozen_at": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ"),
       "note": "loan v2 decline-arm specialist (knockouts) - locked before gates; "
               "cloned init from models/gpt2 (see train_card provenance_v2.init_checkpoint)"}
open(f"{dst}/freeze_manifest.json", "w", encoding="utf-8").write(json.dumps(man))
print(f"froze {dst} sha256={h[:16]}...")
EOF
done
