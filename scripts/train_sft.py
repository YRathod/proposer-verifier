"""GPT-2 124M SFT on concept-dynamics line grammar (format canary).

Kimi fix of scripts/train_gpt2_sft.py — changes:

1. EXACT label boundary: prompt and completion are tokenized separately and
   the id lists concatenated. The original tokenized prefix and full text
   separately and masked by prefix length, which BPE does not guarantee.
2. Guards: refuses DPO pair records (chosen/rejected) instead of silently
   training on rejected text; ladders are TRAINED (multi-turn, MODEL turns
   supervised) instead of silently dropped.
3. Metrics that don't lie: outcome rate excludes tasks with no outcome from
   the denominator (was: automatic misses); legal check is task-aware (a
   correct distractor answer is a bare id, not an APPLY line); per-task
   breakdown printed.
4. Transfer evals: --eval-files defaults to val_iid + stagecross + s4_obf +
   worlds, each reported separately. Best checkpoint selected on the val
   outcome metric only.
5. train_card carries per-run provenance_v2 (actual train/eval paths +
   SHA-256, seed, hyperparams, git SHA). The legacy data_provenance key
   (global manifest boilerplate) is kept for backward compat only — do
   not cite it (v14 A1).

Custom loop — no TRL / datasets / pandas (Application Control).

Example:
  .\\.venv\\Scripts\\python.exe scripts\\train_sft.py --epochs 1 --limit 64 --eval-every 0
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "gpt2"
DEFAULT_TRAIN = ROOT / "data" / "tasks" / "train.jsonl"
DEFAULT_VAL = ROOT / "data" / "tasks" / "val_iid.jsonl"
DEFAULT_EVALS = [
    ROOT / "data" / "tasks" / "val_iid.jsonl",
    ROOT / "data" / "tasks" / "eval_s4_obf.jsonl",
    ROOT / "data" / "tasks" / "eval_worlds.jsonl",
]
# Hypothesis episode (st.1604/st.1607) is NOT a default eval during training loops;
# score it only via --eval-files data/holdout/hypothesis_episode.jsonl after train.
DEFAULT_OUT = ROOT / "models" / "kimi-gpt2-sft-concept"
DEFAULT_LADDERS = ROOT / "data" / "ladders" / "train_ladders.jsonl"

# Sealed hypothesis episode — never trainable
HYPOTHESIS_STAGES = frozenset({"st.1604", "st.1607",
                               "st.E1.S0", "st.E1.S1", "st.E1.S2",
                               "st.E4.S0", "st.E4.S1", "st.E4.S2",
                               "st.E2.S0", "st.E2.S1", "st.E2.S2",
                               "st.E3.S0", "st.E3.S1", "st.E3.S2",
                               "st.E5.S0", "st.E5.S1", "st.E5.S2",
                               "st.CHM.E1.S0", "st.CHM.E1.S1",
                               "st.CHM.E2.S0", "st.CHM.E2.S1",
                               "st.CHM.E4.S0", "st.CHM.E4.S1",
                               "st.ARCDIV.A5.S0", "st.ARCDIV.A5.S1",
                               "st.LN.E1.S0", "st.LN.E1.S1", "st.LN.E1.S2",
                               "st.LN.E2.S0", "st.LN.E2.S1", "st.LN.E2.S2",
                               "st.LN.E1S.S0", "st.LN.E1S.S1", "st.LN.E1S.S2",
                               "st.LN.E2S.S0", "st.LN.E2S.S1", "st.LN.E2S.S2",
                               "st.ARCLEN.S4.S0", "st.ARCLEN.S4.S1",
                               "st.ARCLEN.S7.S0", "st.ARCLEN.S7.S1",
                               "st.ARCLEN.S10.S0", "st.ARCLEN.S10.S1",
                               "st.ARCLEN.S15.S0", "st.ARCLEN.S15.S1",
                               "st.ARCLEN.S25.S0", "st.ARCLEN.S25.S1",
                               "st.ARCLEN.S50.S0", "st.ARCLEN.S50.S1",
                               "st.BRW.E1.S0", "st.BRW.E1.S1",
                               "st.BRW.E1V2.S0", "st.BRW.E1V2.S1",
                               "st.PE.E1.S0", "st.PE.E1.S1",
                               # loan v2 decline arm — sealed LN-D gates
                               "st.LN2.D1.S0", "st.LN2.D1.S1",
                               "st.LN2.D1C.S0", "st.LN2.D1C.S1",
                               "st.LN2.D2.S0", "st.LN2.D2.S1",
                               "st.LN2.D2C.S0", "st.LN2.D2C.S1",
                               "st.LN2.D3.S0", "st.LN2.D3.S1",
                               "st.LN2.D3C.S0", "st.LN2.D3C.S1",
                               "st.LN2.D4.S0", "st.LN2.D4.S1",
                               "st.LN2.D4C.S0", "st.LN2.D4C.S1"})
HOLDOUT_DIR_NAME = "holdout"

STEP_RE = re.compile(r"^(APPLY|AUDIT|HALT|ADOPT|DROP|DECLINE)\b", re.M)
FLAG_RE = re.compile(r"^STEP \d+ ILLEGAL: \S+", re.M)
DISTRACTOR_RE = re.compile(r"^(underivable|(ax|th|t|d|an)\.\S+)\s*$", re.M)
# anchored to step lines: a "=>" inside GLOSS prose must never yield an
# outcome tag. First alternative: a step line (optionally EVAL/SELECT/MODEL:
# prefixed) carrying "=> OUTCOME"; second: a bare HALT step line.
OUTCOME_RE = re.compile(
    r"^(?:(?:EVAL|SELECT|MODEL:)\s+)?(?:APPLY|AUDIT|ADOPT|DROP|DECLINE)\b[^\n]*?"
    r"=>\s*(NEW|CONFLICT|NOTHING|DEFECT|NO DEFECT|ADOPT|DECLINED|KNOCKOUT)\b"
    r"|^(?:(?:EVAL|SELECT|MODEL:)\s+)?(HALT)\b", re.M)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def assert_trainable_path(path: Path, role: str = "train") -> None:
    """Refuse sealed holdout paths."""
    resolved = path.resolve()
    parts = {p.lower() for p in resolved.parts}
    if HOLDOUT_DIR_NAME in parts or path.name == "hypothesis_episode.jsonl":
        raise SystemExit(
            f"refusing {role} path under data/holdout/: {path}\n"
            f"Hypothesis episode is sealed; use data/tasks/train.jsonl"
        )


def assert_no_hypothesis_stages(rows: list[dict], role: str) -> None:
    bad = [r.get("id") for r in rows if r.get("stage") in HYPOTHESIS_STAGES]
    if bad:
        raise SystemExit(
            f"refusing {role}: {len(bad)} records have sealed stages "
            f"{sorted(HYPOTHESIS_STAGES)} (e.g. {bad[0]}). "
            f"Run scripts/seal_hypothesis_holdout.py or regenerate."
        )


def lite_prompt(prompt: str) -> str:
    """Strip :: gloss from STATE entity lines (GPT-2 lite transform)."""
    lines = []
    for line in prompt.splitlines():
        if " :: " in line:
            lines.append(line.split(" :: ", 1)[0])
        else:
            lines.append(line)
    return "\n".join(lines)


def truncate_gloss(text: str, max_words: int = 30) -> str:
    out = []
    for line in text.splitlines():
        if line.startswith("GLOSS "):
            words = line[6:].split()
            if len(words) > max_words:
                line = "GLOSS " + " ".join(words[:max_words])
            out.append(line)
        else:
            out.append(line)
    return "\n".join(out)


# --- examples: every example is a list of (text, supervise) segments --------

def expand_records(rows: list[dict], use_lite: bool) -> list[dict]:
    """Return examples {id, task, segments: [(text, supervise)]}.

    Guards against the union-file footgun: pair records (chosen/rejected)
    must never enter SFT — rejected text would be trained as positive.
    """
    out: list[dict] = []
    for r in rows:
        if "chosen" in r or "rejected" in r:
            raise SystemExit(
                f"refusing SFT on preference record {r.get('id')}: "
                f"point --train at data/tasks/train.jsonl, not the union file"
            )
        if "turns" in r:
            # ladder: FIELD:/MODEL: prefixes, MODEL turns supervised (fix #2)
            segments = []
            for t in r["turns"]:
                tag = "FIELD: " if t["who"] == "field" else "MODEL: "
                text = t["text"]
                if t["who"] == "field" and use_lite and text.startswith("STATE @"):
                    text = lite_prompt(text)
                if t["who"] == "model" and use_lite:
                    text = truncate_gloss(text)
                segments.append((tag + text + "\n", t["who"] == "model"))
            out.append({"id": r["id"], "task": "ladder", "segments": segments})
            continue
        if "prompt" not in r:
            raise SystemExit(f"unknown record shape (no prompt/turns): {r.get('id')}")
        prompt = lite_prompt(r["prompt"]) if use_lite else r["prompt"]
        prefix = prompt.rstrip() + "\n"
        if "completion" in r:
            comp = truncate_gloss(r["completion"]) if use_lite else r["completion"]
            out.append({"id": r["id"], "task": r["task"],
                        "segments": [(prefix, False), (comp, True)]})
        elif "completions" in r:
            if r.get("labels") and not all(r["labels"]):
                continue  # never train on a rollout with an invalid step
            joined = "\n".join(r["completions"])
            if use_lite:
                joined = "\n".join(
                    truncate_gloss(c) if c != "HALT" else c for c in r["completions"])
            out.append({"id": r["id"] + "#rollout", "task": "rollout",
                        "segments": [(prefix, False), (joined, True)]})
        else:
            raise SystemExit(f"unknown record shape: {r.get('id')}")
    return out


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


class SFTJsonl(Dataset):
    def __init__(self, examples: list[dict], tok, max_len: int):
        self.examples = examples
        self.tok = tok
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        input_ids: list[int] = []
        labels: list[int] = []
        # exact boundary: tokenize each segment alone, concatenate ids (fix #1)
        for text, supervise in ex["segments"]:
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            input_ids.extend(ids)
            labels.extend(ids if supervise else [-100] * len(ids))
        eos = self.tok.eos_token_id
        if eos is not None:
            input_ids.append(eos)
            labels.append(eos)
        input_ids = input_ids[: self.max_len]
        labels = labels[: self.max_len]
        return {"input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels, "id": ex["id"]}


def collate(features: list[dict], pad_id: int) -> Batch:
    max_len = max(len(f["input_ids"]) for f in features)
    bsz = len(features)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, f in enumerate(features):
        n = len(f["input_ids"])
        input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = torch.tensor(f["attention_mask"], dtype=torch.long)
        labels[i, :n] = torch.tensor(f["labels"], dtype=torch.long)
    return Batch(input_ids, attention_mask, labels)


def first_step(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("GLOSS"):
            return s
    return ""


def outcome_tag(text: str) -> str | None:
    m = OUTCOME_RE.search(text)
    if not m:
        return None
    if m.group(2):
        return "HALT"
    return m.group(1)


def legal_for_task(task: str, text: str) -> bool:
    head = text.strip()[:200]
    if not head:
        return False
    if task == "distractor":
        return bool(DISTRACTOR_RE.search(head))
    if task in ("derivation_flag", "replay"):
        return bool(FLAG_RE.search(head))
    if task == "traverse":
        return (head.startswith("LEGAL") or head.startswith("EXPAND")) and "SELECT " in text
    return bool(STEP_RE.search(head))


@torch.inference_mode()
def generate(tok, model, prompt: str, max_new: int = 80) -> str:
    # Qwen exposes max_position_embeddings (32768), not n_positions; GPT-2 has
    # both at 1024, so GPT-2 behavior is unchanged.
    max_ctx = getattr(model.config, "max_position_embeddings",
                      getattr(model.config, "n_positions", 1024))
    enc = tok(prompt.rstrip() + "\n", return_tensors="pt",
              truncation=True, max_length=max_ctx - max_new)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    gen = out[0][enc["input_ids"].shape[1]:]
    return tok.decode(gen, skip_special_tokens=True)


def eval_probe(tok, model, examples: list[dict], limit: int, seed: int) -> dict:
    """Per-task metrics; outcome denominator counts only tasks that HAVE an
    outcome (fix #3)."""
    rng = random.Random(seed)
    sample = [e for e in examples if e["task"] != "ladder"]  # ladders need dialogue eval
    rng.shuffle(sample)
    sample = sample[:limit]
    per_task: dict[str, dict[str, int]] = {}
    out_examples = []
    for e in sample:
        _id, task = e["id"], e["task"]
        prompt = e["segments"][0][0]
        gold = "".join(t for t, s in e["segments"] if s)
        gen = generate(tok, model, prompt)
        g_step, p_step = first_step(gold), first_step(gen)
        g_out, p_out = outcome_tag(gold), outcome_tag(gen)
        m = per_task.setdefault(task, {"n": 0, "legal": 0, "exact": 0,
                                       "out_hit": 0, "out_n": 0})
        m["n"] += 1
        m["legal"] += legal_for_task(task, gen)
        m["exact"] += (p_step == g_step and bool(g_step))
        if g_out is not None:  # only scored where an outcome exists
            m["out_n"] += 1
            m["out_hit"] += (p_out == g_out)
        if len(out_examples) < 5:
            out_examples.append({"id": _id, "pred": p_step[:120], "gold": g_step[:120]})
    def rate(a, b):
        return a / b if b else None
    metrics = {"n": len(sample), "per_task": {}}
    tot_legal = tot_exact = tot_oh = tot_on = tot_n = 0
    for task, m in sorted(per_task.items()):
        metrics["per_task"][task] = {
            "n": m["n"], "legal": rate(m["legal"], m["n"]),
            "exact": rate(m["exact"], m["n"]),
            "outcome": rate(m["out_hit"], m["out_n"])}
        tot_legal += m["legal"]
        tot_exact += m["exact"]
        tot_oh += m["out_hit"]
        tot_on += m["out_n"]
        tot_n += m["n"]
    metrics["legal_prefix_rate"] = rate(tot_legal, tot_n)
    metrics["exact_first_step_rate"] = rate(tot_exact, tot_n)
    metrics["outcome_match_rate"] = rate(tot_oh, tot_on)
    metrics["examples"] = out_examples
    return metrics


def fmt_metrics(name: str, metrics: dict) -> str:
    def pct(x):
        return "  n/a" if x is None else f"{x:.2%}"
    s = (f"  [{name}] legal={pct(metrics['legal_prefix_rate'])} "
         f"outcome={pct(metrics['outcome_match_rate'])} "
         f"exact={pct(metrics['exact_first_step_rate'])}")
    for task, m in metrics["per_task"].items():
        s += f"\n      {task:16s} n={m['n']:3d} legal={pct(m['legal'])} " \
             f"outcome={pct(m['outcome'])} exact={pct(m['exact'])}"
    return s


def _sha256_file(path: Path) -> str | None:
    """Streamed SHA-256 of a data file; None if unreadable."""
    import hashlib
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _git_sha() -> str | None:
    """HEAD SHA of the repo containing this script; None outside a repo."""
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def _card_provenance(args: argparse.Namespace, n_train: int) -> dict:
    """A1 (v14): real per-run provenance — actual files + hashes, run
    hyperparams, git SHA, seed. Replaces the stale global-manifest
    boilerplate as the citable record. loan v2 adds the init-checkpoint
    SHA so cloned-init lineage is auditable (loan-v2-decline-arm
    §5)."""
    init_weights = Path(args.model) / "model.safetensors"
    return {
        "train_file": {"path": str(args.train), "sha256": _sha256_file(args.train),
                       "records": n_train},
        "eval_files": [{"path": str(p), "sha256": _sha256_file(p)}
                       for p in args.eval_files],
        "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
        "dtype": args.dtype or "checkpoint",
        "init_checkpoint": {"path": str(args.model),
                            "sha256": _sha256_file(init_weights)
                            if init_weights.exists() else None},
        "provenance_v2": {"tf32": bool(getattr(args, "tf32", False)),
                          "dtype": args.dtype or "checkpoint",
                          "batch_size": args.batch_size,
                          "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
        "git_sha": _git_sha(),
    }


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and getattr(args, "tf32", False):
        # fp32 tensor-core path, opt-in per run (fable s5 condition b:
        # no silent global). Recorded in the train card provenance.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"device={device} tf32={getattr(args, 'tf32', False)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    _dtypes = {"float32": torch.float32, "bfloat16": torch.bfloat16,
               "float16": torch.float16}
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=_dtypes.get(args.dtype) if args.dtype else None)
    model.to(device)

    train_rows = load_jsonl(args.train)
    assert_trainable_path(args.train, "train")
    assert_no_hypothesis_stages(train_rows, "train")
    if args.ladders.exists() and not args.no_ladders:
        assert_trainable_path(args.ladders, "ladders")
        lad_rows = load_jsonl(args.ladders)
        assert_no_hypothesis_stages(lad_rows, "ladders")
        train_rows += lad_rows
    if args.limit:
        train_rows = train_rows[: args.limit]
    train_examples = expand_records(train_rows, use_lite=args.lite)

    eval_sets: dict[str, list[dict]] = {}
    for p in args.eval_files:
        if p.exists():
            eval_sets[p.stem] = expand_records(load_jsonl(p), use_lite=args.lite)
    if not eval_sets:
        raise SystemExit("no eval files found")
    n_lad = sum(1 for e in train_examples if e["task"] == "ladder")
    print(f"train examples={len(train_examples)} (incl. {n_lad} ladders) "
          f"evals={list(eval_sets)} lite={args.lite}", flush=True)

    ds = SFTJsonl(train_examples, tok, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda feats: collate(feats, tok.pad_token_id))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(loader))
    warmup = max(1, int(0.05 * total_steps))
    sched = get_linear_schedule_with_warmup(opt, warmup, total_steps)

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train_log.jsonl"
    # stems starting with "val" only: a substring test also matches "eval_*"
    val_name = next((n for n in eval_sets if n.startswith("val")),
                    next(iter(eval_sets)))
    best_outcome = -1.0
    step = 0
    t0 = time.perf_counter()

    def run_evals():
        all_metrics = {}
        for name, examples in eval_sets.items():
            m = eval_probe(tok, model, examples, args.eval_limit, args.seed)
            all_metrics[name] = m
            print(fmt_metrics(name, m), flush=True)
        return all_metrics

    def maybe_save_best(all_metrics):
        nonlocal best_outcome
        om = all_metrics[val_name]["outcome_match_rate"] or 0.0
        if om >= best_outcome:
            best_outcome = om
            ckpt = args.out / "best"
            ckpt.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt)
            tok.save_pretrained(ckpt)

    model.train()
    for epoch in range(args.epochs):
        running, n_batches = 0.0, 0
        for batch in loader:
            step += 1
            out = model(input_ids=batch.input_ids.to(device),
                        attention_mask=batch.attention_mask.to(device),
                        labels=batch.labels.to(device))
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            running += loss.item()
            n_batches += 1

            if step % args.log_every == 0:
                avg = running / max(1, n_batches)
                print(f"epoch={epoch+1} step={step}/{total_steps} "
                      f"loss={avg:.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"epoch": epoch + 1, "step": step,
                                        "loss": avg, "lr": sched.get_last_lr()[0]}) + "\n")
                running, n_batches = 0.0, 0

            if args.eval_every and step % args.eval_every == 0:
                model.eval()
                all_metrics = run_evals()
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "eval": all_metrics}) + "\n")
                maybe_save_best(all_metrics)
                model.train()

        model.eval()
        all_metrics = run_evals()
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch + 1, "eval": all_metrics}) + "\n")
        maybe_save_best(all_metrics)
        model.train()

    final = args.out / "final"
    final.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final)
    tok.save_pretrained(final)

    elapsed = time.perf_counter() - t0
    provenance = {}
    prov_path = ROOT / "data" / "manifests" / "provenance.json"
    if prov_path.exists():
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))
    card = {
        "model": str(args.model), "out": str(args.out), "epochs": args.epochs,
        "train_examples": len(train_examples), "ladders": n_lad, "lite": args.lite,
        "eval_files": [str(p) for p in args.eval_files],
        "best_val_outcome_match_rate": best_outcome,
        "data_provenance": provenance,
        "provenance_v2": _card_provenance(args, len(train_examples)),
        "elapsed_sec": round(elapsed, 1), "device": str(device),
    }
    (args.out / "train_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"\nSaved final -> {final}", flush=True)
    print(f"Saved best  -> {args.out / 'best'} (val outcome={best_outcome:.2%})", flush=True)
    print(f"Elapsed {elapsed/60:.1f} min", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT-2 SFT for concept-dynamics (kimi fix)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    p.add_argument("--ladders", type=Path, default=DEFAULT_LADDERS)
    p.add_argument("--no-ladders", action="store_true")
    p.add_argument("--eval-files", type=Path, nargs="+", default=DEFAULT_EVALS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--dtype", default=None, choices=["float32", "bfloat16", "float16"],
                   help="force load dtype (default: checkpoint config dtype)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--lite", action=argparse.BooleanOptionalAction, default=False,
                   help="strip glosses (ABLATION ONLY since v8.1: the gloss "
                        "channel carries the join mechanism; stripping it at "
                        "train time was the project's deepest serialization bug)")
    p.add_argument("--limit", type=int, default=0, help="cap train records (0=all)")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-limit", type=int, default=40)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--tf32", action="store_true",
                   help="opt-in fp32 tensor-core matmul (recorded in provenance_v2)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train(args)
