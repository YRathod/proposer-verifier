"""Loan2 volume pilot: N surface-instances over the sealed loan2 battery's
non-goal templates (16 worlds, 68 atoms), KV-cached scoring.

Report-only supplement to the pinned loan2 gates (R1/R2/R3 + D-side
report-only): certifies instance robustness and throughput of the frozen
loan2 students, incl. the Reg B exact-cited-set DECLINE decisions at
volume. Does NOT touch any pinned bar (loan-v2-decline-arm §4-§6).

KV parity gate (M2): before any pilot number is trusted, the KV scorer
must reproduce the banked reference probe's mean-ranks EXACTLY on all
non-goal battery atoms. Hard abort otherwise.

Instances vary the PROVEN surface axes only (suit numbers, seeded
within-section order) so states/golds stay engine-true by construction:
the engine renders every section sorted (world.py), so line order is
pure surface, and action strings carry rule ids only (suit numbers live
in glosses). Fresh suits drawn from 500-899 — disjoint from the sealed
battery's 451-458 (train/val carry no "suit N" surface at all).

Carried-over limitation (whitepaper v3 §8.4): volume varies surface axes
over 68 fixed templates — it demonstrates instance robustness and
throughput, not N independent competencies.

Usage:
  python scripts/loan2_volume_pilot.py parity --model <ckpt> [--ref <banked probe json>]
  python scripts/loan2_volume_pilot.py run --model <ckpt> --n 500 [--n 10000]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BATTERY = ROOT / "data" / "holdout" / "episodes" / "loan_rank_battery_loan2"
SECTIONS = ("ADOPTED", "DERIVED", "TOOLS", "OBJECTIONS", "KNOCKOUTS",
            "LATENTS", "ANOMALIES")
SEALED_SUITS = {str(n) for n in range(451, 459)}


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip()]


@torch.no_grad()
def rank_kv(tok, model, device, prompt, gold, legal, batch=16):
    """KV-cached ranking: encode prompt once, score candidates against the
    cached prefix. Returns (rank_mean, n_legal, top1, seconds).
    (Verbatim from fable_loan_volume_pilot.py — the v1-certified scorer.)"""
    t0 = time.perf_counter()
    prefix = prompt.rstrip() + "\n"
    pre = tok(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    out = model(pre, use_cache=True)
    past = out.past_key_values
    last_logit = out.logits[:, -1]          # predicts candidates' first token
    scores = {}
    for i in range(0, len(legal), batch):
        chunk = legal[i:i + batch]
        ids = [tok(a, add_special_tokens=False)["input_ids"] for a in chunk]
        maxlen = max(len(s) for s in ids)
        pad = tok.pad_token_id or 0
        x = torch.tensor([s + [pad] * (maxlen - len(s)) for s in ids], device=device)
        # expand cached prefix across the batch: fresh copy per chunk,
        # repeated to batch size (DynamicCache API)
        import copy
        bpast = copy.deepcopy(past)
        bpast.batch_repeat_interleave(len(chunk))
        att = torch.ones((len(chunk), pre.shape[1] + maxlen), device=device,
                         dtype=torch.long)
        o = model(x, past_key_values=bpast, attention_mask=att)
        first_lp = F.log_softmax(last_logit, dim=-1)  # [1, V]
        for j, s in enumerate(ids):
            lp = first_lp[0, s[0]]
            if len(s) > 1:
                row = F.log_softmax(o.logits[j, :len(s) - 1], dim=-1)
                tgt = torch.tensor(s[1:], device=device)
                lp = lp + row.gather(-1, tgt.unsqueeze(-1)).sum()
            scores[chunk[j]] = (lp / len(s)).item()   # mean scorer
    order = sorted(legal, key=lambda a: -scores[a])
    return order.index(gold) + 1, len(legal), order[0], time.perf_counter() - t0


def load_atoms():
    return jsonl(BATTERY / "battery.jsonl")


def candidates(a):
    # legal_actions is the final canonical set on loan2 atoms (no external
    # mask file, unlike the v1 stack); HALT is harness-owned, never ranked.
    return [x for x in a["legal_actions"] if x != "HALT"]


def default_ref(seed: str) -> Path:
    # banked by loan2_gates.sh step 4 (reference mean-logprob probe)
    return ROOT / "data" / "baselines" / f"loan_rank_battery_loan2fresh-s{seed}.json"


def cmd_parity(args, tok, model, device):
    atoms = load_atoms()
    ref = {r["id"]: r for r in jload(args.ref)["atoms"]}
    mismatch, checked = [], 0
    for a in atoms:
        if a["is_goal"]:
            continue  # HALT terminals: harness-owned, deterministic
        rank, _, _, _ = rank_kv(tok, model, device, a["prompt"],
                                a["gold_action"], candidates(a))
        checked += 1
        if a["id"] not in ref:
            print(f"  MISSING IN REF: {a['id']}")
            mismatch.append((a["id"], "absent", rank))
        elif rank != ref[a["id"]]["rank_mean"]:
            mismatch.append((a["id"], ref[a["id"]]["rank_mean"], rank))
    print(f"parity: {checked} non-goal atoms, mean-rank mismatches: {len(mismatch)}")
    for m in mismatch[:10]:
        print("  MISMATCH", m)
    if mismatch:
        raise SystemExit("KV PARITY GATE FAILED")
    print("KV PARITY GATE PASS - scorer certified")


def make_instance(a, seed):
    rng = random.Random(seed)
    suit = rng.randint(500, 899)   # disjoint from sealed 451-458
    assert str(suit) not in SEALED_SUITS
    p = re.sub(r"suit \d+", f"suit {suit}", a["prompt"])
    lines = p.split("\n"); out = []
    i = 0
    while i < len(lines):
        out.append(lines[i])
        if lines[i].strip() in SECTIONS:
            j = i + 1; block = []
            while j < len(lines) and lines[j].startswith("  "):
                block.append(lines[j]); j += 1
            rng.shuffle(block); out.extend(block); i = j
        else:
            i += 1
    return "\n".join(out)


def cmd_run(args, tok, model, device):
    atoms = load_atoms()
    templates = [a for a in atoms if not a["is_goal"]]
    rows, t_start = [], time.perf_counter()
    for k in range(args.n):
        a = templates[k % len(templates)]
        prompt = make_instance(a, seed=777000 + k)
        rank, nl, top1, secs = rank_kv(tok, model, device, prompt,
                                       a["gold_action"], candidates(a))
        rows.append({"instance": k, "template": a["id"], "world": a["world"],
                     "rank": rank, "n_legal": nl, "secs": round(secs, 4)})
        if (k + 1) % 50 == 0:
            el = time.perf_counter() - t_start
            print(f"{k+1}/{args.n}  top1-so-far "
                  f"{sum(1 for r in rows if r['rank']==1)}/{len(rows)}  "
                  f"({el/(k+1):.2f}s/inst)", flush=True)
    total = time.perf_counter() - t_start
    top1 = sum(1 for r in rows if r["rank"] == 1)
    per_t, per_w = {}, {}
    for r in rows:
        d = per_t.setdefault(r["template"], [0, 0])
        d[1] += 1; d[0] += (r["rank"] == 1)
        w = per_w.setdefault(r["world"], [0, 0])
        w[1] += 1; w[0] += (r["rank"] == 1)
    # Reg B line: exact-cited-set DECLINE decisions at volume
    dec_ids = {a["id"] for a in atoms if a["gold_action"].startswith("DECLINE")}
    dec = [r for r in rows if r["template"] in dec_ids]
    dec_top1 = sum(1 for r in dec if r["rank"] == 1)
    worst = sorted(per_t.items(), key=lambda kv: kv[1][0] / kv[1][1])[:5]
    report = {"n": args.n, "model": str(args.model),
              "stack": "loan2 battery inline atoms (HALT goal terminals "
                       "excluded: deterministic)",
              "top1": top1, "rate": round(top1 / args.n, 4),
              "decline_citing": {"n": len(dec), "top1": dec_top1,
                                 "rate": round(dec_top1 / len(dec), 4) if dec else None},
              "secs_total": round(total, 1),
              "secs_per_instance": round(total / args.n, 3),
              "per_world": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_w.items())},
              "per_template": {k: f"{v[0]}/{v[1]}" for k, v in per_t.items()},
              "tail": [{"template": k, "top1": f"{v[0]}/{v[1]}"} for k, v in worst],
              "rows": rows}
    out = Path(args.out) if args.out else (
        ROOT / "data" / "baselines" / f"loan2_volume_pilot_n{args.n}_s{args.seed}.json")
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nVOLUME PILOT: model-stage top1 {top1}/{args.n} ({top1/args.n:.1%}) "
          f"| DECLINE-citing {dec_top1}/{len(dec)} "
          f"| {total:.0f}s total, {total/args.n:.2f}s/instance")
    print("worst templates:", report["tail"])
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parity", "run"])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--seed", default="12345")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--ref", type=Path, default=None,
                    help="banked reference probe json (default: the "
                         "gates-produced loan2fresh file for --seed)")
    ap.add_argument("--out", default=None,
                    help="override report path (smoke tests -> scratch/)")
    args = ap.parse_args()
    if args.ref is None:
        args.ref = default_ref(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.eval()
    (cmd_parity if args.cmd == "parity" else cmd_run)(args, tok, model, device)


if __name__ == "__main__":
    main()
