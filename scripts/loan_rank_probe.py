"""Rank probe over the sealed loan rank battery (54 atoms, 8 worlds).

For each atom: rank the gold action among ALL legal actions by BOTH
summed and mean per-token logprob (M2: the sum scorer carries a
token-length penalty and has manufactured wrong verdicts before; both
are reported, mean is primary per the banked k3 rescue).

Reports P(rank1), P(rank<=2), P(rank<=3) with 95% Wilson CIs, pooled AND
per-world (atoms cluster by world; n_independent ~= 8, not 54 — the
manifest's clustering note is part of the verdict).

Usage:
  .venv/Scripts/python.exe scripts/loan_rank_probe.py --model <path>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BATTERY = ROOT / "data" / "holdout" / "episodes" / "loan_rank_battery" / "battery.jsonl"  # default; override with --battery


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(p, 3), round(c - h, 3), round(c + h, 3)


@torch.no_grad()
def rank_gold(tok, model, device, prompt, gold, legal, batch=8):
    prefix = prompt.rstrip() + "\n"
    pre = tok(prefix, add_special_tokens=False)["input_ids"]
    scores = {}
    for i in range(0, len(legal), batch):
        chunk = legal[i:i + batch]
        seqs = [pre + tok(a, add_special_tokens=False)["input_ids"] for a in chunk]
        maxlen = max(len(s) for s in seqs)
        pad = tok.pad_token_id or 0
        x = torch.tensor([s + [pad] * (maxlen - len(s)) for s in seqs], device=device)
        logits = model(x).logits
        # M6: slice to the continuation region BEFORE softmax — full-vocab
        # logits for a whole long-prompt batch are ~GBs; the continuation
        # is ~10 tokens. (This exact OOM killed the first overnight run.)
        for j, s in enumerate(seqs):
            cont_logits = logits[j, len(pre) - 1:len(s) - 1]
            tgt = torch.tensor(s[len(pre):], device=device)
            cont = F.log_softmax(cont_logits, dim=-1).gather(
                -1, tgt.unsqueeze(-1)).squeeze(-1)
            scores[chunk[j]] = (cont.sum().item(), cont.mean().item())
        del logits, x
    def rank(idx):
        order = sorted(legal, key=lambda a: -scores[a][idx])
        return order.index(gold) + 1
    top3 = sorted(legal, key=lambda a: -scores[a][1])[:3]
    return rank(0), rank(1), len(legal), top3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--battery", type=Path, default=BATTERY)
    ap.add_argument("--mask-file", type=Path, default=None,
                    help="gated engine-backed candidate masks (F2)")
    ap.add_argument("--r3", action="store_true",
                    help="verifier-owned termination: force HALT at is_goal "
                         "states (harness win, model not consulted), mask "
                         "HALT from the candidate set pre-goal")
    args = ap.parse_args()
    masks = {}
    if args.mask_file:
        masks = json.loads(args.mask_file.read_text(encoding="utf-8"))
    flags = {}
    if args.r3:
        flags = json.loads((args.battery.parent / "r3_goal_flags.json")
                           .read_text(encoding="utf-8"))

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.eval()

    atoms = [json.loads(l) for l in args.battery.read_text(encoding="utf-8").splitlines()
             if l.strip()]
    rows = []
    for a in atoms:
        if args.r3 and flags.get(a["id"], {}).get("is_goal"):
            # verifier forces HALT at goal states; deterministic, model
            # not consulted; reported as a HARNESS win, never a model win
            rows.append({"id": a["id"], "world": a["world"], "step": a["step"],
                         "rank_sum": 1, "rank_mean": 1, "n_legal": 1,
                         "harness_forced": True, "top3_mean": ["HALT"]})
            print(f"{a['id']:28s} HARNESS-FORCED HALT (is_goal)", flush=True)
            continue
        legal = a["legal_actions"]
        if masks:
            mk = set(masks.get(a["id"], []))
            legal = [x for x in legal if x not in mk]
        if args.r3:
            legal = [x for x in legal if x != "HALT"]
        rs, rm, nl, top3 = rank_gold(tok, model, device, a["prompt"],
                                     a["gold_action"], legal)
        rows.append({"id": a["id"], "world": a["world"], "step": a["step"],
                     "rank_sum": rs, "rank_mean": rm, "n_legal": nl,
                     "harness_forced": False, "top3_mean": top3})
        print(f"{a['id']:28s} sum={rs:3d} mean={rm:3d} n_legal={nl}", flush=True)

    report = {"model": str(args.model), "battery_sha_manifest":
              str(args.battery.parent / "manifest.json"), "atoms": rows}
    for scorer in ("rank_mean", "rank_sum"):
        pooled = {}
        for k in (1, 2, 3):
            hit = sum(1 for r in rows if r[scorer] <= k)
            pooled[f"top{k}"] = {"k": hit, "n": len(rows),
                                 "p_ci95": wilson(hit, len(rows))}
        per_world = {}
        for w in sorted({r["world"] for r in rows}):
            sub = [r for r in rows if r["world"] == w]
            per_world[w] = {"n": len(sub),
                            "top1": sum(1 for r in sub if r[scorer] <= 1),
                            "top3": sum(1 for r in sub if r[scorer] <= 3),
                            "median_rank": sorted(r[scorer] for r in sub)[len(sub) // 2]}
        report[scorer] = {"pooled": pooled, "per_world": per_world}

    tag = args.out_tag or args.model.parent.name or args.model.name
    out = ROOT / "data" / "baselines" / f"loan_rank_battery_{tag}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    m = report["rank_mean"]["pooled"]
    print(f"\nMEAN scorer: top1 {m['top1']['k']}/{m['top1']['n']} "
          f"CI {m['top1']['p_ci95']} | top3 {m['top3']['k']}/{m['top3']['n']} "
          f"CI {m['top3']['p_ci95']}")
    print("clustering note: 8 world clusters — pooled CI overstates "
          "independence; per-world table is part of the verdict")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
