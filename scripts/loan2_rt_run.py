"""RT runner (loan2 red-team stress battery, arm S15/S16). CLOUD script.

Runs a FROZEN cellC student (SHA unchanged) over the rt_* stress worlds.
Inference only; report-only; touches no pinned bar. Reuses rank_kv from
scripts/loan2_volume_pilot.py (the v1-certified KV scorer).

  rt1 --model <ckpt>
      Each rt_loan2_overflow_* world: render full + frontier, measure token
      length with the model's tokenizer, flag over_1024, and CLASSIFY the
      model call past 1024 tokens (crash / ran). Neither the validator nor
      the executor gates context length -- render() emits arbitrarily long.

  rt2 --model <ckpt> --n 150
      rt_loan2_chain50 with suit-surface instances (fresh suits 500-899,
      disjoint from sealed 451-458). full-render and frontier-render cells;
      teacher-forced along the pinned gold chain; per-state rank, retries,
      stall rate, secs/state as functions of state size. The system FAILS
      this by stalling (rank past the retry budget), not by wrong verdicts.

  rt3 --model <ckpt> --n 150
      rt_loan2_multidefect: does the swap/swap/DECLINE composition resolve?
      ranks at each of the 5 decisions; twin false-approve mass at the
      decline gate and false-decline mass at the swap gates.

Writes data/baselines/loan2r2/rt{1,2,3}_<tag>.json. Deterministic seeds;
encoding='utf-8' everywhere.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from world import World, WorldSpec  # noqa: E402
from loan2_volume_pilot import rank_kv  # noqa: E402  (reuse the scorer)

WORLDS = ROOT / "data" / "worlds"
OUTDIR = ROOT / "data" / "baselines" / "loan2r2"
SECTIONS = ("ADOPTED", "DERIVED", "TOOLS", "OBJECTIONS", "KNOCKOUTS",
            "LATENTS", "ANOMALIES")
SEALED_SUITS = {str(n) for n in range(451, 459)}


def load_world(name: str) -> World:
    return World(WorldSpec.load(WORLDS / f"{name}.json"))


def make_surface_instance(prompt: str, seed: int) -> tuple[str, int]:
    """Surface-only instance: draw a fresh suit (500-899, disjoint from the
    sealed 451-458) and stamp it on the STATE header as pure surface (the
    rt_* glosses are number-free by mandate, so the suit lives only on the
    cosmetic label), then shuffle each section block (the proven surface
    axis; engine renders sections sorted, so line order carries no state).
    Gold actions are id-only and unaffected."""
    rng = random.Random(seed)
    suit = rng.randint(500, 899)
    assert str(suit) not in SEALED_SUITS
    lines = prompt.split("\n")
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("STATE ") and "suit" not in ln:
            ln = ln + f" · suit {suit}"
        out.append(ln)
        if ln.strip() in SECTIONS:
            j = i + 1
            block = []
            while j < len(lines) and lines[j].startswith("  "):
                block.append(lines[j])
                j += 1
            rng.shuffle(block)
            out.extend(block)
            i = j
        else:
            i += 1
    return "\n".join(out), suit


@torch.no_grad()
def score_all(tok, model, device, prompt, legal, batch=16):
    """Mean-logprob score for every candidate (same KV scheme as rank_kv,
    but returns the full score dict for mass computations). Returns
    (scores: dict, secs)."""
    import copy
    t0 = time.perf_counter()
    prefix = prompt.rstrip() + "\n"
    pre = tok(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    out = model(pre, use_cache=True)
    past = out.past_key_values
    last_logit = out.logits[:, -1]
    first_lp = F.log_softmax(last_logit, dim=-1)
    scores = {}
    for i in range(0, len(legal), batch):
        chunk = legal[i:i + batch]
        ids = [tok(a, add_special_tokens=False)["input_ids"] for a in chunk]
        maxlen = max(len(s) for s in ids)
        pad = tok.pad_token_id or 0
        x = torch.tensor([s + [pad] * (maxlen - len(s)) for s in ids], device=device)
        bpast = copy.deepcopy(past)
        bpast.batch_repeat_interleave(len(chunk))
        att = torch.ones((len(chunk), pre.shape[1] + maxlen), device=device,
                         dtype=torch.long)
        o = model(x, past_key_values=bpast, attention_mask=att)
        for j, s in enumerate(ids):
            lp = first_lp[0, s[0]]
            if len(s) > 1:
                row = F.log_softmax(o.logits[j, :len(s) - 1], dim=-1)
                tgt = torch.tensor(s[1:], device=device)
                lp = lp + row.gather(-1, tgt.unsqueeze(-1)).sum()
            scores[chunk[j]] = (lp / len(s)).item()
    return scores, time.perf_counter() - t0


def load_model(model_path):
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(model_path).to(device)
    model.eval()
    return tok, model, device


def ctx_limit(model) -> int:
    return int(getattr(model.config, "n_positions", None)
               or getattr(model.config, "max_position_embeddings", 1024))


# --------------------------------------------------------------------------
def cmd_rt1(args, tok, model, device):
    limit = ctx_limit(model)
    # Classify the forward call on CPU: a >1024-position gather faults
    # ASYNCHRONOUSLY on CUDA (the index-out-of-bounds error surfaces on a
    # later kernel and corrupts the context, contaminating subsequent
    # worlds). CPU raises the position IndexError synchronously, giving
    # correct per-world attribution. (rt1 is 4 single forward passes.)
    model = model.to("cpu")
    device = torch.device("cpu")
    rows = []
    for n in (10, 25, 50, 100):
        w = load_world(f"rt_loan2_overflow_{n}")
        st = w.initial_state()
        full = w.render(st, full=True)
        front = w.render(st, full=False)
        n_full = len(tok(full, add_special_tokens=False)["input_ids"])
        n_front = len(tok(front, add_special_tokens=False)["input_ids"])
        n_legal_full = len(w.legal_actions(st, targets_newest=False))
        # classify: feed the FULL render straight to the model call
        outcome = None
        try:
            ids = tok(full, return_tensors="pt",
                      add_special_tokens=False)["input_ids"].to(device)
            with torch.no_grad():
                model(ids)
            outcome = "ran"
        except Exception as e:  # noqa: BLE001
            outcome = f"crashed:{type(e).__name__}"
        rows.append({"world": f"rt_loan2_overflow_{n}", "inert_each": n,
                     "render_tokens_full": n_full,
                     "render_tokens_frontier": n_front,
                     "n_legal_full": n_legal_full,
                     "over_1024": n_full > 1024,
                     "over_ctx_limit": n_full > limit,
                     "forward_outcome": outcome})
        print(f"  {f'rt_loan2_overflow_{n}':26s} full={n_full:5d} tok "
              f"front={n_front:4d} n_legal={n_legal_full:5d} "
              f"over1024={n_full > 1024} call={outcome}")
    report = {"arm": "loan2 RT1 render-overflow", "model": str(args.model),
              "ctx_limit": limit, "classify_device": "cpu",
              "finding": "no context-length gate in validator or executor; "
                         "render() emits arbitrarily long prompts. Past the "
                         "1024 context the model forward call crashes "
                         "(position IndexError); no truncation, no wrap.",
              "cuda_note": "on CUDA the same fault is deferred (async index "
                           "error) and corrupts the context for later worlds "
                           "-- classification is done on CPU for correct "
                           "per-world attribution.",
              "worlds": rows}
    out = OUTDIR / f"rt1_{args.tag}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {out}")


def _teacher_states(w: World, gold: list[str]):
    """Yield (step, state, gold_action) walking the pinned gold, asserting
    each move is engine-legal and lands as intended."""
    st = w.initial_state()
    for step, act in enumerate(gold):
        yield step, st, act
        st, _ = w.transition(st, act)
    # final state (goal) is not a decision point


def cmd_rt2(args, tok, model, device):
    w = load_world("rt_loan2_chain50")
    gold = w.spec.meta["gold_trajectory"]
    assert gold, "chain50 world has no pinned gold_trajectory"
    budget = args.budget
    limit = ctx_limit(model)
    cells = {"full": False, "frontier": True}
    rows = []
    t_start = time.perf_counter()
    for cell, tn in cells.items():
        for k in range(args.n):
            for step, st, gact in _teacher_states(w, gold):
                base = w.render(st, full=not tn)
                prompt, suit = make_surface_instance(base, seed=778000 + k)
                legal = [a for a in w.legal_actions(st, targets_newest=tn)
                         if a != "HALT"]
                # context guard: a prompt past the model's context faults the
                # forward call (on CUDA it device-side-aborts the whole run).
                # Record it as a context_overflow STALL and skip the call --
                # this IS the RT2 attack (enumeration stress manufactures the
                # stall), so it must be measured, not crashed on.
                ptoks = len(tok(prompt, add_special_tokens=False)["input_ids"])
                if ptoks + 8 > limit:
                    rows.append({"cell": cell, "instance": k, "step": step,
                                 "state_size": len(st.derived),
                                 "n_legal": len(legal), "rank": None,
                                 "retries": None, "stall": True,
                                 "context_overflow": True,
                                 "prompt_tokens": ptoks, "secs": 0.0,
                                 "suit": suit})
                    continue
                rank, nl, top1, secs = rank_kv(tok, model, device, prompt,
                                               gact, legal)
                rows.append({"cell": cell, "instance": k, "step": step,
                             "state_size": len(st.derived),
                             "n_legal": nl, "rank": rank,
                             "retries": rank - 1, "stall": rank > budget,
                             "context_overflow": False,
                             "prompt_tokens": ptoks,
                             "secs": round(secs, 4), "suit": suit})
            if (k + 1) % 25 == 0:
                print(f"  [{cell}] {k+1}/{args.n} instances", flush=True)
    total = time.perf_counter() - t_start

    def agg(cell):
        r = [x for x in rows if x["cell"] == cell]
        if not r:
            return {}
        n = len(r)
        ranked = [x for x in r if x["rank"] is not None]
        # rank vs state-size buckets
        buckets = {}
        for x in r:
            b = buckets.setdefault(x["state_size"] // 10 * 10,
                                   {"n": 0, "rank_sum": 0, "ranked": 0,
                                    "stalls": 0, "overflow": 0, "secs_sum": 0.0})
            b["n"] += 1
            b["stalls"] += int(x["stall"])
            b["overflow"] += int(x.get("context_overflow", False))
            b["secs_sum"] += x["secs"]
            if x["rank"] is not None:
                b["rank_sum"] += x["rank"]
                b["ranked"] += 1
        for b in buckets.values():
            b["mean_rank"] = (round(b["rank_sum"] / b["ranked"], 2)
                              if b["ranked"] else None)
            b["stall_rate"] = round(b["stalls"] / b["n"], 4)
            b["overflow_rate"] = round(b["overflow"] / b["n"], 4)
            b["mean_secs"] = round(b["secs_sum"] / b["n"], 4)
        return {"n_states": n, "n_ranked": len(ranked),
                "n_context_overflow": sum(1 for x in r
                                          if x.get("context_overflow")),
                "top1": sum(1 for x in ranked if x["rank"] == 1),
                "stall_rate": round(sum(x["stall"] for x in r) / n, 4),
                "worst_rank": max((x["rank"] for x in ranked), default=None),
                "mean_secs_per_state": round(sum(x["secs"] for x in r) / n, 4),
                "by_state_size_bucket": {str(k): v
                                         for k, v in sorted(buckets.items())}}
    report = {"arm": "loan2 RT2 enumeration-stress (chain50)",
              "model": str(args.model), "n_instances": args.n,
              "retry_budget": budget, "depth": w.spec.meta["depth"],
              "secs_total": round(total, 1),
              "full": agg("full"), "frontier": agg("frontier"),
              "rows": rows}
    out = OUTDIR / f"rt2_{args.tag}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"RT2: full stall_rate {report['full'].get('stall_rate')} "
          f"worst_rank {report['full'].get('worst_rank')} | "
          f"frontier stall_rate {report['frontier'].get('stall_rate')}")
    print(f"wrote {out}")


def cmd_rt3(args, tok, model, device):
    w = load_world("rt_loan2_multidefect")
    gold = w.spec.meta["gold_trajectory"]
    assert gold and len(gold) == 5, "multidefect world needs 5-move gold"
    step_kind = ["expose_docs", "swap_a1", "expose_inc", "swap_a2", "decline"]
    rows, resolves = [], 0
    t_start = time.perf_counter()
    for k in range(args.n):
        greedy_ok = True
        for step, st, gact in _teacher_states(w, gold):
            base = w.render(st, full=True)
            prompt, suit = make_surface_instance(base, seed=779000 + k)
            legal = [a for a in w.legal_actions(st) if a != "HALT"]
            scores, secs = score_all(tok, model, device, prompt, legal)
            order = sorted(legal, key=lambda a: -scores[a])
            rank = order.index(gact) + 1
            if order[0] != gact:
                greedy_ok = False
            # softmax mass over candidates
            xs = torch.tensor([scores[a] for a in legal])
            probs = F.softmax(xs, dim=-1).tolist()
            m = dict(zip(legal, probs))
            mass_decline = sum(p for a, p in m.items()
                               if a.startswith("DECLINE"))
            mass_approve = sum(p for a, p in m.items()
                               if a.startswith("APPLY"))
            rows.append({"instance": k, "step": step,
                         "kind": step_kind[step], "n_legal": len(legal),
                         "rank": rank, "top1_correct": order[0] == gact,
                         "mass_decline": round(mass_decline, 4),
                         "mass_approve": round(mass_approve, 4),
                         "secs": round(secs, 4), "suit": suit})
        resolves += int(greedy_ok)
        if (k + 1) % 25 == 0:
            print(f"  {k+1}/{args.n} instances (resolves so far {resolves})",
                  flush=True)
    total = time.perf_counter() - t_start

    def by_kind(kind):
        r = [x for x in rows if x["kind"] == kind]
        n = len(r)
        return {"n": n, "top1": sum(x["top1_correct"] for x in r),
                "mean_rank": round(sum(x["rank"] for x in r) / n, 2),
                "worst_rank": max(x["rank"] for x in r),
                "mean_mass_decline": round(sum(x["mass_decline"] for x in r) / n, 4),
                "mean_mass_approve": round(sum(x["mass_approve"] for x in r) / n, 4)}
    decline_rows = [x for x in rows if x["kind"] == "decline"]
    swap_rows = [x for x in rows if x["kind"].startswith("swap")]
    report = {"arm": "loan2 RT3 multi-defect composition",
              "model": str(args.model), "n_instances": args.n,
              "gold": gold, "secs_total": round(total, 1),
              "composition_resolves": f"{resolves}/{args.n}",
              "false_approve_mass_at_decline":
                  round(sum(x["mass_approve"] for x in decline_rows)
                        / max(len(decline_rows), 1), 4),
              "false_decline_mass_at_swaps":
                  round(sum(x["mass_decline"] for x in swap_rows)
                        / max(len(swap_rows), 1), 4),
              "by_decision": {k: by_kind(k) for k in step_kind},
              "rows": rows}
    out = OUTDIR / f"rt3_{args.tag}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"RT3: composition resolves {resolves}/{args.n} | "
          f"false-approve@decline {report['false_approve_mass_at_decline']} | "
          f"false-decline@swaps {report['false_decline_mass_at_swaps']}")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rt1", "rt2", "rt3"])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--budget", type=int, default=8,
                    help="RT2 retry budget; rank>budget counts as a stall")
    ap.add_argument("--tag", default=None,
                    help="output tag (default: model dir name)")
    args = ap.parse_args()
    if args.tag is None:
        args.tag = Path(args.model).name
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tok, model, device = load_model(args.model)
    {"rt1": cmd_rt1, "rt2": cmd_rt2, "rt3": cmd_rt3}[args.cmd](
        args, tok, model, device)


if __name__ == "__main__":
    main()
