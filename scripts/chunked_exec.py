"""Chunked executor + the n-curve gate (pre-registered:
docs/kimi_chunking/kimi_chunking-arm.md).

Zero training. The harness owns depth: per step, a constant-size atomic
call — render (with pruning of conserved-but-inactive entities), model
ranks legal actions, simulator verifies, reject => mask and re-rank
(v4 non-repetition). The UNCHUNKED control runs the same world with
the full state and all targets legal, no pruning, no verification-
guided retry beyond masking — the number that prices what chunking buys.

Gate worlds (eval data, dumped for audit): post-swap-shaped B-arc
states — law ax.b3 adopted, definition th.d0 latent-visible, chain
th.c1..th.cN (N = depth), one chain tool (t.cmean or t.cavg) plus
distractors (t.b2, t.b3, the fresh exposer). Fresh pairs f7/f8 (held
out from all training). World semantics are DATA manifests
(data/worlds/chain_*.json, executed by world.World).

World semantics (both modes): ADOPT th.d0 -> derive chain tool on
th.d0 => NEW th.c1, on th.cK => NEW th.c{K+1} (K < N); every other
move => NOTHING (rejected). Goal: th.cN derived. False-fire is
impossible by construction (only world-legal productive outcomes are
accepted); retries per step are the reported compounding metric.

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\chunked_exec.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from world import State, World, WorldSpec  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODELS = [
    ROOT / "models" / "kimi-gpt2-v116c-s12345" / "best",
    ROOT / "models" / "kimi-gpt2-v116b-s12345" / "best",
    ROOT / "models" / "kimi-qwen05-v116c-s12345" / "best",
    ROOT / "models" / "kimi-qwen05-v116b-s12345" / "best",
]
OUT = ROOT / "data" / "baselines" / "chain_curve.json"
WORLDS_OUT = ROOT / "data" / "tasks" / "eval_chaincurve.jsonl"
DEPTHS = [2, 4, 8, 16]
PAIRS = ["f7", "f8"]
CHAIN_TOOLS = {"f7": "t.cmean", "f8": "t.cavg"}

WORLDS = ROOT / "data" / "worlds"
RETRY_CAP = 3  # rejects at one step -> chain dies at that depth


def chain_depth(world: World, st: State) -> int:
    """Chain rungs reached: derived theorems minus adopted definitions."""
    return len(st.derived - set(world.spec.adoptable))


@torch.inference_mode()
def rank_actions(tok, model, prompt: str, acts: list[str], device) -> list[tuple[float, str]]:
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    plen = enc["input_ids"].shape[1]
    rows = []
    for a in acts:
        ids = tok(a, add_special_tokens=False)["input_ids"]
        x = torch.cat([enc["input_ids"][0], torch.tensor(ids, device=device)]).unsqueeze(0)
        l = F.log_softmax(model(x).logits[0, plen - 1:-1], dim=-1) \
            .gather(-1, x[0, plen:].unsqueeze(-1)).sum().item()
        rows.append((l, a))
    rows.sort(key=lambda r: -r[0])
    return rows


def run_chain(tok, model, world: World, render_full: bool,
              targets_newest: bool, device, max_steps: int = 0) -> dict:
    """One rollout in one cell (render full/pruned x targets all/newest).
    Per-step retry cap: RETRY_CAP rejects at a step -> chain dies there."""
    st = world.initial_state()
    steps, retries = 0, 0
    cap = max_steps or (6 * (world.spec.meta.get("depth", len(world.spec.derive)) + 2))
    masked: set[str] = set()
    step_rejects = 0
    fail_depth = None
    while not world.is_goal(st) and steps < cap:
        acts = [a for a in world.legal_actions(st, targets_newest) if a not in masked]
        if not acts:
            fail_depth = chain_depth(world, st)  # death-by-exhaustion counts too
            break
        prompt = world.render(st, render_full)
        top = rank_actions(tok, model, prompt, acts, device)[0][1]
        steps += 1
        ns, _out = world.transition(st, top)
        # acceptance is STRUCTURAL: state strictly grows or it doesn't.
        # Chain worlds have no expose rule: CONFLICT cannot be produced.
        if ns != st:
            st = ns
            step_rejects = 0
            # state grew: previously-rejected actions must be unmasked —
            # an action inert at the old state (e.g. apply-to-definition
            # before adoption) can be the ONLY productive one at the new
            # state. Global masking would poison it and record a fake
            # model failure (review finding H1).
            masked.clear()
        else:
            retries += 1
            step_rejects += 1
            masked.add(top)
            if step_rejects >= RETRY_CAP:
                fail_depth = chain_depth(world, st)
                break
    return {"resolved": world.is_goal(st), "steps": steps, "retries": retries,
            "depth_reached": chain_depth(world, st),
            "fail_depth": fail_depth}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, nargs="+", default=MODELS)
    ap.add_argument("--depths", type=int, nargs="+", default=DEPTHS)
    ap.add_argument("--pairs", nargs="+", default=PAIRS)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    worlds = [{"pair": p, "depth": n, "chain_tool": CHAIN_TOOLS[p]}
              for p in args.pairs for n in args.depths]
    # validate every manifest BEFORE writing the eval index or running —
    # an off-grid depth must fail loud without leaving stale outputs
    specs = {(p, n): WorldSpec.load(WORLDS / f"chain_{p}_n{n}.json")
             for p in args.pairs for n in args.depths}
    WORLDS_OUT.write_text("".join(json.dumps(w) + "\n" for w in worlds), encoding="utf-8")

    report: dict = {"worlds": worlds, "retry_cap": RETRY_CAP, "cells": {}}
    CELLS = {"A_full_all": (True, False),
             "B_full_newest": (True, True),
             "C_pruned_newest": (False, True)}
    for mpath in args.models:
        name = mpath.parent.name
        if name in report["cells"]:
            raise SystemExit(f"duplicate model key (same parent dir name): {name} — "
                             f"report would silently overwrite; rename one checkpoint dir")
        tok = AutoTokenizer.from_pretrained(mpath)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(mpath).to(device).eval()
        cells = {}
        print(f"\n=== {name} ===", flush=True)
        for pair in args.pairs:
            for n in args.depths:
                world = World(specs[(pair, n)])
                row = {}
                for cname, (rf, tn) in CELLS.items():
                    row[cname] = run_chain(tok, model, world,
                                           render_full=rf, targets_newest=tn, device=device)
                cells[f"{pair}/n{n}"] = row
                print(f"  {pair}/n{n:>2} | "
                      + " | ".join(f"{cname.split('_')[0]}:{'OK' if row[cname]['resolved'] else 'fail@' + str(row[cname]['fail_depth'])}"
                                  for cname in CELLS), flush=True)
        report["cells"][name] = cells
        del model
        torch.cuda.empty_cache()

    # summary curve per cell + hazard (death depth histogram)
    summary: dict = {}
    for n in args.depths:
        for cname in CELLS:
            ok = sum(report["cells"][m][f"{p}/n{n}"][cname]["resolved"]
                     for m in report["cells"] for p in args.pairs)
            tot = len(report["cells"]) * len(args.pairs)
            summary[f"n{n}/{cname}"] = f"{ok}/{tot}"
    hazards: dict = {}
    for cname in CELLS:
        deaths: dict = {}
        for m in report["cells"]:
            for p in args.pairs:
                for n in args.depths:
                    r = report["cells"][m][f"{p}/n{n}"][cname]
                    if not r["resolved"] and r["fail_depth"] is not None:
                        deaths[r["fail_depth"]] = deaths.get(r["fail_depth"], 0) + 1
        hazards[cname] = dict(sorted(deaths.items()))
    report["summary"] = summary
    report["first_failure_depth_histogram"] = hazards
    print(f"\n=== CURVE (OK/total per cell) ===", flush=True)
    for n in args.depths:
        print(f"  n={n:>2}: " + "  ".join(f"{cname.split('_')[0]}={summary[f'n{n}/{cname}']}"
                                          for cname in CELLS), flush=True)
    print(f"  first-failure-depth histograms: {hazards}", flush=True)
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {OUT} and {WORLDS_OUT}")


if __name__ == "__main__":
    main()
