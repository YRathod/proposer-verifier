"""Verdict-level 10K adjudication: harness rollouts to terminal, confusion
matrix vs manifest gold. Gold is known IN ADVANCE by construction: a world
whose goal adopts ax.ln.declined is a reject case; a derived-goal world is
an approve case. Surface instances vary suit numbers only (the pilot's
proven axis; fresh suits 500-899, disjoint from sealed 451-458).

Model policy = KV-cached top-1 over legal actions minus HALT (HALT is
harness-owned). Terminal classes: approve (goal derived), decline
(ax.ln.declined adopted; cited-set correctness asserted structurally),
stall (cap or no legal action). Per-instance rows + confusion banked.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from world import World, WorldSpec  # noqa: E402
from loan2_volume_pilot import rank_kv  # noqa: E402

WORLDS = ["loan2_d1", "loan2_d2", "loan2_d3", "loan2_d4",
          "loan2_d1c", "loan2_d2c", "loan2_d3c", "loan2_d4c",
          "loan2_d1_twin", "loan2_d2_twin", "loan2_d3_twin", "loan2_d4_twin",
          "loan2_d1c_twin", "loan2_d2c_twin", "loan2_d3c_twin", "loan2_d4c_twin"]
CAP = 24
SUIT_RE = re.compile(r"suit \d+")


def gold_verdict(spec) -> str:
    g = spec.goal
    ids = g.get("adopted", [])
    ids = [ids] if isinstance(ids, str) else ids
    return "decline" if "ax.ln.declined" in ids else "approve"


def instanced(spec, suit: int):
    ents = {k: SUIT_RE.sub(f"suit {suit}", v) for k, v in spec.entities.items()}
    return replace(spec, entities=ents)


def rollout(tok, model, device, world: World) -> tuple[str, int]:
    st = world.initial_state()
    visited = set()
    for step in range(CAP):
        if world.is_goal(st):
            break
        legal = [a for a in world.legal_actions(st)
                 if a != "HALT" and (st, a) not in visited]
        if not legal:
            return "stall", step
        if len(legal) == 1:
            top = legal[0]
        else:
            _, _, top, _ = rank_kv(tok, model, device, world.render(st, True),
                                   legal[0], legal)
        visited.add((st, top))
        ns, out = world.transition(st, top)
        if "DECLINED" in out:
            cited = frozenset(top.split()[2:])
            assert cited == st.knockouts, "cited set != outstanding (structural breach)"
        st = ns
    if world.is_goal(st):
        return ("decline" if "ax.ln.declined" in st.adopted else "approve"), step
    return "stall", CAP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()

    rng = random.Random(args.seed + 900)
    per_world = args.n // len(WORLDS)
    conf = {"approve/approve": 0, "decline/decline": 0,
            "approve/decline": 0, "decline/approve": 0,
            "approve/stall": 0, "decline/stall": 0}
    pw, steps_sum, t0 = {}, 0, time.perf_counter()
    for wname in WORLDS:
        spec0 = WorldSpec.load(ROOT / "data" / "worlds" / f"{wname}.json")
        gold = gold_verdict(spec0)
        cell = {"gold": gold, "approve": 0, "decline": 0, "stall": 0}
        for i in range(per_world):
            suit = rng.randint(500, 899)
            w = World(instanced(spec0, suit))
            verdict, steps = rollout(tok, model, device, w)
            cell[verdict] += 1
            steps_sum += steps
            conf[f"{gold}/{verdict}"] += 1
        pw[wname] = cell
        print(f"{wname}: gold={gold} {cell}", flush=True)
    n = per_world * len(WORLDS)
    secs = time.perf_counter() - t0
    correct = conf["approve/approve"] + conf["decline/decline"]
    rpt = {"model": str(args.model), "n": n, "cap": CAP,
           "confusion_gold_slash_model": conf,
           "accuracy": round(correct / n, 4),
           "wrong_verdicts": conf["approve/decline"] + conf["decline/approve"],
           "stalls": conf["approve/stall"] + conf["decline/stall"],
           "per_world": pw, "mean_steps": round(steps_sum / n, 2),
           "secs_total": round(secs, 1), "secs_per_app": round(secs / n, 4),
           "note": "gold known in advance from manifest goal; suits 500-899 "
                   "disjoint from sealed; DECLINE cited-set asserted per fire"}
    args.out.write_text(json.dumps(rpt, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rpt.items() if k != "per_world"}, indent=1))


if __name__ == "__main__":
    main()
