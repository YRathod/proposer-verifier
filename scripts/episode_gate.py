"""Episode gate for model-3: greedy rollout from the sealed S6 state.

The falsification gate from docs/kimi-v9-steering-model.md §6 (R3):
starting from the sealed S6 field state, does a greedy rollout choose
`DROP ax.vs CONSERVE th.t2 th.odd => ADOPT ax.vt` after the exposure —
the move every prior model refused?

Harness owns transitions and termination (per v9 design): the model only
proposes moves; the simulator applies them; the episode ends on ax.vt
adopted (resolved) or 8 moves (overrun).

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\episode_gate.py --model models\\kimi-gpt2-traj\\best
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from world import State, World, WorldSpec  # noqa: E402

DEFAULT_MODEL = ROOT / "models" / "kimi-gpt2-traj" / "best"
WORLD = ROOT / "data" / "worlds" / "sealed_s6.json"


def render(st: State) -> str:
    return (f"STATE @{st.tick}\n"
            f"ADOPTED\n" + "\n".join(f"  {i}" for i in sorted(st.adopted)) + "\n"
            f"DERIVED\n" + "\n".join(f"  {i}" for i in sorted(st.derived)) + "\n"
            f"TOOLS\n" + "\n".join(f"  {i}" for i in sorted(st.tools)) + "\n"
            f"OBJECTIONS\n" + "\n".join(f"  {i}" for i in sorted(st.objections)) + "\n"
            f"ANOMALIES\n" + "\n".join(f"  {i}" for i in sorted(st.anomalies)) +
            "\nTASK next move\n")


def gloss_registry() -> dict[str, str]:
    """canonical entity id -> gloss, from the spine registries (v2)."""
    reg: dict[str, str] = {}
    for f in ("tools", "axioms"):
        for e, v in json.loads((ROOT / "data" / "spine" / f"{f}.json").read_text(encoding="utf-8")).items():
            reg[e] = v["gloss"]
    nodes = json.loads((ROOT / "data" / "spine" / "nodes.json").read_text(encoding="utf-8"))
    for grp in ("theorems", "anomalies", "defects"):
        for e, v in nodes[grp].items():
            reg[e] = v["gloss"]
    return reg


def render_v2(st: State, reg: dict[str, str]) -> str:
    """Glossed render (episode-gate v2): same sections as v1 but every
    entity carries its gloss — the v8.1 lite lesson applied to the
    episode: the gloss channel carries the bearing relation, and a bare
    canonical id state gives the model nothing to join on."""
    def block(ids) -> str:
        return "\n".join(f"  {i} :: {reg[i]}" for i in sorted(ids)) if ids else "  none"
    return (f"STATE @{st.tick}\n"
            f"ADOPTED\n{block(st.adopted)}\n"
            f"DERIVED\n{block(st.derived)}\n"
            f"TOOLS\n{block(st.tools)}\n"
            f"OBJECTIONS\n{block(st.objections)}\n"
            f"ANOMALIES\n{block(st.anomalies)}\n"
            f"TASK next move\n")


@torch.inference_mode()
def greedy_move(tok, model, world: World, st: State, render_fn=render, banned=frozenset()) -> str | None:
    acts = [a for a in world.legal_actions(st) if a not in banned]
    if not acts:
        return None  # all moves masked (v4 non-repetition)
    prompt = render_fn(st)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    best, best_lp = None, float("-inf")
    for a in acts:
        ids = tok(a, add_special_tokens=False)["input_ids"]
        x = torch.cat([enc["input_ids"][0], torch.tensor(ids, device=model.device)]).unsqueeze(0)
        lp = model(x).logits[0, enc["input_ids"].shape[1] - 1:-1]
        import torch.nn.functional as F
        tgt = x[0, enc["input_ids"].shape[1]:]
        l = F.log_softmax(lp, dim=-1).gather(-1, tgt.unsqueeze(-1)).sum().item()
        if l > best_lp:
            best, best_lp = a, l
    return best


def rollout(tok, model, world: World, start: State, max_moves=8, verbose=True, macro=False,
            render_fn=render, nonrep=False):
    st, path = start, []
    visited: set[tuple[State, str]] = set()
    for _ in range(max_moves):
        if world.is_goal(st):
            break
        # macro: derive the swap from the manifest (Fable S5 — no
        # world-specific literals in consumer code)
        if macro:
            swap = next(((z, dead, defect) for z, (dead, defect)
                         in world.spec.swap_candidates.items()
                         if defect in st.objections), None)
            if swap:
                z, dead, defect = swap
                tool = world.spec.exposed_by.get(defect, "?")
                act = f"EXPOSWAP {tool} {defect} => ADOPT {z}"
                st = State(frozenset({z}) | (st.adopted - {dead}), st.derived, st.tools,
                           st.objections, st.anomalies, st.tick)
                path.append(f"{act}   [macro swap]")
                break
        banned = frozenset(a for (s, a) in visited if s == st) if nonrep else frozenset()
        act = greedy_move(tok, model, world, st, render_fn, banned)
        if act is None:
            path.append("[all legal moves masked — non-repetition]")
            break
        visited.add((st, act))
        st, out = world.transition(st, act)
        path.append(f"{act}   [{out.split(' => ')[-1]}]")
    return world.is_goal(st), path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--world", type=Path, default=None,
                    help="world manifest to run (default: data/worlds/sealed_s6.json)")
    ap.add_argument("--max-moves", type=int, default=8,
                    help="rollout move budget (default 8; E2's ledger needs "
                         ">= 12, E3's double override >= 8)")
    ap.add_argument("--macro", action="store_true",
                    help="allow the EXPOSWAP macro-move at the exposed state")
    ap.add_argument("--v2", action="store_true",
                    help="glossed render (episode-gate v2): entities carry "
                         "their spine glosses; results write to "
                         "episode_gate_v2_*.json and are not comparable to v1")
    ap.add_argument("--v3", action="store_true",
                    help="v2 + LATENTS section (d.rest / replacement ax.vt "
                         "visible); writes episode_gate_v3_*.json")
    ap.add_argument("--v4", action="store_true",
                    help="v3 + harness non-repetition (visited (state,action) "
                         "pairs masked at rollout); writes episode_gate_v4_*.json")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(
        torch.device("cuda" if torch.cuda.is_available() else "cpu")).eval()

    world = World(WorldSpec.load(args.world or WORLD))
    render_fn = render
    tag = "episode_gate_"
    if args.v2 or args.v3 or args.v4:
        if args.v3 or args.v4:
            render_fn = world.render
        else:
            reg = gloss_registry()
            render_fn = (lambda st: render_v2(st, reg))  # noqa: E731
        tag = "episode_gate_v4_" if args.v4 else ("episode_gate_v3_" if args.v3 else "episode_gate_v2_")

    start = world.initial_state()
    ok, path = rollout(tok, model, world, start, max_moves=args.max_moves,
                       macro=args.macro, render_fn=render_fn,
                       nonrep=args.v4)
    ver = " v4" if args.v4 else (" v3" if args.v3 else (" v2" if args.v2 else ""))
    print(f"\n=== EPISODE GATE{ver}: sealed S6 -> swap, greedy rollout ===")
    print(f"model: {args.model}")
    for p in path:
        print(f"  {p}")
    print(f"\nRESULT: {'RESOLVED — swap performed' if ok else 'NOT RESOLVED — ' + ('overrun' if len(path) >= args.max_moves else 'halted early')}")
    wtag = f"{args.world.stem}_" if args.world else ""
    out = ROOT / "data" / "baselines" / f"{tag}{wtag}{args.model.parent.name}.json"
    out.write_text(json.dumps({"model": str(args.model),
                               "render": ver.strip() or "v1",
                               "resolved": ok, "path": path}, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
