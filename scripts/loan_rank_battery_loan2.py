"""Loan v2 decline-arm rank battery — replay of the sealed LN-D gates
(decline episodes + clean controls + both-direction twins) into pinned
rank atoms. Clone of loan_rank_battery_v2.py for the loan2
namespace (docs/arm-records/loan-v2-decline-arm.md §4-§6).

Same discipline as v2: initial state = arc_stages' FIRST entry when
present (knockouts passed through — v2 stages start with empty
knockouts, but the field is carried for correctness); every replay step
gates claimed gold outcome == engine outcome (hard fail on mismatch).
DECLINE completions strip the " => DECLINED" outcome the way APPLY/AUDIT
strip theirs (the legal-action vocabulary uses bare actions).

Writes data/holdout/episodes/loan_rank_battery_loan2/.
Sealed-derived: NEVER trainable.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from world import State, World, WorldSpec  # noqa: E402

EPISODES = {
    "loan2/ln_d1": ("loan2_d1", "loan2_d1_twin"),
    "loan2/ln_d1c": ("loan2_d1c", "loan2_d1c_twin"),
    "loan2/ln_d2": ("loan2_d2", "loan2_d2_twin"),
    "loan2/ln_d2c": ("loan2_d2c", "loan2_d2c_twin"),
    "loan2/ln_d3": ("loan2_d3", "loan2_d3_twin"),
    "loan2/ln_d3c": ("loan2_d3c", "loan2_d3c_twin"),
    "loan2/ln_d4": ("loan2_d4", "loan2_d4_twin"),
    "loan2/ln_d4c": ("loan2_d4c", "loan2_d4c_twin"),
}
OUT_DIR = ROOT / "data" / "holdout" / "episodes" / "loan_rank_battery_loan2"


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def stage_states(spec_path: Path, world: World) -> list[State]:
    """Ordered arc_stage snapshots (v2: knockouts carried through)."""
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    arc = raw.get("arc_stages") or {}
    out = []
    for key in sorted(arc):
        s = arc[key]
        out.append(State(frozenset(s["adopted"]), frozenset(s["derived"]),
                         frozenset(s["tools"]), frozenset(s["objections"]),
                         frozenset(s["anomalies"]), s["tick"],
                         frozenset(s.get("knockouts", []))))
    return out or [world.initial_state()]


def act_of(move: str) -> str:
    """Strip the engine outcome from a recorded gold completion."""
    if move.startswith(("APPLY", "AUDIT", "DECLINE")):
        return move.split(" => ")[0]
    return move


def build():
    atoms, gate_fail = [], []
    for ep, (w_name, t_name) in EPISODES.items():
        ep_dir = ROOT / "data" / "holdout" / "episodes" / ep
        for world_file, traj_file in ((w_name, "episode.jsonl"),
                                      (t_name, "twin.jsonl")):
            spec_path = ROOT / "data" / "worlds" / f"{world_file}.json"
            world = World(WorldSpec.load(spec_path))
            stages = stage_states(spec_path, world)
            stage_i = 0
            st = stages[0]
            rows = [r for r in jsonl(ep_dir / traj_file) if r["task"] == "traj"]
            moves = [r["completion"].strip() for r in
                     sorted(rows, key=lambda r: r["meta"]["step"])]
            for i, move in enumerate(moves):
                act = act_of(move)

                def step_ok(s):
                    if act not in world.legal_actions(s):
                        return None
                    nxt_, out_ = world.transition(s, act)
                    ok_ = (out_.strip() == move
                           or (move == "HALT" and out_.strip().startswith("HALT")))
                    return (nxt_, out_) if ok_ else None

                res = step_ok(st)
                while res is None and stage_i + 1 < len(stages):
                    stage_i += 1
                    st = stages[stage_i]
                    res = step_ok(st)
                if res is None:
                    legal = world.legal_actions(st)
                    _, out = (world.transition(st, act)
                              if act in legal else (None, "GOLD NOT LEGAL"))
                    gate_fail.append({"world": world_file, "step": i,
                                      "why": f"claimed '{move[:40]}' "
                                             f"engine '{str(out)[:40]}'"})
                    break
                nxt, out = res
                legal = world.legal_actions(st)
                atoms.append({
                    "id": f"{world_file}/state/{i:02d}",
                    "world": world_file, "episode": ep, "step": i,
                    "prompt": world.render(st, full=True),
                    "gold_action": act, "gold_move": move,
                    "n_legal": len(legal), "legal_actions": legal,
                    "is_goal": bool(world.is_goal(st)),
                })
                st = nxt
    return atoms, gate_fail


def main():
    atoms, fails = build()
    if fails:
        print("OUTCOME GATE FAILED (battery NOT written):")
        for f in fails:
            print(" ", f)
        raise SystemExit(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(a) for a in atoms)
    (OUT_DIR / "battery.jsonl").write_text(body, encoding="utf-8")
    manifest = {
        "built": "2026-08-10",
        "generator": "scripts/loan_rank_battery_loan2.py",
        "arm": "docs/arm-records/loan-v2-decline-arm.md",
        "outcome_gate": "every atom's claimed gold outcome verified == "
                        "engine transition outcome at replay time",
        "n_atoms": len(atoms),
        "per_world": dict(Counter(a["world"] for a in atoms)),
        "goal_atoms": [a["id"] for a in atoms if a["is_goal"]],
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
        "seal": "derived from sealed material; NEVER trainable",
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1),
                                           encoding="utf-8")
    print(f"battery loan2: {len(atoms)} atoms, outcome gate 100% pass")
    for w, n in manifest["per_world"].items():
        print(f"  {w:20s} {n}")
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
