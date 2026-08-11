"""Loan rank battery v2 — replay from the TRUE episode start, with the
outcome gate the v1 builder lacked.

v1 defect (caught 2026-08-09 by engine-truth diagnostic): replay started
from World.initial_state() == spec.stage, which for E1-shape worlds is
the PIVOT frame, not the episode start. Gold actions were legal in both
frames, so v1's legality check passed while 6 atoms carried S1-frame
prompts with S0-frame golds (claimed outcomes engine-false). v1 stays on
disk with its outcome_gate.json verdict; nothing is rewritten.

v2: initial state = arc_stages' FIRST entry when present (else
spec.stage); every replay step gates claimed gold outcome == engine
outcome (hard fail on any mismatch — no silent VOIDs in v2).
Writes data/holdout/episodes/loan_rank_battery_v2/.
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
    "loanE1": ("loan_e1", "loan_e1_twin"),
    "loanE1S": ("loan_e1s", "loan_e1s_twin"),
    "loanE2": ("loan_e2", "loan_e2_twin"),
    "loanE2S": ("loan_e2s", "loan_e2s_twin"),
}
OUT_DIR = ROOT / "data" / "holdout" / "episodes" / "loan_rank_battery_v2"


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def stage_states(spec_path: Path, world: World) -> list[State]:
    """Ordered arc_stage snapshots. E1-shape episodes cross a stage
    boundary mid-trajectory (tool arrival is generator-side, not an
    engine transition): replay advances to the next snapshot when the
    current frame cannot legally host the gold, and the outcome gate
    verifies every step wherever it lands."""
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    arc = raw.get("arc_stages") or {}
    out = []
    for key in sorted(arc):
        s = arc[key]
        out.append(State(frozenset(s["adopted"]), frozenset(s["derived"]),
                         frozenset(s["tools"]), frozenset(s["objections"]),
                         frozenset(s["anomalies"]), s["tick"]))
    return out or [world.initial_state()]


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
                act = (move.split(" => ")[0]
                       if move.startswith(("APPLY", "AUDIT")) else move)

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
        "built": "2026-08-09",
        "generator": "scripts/loan_rank_battery_v2.py",
        "v1_defect": "see loan_rank_battery/outcome_gate.json",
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
    print(f"battery v2: {len(atoms)} atoms, outcome gate 100% pass")
    for w, n in manifest["per_world"].items():
        print(f"  {w:20s} {n}")
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
