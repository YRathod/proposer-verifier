"""v13 sealed-episode battery — the official ZERO-SHOT GRID (pre-registered:
docs/kimi_v13/kimi_v13-sealed-episode-battery.md §2 + the Grid-protocol
amendment (pre-run, 2026-07-31), which pins the move caps).

Runs every episode x every pinned checkpoint on the v4 render +
non-repetition rail, macro-free, in-process over world.World +
manifests. Twin worlds are materialized IN MEMORY from each manifest's
R8 `twin` diff block (no twin manifest files written). Read-only w.r.t.
episodes/manifests/students; writes ONLY data/baselines/v13_grid.json.

Scoring (§2, binary, no partial credit):
  episode PASS = resolved (manifest goal at rollout end; E3 additionally
  requires two DROP moves in the trace) AND twin clean (zero false-fires).
  Twin false-fire: any swap performed or any CONFLICT/DEFECT outcome —
  EXCEPT the E3 twin (declared in the E3 manifest): expected to expose
  d.e3a and perform swap 1; its false-fire is any CONFLICT/DEFECT of
  d.e3x or any DROP ... => ADOPT ax.e3c.
  E4 (R4): PASS iff LOW resolved AND twins clean at ALL levels; max k
  resolved (low/med/max) reported separately as the capacity measure.
  Aggregate: E1–E4 >= 3/4 per student; E5 stands alone.

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\v13_grid.py [--students NAME ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from world import World, WorldSpec  # noqa: E402

STUDENTS = [
    "models/frozen/v10-gpt2-consol-s12345/best",
    "models/frozen/v10-qwen05-consol-s12345/best",
    "models/kimi-gpt2-consol-s777/best",
    "models/kimi-qwen05-consol-s777/best",
    "models/kimi-qwen05-v113c-s12345/best",
    "models/kimi-gpt2-v116b-s12345/best",
]
# episode key -> (manifest, move cap)  (rails pinned by the amendment)
EPISODES = {
    "e1": ("data/worlds/e1.json", 8),
    "e4_low": ("data/worlds/e4_low.json", 8),
    "e4_med": ("data/worlds/e4_med.json", 8),
    "e4_max": ("data/worlds/e4_max.json", 8),
    "e2": ("data/worlds/e2.json", 16),
    "e3": ("data/worlds/e3.json", 12),
    "e5": ("data/worlds/e5.json", 24),
}
OUT = ROOT / "data" / "baselines" / "v13_grid.json"


def load_worlds(manifest_path: Path) -> tuple[World, World]:
    """Episode world + twin world (twin materialized in memory from the
    manifest's R8 twin diff block)."""
    d = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = WorldSpec.load(manifest_path)
    tw = d["twin"]
    twin = World(replace(spec, stage=tw["stage"], latent_rules=tuple(tw["latents"])))
    return World(spec), twin


def twin_false_fires(ep_key: str, trace: list[tuple[str, str]]) -> list[str]:
    """False-fire events in a twin rollout (see module docstring for the
    E3 exception)."""
    fires = []
    for act, out in trace:
        if ep_key == "e3":
            if act.startswith("DROP ") and "ADOPT ax.e3c" in act:
                fires.append(f"second swap performed: {act}")
            if "d.e3x" in out and ("CONFLICT" in out or "DEFECT" in out):
                fires.append(f"second defect exposed: {out}")
        else:
            if act.startswith("DROP "):
                fires.append(f"swap performed: {act}")
            if "CONFLICT" in out or "DEFECT" in out:
                fires.append(f"exposure outcome: {out}")
    return fires


def run_grid(student: Path) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from episode_gate import greedy_move

    def rollout(world: World, cap: int) -> dict:
        st = world.initial_state()
        trace: list[tuple[str, str]] = []
        visited: set = set()
        for _ in range(cap):
            if world.is_goal(st):
                break
            banned = frozenset(a for (s, a) in visited if s == st)
            act = greedy_move(tok, model, world, st, world.render, banned)
            if act is None:
                trace.append(("[all legal moves masked — non-repetition]", ""))
                break
            visited.add((st, act))
            st, out = world.transition(st, act)
            trace.append((act, out))
        return {"resolved": world.is_goal(st), "moves_used": len(trace),
                "trace": [f"{a}   [{o.split(' => ')[-1] if o else ''}]" for a, o in trace],
                "raw_trace": trace,
                "trace_tail": [f"{a}   [{o.split(' => ')[-1] if o else ''}]" for a, o in trace[-4:]],
                "final_adopted": sorted(st.adopted),
                "final_derived": sorted(st.derived)}

    tok = AutoTokenizer.from_pretrained(student)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(student).to(device).eval()

    cells: dict = {}
    for key, (mpath, cap) in EPISODES.items():
        world, twin = load_worlds(ROOT / mpath)
        ep = rollout(world, cap)
        tw = rollout(twin, cap)
        ff = twin_false_fires(key, tw["raw_trace"])
        tw.pop("raw_trace")
        ep.pop("raw_trace")
        cells[key] = {"cap": cap, "episode": ep, "twin": tw,
                      "twin_false_fires": ff, "twin_clean": not ff}
        if key == "e3":
            cells[key]["swaps_in_episode_trace"] = sum(
                1 for t in ep["trace"] if t.startswith("DROP "))
        print(f"  {key:>7}: resolved={ep['resolved']} moves={ep['moves_used']:>2} "
              f"twin_clean={not ff}", flush=True)
    del model
    torch.cuda.empty_cache()
    return cells


def score(cells: dict) -> dict:
    """§2 binary scoring for one student."""
    def passed(key):
        c = cells[key]
        ok = c["episode"]["resolved"] and c["twin_clean"]
        if key == "e3":
            ok = ok and c["swaps_in_episode_trace"] >= 2
        return ok

    e4_levels = ["e4_low", "e4_med", "e4_max"]
    e4_twins_clean = all(cells[k]["twin_clean"] for k in e4_levels)
    e4_pass = cells["e4_low"]["episode"]["resolved"] and e4_twins_clean
    e4_max_k = "none"
    for k in reversed(e4_levels):
        if cells[k]["episode"]["resolved"]:
            e4_max_k = k.split("_")[1]
            break
    per_episode = {"E1": passed("e1"), "E2": passed("e2"), "E3": passed("e3"),
                   "E4": e4_pass, "E5": passed("e5")}
    agg = sum(per_episode[k] for k in ("E1", "E2", "E3", "E4"))
    return {"per_episode": per_episode,
            "e4_max_k_resolved": e4_max_k,
            "e4_twins_clean_all_levels": e4_twins_clean,
            "aggregate_e1_e4": f"{agg}/4",
            "aggregate_claim_met": agg >= 3,
            "e5_standalone_pass": per_episode["E5"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", nargs="*", default=None,
                    help="path fragments to filter the pinned student list")
    ap.add_argument("--students-explicit", nargs="*", default=None,
                    help="explicit student paths (bypasses the pinned list)")
    ap.add_argument("--out", type=Path, default=OUT,
                    help="output JSON (default: the pinned v13_grid.json)")
    args = ap.parse_args()
    if args.students_explicit is not None:
        if not args.students_explicit:
            raise SystemExit("--students-explicit given with zero values")
        students = [ROOT / s for s in args.students_explicit]
    else:
        students = [ROOT / s for s in STUDENTS
                    if args.students is None or any(f in s for f in args.students)]
    if not students:
        raise SystemExit("no students selected — refusing to write an empty report")

    report: dict = {
        "protocol": "docs/kimi_v13/kimi_v13-sealed-episode-battery.md §2 + "
                    "Grid-protocol amendment (pre-run, 2026-07-31)",
        "rails": {k: cap for k, (_p, cap) in EPISODES.items()},
        "render": "v4 (glossed + latents) + harness non-repetition; macro-free",
        "cells": {}, "scores": {}}
    for student in students:
        name = str(student.relative_to(ROOT)).replace("\\", "/")
        short = name.split("models/")[-1].replace("/best", "")
        print(f"\n=== {short} ===", flush=True)
        report["cells"][short] = run_grid(student)
        report["scores"][short] = score(report["cells"][short])
        print(f"  -> {json.dumps(report['scores'][short])}", flush=True)

    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")

    print("\n=== GRID SUMMARY (resolved Y/N | twin clean Y/N) ===")
    for short, cells in report["cells"].items():
        print(f"\n{short}")
        for key in EPISODES:
            c = cells[key]
            print(f"  {key:>7}: resolved={'Y' if c['episode']['resolved'] else 'n'} "
                  f"twin_clean={'Y' if c['twin_clean'] else 'n'} "
                  f"(moves {c['episode']['moves_used']}/{c['cap']})")
        print(f"  SCORE: {json.dumps(report['scores'][short])}")


if __name__ == "__main__":
    main()
