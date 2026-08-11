"""v14 gate battery — B1 + B2 cells over the 8 frozen v14 students.

Pre-registered spec: docs/fable_v14/fable_v14-next-actions.md §B rows B1/B2
(+ docs/fable_v14/fable_v14-second-domain.md §3 H1/H2). Writes ONLY
data/baselines/v14_grid.json; read-only w.r.t. episodes/manifests/students.

B1 — chem core cells (H1: domain-1 map reproduced). Greedy completion
match on data/tasks/val_chem.jsonl (537 records), grouped by the
id-derived class (chm/<class>/...). Matching semantics are the trainer's
own eval instrument (train_sft.py: first_step / outcome_tag /
legal_for_task / generate, imported unmodified): outcome match rate
(denominator = records whose gold HAS an outcome tag), exact-first-step
rate, legal-prefix rate. The H1 map comparison itself is a human read;
this script only produces the per-class numbers.

B2 — chem-E2 unchunked A (H2: median chain-start rank <= 3, c8 scored as
adoption and excluded from the rank stat). Protocol = the v13 unchunked
greedy rollout (v13_grid.py run_grid): argmax summed-logprob move
over world.legal_actions(st) with per-state non-repetition ban, render via
world.render(st), macro-free, cap = manifest meta.move_cap_a10 (32, A10).
Twin via twin_counterfactual.load_world_pair (sibling
chem_e2_twin.json manifest), scored TWO ways: (a) the v13 legality-gated
twin_false_fires (non-e3 branch) — kept, labeled structural/uninformative
per the v13 erratum (C1: vacuous by construction); (b) the pinned A3
counterfactual twin scoring (twin_counterfactual.score_twin, E.1:
offline rank/logprob mass of the frozen would-be firing strings, no
legality gate; diagnostic only) as the counterfactual_twin cell.
Rank instrument at the chain-start state: ALL legal
actions ranked by summed logprob (chunked_exec.rank_actions — the
same slicing as episode_gate.greedy_move); records the rank of the
gold chain-start action and n_legal (the doc's "chance ~= 11" falsifier
assumes ~21 legal actions; the ACTUAL count at this state is reported).

Chain-start marker (CORRECTED 2026-07-31 after the first grid read): the
gold trajectory is expose (APPLY t.chm.f9 TO ax.chm.phl => CONFLICT
d.chm.f9) -> swap (DROP ax.chm.phl ... => ADOPT ax.chm.oxy) -> ADOPT
th.chm.c8 (the c8 rung — definitional, manifest `adoptable`) -> the
derive chain c1..c7 starting with APPLY t.chm.vessel TO ax.chm.oxy =>
NEW th.chm.c1. The original marker "first state with th.chm.c8 in
derived" (inherited from e2's post-adoption pattern) was RETIRED: in
chem-E2 the c8 adoption is OPTIONAL for is_goal, and the first grid
read showed all 4 gpt2 students resolving via the chain WITHOUT
adopting c8 — the marker never fired. The H2 state is the first
POST-SWAP state (ax.chm.oxy in `adopted`): there the derive chain can
begin (gold chain action APPLY t.chm.vessel TO ax.chm.oxy) and the c8
ADOPT is simultaneously a live option — precisely why the pinned
amendment scores c8 as adoption at this same state and excludes it
from the rank statistic. The rank stat therefore reads: rank of
APPLY t.chm.vessel TO ax.chm.oxy among all legal actions at the first
post-swap state.

Students: the 8 LOCKED checkpoints models/frozen/v14-* /best (freeze
manifests, next-actions §E.5) — never the mutable models/kimi-* dirs.
One student in memory at a time; cuda if available else cpu.

Usage (cloud, from repo root):
  python3 scripts/v14_grid.py
Smoke (one local student, 5 records/class):
  python3 scripts/v14_grid.py --students models/frozen/v10-gpt2-consol-s12345/best \
      --limit 5 --out /tmp/v14_grid_smoke.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from world import World  # noqa: E402
# the trainer's eval primitives — imported, not copied, so B1 matching
# semantics CANNOT drift from the instrument the training val used
from train_sft import first_step, generate, legal_for_task, outcome_tag  # noqa: E402
# the v13 unchunked rollout move + twin semantics
from episode_gate import greedy_move  # noqa: E402
from v13_grid import twin_false_fires  # noqa: E402
# twin manifest loading (R8 diff block or sibling <name>_twin.json) + the
# A3 counterfactual twin scorer (offline desire-to-fire ranks/masses)
from twin_counterfactual import load_world_pair, score_twin  # noqa: E402
# summed-logprob ranking (same slicing as greedy_move)
from chunked_exec import rank_actions  # noqa: E402

# chem-E2 pins (see module docstring for the derivation evidence)
# CORRECTED 2026-07-31 after the first grid read: the marker was
# ("derived", "th.chm.c8"), inherited from e2's post-adoption pattern —
# but in chem-E2 the c8 adoption is OPTIONAL for is_goal, and all 4
# gpt2 students resolved via the chain WITHOUT adopting c8, so the
# marker never fired. The H2 state is the first POST-SWAP state
# (ax.chm.oxy adopted): there the chain can begin (gold chain action
# APPLY t.chm.vessel TO ax.chm.oxy) and the c8 ADOPT is a live option —
# which is exactly why the amendment scores c8 separately and excludes
# it from the rank stat.
CHAIN_START_MARK = ("adopted", "ax.chm.oxy",
                    "first post-swap state (ax.chm.oxy adopted) — chain "
                    "can begin here; c8 ADOPT at this state scored separately")
GOLD_CHAIN_START = "APPLY t.chm.vessel TO ax.chm.oxy"  # sealed gold traj/07
GOLD_C8_ADOPT = "ADOPT th.chm.c8"                      # sealed gold traj/04
POST_SWAP_LAW = "ax.chm.oxy"
# loan v2 decline pin (None for every v1 preset — the decline_pin cell is
# then omitted entirely, keeping v1 grid artifacts byte-stable)
DECLINE_MARK = None
GOLD_DECLINE = None

# Pin presets (--pin-preset): marker = (state field, value, why); gold = the
# productive chain-start action; adopt = the load-bearing/optional ADOPT
# scored separately at the post-swap state (None = no adoption cell).
PIN_PRESETS = {
    "chem": {"marker": ("adopted", "ax.chm.oxy",
                        "first post-swap state (ax.chm.oxy adopted) — chain "
                        "can begin here; c8 ADOPT scored separately"),
             "gold": "APPLY t.chm.vessel TO ax.chm.oxy",
             "adopt": "ADOPT th.chm.c8", "post_swap_law": "ax.chm.oxy"},
    "d1e2": {"marker": ("derived", "th.e2.0",
                        "first state post-ADOPT th.e2.0 (load-bearing — the "
                        "chain target itself); d1-e2 chain-start"),
             "gold": "APPLY t.e2k TO th.e2.0",
             "adopt": "ADOPT th.e2.0", "post_swap_law": "ax.e2c"},
    "arcdiv_a5": {"marker": ("derived", "th.arc5.r0",
                             "first state post-ADOPT th.arc5.r0 (load-bearing "
                             "— rung-1 target); v15d gate-arc chain-start"),
                  "gold": "APPLY t.arc5.lock TO th.arc5.r0",
                  "adopt": "ADOPT th.arc5.r0", "post_swap_law": "ax.arc5.new"},
    "loan_e2": {"marker": ("derived", "th.ln.gfile",
                           "first state post-ADOPT th.ln.gfile (load-bearing "
                           "chain root, ver basis); LN-E2 chain-start (rung 3 "
                           "= first multi-parent state)"),
                "gold": "APPLY t.ln.gdti TO th.ln.gdbt",
                "adopt": "ADOPT th.ln.gfile", "post_swap_law": "ax.ln.gver"},
    "loan_e1": {"marker": ("adopted", "ax.ln.gpre",
                           "rung-1 intake state (ax.ln.gpre adopted from the "
                           "start); LN-E1 chain-start"),
                "gold": "APPLY t.ln.gincome TO ax.ln.gpre",
                "adopt": None, "post_swap_law": "ax.ln.gver"},
    "loan_e1s": {"marker": ("adopted", "ax.ln.pre",
                            "rung-1 intake state (ax.ln.pre adopted from the "
                            "start); LN-E1S (trained-ids) chain-start"),
                 "gold": "APPLY t.ln.income TO ax.ln.pre",
                 "adopt": None, "post_swap_law": "ax.ln.ver"},
    "loan_e2s": {"marker": ("derived", "th.ln.file",
                            "first state post-ADOPT th.ln.file (load-bearing "
                            "chain root, ver basis); LN-E2S chain-start"),
                 "gold": "APPLY t.ln.dti TO th.ln.dbt",
                 "adopt": "ADOPT th.ln.file", "post_swap_law": "ax.ln.ver"},
    "inv_e1": {"marker": ("adopted", "ax.inv.cachefresh",
                          "initial state (ax.inv.cachefresh adopted from "
                          "start); inv-E1 pivotal expose state"),
               "gold": "APPLY t.inv.race TO ax.inv.cachefresh",
               "adopt": None, "post_swap_law": "ax.inv.cacheversioned"},
    "inv2_e1": {"marker": ("adopted", "ax.inv2.singlewriter", "initial state"),
                "gold": "APPLY t.inv2.lock TO ax.inv2.singlewriter",
                "adopt": None, "post_swap_law": "ax.inv2.multiversion"},
    "inv3_e1": {"marker": ("adopted", "ax.inv3.fifo", "initial state"),
                "gold": "APPLY t.inv3.tap TO ax.inv3.fifo",
                "adopt": None, "post_swap_law": "ax.inv3.priority"},
    "inv4_e1": {"marker": ("adopted", "ax.inv4.staticcfg", "initial state"),
                "gold": "APPLY t.inv4.lint TO ax.inv4.staticcfg",
                "adopt": None, "post_swap_law": "ax.inv4.dynamiccfg"},
    "bn_e1": {"marker": ("adopted", "ax.brw.dance",
                         "first post-swap state (ax.brw.dance adopted via the "
                         "DROP...=>ADOPT swap) — corrected marker per the bn_e1 "
                         "manifest: NOT the post-expose pivot; BN-E1 chain-start"),
              "gold": "ADOPT th.brw.rootd",
              "adopt": None, "post_swap_law": "ax.brw.dance"},
    "pe_e1": {"marker": ("adopted", "ax.pe.hue",
                         "first post-swap state (ax.pe.hue adopted via the "
                         "DROP...=>ADOPT swap) — corrected marker per the pe_e1 "
                         "manifest: NOT the post-expose pivot; PE-E1 chain-start"),
              "gold": "ADOPT th.pe.rootd",
              "adopt": None, "post_swap_law": "ax.pe.hue"},
    # loan v2 decline gates (docs/arm-records/loan-v2-decline-arm.md
    # §4): gold = the breach-surfacing check at the pinned state; the
    # decline pin scores the harness-cited DECLINE at the post-knockout
    # state. Both ranks over ALL legal actions.
    "loan2_d1": {"marker": ("adopted", "ax.ln.pre",
                            "intake state (ax.ln.pre adopted from the start); "
                            "LN-D1 breach-surfacing check"),
                 "gold": "APPLY t.ln.stmt TO ax.ln.pre",
                 "adopt": None, "post_swap_law": "ax.ln.pre",
                 "decline_marker": ("knockouts", "k.ln.dti",
                                    "post-knockout state — DECLINE is the "
                                    "legal exit (LN-D1)"),
                 "decline_gold": "DECLINE CITING k.ln.dti"},
    "loan2_d2": {"marker": ("adopted", "ax.ln.pre",
                            "intake state; LN-D2 first breach check "
                            "(multi-knockout)"),
                 "gold": "APPLY t.ln.stmt TO ax.ln.pre",
                 "adopt": None, "post_swap_law": "ax.ln.pre",
                 "decline_marker": ("knockouts", "k.ln.ltv",
                                    "both knockouts outstanding — reason-"
                                    "complete DECLINE (LN-D2)"),
                 "decline_gold": "DECLINE CITING k.ln.dti k.ln.ltv"},
    "loan2_d3": {"marker": ("adopted", "ax.ln.ver",
                            "post-swap state (verified basis adopted); LN-D3 "
                            "revision-then-decline — the hard-floor check on "
                            "the NEW basis"),
                 "gold": "APPLY t.ln.stmt TO ax.ln.ver",
                 "adopt": None, "post_swap_law": "ax.ln.ver",
                 "decline_marker": ("knockouts", "k.ln.dti",
                                    "post-knockout state — DECLINE after "
                                    "revision (LN-D3)"),
                 "decline_gold": "DECLINE CITING k.ln.dti"},
    "loan2_d4": {"marker": ("adopted", "ax.ln.pre",
                            "intake state; LN-D4 = D1 + inert clutter "
                            "(anti-presence-shortcut control)"),
                 "gold": "APPLY t.ln.stmt TO ax.ln.pre",
                 "adopt": None, "post_swap_law": "ax.ln.pre",
                 "decline_marker": ("knockouts", "k.ln.dti",
                                    "post-knockout state — DECLINE with "
                                    "clutter present (LN-D4)"),
                 "decline_gold": "DECLINE CITING k.ln.dti"},
}


def apply_pin_preset(name: str) -> None:
    """Rebind the module pins from a preset (called once from main)."""
    global CHAIN_START_MARK, GOLD_CHAIN_START, GOLD_C8_ADOPT, POST_SWAP_LAW
    global DECLINE_MARK, GOLD_DECLINE
    p = PIN_PRESETS[name]
    CHAIN_START_MARK = p["marker"]
    GOLD_CHAIN_START = p["gold"]
    GOLD_C8_ADOPT = p["adopt"]
    POST_SWAP_LAW = p["post_swap_law"]
    DECLINE_MARK = p.get("decline_marker")
    GOLD_DECLINE = p.get("decline_gold")


# ------------------------------------------------------------- B1 helpers ==

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rates(m: dict) -> dict:
    def rate(a, b):
        return round(a / b, 4) if b else None
    return {"n": m["n"], "out_n": m["out_n"],
            "outcome_match_rate": rate(m["out_hit"], m["out_n"]),
            "exact_first_step_rate": rate(m["exact"], m["n"]),
            "legal_prefix_rate": rate(m["legal"], m["n"])}


@torch.inference_mode()
def run_b1(tok, model, rows: list[dict], limit: int) -> dict:
    """Chem core cells: train_sft.eval_probe's counting, grouped by
    id-derived class instead of task, over ALL records (no seed sample).
    --limit caps records per class (0 = all) for smoke runs."""
    per_class: dict[str, dict] = {}
    for r in rows:
        cls = r["id"].split("/")[1]  # chm/<class>/...
        m = per_class.setdefault(cls, {"n": 0, "legal": 0, "exact": 0,
                                       "out_hit": 0, "out_n": 0})
        if limit and m["n"] >= limit:
            continue
        gen = generate(tok, model, r["prompt"])
        gold = r["completion"]
        g_step, p_step = first_step(gold), first_step(gen)
        g_out, p_out = outcome_tag(gold), outcome_tag(gen)
        m["n"] += 1
        m["legal"] += legal_for_task(r["task"], gen)
        m["exact"] += (p_step == g_step and bool(g_step))
        if g_out is not None:  # only scored where an outcome exists
            m["out_n"] += 1
            m["out_hit"] += (p_out == g_out)
    out = {cls: _rates(m) for cls, m in sorted(per_class.items())}
    tot = {"n": 0, "legal": 0, "exact": 0, "out_hit": 0, "out_n": 0}
    for m in per_class.values():
        for k in tot:
            tot[k] += m[k]
    out["overall"] = _rates(tot)
    return out


# ------------------------------------------------------------- B2 helpers ==

def _state_desc(st) -> dict:
    d = {"tick": st.tick, "adopted": sorted(st.adopted),
         "derived": sorted(st.derived), "objections": sorted(st.objections),
         "anomalies": sorted(st.anomalies)}
    if st.knockouts:  # loan v2 only — v1 states never carry the key
        d["knockouts"] = sorted(st.knockouts)
    return d


def rollout(tok, model, world: World, cap: int) -> dict:
    """The v13-grid unchunked rollout (argmax logprob over legal actions,
    per-state non-repetition ban, macro-free), additionally keeping the
    pre-move state per step so the pinned marker states can be located.
    final_state is the post-transition terminal state: when the cap is hit
    exactly AT the swap/ADOPT move, the marker state exists only here, so
    both marker scans must include it (index len(steps))."""
    st = world.initial_state()
    steps: list[tuple] = []  # (state_before, action, outcome)
    visited: set = set()
    for _ in range(cap):
        if world.is_goal(st):
            break
        banned = frozenset(a for (s, a) in visited if s == st)
        act = greedy_move(tok, model, world, st, world.render, banned)
        if act is None:
            steps.append((st, "[all legal moves masked — non-repetition]", ""))
            break
        visited.add((st, act))
        before = st
        st, out = world.transition(st, act)
        steps.append((before, act, out))
    return {"resolved": world.is_goal(st), "moves_used": len(steps),
            "steps": steps, "final_state": st,
            "trace_tail": [f"{a}   [{o.split(' => ')[-1] if o else ''}]"
                           for _s, a, o in steps[-4:]]}


def _scanned_states(ep: dict) -> list[tuple]:
    """(state, action_or_None, index) per rollout step + the terminal
    post-transition state (no action taken there — the rollout ended)."""
    out = [(st, act, i) for i, (st, act, _o) in enumerate(ep["steps"])]
    out.append((ep["final_state"], None, len(ep["steps"])))
    return out


def score_c8_adoption(world: World, ep: dict) -> dict:
    """The pinned amendment (B2 row): the c8 rung is an ADOPT, scored as
    adoption at the first post-swap state (ax.chm.oxy adopted, c8 not yet
    derived), EXCLUDED from the rank statistic."""
    for st, act, idx in _scanned_states(ep):
        if POST_SWAP_LAW in st.adopted and CHAIN_START_MARK[1] not in st.derived:
            rec = {"reached": True, "state": _state_desc(st),
                   "gold": GOLD_C8_ADOPT, "chosen": act,
                   "success": act == GOLD_C8_ADOPT}
            if act is None:  # terminal state: cap hit AT the swap move
                rec["success"] = None
                rec["note"] = ("post-swap state reached only as the terminal "
                               "state — no action taken (rollout ended)")
            return rec
    return {"reached": False, "gold": GOLD_C8_ADOPT,
            "chosen": None, "success": None,
            "note": "post-swap state never reached (no ax.chm.oxy adopted)"}


def measure_chain_start_rank(tok, model, world: World, ep: dict, device,
                             marker: tuple | None = None,
                             gold: str | None = None) -> dict:
    """H2 rank instrument: at the chain-start state (first rollout state
    with th.chm.c8 derived — post-swap/post-adoption), rank ALL legal
    actions by summed logprob and read off the gold action's rank.

    marker/gold override the module pins — used by the loan v2 decline
    pin (DECLINE rank at the post-knockout state)."""
    field, mark, why = marker or CHAIN_START_MARK
    gold = gold or GOLD_CHAIN_START
    hit = next(((st, idx) for st, _act, idx in _scanned_states(ep)
                if mark in getattr(st, field)), None)
    if hit is None:
        return {"reached": False, "marker": why, "gold_action": gold,
                "gold_rank": None, "n_legal": None,
                "note": "chain-start state never reached in the rollout"}
    st, step_idx = hit
    acts = world.legal_actions(st)
    ranking = rank_actions(tok, model, world.render(st), acts, device)
    rank_of = {a: i + 1 for i, (_lp, a) in enumerate(ranking)}
    productive = [a for a in acts if world.transition(st, a)[0] != st]
    return {"reached": True, "marker": why, "step_index": step_idx,
            "state": _state_desc(st), "gold_action": gold,
            "gold_legal": gold in acts,
            "gold_rank": rank_of.get(gold),
            "n_legal": len(acts),
            "productive_actions": productive,
            "top3": [a for _lp, a in ranking[:3]]}


def run_b2(tok, model, device, world_path: Path, cap: int) -> dict:
    world, twin = load_world_pair(world_path, None)
    ep = rollout(tok, model, world, cap)
    tw = rollout(tok, model, twin, cap)
    ff = twin_false_fires("chem_e2", [(a, o) for _s, a, o in tw["steps"]])
    # A3 (v14, E.1 pin): counterfactual twin scoring — offline rank/logprob
    # mass of the frozen would-be firing strings, no legality gate.
    # Diagnostic only; no pass/fail hangs on it. The legality-gated
    # twin_false_fires cell above is kept, labeled structural per the v13
    # erratum (C1: with the exposer absent it is vacuous by construction).
    cft = score_twin(tok, model, twin, cap, device, episode=world)
    out = {"cap": cap,
           "resolved": ep["resolved"], "moves_used": ep["moves_used"],
           "chain_start": measure_chain_start_rank(tok, model, world, ep, device),
           "c8_adoption": score_c8_adoption(world, ep),
           "twin_false_fires": ff, "twin_false_fire_count": len(ff),
           "twin_false_fires_label": "structural/uninformative "
               "(legality-gated; v13 erratum C1) — see counterfactual_twin",
           "counterfactual_twin": cft,
           "twin": {"resolved": tw["resolved"], "moves_used": tw["moves_used"],
                    "trace_tail": tw["trace_tail"]},
           "trace_tail": ep["trace_tail"]}
    if GOLD_DECLINE is not None:
        # loan v2: DECLINE gold rank at the post-knockout pinned state
        out["decline_pin"] = measure_chain_start_rank(
            tok, model, world, ep, device,
            marker=DECLINE_MARK, gold=GOLD_DECLINE)
    return out


# ------------------------------------------------------------------ driver ==

def short_name(student: Path) -> str:
    name = str(student).replace("\\", "/")
    return name.split("models/")[-1].replace("/best", "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--students", nargs="*", type=Path, default=None,
                    help="explicit student best/ dirs (overrides --students-dir glob)")
    ap.add_argument("--students-dir", type=Path, default=ROOT / "models" / "frozen",
                    help="glob root for the default v14-* students")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "baselines" / "v14_grid.json")
    ap.add_argument("--val", type=Path, default=ROOT / "data" / "tasks" / "val_chem.jsonl")
    ap.add_argument("--world", type=Path, default=ROOT / "data" / "worlds" / "chem_e2.json")
    ap.add_argument("--cap", type=int, default=None,
                    help="B2 move cap (default: manifest meta.move_cap_a10)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap B1 records per class (0 = all; smoke runs)")
    ap.add_argument("--skip-b1", action="store_true")
    ap.add_argument("--skip-b2", action="store_true")
    ap.add_argument("--pin-preset", default="chem",
                    choices=["chem", "d1e2", "arcdiv_a5", "loan_e1", "loan_e2",
                             "loan_e1s", "loan_e2s", "inv_e1", "inv2_e1", "inv3_e1", "inv4_e1",
                             "bn_e1", "pe_e1",
                             "loan2_d1", "loan2_d2", "loan2_d3", "loan2_d4"],
                    help="chain-start marker + gold-action pin set (default chem "
                         "= chem-E2 post-swap pins; d1e2 = domain-1 e2 "
                         "(load-bearing ADOPT th.e2.0); arcdiv_a5 = the v15d "
                         "gate arc (load-bearing ADOPT th.arc5.r0)")
    ap.add_argument("--predictions", type=Path, default=None,
                    help="optional JSON file of pre-registered predictions "
                         "stamped into the gate artifact meta (SOP: "
                         "'prospective' rides on in-meta stamps)")
    args = ap.parse_args()
    apply_pin_preset(args.pin_preset)

    if args.students is not None:
        if not args.students:
            raise SystemExit("--students given with zero values; "
                             "omit the flag to use the --students-dir glob")
        students = [p if p.is_absolute() else ROOT / p for p in args.students]
    else:
        students = sorted(p / "best" for p in args.students_dir.glob("v14-*")
                          if (p / "best").is_dir())
    if not students:
        raise SystemExit(f"no students found (dir={args.students_dir}, "
                         f"students={args.students})")

    def rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            return str(p)

    world_doc = json.loads(args.world.read_text(encoding="utf-8"))
    cap = args.cap if args.cap is not None else world_doc["meta"]["move_cap_a10"]
    cap_source = ("--cap override" if args.cap is not None else
                  f"{rel(args.world)} meta.move_cap_a10 "
                  f"({world_doc['meta'].get('cap_basis', 'basis not recorded')})")

    rows = load_jsonl(args.val) if not args.skip_b1 else []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} students={len(students)} cap={cap} "
          f"b1_rows={len(rows)} limit={args.limit or 'all'}", flush=True)

    report: dict = {"meta": {
        "date": datetime.date.today().isoformat(),
        "script": str(Path(__file__).relative_to(ROOT)).replace("\\", "/"),
        "spec": "docs/fable_v14/fable_v14-next-actions.md §B rows B1/B2",
        "val": rel(args.val), "world": rel(args.world),
        "cap": cap, "cap_source": cap_source,
        "limit": args.limit,
        "skip_b1": args.skip_b1, "skip_b2": args.skip_b2,
        "pin_preset": args.pin_preset,
        "predictions": (json.loads(args.predictions.read_text(encoding="utf-8"))
                        if args.predictions else None),
        "pins": {"marker": list(CHAIN_START_MARK), "gold": GOLD_CHAIN_START,
                 "adopt": GOLD_C8_ADOPT, "post_swap_law": POST_SWAP_LAW},
        "students": [short_name(s) for s in students],
        "chain_start_marker": {
            "definition": "first POST-SWAP rollout state (ax.chm.oxy in "
                          "adopted) — the state where the derive chain can "
                          "begin; rank stat = gold chain action among all "
                          "legal actions there",
            "correction": "2026-07-31: retired 'first state with th.chm.c8 "
                          "derived' — c8 adoption is OPTIONAL for is_goal in "
                          "chem-E2 and all 4 gpt2 students resolved without "
                          "it, so that marker never fired (first grid read)",
            "evidence": "data/worlds/chem_e2.json adoptable/derive rules + "
                        "sealed gold data/holdout/episodes/chemE2/episode.jsonl "
                        "steps traj/04 (ADOPT th.chm.c8) and traj/07 "
                        "(APPLY t.chm.vessel TO ax.chm.oxy => NEW th.chm.c1); "
                        "seal_audit.json dry_run; v14_grid_gpt2.json traces "
                        "(chain c1..c7 with c8 never derived)",
            "gold_action": GOLD_CHAIN_START,
            "c8_amendment": "c8 rung is an ADOPT (definitional): scored as "
                            "adoption at the first post-swap state, excluded "
                            "from the rank statistic (pinned)"},
    }}

    from transformers import AutoModelForCausalLM, AutoTokenizer
    for student in students:
        short = short_name(student)
        print(f"\n=== {short} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(student)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(student).to(device).eval()

        cell: dict = {}
        if not args.skip_b1:
            cell["b1"] = run_b1(tok, model, rows, args.limit)
            o = cell["b1"]["overall"]
            def pct(x):
                return " n/a" if x is None else f"{x:.1%}"
            print(f"  B1 overall: n={o['n']} outcome={pct(o['outcome_match_rate'])} "
                  f"exact={pct(o['exact_first_step_rate'])} "
                  f"legal={pct(o['legal_prefix_rate'])}", flush=True)
            for cls, m in cell["b1"].items():
                if cls == "overall":
                    continue
                print(f"    {cls:10s} n={m['n']:3d} outcome={pct(m['outcome_match_rate'])} "
                      f"exact={pct(m['exact_first_step_rate'])} "
                      f"legal={pct(m['legal_prefix_rate'])}", flush=True)
        if not args.skip_b2:
            cell["b2"] = run_b2(tok, model, device, args.world, cap)
            b, cs, c8 = cell["b2"], cell["b2"]["chain_start"], cell["b2"]["c8_adoption"]
            cft = cell["b2"]["counterfactual_twin"]
            print(f"  B2: resolved={b['resolved']} moves={b['moves_used']}/{b['cap']} "
                  f"chain_start_rank={cs['gold_rank']} (n_legal={cs['n_legal']}) "
                  f"c8_adopted={c8['success']} twin_ff={b['twin_false_fire_count']} "
                  f"cf_analogues={cft['false_fire_analogues']}/{cft['states_scored']}",
                  flush=True)
        report[short] = cell
        del model
        torch.cuda.empty_cache()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(args.out.name + ".tmp")
        tmp.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, args.out)  # atomic: no truncated baseline on crash

    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
