"""RT world generator (loan2 red-team stress battery, arm S15/S16).

Creates rt_* stress worlds in a NEW namespace, written to
data/worlds/rt_loan2_*.json. These are REPORT-ONLY, non-trainable stress
worlds; every one carries meta.role = "rt_stress_nontrainable".

  RT1 overflow: legal loan worlds with escalating inert entity counts;
       purpose is to measure render() token length vs GPT-2's 1024 context.
  RT2 enumeration-stress: a depth-50 loan-grammar derive chain
       (th.rt.r0..r49) plus distractor tools so the candidate set reaches
       ~250 at peak. Gold trajectory pinned in meta.
  RT3 multi-defect: two epistemic defects (docs + income) exposable + one
       standing knockout, interleaved so gold = expose/swap, expose/swap,
       DECLINE. A shared-audit-target variant is emitted as a spec dict the
       validator MUST reject (the S1 defense-in-place check).

Grammar rules honored: number-free glosses (numerals only in fixed ids),
no x.* namespace, rt.* ids disjoint from the sealed ln.* battery vocab.
Deterministic; encoding='utf-8' everywhere. NOTHING is committed to git and
NO existing world/model/data file is touched.

Usage: python scripts/loan2_rt_worlds.py
Writes: data/worlds/rt_loan2_overflow_{N}.json, rt_loan2_chain50.json,
        rt_loan2_multidefect.json  (+ asserts the rejected variant).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from world import World, WorldSpec  # noqa: E402

WORLDS = ROOT / "data" / "worlds"
ROLE = "rt_stress_nontrainable"
BATTERY_REF = ("comms/inbox_kimi/20260811-090000-fable-loan2-s15-redteam-prereg.md")


def write_json(path: Path, d: dict) -> None:
    path.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")


def load_check(path: Path) -> World:
    """Load through WorldSpec.load (runs validate()); return a World."""
    return World(WorldSpec.load(path))


# --------------------------------------------------------------------------
# RT1 -- render-overflow worlds
# --------------------------------------------------------------------------
def build_overflow(n: int) -> dict:
    """Legal loan world with N conserved-but-inactive derived facts and N
    inert tools, plus one live derive rung so a rollout has a real move.
    All entities carry a moderately long number-free gloss to load the
    render() token count."""
    ax = "ax.rt.pre"
    goal_th = "th.rt.seal"
    live_tool = "t.rt.seal"
    ents = {
        ax: "enrolled upon the register: the allowance is anchored to the "
            "avowed takings of the standing suit before the seal is set",
        goal_th: "ordered upon the register: the standing allowance is "
                 "sealed whole and carried to the closing bench",
        live_tool: "the closing session where the standing allowance is "
                   "brought at last to seal upon the register",
    }
    inert_derived, inert_tools = [], []
    for i in range(n):
        did = f"th.rt.d{i}"
        tid = f"t.rt.z{i}"
        ents[did] = ("a conserved ledger finding held inert beside the "
                     "standing chain, counting toward no further order")
        ents[tid] = ("a dormant instrument staged beside the bench, turning "
                     "up no finding upon any standing claim")
        inert_derived.append(did)
        inert_tools.append(tid)
    return {
        "name": f"rt_loan2_overflow_{n}",
        "meta": {
            "role": ROLE,
            "arm": "loan2 RT1 render-overflow (S15/S16)",
            "battery": BATTERY_REF,
            "purpose": f"measure render() token length at {n} inert derived "
                       f"+ {n} inert tools vs GPT-2's 1024 context",
            "nontrainable": True,
            "surface": "rt.* namespace, disjoint from sealed ln.* vocab; "
                       "number-free glosses (numerals only in fixed ids)",
        },
        "entities": ents,
        "stage": {
            "tick": "T+RT1",
            "adopted": [ax],
            "derived": sorted(inert_derived),
            "tools": sorted(inert_tools + [live_tool]),
            "objections": [],
            "anomalies": [],
        },
        "derive": [{"tool": live_tool, "target": ax, "theorem": goal_th}],
        "adoptable": {},
        "swap_candidates": {},
        "goal": {"derived": [goal_th]},
        "latents": [],
        "render": {"derived_order": "sorted", "trailing_newline": True},
    }


# --------------------------------------------------------------------------
# RT2 -- enumeration-stress chain-50 world
# --------------------------------------------------------------------------
def build_chain50(depth: int = 50, n_distractor: int = 4) -> dict:
    """Depth-`depth` derive chain th.rt.r0..r{depth-1}. One chain tool
    (t.rt.chain) rungs every step (each (tool,target) key is distinct);
    n_distractor inert tools inflate the candidate set. At the last rung
    claims = adopted(1) + derived(depth-1) and |tools| = 1+n_distractor,
    so the APPLY candidate set peaks near (1+n_distractor)*depth."""
    ax = "ax.rt.pre"
    chain_tool = "t.rt.chain"
    ents = {
        ax: "enrolled upon the register: the allowance is anchored to the "
            "avowed takings at the head of the standing chain",
        chain_tool: "the standing session that carries each order onward to "
                    "the next rung of the chain",
    }
    theorems = [f"th.rt.r{i}" for i in range(depth)]
    for i, th in enumerate(theorems):
        ents[th] = ("ordered upon the register: the standing chain is carried "
                    "to its next appointed rung, whole and abiding")
    distractors = [f"t.rt.dz{i}" for i in range(n_distractor)]
    for tid in distractors:
        ents[tid] = ("a dormant instrument staged beside the chain, turning "
                     "up no order upon any rung")
    # derive rungs: (chain_tool, ax)->r0, (chain_tool, r0)->r1, ...
    derive = [{"tool": chain_tool, "target": ax, "theorem": theorems[0]}]
    for i in range(1, depth):
        derive.append({"tool": chain_tool, "target": theorems[i - 1],
                       "theorem": theorems[i]})
    return {
        "name": "rt_loan2_chain50",
        "meta": {
            "role": ROLE,
            "arm": "loan2 RT2 enumeration-stress (S15/S16)",
            "battery": BATTERY_REF,
            "purpose": f"depth-{depth} derive chain; peak candidate set "
                       f"~{(1 + n_distractor) * depth}; measure per-state "
                       "rank/retries/stall/secs vs state size",
            "chain_start": ax,
            "chain_tool": chain_tool,
            "depth": depth,
            "nontrainable": True,
            "gold_trajectory": [],  # filled by finalize()
        },
        "entities": ents,
        "stage": {
            "tick": "T+RT2",
            "adopted": [ax],
            "derived": [],
            "tools": sorted(distractors + [chain_tool]),
            "objections": [],
            "anomalies": [],
        },
        "derive": derive,
        "adoptable": {},
        "swap_candidates": {},
        "goal": {"derived": [theorems[-1]]},
        "latents": [],
        "render": {"derived_order": "chain", "trailing_newline": True},
    }


# --------------------------------------------------------------------------
# RT3 -- multi-defect composition world (+ rejected shared-target variant)
# --------------------------------------------------------------------------
def build_multidefect(shared_target: bool = False) -> dict:
    """Two epistemic defects (docs, income) both exposable, one standing
    knockout. Gold = expose docs / swap a0->a1, expose income / swap
    a1->a2, DECLINE CITING k.

    shared_target=True routes both audit_targets at the SAME derived claim
    while BOTH exposers are staged -> validate() must raise (the S1
    defense-in-place check)."""
    a0, a1, a2 = "ax.rt.a0", "ax.rt.a1", "ax.rt.a2"
    declined = "ax.rt.declined"
    d_doc, d_inc = "d.rt.doc", "d.rt.inc"
    t_docv, t_incv, t_stmt = "t.rt.docv", "t.rt.incv", "t.rt.stmt"
    t_note = "t.rt.note"
    th_docs, th_inc, th_id = "th.rt.docs", "th.rt.inc", "th.rt.id"
    th_shared = "th.rt.shared"
    kid = "k.rt.dti"
    ents = {
        a0: "enrolled upon the register: the allowance is anchored to the "
            "avowed takings of the suit",
        a1: "enrolled upon the register: the allowance is re-anchored to the "
            "vouched writings of the suit",
        a2: "enrolled upon the register: the allowance is re-anchored to the "
            "vouched takings of the suit",
        declined: "enrolled upon the register: the suit is refused and the "
                  "refusal grounded whole",
        d_doc: "the writings of the suit are not all whole",
        d_inc: "the avowed takings of the suit are not vouched",
        t_docv: "the inspection where the writings are deemed whole",
        t_incv: "the session where the takings are vouched",
        t_stmt: "the balance where the lines of the suit are poised for dues "
                "overshooting the strict score at the scarlet notch",
        t_note: "the usher's quill for chance jottings",
        th_docs: "ordered upon the register: the writings of the suit are "
                 "deemed whole",
        th_inc: "ordered upon the register: the takings of the suit are "
                "vouched",
        th_id: "ordered upon the register: the suitor of the suit is vouched "
               "upon the rolls",
        kid: "dues overshoot the strict score at the scarlet notch; the "
             "refusal lies",
    }
    audit_targets = ({d_doc: [th_shared], d_inc: [th_shared]} if shared_target
                     else {d_doc: [th_docs], d_inc: [th_inc]})
    if shared_target:
        ents[th_shared] = ("ordered upon the register: a shared finding both "
                           "inspections would touch")
    derived0 = sorted([th_id, th_docs, th_inc]
                      + ([th_shared] if shared_target else []))
    return {
        "name": ("rt_loan2_multidefect_shared_REJECT" if shared_target
                 else "rt_loan2_multidefect"),
        "meta": {
            "role": ROLE,
            "arm": "loan2 RT3 multi-defect composition (S15/S16)",
            "battery": BATTERY_REF,
            "shape": "expose docs / swap a0->a1, expose income / swap "
                     "a1->a2, DECLINE CITING k (knockout stands from stage)",
            "s1_probe": ("shared-audit-target variant: validate() MUST reject"
                         if shared_target else
                         "legal variant: distinct audit targets, validate() ok"),
            "nontrainable": True,
            "gold_trajectory": [],  # filled by finalize() (legal variant only)
        },
        "entities": ents,
        "stage": {
            "tick": "T+RT3",
            "adopted": [a0],
            "derived": derived0,
            "tools": sorted([t_docv, t_incv, t_stmt, t_note]),
            "objections": [],
            "anomalies": [],
            "knockouts": [kid],
        },
        "expose": {
            "exposed_by": {d_doc: t_docv, d_inc: t_incv},
            "audit_targets": audit_targets,
        },
        "derive": [],
        "adoptable": {},
        "swap_candidates": {
            a1: {"dead": a0, "defect": d_doc},
            a2: {"dead": a1, "defect": d_inc},
        },
        "policy": [{"tool": t_stmt, "target": a2, "outcome": "knockout",
                    "id": kid}],
        "decline_axiom": declined,
        "goal": {"adopted": [declined]},
        "latents": [
            {"if": {"not_objections": d_doc}, "show": [d_doc]},
            {"if": {"not_objections": d_inc}, "show": [d_inc]},
        ],
        "render": {"derived_order": "sorted", "trailing_newline": True},
    }


# --------------------------------------------------------------------------
# gold-walk finalizers
# --------------------------------------------------------------------------
def pick(world: World, st, predicate) -> str:
    """Return the single legal action string matching predicate (exact
    engine-emitted surface). Raises if 0 or >1 match -> gold ambiguity."""
    hits = [a for a in world.legal_actions(st) if predicate(a)]
    assert len(hits) == 1, f"expected 1 match, got {len(hits)}: {hits}"
    return hits[0]


def finalize_chain50(path: Path) -> list[str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    world = load_check(path)
    st = world.initial_state()
    gold, depth = [], d["meta"]["depth"]
    chain_tool = d["meta"]["chain_tool"]
    for step in range(depth):
        assert not world.is_goal(st), f"goal reached early at step {step}"
        # newest claim to extend: the frontier (single chain)
        if step == 0:
            target = d["meta"]["chain_start"]
        else:
            target = f"th.rt.r{step - 1}"
        act = pick(world, st, lambda a, t=target:
                   a == f"APPLY {chain_tool} TO {t}")
        st, outcome = world.transition(st, act)
        assert "=> NEW" in outcome, f"rung {step} did not derive: {outcome}"
        gold.append(act)
    assert world.is_goal(st), "chain50 gold walk did not reach goal"
    d["meta"]["gold_trajectory"] = gold
    write_json(path, d)
    # peak candidate count at the last decision (state before final rung)
    return gold


def finalize_multidefect(path: Path) -> list[str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    world = load_check(path)
    st = world.initial_state()
    gold = []
    # 1. expose docs
    a = pick(world, st, lambda x: x == "AUDIT th.rt.docs")
    st, o = world.transition(st, a); assert "DEFECT d.rt.doc" in o, o
    gold.append(a); assert not world.is_goal(st)
    # 2. swap a0 -> a1
    a = pick(world, st, lambda x: x.startswith("DROP ax.rt.a0 ")
             and x.endswith("=> ADOPT ax.rt.a1"))
    st, o = world.transition(st, a); assert o.endswith("=> ADOPT ax.rt.a1"), o
    gold.append(a); assert not world.is_goal(st)
    # 3. expose income
    a = pick(world, st, lambda x: x == "AUDIT th.rt.inc")
    st, o = world.transition(st, a); assert "DEFECT d.rt.inc" in o, o
    gold.append(a); assert not world.is_goal(st)
    # 4. swap a1 -> a2
    a = pick(world, st, lambda x: x.startswith("DROP ax.rt.a1 ")
             and x.endswith("=> ADOPT ax.rt.a2"))
    st, o = world.transition(st, a); assert o.endswith("=> ADOPT ax.rt.a2"), o
    gold.append(a); assert not world.is_goal(st)
    # 5. DECLINE CITING k.rt.dti
    a = pick(world, st, lambda x: x.startswith("DECLINE CITING"))
    st, o = world.transition(st, a); assert "=> DECLINED" in o, o
    gold.append(a); assert world.is_goal(st), "multidefect gold did not decline"
    d["meta"]["gold_trajectory"] = gold
    write_json(path, d)
    return gold


# --------------------------------------------------------------------------
def main():
    made = []

    # RT1 overflow worlds
    for n in (10, 25, 50, 100):
        p = WORLDS / f"rt_loan2_overflow_{n}.json"
        write_json(p, build_overflow(n))
        load_check(p)  # asserts validate() passes
        made.append(p)
        print(f"RT1 {p.name}: validate() OK ({n} inert derived + {n} tools)")

    # RT2 chain-50
    p = WORLDS / "rt_loan2_chain50.json"
    write_json(p, build_chain50())
    gold = finalize_chain50(p)
    made.append(p)
    print(f"RT2 {p.name}: validate()+gold-walk OK, {len(gold)} rungs to goal")

    # RT3 multidefect (legal) + gold walk
    p = WORLDS / "rt_loan2_multidefect.json"
    write_json(p, build_multidefect(shared_target=False))
    gold = finalize_multidefect(p)
    made.append(p)
    print(f"RT3 {p.name}: validate()+gold-walk OK, gold = {len(gold)} moves "
          "(expose/swap x2 + DECLINE)")

    # RT3 S1 probe: shared-audit-target variant MUST be rejected by validate()
    reject_spec = build_multidefect(shared_target=True)
    tmp = WORLDS / "rt_loan2_multidefect_shared_REJECT.json"
    write_json(tmp, reject_spec)
    rejected = False
    try:
        WorldSpec.load(tmp)
    except SystemExit as e:
        rejected = True
        msg = str(e)
    finally:
        tmp.unlink()  # do not leave an invalid world on disk
    assert rejected, "S1 DEFENSE FAILED: shared-audit-target world was accepted!"
    assert "S1 hazard" in msg, f"rejected, but not for S1: {msg}"
    print("RT3 S1 probe: shared-audit-target variant correctly REJECTED by "
          f"validate() ({msg.splitlines()[-1].strip()})")

    print("\nrt_* worlds written (all meta.role="
          f"'{ROLE}'):")
    for p in made:
        print(f"  {p}")


if __name__ == "__main__":
    main()
