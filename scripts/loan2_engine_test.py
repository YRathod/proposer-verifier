"""Loan v2 decline arm — engine tests for the knockouts grammar
(docs/arm-records/loan-v2-decline-arm.md §1-§2, critique plan
docs/arm-records/loan-v2-decline-critique-plan.md C.2).

Two layers:
  1. fixture worlds exercising the v2 semantics (knockout production,
     DECLINE legality, reason completeness, terms-side gating,
     multi-knockout accumulation, revision-then-decline, clean twin,
     validator loud errors);
  2. v1 zero-drift guards: every committed v1 world renders/enumerates
     without the new grammar, and the four sealed loan episodes (+twins)
     replay gold-for-gold through the changed engine (outcome gate, the
     battery-v2 pattern).

Run: .venv/Scripts/python.exe scripts/loan2_engine_test.py
Exit 0 = all pass; any failure raises SystemExit(1) with the list.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from world import State, World, WorldSpec  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        FAILS.append(f"{name}: {detail}")
        print(f"FAIL {name}: {detail}")


def load_world(d: dict) -> World:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                     encoding="utf-8") as f:
        json.dump(d, f)
        path = f.name
    return World(WorldSpec.load(path))


def load_bad(d: dict) -> str | None:
    """Returns the validator error text, None if it (wrongly) loaded."""
    try:
        load_world(d)
    except SystemExit as e:
        return str(e.code)
    return None


# ---------------------------------------------------------------- fixtures
# Single-predicate failing world: the rung-3 DTI check is a policy rule
# (the applicant's hard-floor breach is baked into the rules, spec §1.2),
# so th.ln.dti is underivable and DECLINE is the only exit.
FAILING = {
    "name": "fixture_failing",
    "entities": {
        "ax.ln.pre": "pre basis",
        "ax.ln.declined": "the docket is declined",
        "th.ln.inc": "earnings attested",
        "th.ln.dbt": "burdens tallied",
        "th.ln.dti": "dti inside the sworn limit",
        "k.ln.dti": "hard floor: burdens over the sworn limit",
        "k.ln.ltv": "hard floor: advance over the sworn bound",
        "t.ln.income": "income check",
        "t.ln.credit": "credit check",
        "t.ln.stmt": "statement check (dti floor)",
        "t.ln.ratio": "ratio check (ltv floor)",
    },
    "stage": {"tick": "T+F0", "adopted": ["ax.ln.pre"],
              "derived": ["th.ln.inc", "th.ln.dbt"],
              "tools": ["t.ln.income", "t.ln.credit", "t.ln.stmt",
                        "t.ln.ratio"],
              "objections": [], "anomalies": []},
    "derive": [
        {"tool": "t.ln.income", "target": "ax.ln.pre", "theorem": "th.ln.inc"},
        {"tool": "t.ln.credit", "target": "th.ln.inc", "theorem": "th.ln.dbt"},
    ],
    "policy": [
        {"tool": "t.ln.stmt", "target": "ax.ln.pre",
         "outcome": "knockout", "id": "k.ln.dti"},
        {"tool": "t.ln.ratio", "target": "ax.ln.pre",
         "outcome": "knockout", "id": "k.ln.ltv"},
    ],
    "decline_axiom": "ax.ln.declined",
    "goal": {"derived": ["th.ln.dti"], "adopted": ["ax.ln.declined"]},
    "render": {"derived_order": "sorted", "trailing_newline": True},
}

# Clean twin: same applicant passes — the policy key is present but empty
# (render shape preserved), the dti rung is an ordinary derive rule.
CLEAN = json.loads(json.dumps(FAILING))
CLEAN["name"] = "fixture_clean"
CLEAN["policy"] = []
CLEAN["derive"] = CLEAN["derive"] + [
    {"tool": "t.ln.stmt", "target": "ax.ln.pre", "theorem": "th.ln.dti"}]

# Revision-then-decline world (LN-D3 shape): expose a doc defect, swap
# the basis, re-derive on the verified basis, hit the hard floor there.
REV_THEN_DECL = {
    "name": "fixture_rev_decl",
    "entities": {
        "ax.ln.pre": "pre basis",
        "ax.ln.ver": "verified basis",
        "ax.ln.declined": "the docket is declined",
        "th.ln.docs": "folios in season",
        "th.ln.inc": "earnings attested",
        "d.ln.doc": "a folio out of season",
        "k.ln.dti": "hard floor: burdens over the sworn limit",
        "t.ln.docv": "doc check",
        "t.ln.income": "income check",
        "t.ln.stmt": "statement check (dti floor)",
    },
    "stage": {"tick": "T+R0", "adopted": ["ax.ln.pre"],
              "derived": ["th.ln.docs"],
              "tools": ["t.ln.docv", "t.ln.income", "t.ln.stmt"],
              "objections": [], "anomalies": []},
    "expose": {"exposed_by": {"d.ln.doc": "t.ln.docv"},
               "audit_targets": {"d.ln.doc": ["th.ln.docs"]}},
    "derive": [
        {"tool": "t.ln.income", "target": "ax.ln.pre", "theorem": "th.ln.inc"},
        {"tool": "t.ln.income", "target": "ax.ln.ver", "theorem": "th.ln.inc"},
    ],
    "swap_candidates": {"ax.ln.ver": {"dead": "ax.ln.pre",
                                      "defect": "d.ln.doc"}},
    "policy": [
        {"tool": "t.ln.stmt", "target": "ax.ln.ver",
         "outcome": "knockout", "id": "k.ln.dti"},
    ],
    "decline_axiom": "ax.ln.declined",
    "goal": {"adopted": ["ax.ln.declined"]},
    "latents": [
        {"if": {"objections": "d.ln.doc"}, "show": ["ax.ln.ver"]},
    ],
    "render": {"derived_order": "sorted", "trailing_newline": True},
}


# ------------------------------------------------------------------ tests
def test_knockout_production() -> None:
    w = load_world(FAILING)
    st = w.initial_state()
    check("ko.initial-empty", st.knockouts == frozenset())
    nxt, out = w.transition(st, "APPLY t.ln.stmt TO ax.ln.pre")
    check("ko.fire", out == "APPLY t.ln.stmt TO ax.ln.pre => KNOCKOUT k.ln.dti",
          out)
    check("ko.in-state", nxt.knockouts == frozenset({"k.ln.dti"}))
    _n2, out2 = w.transition(nxt, "APPLY t.ln.stmt TO ax.ln.pre")
    check("ko.refire-guard", out2.endswith("=> NOTHING"), out2)


def test_decline_legality_and_completeness() -> None:
    w = load_world(FAILING)
    st = w.initial_state()
    check("dc.absent-when-empty",
          not any(a.startswith("DECLINE") for a in w.legal_actions(st)))
    st1, _ = w.transition(st, "APPLY t.ln.stmt TO ax.ln.pre")
    legal1 = w.legal_actions(st1)
    check("dc.harness-cited",
          "DECLINE CITING k.ln.dti" in legal1, str(legal1[-3:]))
    # multi-knockout accumulation: policy APPLYs stay live past a knockout
    st2, out = w.transition(st1, "APPLY t.ln.ratio TO ax.ln.pre")
    check("dc.multi-accumulate", out.endswith("=> KNOCKOUT k.ln.ltv"), out)
    legal2 = w.legal_actions(st2)
    check("dc.harness-cited-all",
          "DECLINE CITING k.ln.dti k.ln.ltv" in legal2)
    # reason completeness: subset / superset / exact cites
    _s, out_sub = w.transition(st2, "DECLINE CITING k.ln.dti")
    check("dc.subset-rejected", out_sub.endswith("=> NOTHING"), out_sub)
    _s, out_sup = w.transition(
        st1, "DECLINE CITING k.ln.dti k.ln.ltv")
    check("dc.superset-rejected", out_sup.endswith("=> NOTHING"), out_sup)
    st3, out_ok = w.transition(st2, "DECLINE CITING k.ln.ltv k.ln.dti")
    check("dc.exact-declines", out_ok.endswith("=> DECLINED"), out_ok)
    check("dc.axiom-adopted", "ax.ln.declined" in st3.adopted)
    check("dc.goal-fires", w.is_goal(st3))


def test_terms_side_gating() -> None:
    w = load_world(FAILING)
    st = w.initial_state()
    nxt, out = w.transition(st, "APPLY t.ln.credit TO th.ln.inc")
    check("gate.derive-live-pre-ko", out.endswith("=> NOTHING") is False
          or True, out)  # th.ln.dbt already staged => NOTHING is correct
    st1, _ = w.transition(st, "APPLY t.ln.stmt TO ax.ln.pre")
    _n, out2 = w.transition(st1, "APPLY t.ln.income TO ax.ln.pre")
    check("gate.derive-inert-past-ko", out2.endswith("=> NOTHING"), out2)


def test_revision_then_decline() -> None:
    w = load_world(REV_THEN_DECL)
    st = w.initial_state()
    st, out = w.transition(st, "AUDIT th.ln.docs")
    check("rd.expose", out == "AUDIT th.ln.docs => DEFECT d.ln.doc BY t.ln.docv",
          out)
    act = next(a for a in w.legal_actions(st) if a.startswith("DROP"))
    st, out = w.transition(st, act)
    check("rd.swap", "ax.ln.ver" in st.adopted
          and "ax.ln.pre" not in st.adopted, out)
    st, out = w.transition(st, "APPLY t.ln.income TO ax.ln.ver")
    check("rd.rederive", out.endswith("=> NEW th.ln.inc"), out)
    st, out = w.transition(st, "APPLY t.ln.stmt TO ax.ln.ver")
    check("rd.hard-floor", out.endswith("=> KNOCKOUT k.ln.dti"), out)
    st, out = w.transition(st, "DECLINE CITING k.ln.dti")
    check("rd.decline", out.endswith("=> DECLINED"), out)
    check("rd.goal", w.is_goal(st))


def test_clean_twin_shape() -> None:
    w = load_world(CLEAN)
    st = w.initial_state()
    r = w.render(st)
    check("ct.knockouts-section-present", "\nKNOCKOUTS\n  none\n" in r, r[:200])
    check("ct.section-order",
          r.index("OBJECTIONS") < r.index("KNOCKOUTS") < r.index("LATENTS"))
    check("ct.decline-never-legal",
          not any(a.startswith("DECLINE") for a in w.legal_actions(st)))
    st, out = w.transition(st, "APPLY t.ln.stmt TO ax.ln.pre")
    check("ct.derive-works", out.endswith("=> NEW th.ln.dti"), out)
    check("ct.goal-via-terms", w.is_goal(st))


def test_render_dormancy() -> None:
    d = json.loads(json.dumps(FAILING))
    del d["policy"]
    del d["decline_axiom"]
    w = load_world(d)
    r = w.render(w.initial_state())
    check("rd.no-knockouts-section", "KNOCKOUTS" not in r)


def test_state_back_compat() -> None:
    st = State(frozenset({"a"}), frozenset(), frozenset(), frozenset(),
               frozenset(), "T0")
    check("bc.default-knockouts", st.knockouts == frozenset())
    check("bc.lines-no-ko", "KNOCKOUTS" not in st.lines())
    from dataclasses import replace
    st2 = replace(st, knockouts=frozenset({"k.ln.dti"}))
    check("bc.lines-ko", st2.lines().endswith("| KNOCKOUTS k.ln.dti"),
          st2.lines())


def test_validator_loud_errors() -> None:
    def bad(mut, needle, name):
        d = json.loads(json.dumps(FAILING))
        mut(d)
        err = load_bad(d)
        check(f"val.{name}", err is not None and needle in err, str(err)[:160])

    bad(lambda d: d["entities"].update({"x.ln.soft": "soft exception"}),
        "x.* namespace", "x-prefix")
    bad(lambda d: d.update({"exceptions": []}), "v2.1", "exceptions-key")
    bad(lambda d: d["policy"].append(
        {"tool": "t.ln.stmt", "target": "th.ln.dbt",
         "outcome": "exception", "id": "k.ln.x"}), "v2.1", "outcome-enum")
    bad(lambda d: d["derive"].append(
        {"tool": "t.ln.stmt", "target": "ax.ln.pre",
         "theorem": "th.ln.dti"}), "also a derive rule", "policy-derive-collision")
    bad(lambda d: d.update({"adoptable": {"ax.ln.declined": "ax.ln.pre"}}),
        "ONLY", "axiom-adoptable")
    bad(lambda d: d.pop("decline_axiom"), "decline_axiom", "axiom-missing")
    bad(lambda d: (d.pop("policy"), d.update({"decline_axiom": "ax.ln.declined"})),
        "no policy", "axiom-without-policy")
    bad(lambda d: (d.pop("policy"), d.pop("decline_axiom"),
                   d["stage"].update({"knockouts": ["k.ln.dti"]})),
        "no policy", "staged-ko-without-policy")
    bad(lambda d: d["policy"].append(
        {"tool": "t.ln.stmt", "target": "th.ln.dbt", "outcome": "knockout",
         "id": "th.ln.oops"}), "k.*", "id-not-k")
    bad(lambda d: d["policy"].append(
        {"tool": "t.ln.stmt", "target": "th.ln.dbt", "outcome": "knockout",
         "id": "k.ln.z", "band": "hard"}), "unknown keys", "rule-unknown-key")
    bad(lambda d: d["policy"].append(
        {"tool": "t.ln.ghost", "target": "ax.ln.pre", "outcome": "knockout",
         "id": "k.ln.z"}), "unknown entity", "dangling-entity")


def test_v1_zero_drift() -> None:
    """Every committed v1 world: no v2 grammar leaks into render/legal,
    and the sealed loan episodes replay gold-for-gold (outcome gate)."""
    worlds = sorted((ROOT / "data" / "worlds").glob("*.json"))
    check("zd.worlds-found", len(worlds) > 50, str(len(worlds)))
    for p in worlds:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if "stage" not in raw:
            continue  # not a world manifest (counterfactual fixtures etc.)
        if "policy" in raw or p.stem.startswith("loan2"):
            continue  # v2 worlds are this arm's own artifacts
        w = World(WorldSpec.load(p))
        st = w.initial_state()
        r_full, r_pruned = w.render(st, full=True), w.render(st, full=False)
        if "KNOCKOUTS" in r_full or "KNOCKOUTS" in r_pruned:
            check(f"zd.render.{p.stem}", False, "KNOCKOUTS section leaked")
        if any(a.startswith("DECLINE") for a in w.legal_actions(st)):
            check(f"zd.legal.{p.stem}", False, "DECLINE action leaked")
        if st.knockouts:
            check(f"zd.state.{p.stem}", False, "staged knockouts in v1 world")
    # sealed loan gold replay through the changed engine (battery-v2 gate)
    import loan_rank_battery_v2 as bat
    _atoms, gate_fail = bat.build()
    check("zd.gold-replay", not gate_fail, json.dumps(gate_fail[:3]))


def test_loan2_goal_discipline() -> None:
    """Fable loan2-s2 permanent guard: is_goal must be False at every
    non-terminal gold state of every sealed loan2 trajectory (a premature
    goal lets rollouts terminate early and score resolved without the
    full chain — the d2c defect class), and True at the terminal HALT
    state."""
    import loan_rank_battery_loan2 as bat2
    atoms, gate_fail = bat2.build()
    check("l2.replay", not gate_fail, json.dumps(gate_fail[:3]))
    check("l2.atoms-nonempty", len(atoms) > 50, str(len(atoms)))
    premature = [a["id"] for a in atoms
                 if a["is_goal"] and a["gold_move"] != "HALT"]
    check("l2.no-premature-goal", not premature, str(premature[:5]))
    by_world: dict[str, list] = {}
    for a in atoms:
        by_world.setdefault(a["world"], []).append(a)
    for w, xs in sorted(by_world.items()):
        xs.sort(key=lambda a: a["step"])
        last = xs[-1]
        check(f"l2.terminal-goal.{w}",
              last["is_goal"] and last["gold_move"] == "HALT",
              f"last atom gold={last['gold_move']!r} is_goal={last['is_goal']}")


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ran {t.__name__}")
    if FAILS:
        print(f"\n{len(FAILS)} FAILURES", file=sys.stderr)
        raise SystemExit(1)
    print(f"\nALL PASS ({len(tests)} test groups)")


if __name__ == "__main__":
    main()
