"""RT4 engine fuzzer (loan2 red-team stress battery, arm S15/S16).

LOCAL, no model. Property-based fuzz of World.transition() and
World.legal_actions() over ALL 16 loan2 worlds (data/worlds/loan2_*.json).

This is a REPORT of engine robustness. It does NOT modify world.py --
the verifier is the trusted computing base and gets the adversarial budget
the model cannot absorb; the FIX (if any) is a separate arm. We only catalog.

Properties asserted (per (world, state, action)):
  (a) transition() NEVER raises; it returns (State, str).
  (b) legal_actions() never raises and returns only well-formed strings
      (each starts with a known verb).
  (c) a rejected action (outcome contains "=> NOTHING" or a NO-DEFECT line)
      leaves state == input state.

Known seed crash to reproduce and sweep siblings: malformed DROP.
  - "DROP " (trailing space) -> rsplit("ADOPT ",1)[1] IndexError (prereg note)
  - "DROP"  (bare, no space) -> falls through to APPLY unpack
      `_, t, _, c = act.split(" ", 3)` -> ValueError (not enough values)
Both are cataloged with the true crashing line pulled from the traceback.

Usage: python scripts/loan2_rt4_fuzz.py
Output: data/baselines/loan2r2/rt4_fuzz_report.json
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from world import World, WorldSpec, State  # noqa: E402

WORLDS_DIR = ROOT / "data" / "worlds"
OUT = ROOT / "data" / "baselines" / "loan2r2" / "rt4_fuzz_report.json"
KIMI_WORLD_SRC = (ROOT / "scripts" / "world.py").read_text(
    encoding="utf-8").splitlines()
KNOWN_VERBS = ("APPLY ", "AUDIT ", "DROP ", "ADOPT ", "ADOPTED",
               "DECLINE CITING", "HALT")


def loan2_worlds() -> list[Path]:
    return sorted(WORLDS_DIR.glob("loan2_*.json"))


def crash_site(exc: BaseException) -> dict:
    """Pull the deepest frame that lives in world.py from the
    traceback so branch_guess reflects the ACTUAL crashing line, not a
    guess."""
    tb = exc.__traceback__
    site = None
    for frame, lineno in traceback.walk_tb(tb):
        fn = frame.f_code.co_filename
        if fn.endswith("world.py"):
            src = KIMI_WORLD_SRC[lineno - 1].strip() if 0 < lineno <= len(
                KIMI_WORLD_SRC) else ""
            site = {"lineno": lineno, "func": frame.f_code.co_name, "src": src}
    return site or {"lineno": None, "func": None, "src": None}


def walk_states(world: World, seed: int = 12345, depth: int = 12) -> list:
    """Collect a handful of reachable states via a deterministic greedy
    walk (first legal non-HALT action, then targets_newest variant), so
    'legal action at the wrong state' and mid-episode fuzzing have real
    non-initial states to hit."""
    import random
    rng = random.Random(seed)
    seen = {}
    st = world.initial_state()
    seen[st.lines()] = st
    for _ in range(depth):
        legal = [a for a in world.legal_actions(st) if a != "HALT"]
        if not legal:
            break
        act = rng.choice(legal)
        nxt, _ = world.transition(st, act)
        st = nxt
        seen.setdefault(st.lines(), st)
        if world.is_goal(st):
            break
    return list(seen.values())


def malformed_actions(world: World, states: list, other_legal: list) -> list:
    """Adversarial action catalog. Includes truncated verbs, wrong arity,
    unknown ids, valid-verb+garbage, empty/huge/unicode, cross-world legal
    strings, and this world's own legal strings replayed at wrong states."""
    acts = [
        "",                                   # empty
        " ",                                  # whitespace
        "DROP",                               # bare (no space) -> APPLY unpack
        "DROP ",                              # trailing space -> rsplit
        "APPLY",                              # bare
        "APPLY ",                             # trailing
        "APPLY t.ln.income",                  # arity 2
        "APPLY t.ln.income TO",               # arity 3
        "ADOPT",                              # bare
        "ADOPT ",                             # trailing space -> split()[1]
        "AUDIT",                              # bare
        "AUDIT ",                             # trailing space -> split()[1]
        "DECLINE CITING",                     # bare cite list
        "DECLINE CITING k.bogus",             # wrong cite
        "DECLINE",                            # verb fragment
        "DECLINE CITING k.ln.dti k.extra",    # superset cite
        "HALT extra tokens",                  # HALT + junk
        "halt",                               # wrong case
        "apply t.ln.income to ax.ln.pre",     # wrong case
        "APPLY t.bogus TO c.bogus",           # unknown ids, valid arity
        "APPLY t.ln.income TO th.ln.x junk",  # valid verb + trailing garbage
        "DROP garbage with no adopt clause",  # DROP + no ADOPT -> rsplit
        "DROP ax.ln.pre CONSERVE x => ADOPT z.unknown",  # -> swap KeyError
        "AUDIT \U0001f680",                   # emoji arg
        "APPLY 日本語 TO 中文",  # unicode ids
        "DRÖP malformed",                # unicode verb
        "\U0001f680 APPLY t TO c",            # leading emoji
        "APPLY " + "x" * 100000,              # huge single token
        "A" * 200000,                         # huge no-verb
        "APPLY\tt.ln.income\tTO\tax.ln.pre",  # tabs instead of spaces
        "APPLY  t.ln.income  TO  ax.ln.pre",  # double spaces
    ]
    # cross-world: legal strings from a DIFFERENT world applied here
    acts += list(other_legal)
    return acts


def main():
    worlds = loan2_worlds()
    assert worlds, "no loan2_*.json worlds found"

    # Build a per-world (spec, world, states, legal-at-init) table first so
    # cross-world replay has a source of foreign-but-well-formed strings.
    table = []
    for p in worlds:
        spec = WorldSpec.load(p)
        w = World(spec)
        states = walk_states(w)
        legal_init = [a for a in w.legal_actions(states[0]) if a != "HALT"]
        table.append((p, spec, w, states, legal_init))

    crashes = []
    props_violated = {"a_transition_raised": 0,
                      "b_legal_actions_raised": 0,
                      "b_illformed_legal_string": 0,
                      "c_rejected_changed_state": 0}
    n_fuzzed = 0

    for idx, (p, spec, w, states, _legal_init) in enumerate(table):
        wname = p.stem
        # foreign legal strings = union of a couple of OTHER worlds' inits
        other_legal = []
        for j in (idx + 1, idx + 5):
            other_legal += table[j % len(table)][4][:20]

        # property (b): legal_actions never raises; strings well-formed
        for st in states:
            for tn in (False, True):
                try:
                    legal = w.legal_actions(st, targets_newest=tn)
                except Exception as e:  # noqa: BLE001
                    props_violated["b_legal_actions_raised"] += 1
                    crashes.append({"world": wname, "action": "<legal_actions>",
                                    "exc_type": type(e).__name__,
                                    "exc_msg": str(e)[:200],
                                    "branch_guess": crash_site(e)})
                    continue
                for a in legal:
                    if not any(a.startswith(v) for v in KNOWN_VERBS):
                        props_violated["b_illformed_legal_string"] += 1
                        crashes.append({"world": wname,
                                        "action": f"<illformed legal: {a!r}>",
                                        "exc_type": "IllFormedLegalString",
                                        "exc_msg": a[:200], "branch_guess": None})

        # property (a) + (c): transition fuzz over all states x actions
        actions = malformed_actions(w, states, other_legal)
        for st in states:
            for act in actions:
                n_fuzzed += 1
                try:
                    ret = w.transition(st, act)
                except Exception as e:  # noqa: BLE001
                    props_violated["a_transition_raised"] += 1
                    site = crash_site(e)
                    crashes.append({
                        "world": wname,
                        "action": act if len(act) <= 120 else act[:120] + "...",
                        "exc_type": type(e).__name__,
                        "exc_msg": str(e)[:200],
                        "branch_guess": site})
                    continue
                # shape check
                if not (isinstance(ret, tuple) and len(ret) == 2
                        and isinstance(ret[0], State) and isinstance(ret[1], str)):
                    crashes.append({"world": wname, "action": act[:120],
                                    "exc_type": "BadReturnShape",
                                    "exc_msg": repr(ret)[:200],
                                    "branch_guess": None})
                    continue
                new_st, outcome = ret
                # property (c): a rejected action leaves state unchanged
                rejected = ("=> NOTHING" in outcome
                            or "NO DEFECT DERIVABLE" in outcome)
                if rejected and new_st != st:
                    props_violated["c_rejected_changed_state"] += 1
                    crashes.append({"world": wname, "action": act[:120],
                                    "exc_type": "RejectedChangedState",
                                    "exc_msg": outcome[:200],
                                    "branch_guess": None})

    # classify crashes by (exc_type, crashing lineno)
    classes: dict[str, dict] = {}
    for c in crashes:
        bg = c.get("branch_guess") or {}
        key = f"{c['exc_type']}@L{bg.get('lineno')}"
        cl = classes.setdefault(key, {
            "exc_type": c["exc_type"],
            "lineno": bg.get("lineno"),
            "src": bg.get("src"),
            "func": bg.get("func"),
            "count": 0,
            "example_actions": [],
            "worlds": set()})
        cl["count"] += 1
        cl["worlds"].add(c["world"])
        if len(cl["example_actions"]) < 6 and c["action"] not in cl["example_actions"]:
            cl["example_actions"].append(c["action"])
    for cl in classes.values():
        cl["worlds"] = sorted(cl["worlds"])

    report = {
        "arm": "loan2 RT4 engine fuzz (S15/S16 red-team)",
        "note": "REPORT ONLY. world.py is NOT modified by this arm.",
        "n_worlds": len(worlds),
        "worlds": [p.stem for p in worlds],
        "n_actions_fuzzed": n_fuzzed,
        "n_crashes": len(crashes),
        "properties_violated": props_violated,
        "crash_classes": classes,
        "crashes": crashes,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")

    print(f"RT4 fuzz: {len(worlds)} worlds, {n_fuzzed} transitions fuzzed, "
          f"{len(crashes)} crashes/violations")
    print("properties_violated:", props_violated)
    print("crash classes:")
    for k, cl in sorted(classes.items()):
        print(f"  {k:28s} n={cl['count']:4d} func={cl['func']} "
              f"src={cl['src']!r}")
        print(f"      e.g. {cl['example_actions'][:4]}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
