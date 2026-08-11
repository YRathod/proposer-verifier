"""Manifest-driven episode world (v13 build item 1, pre-registered:
docs/kimi_v13/kimi_v13-sealed-episode-battery.md §4, R5/R6).

ONE world class for both episode consumers: the episode gate
(episode_gate.py) and the chunked chain executor
(chunked_exec.py). Episode transition semantics are DATA
(data/worlds/*.json), not code — no per-episode simulator forks.

A world.json manifest declares: entities+glosses, the stage def
(adopted/derived/tools/objections/anomalies/tick), expose rules
(exposed_by/audit_targets), derive rules ((tool, target) -> theorem),
adoptable definitions (definition -> law), swap candidates
(adopt -> (dead, defect)), the goal predicate, and latent-visibility
rules for the render.

Semantics preserve kimi_mcts_episode.py exactly, including the
re-derive guard (theorem already derived => NOTHING) and the re-expose
guard (defect already in objections => falls through to NOTHING).
Chain worlds add two declared options: `apply_requires` (APPLY is inert
until the definition is derived — ChainWorld's definition_adopted gate)
and `apply_targets_include_latents` (the latent definition is a legal
APPLY target before adoption).

Loan v2 (docs/arm-records/loan-v2-decline-arm.md) adds the
knockouts grammar, dormant unless the manifest carries the `policy`
key: `policy: [{tool, target, outcome: "knockout", id}]` maps a check
application to a hard-floor breach (APPLY -> KNOCKOUT k.*);
`decline_axiom` is the axiom DECLINE adopts; the KNOCKOUTS render
section appears after OBJECTIONS; `DECLINE CITING <ids>` (harness-cited
= the full outstanding set) is legal iff knockouts are outstanding, and
the derive chain is inert while any knockout stands. A v1 manifest (no
`policy` key) loads and behaves byte-identically to before.

World-author constraint (fable loan2-s2 note): the APPLY-block under a
standing knockout covers ALL non-policy APPLY outcomes, including
APPLY-expose (CONFLICT) — so a world that needs revision must surface
its knockouts only AFTER the swap (the LN-D3 pattern: expose and swap
run on AUDIT/DROP, which are not gated), or the expose becomes
unreachable once a knockout stands.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class State:
    adopted: frozenset
    derived: frozenset
    tools: frozenset
    objections: frozenset
    anomalies: frozenset
    tick: int
    # loan v2 knockouts grammar: hard-floor breaches surfaced by policy
    # rules. LAST field with a default so every legacy 6-arg positional
    # constructor keeps working; empty in every v1 world (dormant rail).
    knockouts: frozenset = frozenset()

    def lines(self):
        def f(ids):
            return ", ".join(sorted(ids)) if ids else "none"
        out = (f"ADOPTED {f(self.adopted)} | DERIVED {f(self.derived)} | "
               f"TOOLS {f(self.tools)} | OBJECTIONS {f(self.objections)} | "
               f"ANOMALIES {f(self.anomalies)}")
        if self.knockouts:
            # Debug single-line form only: render() (the canonical
            # surface) shows the KNOCKOUTS section whenever the manifest
            # declares policy, even empty; lines() shows it only when
            # non-empty so v1 lines() output stays byte-stable. The
            # difference is deliberate — do not "align" them.
            out += f" | KNOCKOUTS {f(self.knockouts)}"
        return out


@dataclass(frozen=True)
class WorldSpec:
    """Episode semantics as data, loaded from a world.json manifest."""
    name: str
    entities: dict[str, str]                 # entity id -> gloss (render)
    stage: dict                              # initial state def
    exposed_by: dict[str, str]               # defect -> exposing tool
    audit_targets: dict[str, frozenset]      # defect -> auditable claims
    derive: dict[tuple[str, str], str]       # (tool, target) -> theorem
    adoptable: dict[str, str]                # definition -> required law
    swap_candidates: dict[str, tuple]        # adopt -> (dead, defect)
    goal: dict                               # {"adopted"|"derived": id | [ids]}
    latent_rules: tuple                      # [{"if": {...}, "show": [...]}]
    apply_requires: dict                     # APPLY inert until cond holds
    apply_targets_include_latents: bool
    derived_order: str                       # "sorted" | "chain" (render)
    state_label: str | None                  # render label; default @tick
    trailing_newline: bool
    meta: dict
    # --- loan v2 knockouts grammar (dormant unless the manifest carries
    # the "policy" key — even "policy": [] activates it, so clean twins
    # of decline episodes keep the same render shape) ---
    policy: tuple                            # raw policy rules from manifest
    policy_map: dict[tuple[str, str], str]   # (tool, target) -> knockout id
    policy_declared: bool                    # "policy" key present in manifest
    decline_axiom: str | None                # adopted on DECLINE (e.g. ax.ln.declined)

    @classmethod
    def load(cls, path) -> "WorldSpec":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        expose = d.get("expose", {})
        render = d.get("render", {})
        spec = cls(
            name=d.get("name", Path(path).stem),
            entities=d.get("entities", {}),
            stage=d["stage"],
            exposed_by=expose.get("exposed_by", {}),
            audit_targets={k: frozenset(v)
                           for k, v in expose.get("audit_targets", {}).items()},
            derive={(r["tool"], r["target"]): r["theorem"]
                    for r in d.get("derive", [])},
            adoptable=d.get("adoptable", {}),
            swap_candidates={k: (v["dead"], v["defect"])
                             for k, v in d.get("swap_candidates", {}).items()},
            goal=d.get("goal", {}),
            latent_rules=tuple(d.get("latents", [])),
            apply_requires=d.get("apply_requires", {}),
            apply_targets_include_latents=d.get("apply_targets_include_latents", False),
            derived_order=render.get("derived_order", "sorted"),
            state_label=render.get("state_label"),
            trailing_newline=render.get("trailing_newline", True),
            meta=d.get("meta", {}),
            policy=tuple(d.get("policy") or ()),
            policy_map={(r.get("tool"), r.get("target")): r.get("id")
                        for r in d.get("policy") or ()},
            policy_declared="policy" in d,
            decline_axiom=d.get("decline_axiom"),
        )
        spec.validate(path, d)
        return spec

    _TOP_KEYS = {"name", "entities", "stage", "arc_stages", "expose", "derive",
                 "adoptable", "swap_candidates", "goal", "latents", "apply_requires",
                 "apply_targets_include_latents", "render", "meta", "twin",
                 "policy", "decline_axiom"}
    _EXPOSE_KEYS = {"exposed_by", "audit_targets"}
    _RENDER_KEYS = {"derived_order", "state_label", "trailing_newline"}
    _POLICY_KEYS = {"tool", "target", "outcome", "id"}
    # v2.1 reserved surface (loan v2 ships knockouts only): naming these
    # in errors keeps the add-on's slots visible without accepting them.
    _V21_TOP_KEYS = {"exceptions", "waivable"}

    def validate(self, path, raw: dict) -> None:
        """Linter for the data boundary (Fable S2): a typo'd key or a
        dangling entity id must fail LOUD here, never as a fake model
        failure at the gate. Also the Fable S1 hazard: two staged
        exposers whose defects share an audit target."""
        errs = []
        v21 = set(raw) & self._V21_TOP_KEYS
        if v21:
            errs.append(f"keys reserved for the loan v2.1 exceptions add-on, "
                        f"not accepted in v2: {sorted(v21)}")
        unknown = set(raw) - self._TOP_KEYS - self._V21_TOP_KEYS
        if unknown:
            errs.append(f"unknown top-level keys: {sorted(unknown)}")
        unknown_e = set(raw.get("expose", {})) - self._EXPOSE_KEYS
        if unknown_e:
            errs.append(f"unknown expose keys: {sorted(unknown_e)}")
        unknown_r = set(raw.get("render", {})) - self._RENDER_KEYS
        if unknown_r:
            errs.append(f"unknown render keys: {sorted(unknown_r)}")
        ents = set(self.entities)
        for e in ents:
            if e.startswith("x."):
                errs.append(f"entity {e!r}: the x.* namespace is reserved for "
                            f"the loan v2.1 exceptions add-on")
        def ref(where, ids):
            for i in ids:
                if i not in ents:
                    errs.append(f"{where}: unknown entity {i!r}")
        st = self.stage
        for sec in ("adopted", "derived", "tools", "objections", "anomalies",
                    "knockouts"):
            ref(f"stage.{sec}", st.get(sec, []))
        if st.get("knockouts") and not self.policy_declared:
            errs.append("stage.knockouts present but no policy table declared")
        ref("exposed_by", self.exposed_by.keys())
        ref("exposed_by tools", self.exposed_by.values())
        ref("audit_targets", self.audit_targets.keys())
        for v in self.audit_targets.values():
            ref("audit_targets claims", v)
        for (t, x), th in self.derive.items():
            ref("derive", (t, x, th))
        ref("adoptable", self.adoptable.keys())
        ref("adoptable laws", self.adoptable.values())
        for z, (dead, defect) in self.swap_candidates.items():
            ref("swap_candidates", (z, dead, defect))
        for field, ids in self.goal.items():
            ref(f"goal.{field}", [ids] if isinstance(ids, str) else ids)
        for rule in self.latent_rules:
            ref("latents.show", rule.get("show", []))
        # loan v2 knockouts (spec: docs/arm-records/loan-v2-decline-arm.md
        # §1-§2). Dormant unless the manifest carries the "policy" key.
        if self.policy_declared:
            for r in self.policy:
                unknown_p = set(r) - self._POLICY_KEYS
                if unknown_p:
                    errs.append(f"policy rule: unknown keys {sorted(unknown_p)}")
                oc = r.get("outcome")
                if oc != "knockout":
                    errs.append(f"policy outcome {oc!r}: only \"knockout\" ships "
                                f"in v2; \"exception\"/\"waivable\" are reserved "
                                f"for the loan v2.1 add-on")
                kid = r.get("id", "")
                if not str(kid).startswith("k."):
                    errs.append(f"policy id {kid!r} must be a k.* knockout id")
                ref("policy", (r.get("tool"), r.get("target"), kid))
                if (r.get("tool"), r.get("target")) in self.derive:
                    errs.append(f"policy {(r.get('tool'), r.get('target'))}: "
                                f"the same (tool, target) is also a derive rule")
            ax = self.decline_axiom
            if not ax:
                errs.append("policy declared but no decline_axiom given")
            else:
                ref("decline_axiom", (ax,))
                if ax in self.adoptable or ax in self.swap_candidates \
                        or ax in set(self.derive.values()):
                    errs.append(f"decline_axiom {ax!r} must be reachable ONLY "
                                f"via DECLINE (found in adoptable/swap/derive)")
        elif self.decline_axiom is not None:
            errs.append("decline_axiom given but no policy table declared")
        # Fable S1 hazard: two defects sharing an audit target while BOTH
        # exposers are staged — AUDIT becomes order-dependent
        claim_to_defects: dict[str, list[str]] = {}
        for d, claims in self.audit_targets.items():
            for c in claims:
                claim_to_defects.setdefault(c, []).append(d)
        for c, ds in claim_to_defects.items():
            staged = [d for d in ds if self.exposed_by.get(d) in st["tools"]]
            if len(staged) > 1:
                errs.append(f"S1 hazard: audit target {c!r} shared by staged "
                            f"exposers {sorted(staged)}")
        if errs:
            raise SystemExit(f"invalid world manifest {path}:\n  " + "\n  ".join(errs))


class World:
    """Runtime for a WorldSpec: legal actions, deterministic transition,
    glossed render (full / pruned O(1)), goal predicate."""

    def __init__(self, spec: WorldSpec):
        self.spec = spec
        self._src_of = {th: src for (t, src), th in spec.derive.items()}

    def initial_state(self) -> State:
        s = self.spec.stage
        return State(frozenset(s["adopted"]), frozenset(s["derived"]),
                     frozenset(s["tools"]), frozenset(s["objections"]),
                     frozenset(s["anomalies"]), s["tick"],
                     frozenset(s.get("knockouts", ())))

    @staticmethod
    def _cond(st: State, cond: dict) -> bool:
        """State condition: {"adopted": e} holds iff e present; the
        "not_*" form ({"not_derived": e}) iff e absent."""
        for k, e in cond.items():
            neg = k.startswith("not_")
            present = e in getattr(st, k[4:] if neg else k)
            if present == neg:
                return False
        return True

    def latents(self, st: State) -> list[str]:
        """Visible latents per the spec's rules; first matching rule wins."""
        for rule in self.spec.latent_rules:
            if self._cond(st, rule["if"]):
                return list(rule["show"])
        return []

    def _depth(self, x: str) -> int:
        """Derivation depth of a theorem (0 = not rule-produced)."""
        d, seen = 0, set()
        while x in self._src_of and x not in seen:
            seen.add(x)
            x = self._src_of[x]
            d += 1
        return d

    def _newest(self, st: State) -> str:
        """Newest derived theorem = max derivation depth (single-chain
        frontier). Multi-chain episode worlds (E2's conserved theorems
        beside the air chain) need _frontier instead."""
        return max(st.derived, key=lambda x: (self._depth(x), x))

    def _frontier(self, st: State) -> list[str]:
        """Chain frontier = the newest derived theorem PER CHAIN ROOT
        (the chunked executor's targets_newest, generalized from the
        chain-curve worlds — whose derived set is always one chain — to
        episode worlds that also carry conserved theorems, E2/E3/E5).
        A theorem's root is found by walking derive sources while they
        stay inside st.derived; each root group contributes its deepest
        member. On a single-chain state this is exactly [_newest(st)]."""
        groups: dict[str, list[str]] = {}
        for x in st.derived:
            r, seen = x, set()
            while r in self._src_of and self._src_of[r] in st.derived \
                    and r not in seen:
                seen.add(r)
                r = self._src_of[r]
            groups.setdefault(r, []).append(x)
        return [max(xs, key=lambda y: (self._depth(y), y))
                for xs in groups.values()]

    def _derived_order(self, st: State) -> list[str]:
        if self.spec.derived_order == "chain":
            return sorted(st.derived, key=lambda x: (self._depth(x), x))
        return sorted(st.derived)

    def legal_actions(self, st: State, targets_newest: bool = False) -> list[str]:
        spec = self.spec
        claims = st.adopted | st.anomalies
        if targets_newest:
            if st.derived:
                claims = claims | set(self._frontier(st))
        else:
            claims = claims | st.derived
        if spec.apply_targets_include_latents:
            claims = claims | set(self.latents(st))
        acts = []
        for t in sorted(st.tools):
            for c in sorted(claims):
                acts.append(f"APPLY {t} TO {c}")
        for c in sorted(claims):
            # skip no-op audits: defect already exposed (a historian wouldn't re-expose)
            pending = [d for d, t in spec.exposed_by.items()
                       if t in st.tools and c in spec.audit_targets.get(d, frozenset())
                       and d not in st.objections]
            if pending:
                acts.append(f"AUDIT {c}")
        for x in sorted(st.adopted):
            for z, (dead, defect) in spec.swap_candidates.items():
                if x == dead and defect in st.objections and st.derived:
                    cons = " ".join(sorted(st.derived))
                    acts.append(f"DROP {x} CONSERVE {cons} => ADOPT {z}")
        for th, law in spec.adoptable.items():
            if law in st.adopted and th not in st.derived:
                acts.append(f"ADOPT {th}")
        if spec.policy_declared and st.knockouts:
            # harness-written cite list (CONSERVE pattern): the full
            # outstanding knockout set, never authored — reason
            # completeness is structural.
            acts.append(f"DECLINE CITING {' '.join(sorted(st.knockouts))}")
        acts.append("HALT")
        return acts

    def transition(self, st: State, act: str) -> tuple[State, str]:
        """Deterministic simulator. Returns (new_state, outcome_line)."""
        spec = self.spec
        if act == "HALT":
            return st, "HALT => NOTHING"
        if act.startswith("ADOPT ") and not act.startswith("ADOPTED"):
            th = act.split()[1]
            if spec.adoptable.get(th) in st.adopted and th not in st.derived:
                return replace(st, derived=st.derived | {th}), act
            return st, f"{act} => NOTHING"
        if act.startswith("AUDIT "):
            c = act.split()[1]
            for d, t in spec.exposed_by.items():
                if t in st.tools and c in spec.audit_targets.get(d, frozenset()) \
                        and d not in st.objections:
                    return replace(st, objections=st.objections | {d}), \
                        f"AUDIT {c} => DEFECT {d} BY {t}"
            return st, f"AUDIT {c} => NO DEFECT DERIVABLE"
        if act.startswith("DROP "):
            z = act.rsplit("ADOPT ", 1)[1]
            dead, _defect = spec.swap_candidates[z]
            return replace(st, adopted=frozenset({z}) | (st.adopted - {dead})), act
        if act.startswith("DECLINE CITING"):
            # Terminal decline (loan v2). Legal iff the manifest declares
            # a policy table, knockouts are outstanding, and the cited id
            # set equals the outstanding set exactly — a subset/superset
            # cite is a NOTHING (reason-completeness invariant, the
            # structural test of the Reg B claim).
            if spec.policy_declared:
                cited = frozenset(act.split()[2:])
                if cited and cited == st.knockouts:
                    return replace(st, adopted=st.adopted | {spec.decline_axiom}), \
                        f"{act} => DECLINED"
            return st, f"{act} => NOTHING"
        # APPLY
        if spec.apply_requires and not self._cond(st, spec.apply_requires):
            return st, f"{act} => NOTHING"
        _, t, _, c = act.split(" ", 3)
        tool, claim = t, c
        if (tool, claim) in spec.policy_map:
            kid = spec.policy_map[(tool, claim)]
            if kid in st.knockouts:
                return st, f"{act} => NOTHING"  # already surfaced — nothing new
            return replace(st, knockouts=st.knockouts | {kid}), \
                f"{act} => KNOCKOUT {kid}"
        if spec.policy_declared and st.knockouts:
            # approval past a knockout is illegal (the terms-side derive
            # chain is gated on knockouts = empty); policy APPLYs above
            # stay live so multi-knockout worlds can accumulate before
            # the DECLINE exit. AUDIT/DROP/ADOPT are untouched, keeping
            # revision-then-decline reachable.
            return st, f"{act} => NOTHING"
        if (tool, claim) in spec.derive:
            th = spec.derive[(tool, claim)]
            if th in st.derived:
                return st, f"{act} => NOTHING"  # already derived — nothing new
            return replace(st, derived=st.derived | {th}), f"{act} => NEW {th}"
        for d, et in spec.exposed_by.items():
            if et == tool and claim in spec.audit_targets.get(d, frozenset()) \
                    and d not in st.objections:
                return replace(st, objections=st.objections | {d}), \
                    f"{act} => CONFLICT {d}"
        return st, f"{act} => NOTHING"

    def render(self, st: State, full: bool = True) -> str:
        """Glossed render. full = every derived theorem; pruned = O(1)
        (adopted law, tools, definition-if-unadopted, the chain frontier —
        newest derived per chain root; equals newest-only on single-chain
        worlds).

        OPT-IN render lineage (v17 remediation, fable post1900 s20):
        when the manifest meta carries "render_shuffle_seed", each block
        is rendered as random.Random(f"{seed}:{label}:{block}")-shuffled
        over its sorted base (PYTHONHASHSEED-independent: random.Random
        seeds str via int.from_bytes+sha512, never the salted hash()).
        When the flag is ABSENT the render is byte-identical to the
        legacy lineage — banked results keep reading under the old
        reader; the shuffle is a NEW reader lineage, not an edit under
        old ones."""
        seed = self.spec.meta.get("render_shuffle_seed")
        label = self.spec.state_label or f"@{st.tick}"

        def block(blockname, ids) -> str:
            ids = list(ids)
            if seed is not None and len(ids) > 1:
                random.Random(f"{seed}:{label}:{blockname}").shuffle(ids)
            return "\n".join(f"  {i} :: {self.spec.entities[i]}"
                             for i in ids) if ids else "  none"
        der = self._derived_order(st) if full \
            else sorted(self._frontier(st)) if st.derived else []
        # Section order is load-bearing (banked v1 renders are
        # byte-compared): KNOCKOUTS lands after OBJECTIONS and only when
        # the manifest declared a policy table; the v2.1 EXCEPTIONS
        # section is reserved to land between OBJECTIONS and KNOCKOUTS.
        ko = (f"KNOCKOUTS\n{block('KNOCKOUTS', sorted(st.knockouts))}\n"
              if self.spec.policy_declared else "")
        out = (f"STATE {label}\n"
               f"ADOPTED\n{block('ADOPTED', sorted(st.adopted))}\n"
               f"DERIVED\n{block('DERIVED', der)}\n"
               f"TOOLS\n{block('TOOLS', sorted(st.tools))}\n"
               f"OBJECTIONS\n{block('OBJECTIONS', sorted(st.objections))}\n"
               f"{ko}"
               f"LATENTS\n{block('LATENTS', sorted(self.latents(st)))}\n"
               f"ANOMALIES\n{block('ANOMALIES', sorted(st.anomalies))}\n"
               f"TASK next move")
        return out + "\n" if self.spec.trailing_newline else out

    def is_goal(self, st: State) -> bool:
        for field, ids in self.spec.goal.items():
            ids = [ids] if isinstance(ids, str) else list(ids)
            if any(e in getattr(st, field) for e in ids):
                return True
        return False
