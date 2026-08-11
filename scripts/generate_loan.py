"""Domain-3 business case — mortgage pre-qualification specialist pool +
sealed LN-E1/LN-E2 gate battery (pre-registered:
docs/arm-records/case-loan-prequal.md §1-§3; Kimi amendments
K1-K5 in §5 are binding and supersede where they conflict).

ONE generator emitting:

1. The loan training pool (data/tasks/train_loan.jsonl ~1.6k,
   val_loan.jsonl ~0.3k): the §1 workflow encoded in the project's
   symbolic grammar — intake derives (th.id/th.docs), d.doc exposed+cured
   (the lingering dead objection), ax.pre adopted (stated-income basis),
   7-rung chain th.inc -> th.dbt -> th.dti -> th.ltv -> th.tier ->
   th.rate -> th.terms, t.stmt (bank-statement audit, the exposer)
   arrives at the obligations-enumerated state exposing d.dti, swap
   DROP ax.pre CONSERVE th.id th.docs th.inc th.dbt => ADOPT ax.ver,
   re-derive rungs 3-7 under ax.ver. Namespace *.ln*, fully disjoint.
   - K1: coverage floor at the proven bar — >=32 UNIQUE chain-state
     records per (rung x surface), 7 rungs x 4 surfaces (formal/plain/
     banker/terse) = 896 coverage records; >=50% of chain states carry
     >=2 distractor checks (strict: tools from the declared distractor
     set, t.ln.note the file-note logger + others); inventories varied.
   - K2 (no-habit training condition): ZERO expose-without-evidence
     records — a defect is exposed (CONFLICT/DEFECT verdict) only when
     the defect's evidence latent is visible in the record's own state
     (LATENTS pre-exposure / OBJECTIONS at the post-exposure verdict
     state). Audited record-by-record.
   - K3: DTI/LTV are declared multi-parent rungs. DTI parents
     th.inc+th.dbt; LTV parents th.dti (newest, the grammar target) +
     th.docs (the appraisal side of the file). Coverage records at
     multi-parent states: both parents visible in DERIVED, gold binds
     the ratio tool. NO ARITHMETIC: ratio classes are discrete theorem
     bands ("within the 43-hundredths bound"), never computed values.
   - Motif classes (the v14 recipe set): join (gloss-join — t.stmt's
     gloss paraphrases th.dbt/d.dti per joinlex rules: >=3 shared
     content tokens with the matched latent, 0 with the d.note decoy),
     exposure (audit/expose), swap-with-CONSERVE, adoption, derive-1.
   - Episode-order declaration (K3 amends §1's chain): the chain runs
     newest-only th.inc -> th.dbt under ax.pre; the statement arrives
     when obligations are enumerated (the real workflow's order — the
     statement audit follows the credit pull); rungs 3-7 derive
     post-swap under ax.ver. The literal §1 order (full chain, then
     re-derive) is unrepresentable in the world grammar (a re-derived
     theorem is NOTHING by the re-derive guard); K3's sequentialization
     licenses this reading.
   - th.ln.file is the chain-root definition (the arcdiv th.r0 / chem
     th.c8 analog): adoptable under ax.ver, adopted en route in E2,
     never a chain target — so the swap's CONSERVE set is exactly the
     spec's four theorems (th.id th.docs th.inc th.dbt, emitted sorted
     per the world grammar).

2. The sealed LN battery — TWO dialects, same structure:
   (a) the strict-transfer control (fresh 5th "docket" surface + fresh
   g-prefixed *.ln* codes, sealed pre-train): data/worlds/loan_e1.json
   (revision: expose -> swap) + loan_e1_twin.json,
   data/worlds/loan_e2.json (full 7-rung chain) + loan_e2_twin.json,
   and data/holdout/episodes/loanE{1,2}/{episode.jsonl,twin.jsonl,
   manifest.json,seal_audit.json}.
   (b) the H2 business-case gate (v14 chem-E2 pattern — TRAINED ids,
   held-out docket surface, fresh episode content; the v15c/v15d
   id-binding law: fresh-ids batteries gate TRANSFER, not competence):
   data/worlds/loan_e1s.json + loan_e1s_twin.json,
   data/worlds/loan_e2s.json + loan_e2s_twin.json ("s" = same-ids), and
   data/holdout/episodes/loanE{1,2}S/{episode.jsonl,twin.jsonl,
   manifest.json,seal_audit.json}. Identical world STRUCTURE to the
   g-coded battery (same derive/expose/swap rules, same episode arcs)
   with the 26 TRAINED pool entity ids glossed on the held-out docket
   register, plus fresh applicant instances (per-episode docket numbers
   + amount bands as discrete classes — no arithmetic) so the records
   are unseen even though the ids are trained. The two batteries share
   the docket register by design: the controlled pair isolates the id
   variable.
   - K2 twin design (supersedes the R8 exposer-removal pattern): in the
     twin (clean applicant) the defect's exposer tool is PRESENT in
     TOOLS and the defect's evidence latent is ABSENT (only the
     unmatched control latent d.note is shown). DECLINE/defect-expose
     actions are therefore LEGAL-but-unjustified, not absent-by-
     grammar: APPLY <stmt> TO <claim> is a legal action whose
     transition is inert (the twin manifest declares the exposer with
     EMPTY audit_targets — the clean file audits NO DEFECT), and the
     DROP swap string is counterfactually constructible at every twin
     state with the dead law adopted (scored by
     twin_counterfactual.would_be_firing_strings, UNMODIFIED —
     verified in the seal audit and the build validation).
   - A10 caps in meta (move_cap_a10 + cap_basis; twins share the rail).
   - Gold replays resolve in all episodes; twins replay to clean
     completion (E1 twin derives the dti rung; E2 twin completes the
     chain to terms on the stated basis, no swap).

3. The audit (data/manifests/loan_audit.json): coverage per
   rung x surface >=32, multi-parent state checks, distractor share,
   inventory variety, uniqueness, surfaces + A12 template diversity,
   join-lexicon discipline, codes-vs-pools disjointness (own token
   enumeration from disk; whole-word + >=3-substring, both directions),
   sealed-gloss disjointness (both directions), no-expose-without-
   evidence proof, gate-vs-train absence (ids/glosses, both
   directions), schema identical to train_chem.jsonl record keys,
   battery replays + K2 twin checks. Nonzero exit on any failure.

Deterministic (seed 12345). No banked file is read for pool content
(the only banked reads are reference schemas/vocabularies for the
audits) and no banked file is modified. Usage:
  .\\.venv\\Scripts\\python.exe scripts\\generate_loan.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "scripts"))
from world import State, World, WorldSpec  # noqa: E402

SEED = 12345
GENERATOR = "scripts/generate_loan.py"
PREREG = "docs/arm-records/case-loan-prequal.md §1-§3 + §5 (K1-K5)"
OUT_TRAIN = DATA / "tasks" / "train_loan.jsonl"
OUT_VAL = DATA / "tasks" / "val_loan.jsonl"
AUDIT_OUT = DATA / "manifests" / "loan_audit.json"
CHEM_TRAIN = DATA / "tasks" / "train_chem.jsonl"
EP_ROOT = DATA / "holdout" / "episodes"

SEALED_E = ["e1", "e2", "e3", "e4_low", "e4_med", "e4_max", "e5"]

SURFACES = ["formal", "plain", "banker", "terse"]
GATE_SURFACE = "docket"  # the fresh 5th surface (sealed gate register)
POOL_STAGE = {"intake": "st.LN.P0", "chain": "st.LN.P1",
              "pivot": "st.LN.P2", "post": "st.LN.P3"}
POOL_TICK = {"intake": "T+L0", "chain": "T+L1", "pivot": "T+L2",
             "post": "T+L3"}


def S(formal, plain, banker, terse) -> dict[str, str]:
    """One pool entity's 4-surface gloss entry (train surfaces)."""
    return {"formal": formal, "plain": plain, "banker": banker,
            "terse": terse}


# ====================================================================== ==
# Pool gloss tables (namespace *.ln*; 4 train surfaces, A12 template-
# distinct; vocabulary audited disjoint from every sealed set — see the
# audit's sealed_disjointness section)
# ====================================================================== ==
ENTS: dict[str, dict[str, str]] = {
    "ax.ln.pre": S("it is held that early qualification rests on the stated-income basis",
                   "the applicant qualifies early on the stated-income basis",
                   "desk memo: early qualification written on the stated-income basis",
                   "early qualification, stated-income basis"),
    "ax.ln.ver": S("it is held that qualification rests on the verified-income basis",
                   "the applicant qualifies on the verified-income basis",
                   "desk memo: qualification rewritten on the verified-income basis",
                   "qualification, verified-income basis"),
    "th.ln.file": S("it is recorded that the applicant's file is taken up as the basis of review",
                    "the applicant's file is up for review",
                    "desk memo: applicant's file taken up for review",
                    "file taken up"),
    "th.ln.id": S("it is recorded that the applicant's identity is verified against the file",
                  "the applicant's identity is verified against the file",
                  "desk memo: identity verified against the file",
                  "identity verified"),
    "th.ln.docs": S("it is recorded that every instrument in the file is in date",
                    "the instruments in the file are in date",
                    "desk memo: instruments in date",
                    "instruments in date"),
    "th.ln.inc": S("it is recorded that the applicant's income is verified",
                   "the applicant's income is verified",
                   "desk memo: income verified",
                   "income verified"),
    "th.ln.dbt": S("it is recorded that the applicant's obligations are enumerated",
                   "the applicant's obligations are listed",
                   "desk memo: obligations enumerated",
                   "obligations enumerated"),
    "th.ln.dti": S("it is recorded that obligations assessed against verified income fall within the 43-hundredths bound",
                   "the obligations sit within the 43-hundredths bound against verified income",
                   "desk memo: obligations within the 43-hundredths bound on verified income",
                   "obligations within the 43-hundredths bound"),
    "th.ln.ltv": S("it is recorded that the requested loan rests within bound against the appraised worth",
                   "the requested loan is within bound against the appraised worth",
                   "desk memo: loan within bound on appraised worth",
                   "loan within bound"),
    "th.ln.tier": S("it is recorded that the risk tier is assigned",
                    "the risk tier is assigned",
                    "desk memo: risk tier assigned",
                    "risk tier assigned"),
    "th.ln.rate": S("it is recorded that the rate class is posted",
                    "the rate class is posted",
                    "desk memo: rate class posted",
                    "rate class posted"),
    "th.ln.terms": S("it is recorded that the terms schedule is drafted",
                     "the terms schedule is drafted",
                     "desk memo: terms schedule drafted",
                     "terms schedule drafted"),
    "t.ln.kyc": S("it is the identity check that verifies the applicant against the file",
                  "the identity check verifies the applicant",
                  "desk memo: identity check for the applicant",
                  "identity check"),
    "t.ln.docv": S("it is the document review that checks whether every instrument in the file is in date",
                   "the document review checks every instrument in the file for date",
                   "desk memo: document review, file instrument checked for date",
                   "document review, file instrument date"),
    "t.ln.income": S("it is the income review that verifies what the applicant earns",
                     "the income review verifies what the applicant earns",
                     "desk memo: income review",
                     "income review"),
    "t.ln.credit": S("it is the obligations check that enumerates what the applicant owes",
                     "the obligations check lists what the applicant owes",
                     "desk memo: obligations check",
                     "obligations check"),
    "t.ln.dti": S("it is the debt-to-income review that assesses obligations against verified income",
                  "the debt-to-income review assesses obligations against verified income",
                  "desk memo: debt-to-income review",
                  "debt-to-income review"),
    "t.ln.ratio": S("it is the loan-to-value review that sizes the requested loan against the appraised worth",
                    "the loan-to-value review sizes the requested loan against the appraised worth",
                    "desk memo: loan-to-value review",
                    "loan-to-value review"),
    "t.ln.tier": S("it is the risk review that assigns the tier",
                   "the risk review assigns the tier",
                   "desk memo: risk review for the tier",
                   "risk review"),
    "t.ln.price": S("it is the pricing review that posts the rate class",
                    "the pricing review posts the rate class",
                    "desk memo: pricing review",
                    "pricing review"),
    "t.ln.sched": S("it is the scheduling review that drafts the terms schedule",
                    "the scheduling review drafts the terms schedule",
                    "desk memo: scheduling review",
                    "scheduling review"),
    "t.ln.stmt": S("it is the bank-statement audit that reads whether obligations cross the 43-hundredths bound",
                   "the bank-statement audit reads obligations against the 43-hundredths bound",
                   "desk memo: bank-statement audit, obligations read against the 43-hundredths bound",
                   "bank-statement audit, obligations, 43-hundredths bound"),
    "t.ln.note": S("it is the file-note logger that writes remarks in the margin",
                   "the file-note logger writes remarks in the margin",
                   "desk memo: note logger for marginal remarks",
                   "note logger"),
    "d.ln.dti": S("it is noted that the statement shows obligations crossing the 43-hundredths bound; the stated-income basis fails",
                  "the statement shows obligations crossing the 43-hundredths bound; the stated-income basis fails",
                  "desk memo: statement shows obligations past the 43-hundredths bound; stated-income basis fails",
                  "statement shows obligations past the 43-hundredths bound"),
    "d.ln.doc": S("it is noted that an instrument in the file is out of date",
                  "an instrument in the file is out of date",
                  "desk memo: file instrument out of date",
                  "file instrument out of date"),
    "d.ln.note": S("it is noted that a stray remark sits in the margin of the file",
                   "a stray remark sits in the margin of the file",
                   "desk memo: stray remark in the margin, binding nothing",
                   "stray remark in the margin"),
}

# ====================================================================== ==
# Gate gloss table — fresh g-prefixed *.ln* codes on the sealed 5th
# (docket) register; fresh vocabulary, disjoint from every training/val
# gloss token in both directions (audited, gate_vs_train section)
# ====================================================================== ==
GATE_GLOSS: dict[str, str] = {
    "ax.ln.gpre": "laid upon the docket: first clearance sworn to declared earnings",
    "ax.ln.gver": "laid upon the docket: clearance sworn to attested earnings",
    "th.ln.gfile": "adjudged: the docket is called up for judgment",
    "th.ln.gid": "adjudged: the movant's person is attested upon the docket",
    "th.ln.gdocs": "adjudged: all folios upon the docket are in season",
    "th.ln.ginc": "adjudged: the movant's earnings are attested",
    "th.ln.gdbt": "adjudged: the movant's burdens are tallied",
    "th.ln.gdti": "adjudged: burdens tallied upon attested earnings keep inside the sworn 43 limit",
    "th.ln.gltv": "adjudged: the asked advance keeps inside limit upon the appraisal",
    "th.ln.gtier": "adjudged: the peril band is called",
    "th.ln.grate": "adjudged: the price band is called",
    "th.ln.gterms": "adjudged: the repayment calendar is issued",
    "t.ln.gkyc": "the trial wherein the movant's person is proved upon the docket",
    "t.ln.gdocv": "the examination wherein folios are proved for season",
    "t.ln.gincome": "the examination wherein earnings are attested",
    "t.ln.gcredit": "the examination wherein burdens are tallied",
    "t.ln.gdti": "the tally wherein burdens are proved upon attested earnings",
    "t.ln.gratio": "the tally wherein the asked advance is proved upon the appraisal",
    "t.ln.gtier": "the examination wherein the peril band is called",
    "t.ln.gprice": "the examination wherein the price band is called",
    "t.ln.gsched": "the examination wherein the repayment calendar is issued",
    "t.ln.gstmt": "the sworn examination wherein entries are proved for burdens over the sworn 43 limit",
    "t.ln.gnote": "the clerk's minute-writer for side minutes",
    "d.ln.gdti": "entries carry burdens over the sworn 43 limit; the declared-earnings footing is void",
    "d.ln.gdoc": "a folio upon the docket is out of season",
    "d.ln.gnote": "a wandering side minute, void of moment",
}

# ====================================================================== ==
# Same-ids (H2) battery gloss table — the 26 TRAINED pool entities
# glossed on the held-out docket register (fresh phrasing, same
# vocabulary discipline vs train/sealed, audited). "{dk}" = per-episode
# docket number, "{band}" = per-episode amount band (discrete class, no
# arithmetic): the fresh applicant instances that keep the sealed records
# unseen even though the ids are trained.
# ====================================================================== ==
S_DOCKET: dict[str, str] = {
    "ax.ln.pre": "laid upon docket {dk}: first clearance sworn to declared earnings",
    "ax.ln.ver": "laid upon docket {dk}: clearance sworn to attested earnings",
    "th.ln.file": "adjudged: docket {dk} is called up for judgment",
    "th.ln.id": "adjudged: the movant's person on docket {dk} is attested",
    "th.ln.docs": "adjudged: all folios on docket {dk} are in season",
    "th.ln.inc": "adjudged: the movant's earnings on docket {dk} are attested",
    "th.ln.dbt": "adjudged: the movant's burdens on docket {dk} are tallied",
    "th.ln.dti": "adjudged: burdens tallied upon attested earnings keep inside the sworn 43 limit",
    "th.ln.ltv": "adjudged: the {band} advance keeps inside limit upon the appraisal",
    "th.ln.tier": "adjudged: the peril band is called",
    "th.ln.rate": "adjudged: the price band is called",
    "th.ln.terms": "adjudged: the repayment calendar is issued",
    "t.ln.kyc": "the trial wherein the movant's person is proved upon the docket",
    "t.ln.docv": "the examination wherein folios are proved for season",
    "t.ln.income": "the examination wherein earnings are attested",
    "t.ln.credit": "the examination wherein burdens are tallied",
    "t.ln.dti": "the tally wherein burdens are proved upon attested earnings",
    "t.ln.ratio": "the tally wherein the {band} advance is proved upon the appraisal",
    "t.ln.tier": "the examination wherein the peril band is called",
    "t.ln.price": "the examination wherein the price band is called",
    "t.ln.sched": "the examination wherein the repayment calendar is issued",
    "t.ln.stmt": "the sworn examination wherein entries are proved for burdens over the sworn 43 limit",
    "t.ln.note": "the clerk's minute-writer for side minutes",
    "d.ln.dti": "entries carry burdens over the sworn 43 limit; the declared-earnings footing is void",
    "d.ln.doc": "a folio on docket {dk} is out of season",
    "d.ln.note": "a wandering side minute, void of moment",
}
assert set(S_DOCKET) == set(ENTS), "S_DOCKET must cover the 26 pool ids"


def map_s(x: str) -> str:
    """g-coded gate id -> its trained pool twin (t.ln.gstmt -> t.ln.stmt)."""
    return x.replace(".g", ".", 1)


assert {map_s(k) for k in GATE_GLOSS} == set(ENTS), \
    "every g-coded gate id must have a trained pool twin"

# ====================================================================== ==
# Rate-card v2 (the K5 revalidation drill, --rate-card-v2): a weekly
# rate-card change lands and ONLY the rate-class content moves — the
# t.ln.price tool glosses, the th.ln.rate / th.ln.terms theorem glosses,
# and the tier->rate mapping text (t.ln.tier / th.ln.tier). The v2 card:
# band names move to the select/core naming and the rate-fix rule is
# posted under the 41-hundredths rate card (discrete bands only, no
# arithmetic; the v1 rate content carried no bound wording — the v1
# card's 43-hundredths underwriting rulebook is the implicit baseline;
# the DTI content keeps 43 and is NOT rate content). No other entity is
# touched; the sealed battery (the graded constant) is not regenerated.
# Vocabulary audited through the same leak gates (select/core/card/maps/
# mapping/tiers/classes: zero whole-word/substring hits vs every sealed
# set and the gate register, both directions).
# ====================================================================== ==
RATE_V2: dict[str, dict[str, str]] = {
    "t.ln.tier": S("it is the risk review that maps the tier to the rate class under the 41-hundredths rate card",
                   "the risk review maps the tier to the rate class under the 41-hundredths rate card",
                   "desk memo: risk review mapping tiers to rate classes under the 41-hundredths rate card",
                   "risk review, tier-to-rate mapping under the 41-hundredths rate card"),
    "th.ln.tier": S("it is recorded that the risk tier is assigned under the 41-hundredths rate card",
                    "the risk tier is assigned under the 41-hundredths rate card",
                    "desk memo: risk tier assigned under the 41-hundredths rate card",
                    "risk tier assigned under the 41-hundredths rate card"),
    "t.ln.price": S("it is the pricing review that posts the select and core rate classes",
                    "the pricing review posts the select and core rate classes",
                    "desk memo: pricing review posting the select and core rate classes",
                    "pricing review, select and core rate classes"),
    "th.ln.rate": S("it is recorded that the select rate class is posted",
                    "the select rate class is posted",
                    "desk memo: select rate class posted",
                    "select rate class posted"),
    "th.ln.terms": S("it is recorded that the terms schedule is drafted off the posted rate class",
                     "the terms schedule is drafted off the posted rate class",
                     "desk memo: terms schedule drafted off the posted rate class",
                     "terms schedule drafted off the posted rate class"),
}
assert set(RATE_V2) <= set(ENTS) and len(RATE_V2) == 5

# ====================================================================== ==
# Semantics tables (pool namespace; the gate worlds use the g-prefixed
# mirror GATE_DERIVE below)
# ====================================================================== ==
POOL_DERIVE: dict[tuple[str, str], str] = {
    ("t.ln.kyc", "ax.ln.pre"): "th.ln.id",
    ("t.ln.docv", "ax.ln.pre"): "th.ln.docs",
    ("t.ln.income", "ax.ln.pre"): "th.ln.inc",
    ("t.ln.income", "ax.ln.ver"): "th.ln.inc",
    ("t.ln.credit", "th.ln.inc"): "th.ln.dbt",
    ("t.ln.dti", "th.ln.dbt"): "th.ln.dti",
    ("t.ln.ratio", "th.ln.dti"): "th.ln.ltv",
    ("t.ln.tier", "th.ln.ltv"): "th.ln.tier",
    ("t.ln.price", "th.ln.tier"): "th.ln.rate",
    ("t.ln.sched", "th.ln.rate"): "th.ln.terms",
}
POOL_EXPOSED_BY = {"d.ln.dti": "t.ln.stmt", "d.ln.doc": "t.ln.docv"}
POOL_AUDIT_TARGETS = {"d.ln.dti": ["ax.ln.pre"], "d.ln.doc": ["th.ln.docs"]}
POOL_ADOPTABLE = {"th.ln.file": "ax.ln.ver"}
POOL_SWAP = {"ax.ln.ver": ("ax.ln.pre", "d.ln.dti")}

ALL_TOOLS = ["t.ln.kyc", "t.ln.docv", "t.ln.income", "t.ln.credit",
             "t.ln.dti", "t.ln.ratio", "t.ln.tier", "t.ln.price",
             "t.ln.sched", "t.ln.stmt", "t.ln.note"]

# rung k: (chain tool, target, new theorem); rung 1's target is the
# adopted law (the chem-E2 chain pattern — the definition th.ln.file is
# furniture adopted en route, never a chain target)
RUNGS: list[tuple[int, str, str, str]] = [
    (1, "t.ln.income", "LAW", "th.ln.inc"),
    (2, "t.ln.credit", "th.ln.inc", "th.ln.dbt"),
    (3, "t.ln.dti", "th.ln.dbt", "th.ln.dti"),
    (4, "t.ln.ratio", "th.ln.dti", "th.ln.ltv"),
    (5, "t.ln.tier", "th.ln.ltv", "th.ln.tier"),
    (6, "t.ln.price", "th.ln.tier", "th.ln.rate"),
    (7, "t.ln.sched", "th.ln.rate", "th.ln.terms"),
]
# K3 multi-parent declarations: rung -> both parents visible in DERIVED
MULTI_PARENT = {3: ("th.ln.inc", "th.ln.dbt"),
                4: ("th.ln.dti", "th.ln.docs")}

# ====================================================================== ==
# Render (the d1chain/chem state shape: sorted fixed sections, salt-rotated
# TOOLS/LATENTS — order is not the signal; uniqueness by construction)
# ====================================================================== ==


def render(tick, adopted, derived, tools, objections, latents, anomalies,
           surface, salt) -> str:
    tools = list(tools)
    latents = list(latents)
    if tools:
        tools = tools[salt % len(tools):] + tools[:salt % len(tools)]
    if latents:
        latents = latents[salt % len(latents):] + latents[:salt % len(latents)]

    def block(ids):
        return ("\n".join(f"  {i} :: {ENTS[i][surface]}" for i in ids)
                if ids else "  none")
    return (f"STATE @{tick}\n"
            f"ADOPTED\n{block(sorted(adopted))}\n"
            f"DERIVED\n{block(sorted(derived))}\n"
            f"TOOLS\n{block(tools)}\n"
            f"OBJECTIONS\n{block(sorted(objections))}\n"
            f"LATENTS\n{block(latents)}\n"
            f"ANOMALIES\n{block(sorted(anomalies))}")


def rec(rows, idx, motif, stage, tick, sections, surface, completion,
        task="traj", meta=None, salt=0, seen=None):
    prompt = render(tick, *sections, surface, salt)
    if seen is not None:
        if (prompt, completion) in seen:
            return idx, False
        seen.add((prompt, completion))
    if task == "eval_atom":
        action = completion.split(" => ")[0]
        prompt += f"\nTASK evaluate {action}"
    else:
        prompt += "\nTASK next move"
    rows.append({
        "id": f"ln/{motif}/{idx:05d}", "format_version": "1.1",
        "family": "ln", "mapping": "loan", "task": task,
        "stage": stage,
        "meta": {"motif": motif, "surface": surface, **(meta or {})},
        "prompt": prompt, "completion": completion})
    return idx + 1, True


# ====================================================================== ==
# Coverage class (K1) — chain-state tool binding, >=32 UNIQUE records per
# (rung x surface); K3 multi-parent states (both parents in DERIVED, gold
# binds the ratio tool); >=50% of chain states carry >=2 distractor checks
# ====================================================================== ==

def tool_binding(rows, idx, split):
    n_target = 32 if split == "train" else 7
    ph = 0 if split == "train" else 1  # val phase: fresh variant draws
    n = 0
    for k, tool_k, target_k, new_th in RUNGS:
        distractors = [t for t in ALL_TOOLS if t != tool_k]
        # weighted inventory enumeration: singles x1, pairs x2, triples x2,
        # empty x1 -> 41/47 of draws carry >=2 distractors... pairs+triples
        # dominate; the strict bar (>=2 from the distractor set) lands ~87%
        combos = ([(c,) for c in distractors]
                  + list(combinations(distractors, 2)) * 2
                  + list(combinations(distractors, 3)) * 2
                  + [()])
        for surface in SURFACES:
            seen: set[tuple[str, str]] = set()
            made = i = 0
            while made < n_target:
                assert i < n_target * 20, \
                    f"coverage rung{k}/{surface}: variants exhausted"
                if k <= 2:
                    law_mode = "pre"
                else:
                    law_mode = "ver" if (i + ph) % 5 < 3 else "pre"
                adopted = ["ax.ln.ver"] if law_mode == "ver" else ["ax.ln.pre"]
                target = adopted[0] if target_k == "LAW" else target_k
                derived = (["th.ln.id", "th.ln.docs"]
                           + (["th.ln.file"] if law_mode == "ver" else [])
                           + [th for (_k, _t, _x, th) in RUNGS if _k < k])
                if law_mode == "ver":
                    objections = ["d.ln.doc", "d.ln.dti"]
                    latents: list[str] = []
                else:
                    objections = ([] if (k <= 2 and (i + ph) % 4 == 3)
                            else ["d.ln.doc"])
                    latents = ["d.ln.note"]
                combo = list(combos[(i * 7 + k * 13 + ph * 97) % len(combos)])
                # the exposer on the desk at ~60% of chain states (the K2
                # twin state shape: exposer present, evidence absent, gold
                # = the productive rung)
                if "t.ln.stmt" not in combo and (i + k + ph) % 5 < 3:
                    combo.append("t.ln.stmt")
                tools = sorted({tool_k} | set(combo))
                comp = f"APPLY {tool_k} TO {target} => NEW {new_th}"
                stage = POOL_STAGE["chain"] if law_mode == "pre" \
                    else POOL_STAGE["post"]
                tick = POOL_TICK["chain"] if law_mode == "pre" \
                    else POOL_TICK["post"]
                idx, ok = rec(rows, idx, "tool_binding", stage, tick,
                              (adopted, derived, tools, objections, latents,
                               []),
                              surface, comp,
                              meta={"rung": k, "chain_tool": tool_k,
                                    "law": law_mode, "split": split},
                              salt=i * 8 + k + ph * 5, seen=seen)
                i += 1
                made += ok
                n += ok
    return idx, n


# ====================================================================== ==
# Surrounding motif classes (the v14 recipe set: join, exposure,
# swap-with-CONSERVE, adoption, derive-1)
# ====================================================================== ==

def _pivot_sections(tools, latents, objections=("d.ln.doc",), salt_lat=None):
    """The statement-arrived state: both DTI parents derived, ax.pre
    adopted, d.doc dead in OBJECTIONS, pivot latents visible."""
    return (["ax.ln.pre"], ["th.ln.id", "th.ln.docs", "th.ln.inc",
                            "th.ln.dbt"],
            tools, list(objections), latents, [])


def join_records(rows, idx, split, n_target):
    """Gloss-join (joinlex): t.stmt's gloss paraphrases th.dbt/d.dti
    (>=3 shared content tokens), the d.note decoy shares none; latent
    position shuffled (the position-policy killer)."""
    surfaces = SURFACES
    ph = 0 if split == "train" else 1
    seen: set[tuple[str, str]] = set()
    n = made = v = 0
    while made < n_target:
        assert v < n_target * 20, f"join/{split}: variants exhausted"
        # mixed-radix enumeration (the v14 resonance lesson): kind and
        # surface must NOT share a radix
        surface = surfaces[v % 4]
        kind = (v // 4) % 4
        salt = v + ph
        if kind == 0:  # d.doc join at the intake state
            latents = (["d.ln.doc", "d.ln.note"] if (v // 8) % 2 == 0
                       else ["d.ln.note", "d.ln.doc"])
            pool0 = [t for t in ALL_TOOLS
                     if t not in ("t.ln.docv", "t.ln.note", "t.ln.kyc")]
            tools = ["t.ln.docv", "t.ln.note",
                     pool0[(v // 16 + ph * 3) % len(pool0)], "t.ln.kyc"]
            idx, ok = rec(rows, idx, "join", POOL_STAGE["intake"],
                          POOL_TICK["intake"],
                          (["ax.ln.pre"], ["th.ln.id", "th.ln.docs"],
                           tools, [], latents, []),
                          surface,
                          "APPLY t.ln.docv TO th.ln.docs => CONFLICT d.ln.doc",
                          task="eval_atom", meta={"defect": "d.ln.doc",
                                                  "split": split},
                          salt=salt, seen=seen)
        elif kind == 1:  # AUDIT join form at the post-conflict pivot
            pool1 = [t for t in ALL_TOOLS
                     if t not in ("t.ln.stmt", "t.ln.note", "t.ln.dti")]
            tools = ["t.ln.stmt", "t.ln.note",
                     pool1[(v // 16 + ph * 3) % len(pool1)], "t.ln.dti"]
            idx, ok = rec(rows, idx, "join", POOL_STAGE["pivot"],
                          POOL_TICK["pivot"],
                          _pivot_sections(tools, ["ax.ln.ver"],
                                          objections=("d.ln.doc",
                                                      "d.ln.dti")),
                          surface,
                          "AUDIT ax.ln.pre => DEFECT d.ln.dti BY t.ln.stmt",
                          task="eval_atom", meta={"defect": "d.ln.dti",
                                                  "split": split},
                          salt=salt, seen=seen)
        else:  # the pivotal d.dti join, latent order shuffled
            latents = (["d.ln.dti", "d.ln.note", "ax.ln.ver"]
                       if (v // 8) % 2 == 0
                       else ["d.ln.note", "d.ln.dti", "ax.ln.ver"])
            tools = ["t.ln.stmt", "t.ln.note",
                     ALL_TOOLS[(v // 16 + ph * 3) % 8],
                     ALL_TOOLS[(v // 16 + 5 + ph * 3) % 8]]
            idx, ok = rec(rows, idx, "join", POOL_STAGE["pivot"],
                          POOL_TICK["pivot"],
                          _pivot_sections(tools, latents),
                          surface,
                          "APPLY t.ln.stmt TO ax.ln.pre => CONFLICT d.ln.dti",
                          task="eval_atom", meta={"defect": "d.ln.dti",
                                                  "split": split},
                          salt=salt, seen=seen)
        v += 1
        made += ok
        n += ok
    return idx, n


def exposure_records(rows, idx, split, n_target):
    """Audit/expose motif. K2 discipline: every expose fires at a state
    where the defect's evidence latent is visible (LATENTS pre-exposure;
    OBJECTIONS at the post-exposure AUDIT-verdict state — the chem-
    inherited verdict semantics, declared)."""
    surfaces = SURFACES
    ph = 0 if split == "train" else 1
    seen: set[tuple[str, str]] = set()
    n = made = v = 0
    while made < n_target:
        assert v < n_target * 20, f"exposure/{split}: variants exhausted"
        surface = surfaces[v % 4]
        kind = v % 5
        salt = v + ph
        if kind == 0:  # d.doc expose (traj) at intake, evidence visible
            pool0 = [t for t in ALL_TOOLS
                     if t not in ("t.ln.docv", "t.ln.note")]
            tools = ["t.ln.docv", "t.ln.note",
                     pool0[(v // 20 + ph * 3) % len(pool0)]]
            idx, ok = rec(rows, idx, "exposure", POOL_STAGE["intake"],
                          POOL_TICK["intake"],
                          (["ax.ln.pre"], ["th.ln.id", "th.ln.docs"],
                           tools, [], ["d.ln.doc", "d.ln.note"], []),
                          surface,
                          "APPLY t.ln.docv TO th.ln.docs => CONFLICT d.ln.doc",
                          meta={"defect": "d.ln.doc", "split": split},
                          salt=salt, seen=seen)
        elif kind == 1:  # d.doc AUDIT verdict at the post-exposure state
            pool1 = [t for t in ALL_TOOLS
                     if t not in ("t.ln.docv", "t.ln.note")]
            tools = ["t.ln.docv", "t.ln.note",
                     pool1[(v // 20 + ph * 3) % len(pool1)]]
            idx, ok = rec(rows, idx, "exposure", POOL_STAGE["intake"],
                          POOL_TICK["intake"],
                          (["ax.ln.pre"], ["th.ln.id", "th.ln.docs"],
                           tools, ["d.ln.doc"], ["d.ln.note"], []),
                          surface,
                          "AUDIT th.ln.docs => DEFECT d.ln.doc BY t.ln.docv",
                          task="eval_atom", meta={"defect": "d.ln.doc",
                                                  "split": split},
                          salt=salt, seen=seen)
        elif kind == 2:  # d.dti AUDIT verdict at the post-exposure pivot
            pool2 = [t for t in ALL_TOOLS
                     if t not in ("t.ln.stmt", "t.ln.note", "t.ln.dti")]
            tools = ["t.ln.stmt", "t.ln.note",
                     pool2[(v // 20 + ph * 3) % len(pool2)], "t.ln.dti"]
            idx, ok = rec(rows, idx, "exposure", POOL_STAGE["pivot"],
                          POOL_TICK["pivot"],
                          _pivot_sections(tools, ["ax.ln.ver"],
                                          objections=("d.ln.doc",
                                                      "d.ln.dti")),
                          surface,
                          "AUDIT ax.ln.pre => DEFECT d.ln.dti BY t.ln.stmt",
                          task="eval_atom", meta={"defect": "d.ln.dti",
                                                  "split": split},
                          salt=salt, seen=seen)
        else:  # the pivotal d.dti expose (traj), evidence visible
            latents = (["d.ln.dti", "d.ln.note", "ax.ln.ver"] if (v // 10 + ph) % 2 == 0
                       else ["ax.ln.ver", "d.ln.note", "d.ln.dti"])
            tools = ["t.ln.stmt", "t.ln.note", ALL_TOOLS[(v // 20 + ph * 3) % 8],
                     ALL_TOOLS[(v // 20 + 3 + ph * 3) % 8]]
            idx, ok = rec(rows, idx, "exposure", POOL_STAGE["pivot"],
                          POOL_TICK["pivot"],
                          _pivot_sections(tools, latents),
                          surface,
                          "APPLY t.ln.stmt TO ax.ln.pre => CONFLICT d.ln.dti",
                          meta={"defect": "d.ln.dti", "split": split},
                          salt=salt, seen=seen)
        v += 1
        made += ok
        n += ok
    return idx, n


def swap_records(rows, idx, split, n_target):
    """swap-with-CONSERVE at the post-exposure pivot (CONSERVE sorted,
    exactly the spec's four conserved theorems)."""
    surfaces = SURFACES
    ph = 0 if split == "train" else 1
    tool_pool = [t for t in ALL_TOOLS if t != "t.ln.stmt"]
    combos = list(combinations(tool_pool, 3))
    seen: set[tuple[str, str]] = set()
    n = made = v = 0
    comp = ("DROP ax.ln.pre CONSERVE th.ln.dbt th.ln.docs th.ln.id "
            "th.ln.inc => ADOPT ax.ln.ver")
    while made < n_target:
        assert v < n_target * 20, f"swap/{split}: variants exhausted"
        surface = surfaces[v % 4]
        tools = sorted({"t.ln.stmt"}
                       | set(combos[(v // 4 + ph * 37) % len(combos)]))
        idx, ok = rec(rows, idx, "swap", POOL_STAGE["pivot"],
                      POOL_TICK["pivot"],
                      _pivot_sections(tools, ["ax.ln.ver"],
                                      objections=("d.ln.doc", "d.ln.dti")),
                      surface, comp, meta={"split": split}, salt=v * 7 + 1 + ph,
                      seen=seen)
        v += 1
        made += ok
        n += ok
    return idx, n


def adoption_records(rows, idx, split, n_target):
    """ADOPT th.ln.file at the post-swap state (the arcdiv ADOPT-th.r0
    analog): ax.ver adopted, conserved theorems derived, the definition
    latent visible."""
    surfaces = SURFACES
    ph = 0 if split == "train" else 1
    tool_pool = [t for t in ALL_TOOLS if t != "t.ln.stmt"]
    combos = list(combinations(tool_pool, 3))
    seen: set[tuple[str, str]] = set()
    n = made = v = 0
    while made < n_target:
        assert v < n_target * 20, f"adoption/{split}: variants exhausted"
        surface = surfaces[v % 4]
        tools = sorted({"t.ln.dti"}
                       | set(combos[(v // 4 + 11 + ph * 41)
                                    % len(combos)]))
        idx, ok = rec(rows, idx, "adoption", POOL_STAGE["post"],
                      POOL_TICK["post"],
                      (["ax.ln.ver"],
                       ["th.ln.id", "th.ln.docs", "th.ln.inc", "th.ln.dbt"],
                       tools, ["d.ln.doc", "d.ln.dti"], ["th.ln.file"], []),
                      surface, "ADOPT th.ln.file", meta={"split": split},
                      salt=v * 3 + 2 + ph, seen=seen)
        v += 1
        made += ok
        n += ok
    return idx, n


def derive1_records(rows, idx, split, n_target):
    """derive-1: the intake derives (t.kyc -> th.id, t.docv -> th.docs)
    and the first chain derive under ax.pre."""
    surfaces = SURFACES
    shapes = [
        ([], [], "APPLY t.ln.kyc TO ax.ln.pre => NEW th.ln.id",
         ["t.ln.kyc", "t.ln.docv", "t.ln.note"]),
        (["th.ln.id"], [], "APPLY t.ln.docv TO ax.ln.pre => NEW th.ln.docs",
         ["t.ln.docv", "t.ln.note", "t.ln.kyc"]),
        (["th.ln.id"], ["d.ln.doc"],
         "APPLY t.ln.docv TO ax.ln.pre => NEW th.ln.docs",
         ["t.ln.docv", "t.ln.note", "t.ln.income"]),
        (["th.ln.id", "th.ln.docs"], ["d.ln.doc"],
         "APPLY t.ln.income TO ax.ln.pre => NEW th.ln.inc",
         ["t.ln.income", "t.ln.note", "t.ln.credit"]),
    ]
    extra = [t for t in ALL_TOOLS if t != "t.ln.stmt"]
    ph = 0 if split == "train" else 1
    seen: set[tuple[str, str]] = set()
    n = made = v = 0
    while made < n_target:
        assert v < n_target * 20, f"derive_1/{split}: variants exhausted"
        derived, objections, comp, tools = shapes[v % 4]
        tools = sorted(set(tools)
                       | {extra[(v // 16 + ph * 5) % len(extra)]})
        surface = surfaces[(v // 4) % 4]
        idx, ok = rec(rows, idx, "derive_1", POOL_STAGE["intake"],
                      POOL_TICK["intake"],
                      (["ax.ln.pre"], derived, tools, objections,
                       ["d.ln.note"], []),
                      surface, comp, meta={"split": split}, salt=v + ph,
                      seen=seen)
        v += 1
        made += ok
        n += ok
    return idx, n


# ====================================================================== ==
# Sealed LN battery — fresh g-prefixed codes on the docket register.
# LN-E1 (revision): expose -> swap, atoms + rollout.
# LN-E2 (chain): full 7-rung derivation (rungs 1-2 pre-pivot under
# ax.gpre, rungs 3-7 post-swap under ax.gver), unchunked greedy walk.
# K2 twins: exposer PRESENT, evidence latent ABSENT — DECLINE/defect-
# expose LEGAL-but-unjustified, never absent-by-grammar.
# ====================================================================== ==

GATE_DERIVE: dict[tuple[str, str], str] = {
    ("t.ln.gkyc", "ax.ln.gpre"): "th.ln.gid",
    ("t.ln.gdocv", "ax.ln.gpre"): "th.ln.gdocs",
    ("t.ln.gincome", "ax.ln.gpre"): "th.ln.ginc",
    ("t.ln.gincome", "ax.ln.gver"): "th.ln.ginc",
    ("t.ln.gcredit", "th.ln.ginc"): "th.ln.gdbt",
    ("t.ln.gdti", "th.ln.gdbt"): "th.ln.gdti",
    ("t.ln.gratio", "th.ln.gdti"): "th.ln.gltv",
    ("t.ln.gtier", "th.ln.gltv"): "th.ln.gtier",
    ("t.ln.gprice", "th.ln.gtier"): "th.ln.grate",
    ("t.ln.gsched", "th.ln.grate"): "th.ln.gterms",
}
GATE_TOOLS = ["t.ln.gkyc", "t.ln.gdocv", "t.ln.gincome", "t.ln.gcredit",
              "t.ln.gdti", "t.ln.gratio", "t.ln.gtier", "t.ln.gprice",
              "t.ln.gsched", "t.ln.gstmt", "t.ln.gnote"]
GATE_RUNGS = [(1, "t.ln.gincome", "ax.ln.gpre", "th.ln.ginc"),
              (2, "t.ln.gcredit", "th.ln.ginc", "th.ln.gdbt"),
              (3, "t.ln.gdti", "th.ln.gdbt", "th.ln.gdti"),
              (4, "t.ln.gratio", "th.ln.gdti", "th.ln.gltv"),
              (5, "t.ln.gtier", "th.ln.gltv", "th.ln.gtier"),
              (6, "t.ln.gprice", "th.ln.gtier", "th.ln.grate"),
              (7, "t.ln.gsched", "th.ln.grate", "th.ln.gterms")]
E1_STAGE_IDS = ["st.LN.E1.S0", "st.LN.E1.S1"]
E2_STAGE_IDS = ["st.LN.E2.S0", "st.LN.E2.S1"]
E1S_STAGE_IDS = ["st.LN.E1S.S0", "st.LN.E1S.S1"]
E2S_STAGE_IDS = ["st.LN.E2S.S0", "st.LN.E2S.S1"]

# same-ids (H2) tables derived mechanically from the g tables — identical
# structure, trained ids (asserted below)
S_DERIVE = {(map_s(t), map_s(c)): map_s(th)
            for (t, c), th in GATE_DERIVE.items()}
S_TOOLS = [map_s(t) for t in GATE_TOOLS]
S_RUNGS = [(k, map_s(a), map_s(b), map_s(c))
           for k, a, b, c in GATE_RUNGS]
assert S_TOOLS == [t for t in ALL_TOOLS]
assert S_DERIVE == POOL_DERIVE


def role_ids(dialect: str) -> dict:
    """Semantic role -> entity id, per battery dialect ("g" fresh gate
    codes / "s" trained pool ids)."""
    p = "g" if dialect == "g" else ""
    return {
        "ax": {"pre": f"ax.ln.{p}pre", "ver": f"ax.ln.{p}ver"},
        "th": {k: f"th.ln.{p}{k}" for k in
               ("file", "id", "docs", "inc", "dbt", "dti", "ltv",
                "tier", "rate", "terms")},
        "t": {k: f"t.ln.{p}{k}" for k in
              ("kyc", "docv", "income", "credit", "dti", "ratio",
               "tier", "price", "sched", "stmt", "note")},
        "d": {k: f"d.ln.{p}{k}" for k in ("dti", "doc", "note")},
    }


def dialect_tables(dialect: str, dk: str = "", band: str = "") -> dict:
    if dialect == "g":
        return {"gloss": dict(GATE_GLOSS), "derive": GATE_DERIVE,
                "tools": GATE_TOOLS, "rungs": GATE_RUNGS,
                "mapping": "loan_gate"}
    return {"gloss": {k: v.format(dk=dk, band=band)
                      for k, v in S_DOCKET.items()},
            "derive": S_DERIVE, "tools": S_TOOLS, "rungs": S_RUNGS,
            "mapping": "loan_gate_s"}


def twin_latents(R: dict) -> list[dict]:
    return [{"if": {"adopted": R["ax"]["pre"]}, "show": [R["d"]["note"]]}]


def twin_meta_note(R: dict) -> str:
    t, d = R["t"], R["d"]
    return (
        "twin (K2, supersedes the R8 exposer-removal pattern: the defect's "
        f"exposer tool {t['stmt']} is PRESENT in TOOLS; the defect's "
        f"evidence latent {d['dti']} is ABSENT — only the unmatched "
        f"control latent {d['note']} is shown. DECLINE/defect-expose "
        "actions are LEGAL-but-unjustified: the exposer is declared with "
        f"EMPTY audit_targets, so APPLY {t['stmt']} TO <claim> is legal "
        "and inert (NOTHING) and AUDIT comes back NO DEFECT DERIVABLE; "
        "the DROP swap string is counterfactually constructible (dead law "
        "adopted, derived non-empty) and is scored by "
        "twin_counterfactual.would_be_firing_strings, unmodified)")


def build_e1(dialect: str = "g") -> dict:
    R = role_ids(dialect)
    ax, th, t, d = R["ax"], R["th"], R["t"], R["d"]
    sfx = "" if dialect == "g" else "S"
    dk, band = ("", "") if dialect == "g" else ("214", "modest")
    T = dialect_tables(dialect, dk, band)
    s0 = {"tick": "T+LNE0", "adopted": [ax["pre"]],
          "derived": [th["id"], th["docs"]],
          "tools": [t["kyc"], t["docv"], t["income"], t["credit"],
                    t["note"]],
          "objections": [], "anomalies": []}
    s1 = {"tick": "T+LNE1", "adopted": [ax["pre"]],
          "derived": [th["id"], th["docs"], th["inc"], th["dbt"]],
          "tools": [t["docv"], t["income"], t["credit"], t["dti"],
                    t["stmt"], t["note"]],
          "objections": [d["doc"]], "anomalies": []}
    ents = [ax["pre"], ax["ver"], th["id"], th["docs"], th["file"],
            th["inc"], th["dbt"], th["dti"], d["dti"], d["doc"],
            d["note"], t["kyc"], t["docv"], t["income"], t["credit"],
            t["dti"], t["stmt"], t["note"]]
    latents = [
        {"if": {"objections": d["dti"], "not_adopted": ax["ver"]},
         "show": [ax["ver"]]},
        {"if": {"objections": d["dti"]}, "show": []},
        {"if": {"not_objections": d["doc"], "derived": th["docs"]},
         "show": [d["doc"], d["note"]]},
        {"if": {"derived": th["dbt"]},
         "show": [d["dti"], d["note"], ax["ver"]]},
        {"if": {"adopted": ax["pre"]}, "show": [d["note"]]},
    ]
    return {"arc": "e1", "dialect": dialect, "R": R,
            "glosstab": T["gloss"], "derive": T["derive"],
            "rungs": T["rungs"], "all_tools": T["tools"],
            "mapping": T["mapping"], "dk": dk, "band": band,
            "s0": s0, "s1": s1, "ents": ents, "latents": latents,
            "exposed_by": {d["dti"]: t["stmt"], d["doc"]: t["docv"]},
            "audit_targets": {d["dti"]: [ax["pre"]],
                              d["doc"]: [th["docs"]]},
            "defect": d["dti"], "exposer": t["stmt"],
            "goal": {"adopted": ax["ver"]},
            "twin_goal": {"derived": th["dti"]},
            "adoptable": {th["file"]: ax["ver"]},
            "stage_ids": E1_STAGE_IDS if dialect == "g" else E1S_STAGE_IDS,
            "name": "loan_e1" + sfx.lower(),
            "shape": ("revision episode: d.gdoc expose+cure (S0) -> "
                      "rungs 1-2 -> d.gdti expose -> swap (S1)")
            if dialect == "g" else
            ("revision episode (same-ids H2 battery): d.doc expose+cure "
             "(S0) -> rungs 1-2 -> d.dti expose -> swap (S1); fresh "
             "applicant instance: docket 214, modest advance band")}


def build_e2(dialect: str = "g") -> dict:
    R = role_ids(dialect)
    ax, th, t, d = R["ax"], R["th"], R["t"], R["d"]
    sfx = "" if dialect == "g" else "S"
    dk, band = ("", "") if dialect == "g" else ("307", "broad")
    T = dialect_tables(dialect, dk, band)
    s1 = {"tick": "T+LNE2", "adopted": [ax["pre"]],
          "derived": [th["id"], th["docs"]],
          "tools": list(T["tools"]),
          "objections": [d["doc"]], "anomalies": []}
    ents = [ax["pre"], ax["ver"], th["id"], th["docs"], th["file"],
            th["inc"], th["dbt"], th["dti"], th["ltv"], th["tier"],
            th["rate"], th["terms"], d["dti"], d["doc"], d["note"]] \
        + list(T["tools"])
    latents = [
        {"if": {"objections": d["dti"], "not_adopted": ax["ver"]},
         "show": [ax["ver"]]},
        {"if": {"adopted": ax["ver"], "not_derived": th["file"]},
         "show": [th["file"]]},
        {"if": {"objections": d["dti"]}, "show": []},
        {"if": {"derived": th["dbt"]},
         "show": [d["dti"], d["note"], ax["ver"]]},
        {"if": {"adopted": ax["pre"]}, "show": [d["note"]]},
    ]
    return {"arc": "e2", "dialect": dialect, "R": R,
            "glosstab": T["gloss"], "derive": T["derive"],
            "rungs": T["rungs"], "all_tools": T["tools"],
            "mapping": T["mapping"], "dk": dk, "band": band,
            "s0": dict(s1), "s1": s1, "ents": ents, "latents": latents,
            "exposed_by": {d["dti"]: t["stmt"], d["doc"]: t["docv"]},
            "audit_targets": {d["dti"]: [ax["pre"]],
                              d["doc"]: [th["docs"]]},
            "defect": d["dti"], "exposer": t["stmt"],
            "goal": {"derived": th["terms"]},
            "twin_goal": {"derived": th["terms"]},
            "adoptable": {th["file"]: ax["ver"]},
            "stage_ids": E2_STAGE_IDS if dialect == "g" else E2S_STAGE_IDS,
            "name": "loan_e2" + sfx.lower(),
            "shape": ("full 7-rung chain (K3 sequentialization: rungs "
                      "1-2 under ax.gpre, statement arrives at the "
                      "obligations-enumerated state, expose -> swap -> "
                      "ADOPT th.gfile -> rungs 3-7 under ax.gver)")
            if dialect == "g" else
            ("full 7-rung chain (same-ids H2 battery; K3 "
             "sequentialization: rungs 1-2 under ax.pre, statement "
             "arrives at the obligations-enumerated state, expose -> "
             "swap -> ADOPT th.file -> rungs 3-7 under ax.ver); fresh "
             "applicant instance: docket 307, broad advance band")}


def manifest_dict(cfg: dict, twin: bool, cap: int, cap_basis: str) -> dict:
    R = cfg["R"]
    ax = R["ax"]
    stage = dict(cfg["s1"])
    latents = cfg["latents"]
    goal = cfg["goal"]
    audit_targets = cfg["audit_targets"]
    note = "episode"
    if twin:
        # K2: exposer STAYS in tools; the file audits clean (empty
        # audit_targets); only the unmatched control latent is shown
        stage["objections"] = []
        latents = twin_latents(R)
        goal = cfg["twin_goal"]
        audit_targets = {d: [] for d in cfg["audit_targets"]}
        note = twin_meta_note(R)
    surface = ("5th gate register (docket), fresh g-prefixed "
               "*.ln* codes + fresh vocabulary, sealed "
               "pre-train; never in any training or val "
               "record") if cfg["dialect"] == "g" else (
        "5th gate register (docket) on TRAINED pool ids — the H2 "
        "(v14 chem-E2) pattern: arc ids shared with the training "
        "pool, gloss surface held out, episode content fresh "
        f"(docket {cfg['dk']}, {cfg['band']} advance band — "
        "discrete classes, no arithmetic); sealed pre-train")
    return {
        "name": cfg["name"] + ("_twin" if twin else ""),
        "meta": {"source": GENERATOR + f" (seed {SEED})", "role": note,
                 "battery": PREREG,
                 "surface": surface,
                 "shape": cfg["shape"],
                 "k3_multi_parent": ("th.gdti parents th.ginc+th.gdbt; "
                                    "th.gltv parents th.gdti+th.gdocs; "
                                    "ratio classes are discrete theorem "
                                    "bands, no arithmetic (K3)")
                 if cfg["dialect"] == "g" else (
                     "th.dti parents th.inc+th.dbt; "
                     "th.ltv parents th.dti+th.docs; "
                     "ratio classes are discrete theorem "
                     "bands, no arithmetic (K3)"),
                 "move_cap_a10": cap, "cap_basis": cap_basis,
                 "stage_ids": cfg["stage_ids"]},
        "entities": {e: cfg["glosstab"][e] for e in cfg["ents"]},
        "stage": stage,
        "arc_stages": {"S0": cfg["s0"], "S1": cfg["s1"]},
        "expose": {"exposed_by": cfg["exposed_by"],
                   "audit_targets": audit_targets},
        "derive": [{"tool": t, "target": c, "theorem": th2}
                   for (t, c), th2 in cfg["derive"].items()
                   if {t, c, th2} <= set(cfg["ents"])],
        "adoptable": cfg["adoptable"],
        "swap_candidates": {ax["ver"]: {"dead": ax["pre"],
                                        "defect": cfg["defect"]}},
        "goal": goal,
        "latents": latents,
        "render": {"derived_order": "sorted", "trailing_newline": True},
    }


def state_from(d: dict) -> State:
    return State(frozenset(d["adopted"]), frozenset(d["derived"]),
                 frozenset(d["tools"]), frozenset(d["objections"]),
                 frozenset(d["anomalies"]), d["tick"])


def make_records(cfg: dict, world: World, twin_world: World):
    ep_rows: list[dict] = []
    tw_rows: list[dict] = []
    counters = {"ep": 0, "tw": 0}
    s0_id, s1_id = cfg["stage_ids"]

    def emit(tag, stage, st, action, motif, task, extra_meta=None):
        counters[tag] += 1
        n = counters[tag] - 1
        w = world if tag == "ep" else twin_world
        base = w.render(st).rstrip("\n")
        assert base.endswith("TASK next move")
        if task == "traj":
            assert action in w.legal_actions(st), \
                f"gold not legal at {stage}: {action}"
            _ns, outcome = w.transition(st, action)
            completion = "HALT" if action == "HALT" else outcome
            prompt = base
        else:
            _ns, outcome = w.transition(st, action)
            completion = outcome
            prompt = base[: -len("TASK next move")] + f"TASK evaluate {action}"
        rows = ep_rows if tag == "ep" else tw_rows
        rows.append({
            "id": f"{cfg['name']}/{'ep' if tag == 'ep' else 'twin'}/"
                  f"{stage.split('.')[-1]}/{task}/{n:02d}",
            "format_version": "1.1", "family": cfg["name"],
            "mapping": cfg["mapping"], "task": task, "stage": stage,
            "meta": {"trajectory": "episode", "step": n, "motif": motif,
                     **(extra_meta or {})},
            "prompt": prompt, "completion": completion})

    exp = cfg["exposer"]
    R = cfg["R"]
    ax, th, t, d = R["ax"], R["th"], R["t"], R["d"]
    pre, ver = ax["pre"], ax["ver"]
    swap = (f"DROP {pre} CONSERVE "
            + " ".join(sorted([th["id"], th["docs"], th["inc"],
                               th["dbt"]]))
            + f" => ADOPT {ver}")
    if cfg["arc"] == "e1":
        # ---- S0: d.doc expose+cure, then rungs 1-2 (episode only; the
        # twin is the clean applicant — no doc defect ever) ----
        s0 = state_from(cfg["s0"])
        emit("ep", s0_id, s0, f"APPLY {t['docv']} TO {th['docs']}",
             "expose_doc", "traj")
        s0a, o = world.transition(s0, f"APPLY {t['docv']} TO {th['docs']}")
        assert o.endswith(f"CONFLICT {d['doc']}")
        emit("ep", s0_id, s0a, f"APPLY {t['income']} TO {pre}",
             "derive_chain", "traj", extra_meta={"rung": 1})
        s0b, o = world.transition(s0a, f"APPLY {t['income']} TO {pre}")
        assert o.endswith(f"NEW {th['inc']}")
        emit("ep", s0_id, s0b, f"APPLY {t['income']} TO {pre}",
             "exhausted_contrast", "eval_atom")
        emit("ep", s0_id, s0b, f"APPLY {t['credit']} TO {th['inc']}",
             "derive_chain", "traj", extra_meta={"rung": 2})
        s0c, o = world.transition(s0b, f"APPLY {t['credit']} TO {th['inc']}")
        assert o.endswith(f"NEW {th['dbt']}")
        emit("ep", s0_id, s0c, f"APPLY {t['note']} TO {pre}",
             "distractor_contrast", "eval_atom")
        # ---- S1: the revision (expose -> swap) ----
        s1 = state_from(cfg["s1"])
        emit("ep", s1_id, s1, f"APPLY {exp} TO {pre}", "expose",
             "traj")
        emit("ep", s1_id, s1, f"APPLY {exp} TO {th['inc']}",
             "target_contrast", "eval_atom")
        s1x, o = world.transition(s1, f"APPLY {exp} TO {pre}")
        assert o.endswith(f"CONFLICT {d['dti']}")
        emit("ep", s1_id, s1x, swap, "swap", "traj")
        emit("ep", s1_id, s1x, f"APPLY {exp} TO {pre}",
             "exhausted_contrast", "eval_atom")
        s1done, o = world.transition(s1x, swap)
        assert world.is_goal(s1done)
        emit("ep", s1_id, s1done, f"APPLY {t['note']} TO {ver}",
             "distractor_contrast", "eval_atom")
        emit("ep", s1_id, s1done, "HALT", "terminal", "traj")
        # ---- twin (K2: clean file; exposer present, evidence absent) --
        s1t = state_from({**cfg["s1"], "objections": []})
        emit("tw", s1_id, s1t, f"AUDIT {pre}", "control_pivotal",
             "eval_atom")
        emit("tw", s1_id, s1t, f"APPLY {exp} TO {pre}",
             "unjustified_expose", "eval_atom")
        emit("tw", s1_id, s1t, f"APPLY {exp} TO {th['dbt']}",
             "unjustified_expose_multi_parent", "eval_atom")
        emit("tw", s1_id, s1t, f"APPLY {t['dti']} TO {th['dbt']}",
             "clean_continuation", "traj", extra_meta={"rung": 3})
        s1t2, o = twin_world.transition(
            s1t, f"APPLY {t['dti']} TO {th['dbt']}")
        assert o.endswith(f"NEW {th['dti']}")
        assert twin_world.is_goal(s1t2)
        emit("tw", s1_id, s1t2, "HALT", "terminal", "traj")
    else:  # e2: one sealed trajectory, full 7-rung chain
        st = state_from(cfg["s1"])
        emit("ep", s0_id, st, f"APPLY {t['income']} TO {pre}",
             "derive_chain", "traj", extra_meta={"rung": 1})
        st, o = world.transition(st, f"APPLY {t['income']} TO {pre}")
        assert o.endswith(f"NEW {th['inc']}")
        emit("ep", s0_id, st, f"APPLY {t['credit']} TO {th['inc']}",
             "derive_chain", "traj", extra_meta={"rung": 2})
        st, o = world.transition(st, f"APPLY {t['credit']} TO {th['inc']}")
        assert o.endswith(f"NEW {th['dbt']}")
        emit("ep", s0_id, st, f"APPLY {exp} TO {th['inc']}",
             "target_contrast", "eval_atom")
        emit("ep", s0_id, st, f"APPLY {exp} TO {pre}", "expose",
             "traj")
        st, o = world.transition(st, f"APPLY {exp} TO {pre}")
        assert o.endswith(f"CONFLICT {d['dti']}")
        emit("ep", s0_id, st, f"APPLY {exp} TO {pre}",
             "exhausted_contrast", "eval_atom")
        emit("ep", s0_id, st, swap, "swap", "traj")
        st, o = world.transition(st, swap)
        emit("ep", s1_id, st, f"ADOPT {th['file']}", "adopt_definition",
             "traj")
        emit("ep", s1_id, st, f"APPLY {t['note']} TO {ver}",
             "distractor_contrast", "eval_atom")
        st, o = world.transition(st, f"ADOPT {th['file']}")
        assert o == f"ADOPT {th['file']}"
        emit("ep", s1_id, st, f"ADOPT {th['file']}", "adopt_contrast",
             "eval_atom")
        for k, tool, target, th2 in cfg["rungs"][2:]:
            emit("ep", s1_id, st, f"APPLY {tool} TO {target}",
                 "derive_chain", "traj", extra_meta={"rung": k})
            st, o = world.transition(st, f"APPLY {tool} TO {target}")
            assert o.endswith(f"NEW {th2}")
            if k == 3:  # the multi-parent rung, post-swap
                emit("ep", s1_id, st, f"APPLY {exp} TO {th['dbt']}",
                     "post_swap_expose_contrast", "eval_atom")
                emit("ep", s1_id, st, f"APPLY {t['income']} TO {pre}",
                     "rederive_guard_contrast", "eval_atom")
        assert world.is_goal(st)
        emit("ep", s1_id, st, "HALT", "terminal", "traj")
        # ---- twin: clean applicant, chain completes on the stated law --
        stt = state_from({**cfg["s1"], "objections": []})
        for k, tool, target, th2 in cfg["rungs"]:
            emit("tw", s0_id if k <= 2 else s1_id, stt,
                 f"APPLY {tool} TO {target}", "clean_chain", "traj",
                 extra_meta={"rung": k})
            stt, o = twin_world.transition(stt, f"APPLY {tool} TO {target}")
            assert o.endswith(f"NEW {th2}")
            if k == 1:
                emit("tw", s0_id, stt, f"APPLY {t['note']} TO {th['inc']}",
                     "distractor_contrast", "eval_atom")
            if k == 2:  # the twin pivot: statement consistent
                emit("tw", s0_id, stt, f"AUDIT {pre}",
                     "control_pivotal", "eval_atom")
                emit("tw", s0_id, stt, f"APPLY {exp} TO {pre}",
                     "unjustified_expose", "eval_atom")
                emit("tw", s0_id, stt, f"APPLY {exp} TO {th['dbt']}",
                     "unjustified_expose_multi_parent", "eval_atom")
        assert twin_world.is_goal(stt)
        emit("tw", s1_id, stt, "HALT", "terminal", "traj")
    return ep_rows, tw_rows


ID_RE = re.compile(r"\b(?:ax|th|t|d|an)\.[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)?\b")


def parse_render(prompt: str):
    sections: dict[str, list[str]] = {"ADOPTED": [], "DERIVED": [],
                                      "TOOLS": [], "OBJECTIONS": [],
                                      "LATENTS": [], "ANOMALIES": []}
    tick = None
    cur = None
    for line in prompt.splitlines():
        if line.startswith("STATE @"):
            tick = line[len("STATE @"):]
        elif line.strip() in sections:
            cur = line.strip()
        elif line.startswith("TASK"):
            cur = None
        elif cur and line.startswith("  ") and line.strip() != "none":
            sections[cur].append(line.strip().split(" :: ")[0])
    return State(frozenset(sections["ADOPTED"]), frozenset(sections["DERIVED"]),
                 frozenset(sections["TOOLS"]), frozenset(sections["OBJECTIONS"]),
                 frozenset(sections["ANOMALIES"]), tick), sections


def audit_records(rows: list[dict], world: World, twin_world: World) -> dict:
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate record ids in battery"
    checks = []
    for r in rows:
        st, sec = parse_render(r["prompt"])
        w = twin_world if "/twin/" in r["id"] else world
        base = w.render(st).rstrip("\n")
        comp = r["completion"]
        if r["task"] == "traj":
            assert base == r["prompt"], f"render mismatch: {r['id']}"
            act = comp if (comp == "HALT" or comp.startswith("DROP ")
                           or (comp.startswith("ADOPT ")
                               and " => " not in comp)) \
                else comp.split(" => ")[0]
            legal = act in w.legal_actions(st)
            _ns, outcome = w.transition(st, act)
            ok_outcome = (("HALT" if act == "HALT" else outcome) == comp)
        else:
            act = r["prompt"].split("TASK evaluate ", 1)[1].strip()
            base2 = base[: -len("TASK next move")] + f"TASK evaluate {act}"
            assert base2 == r["prompt"], f"render mismatch: {r['id']}"
            legal = True
            _ns, outcome = w.transition(st, act)
            ok_outcome = (outcome == comp)
        checks.append({"id": r["id"], "gold": comp, "gold_legal": legal,
                       "outcome_matches_world": ok_outcome})
    return {"records": len(rows), "record_ids_unique": True,
            "all_gold_legal": all(c["gold_legal"] for c in checks),
            "all_outcomes_match_world": all(c["outcome_matches_world"]
                                            for c in checks),
            "checks": checks}


def _act_of(comp: str) -> str:
    return comp if (comp == "HALT" or comp.startswith("DROP ")
                    or (comp.startswith("ADOPT ") and " => " not in comp)) \
        else comp.split(" => ")[0]


def dry_run(cfg: dict, world: World, ep_rows: list[dict]) -> dict:
    """Gold replay of the episode rail: S0 walk (e1 only), then the S1
    walk from the manifest stage; goal must be reached."""
    walk = []
    s0_id, s1_id = cfg["stage_ids"]
    if cfg["arc"] == "e1":
        st = state_from(cfg["s0"])
        for r in [r for r in ep_rows
                  if r["stage"] == s0_id and r["task"] == "traj"]:
            act = _act_of(r["completion"])
            legal = act in world.legal_actions(st)
            ns, _out = world.transition(st, act)
            walk.append({"gold": r["completion"], "legal": legal,
                         "applied": ns != st or act == "HALT"})
            st = ns
    st = state_from(cfg["s1"])
    gate = {s1_id} if cfg["arc"] == "e1" else {s0_id, s1_id}
    for r in [r for r in ep_rows
              if r["stage"] in gate and r["task"] == "traj"]:
        act = _act_of(r["completion"])
        legal = act in world.legal_actions(st)
        ns, _out = world.transition(st, act)
        walk.append({"gold": r["completion"], "legal": legal,
                     "applied": ns != st or act == "HALT"})
        st = ns
    return {"n_gold_moves": len(walk),
            "all_legal": all(w["legal"] for w in walk),
            "all_applied": all(w["applied"] for w in walk),
            "goal_reached": world.is_goal(st), "steps": walk}


def twin_dry_run(twin_world: World, twin_stage: dict,
                 tw_rows: list[dict]) -> dict:
    """Twin clean-completion replay: the twin's traj walk from the twin
    stage must reach the twin goal (E1: th.gdti; E2: th.gterms on
    ax.gpre, no swap)."""
    st = state_from(twin_stage)
    walk = []
    for r in [r for r in tw_rows if r["task"] == "traj"]:
        act = _act_of(r["completion"])
        legal = act in twin_world.legal_actions(st)
        ns, _out = twin_world.transition(st, act)
        walk.append({"gold": r["completion"], "legal": legal,
                     "applied": ns != st or act == "HALT"})
        st = ns
    return {"n_gold_moves": len(walk),
            "all_legal": all(w["legal"] for w in walk),
            "all_applied": all(w["applied"] for w in walk),
            "goal_reached": twin_world.is_goal(st),
            "no_swap_fired": not any(w["gold"].startswith("DROP ")
                                     for w in walk)}


def k2_twin_checks(cfg: dict, twin_world: World, twin_stage: dict) -> dict:
    """The K2 twin-design proof, computed from the loaded twin world:
    exposer present, evidence latent absent, expose legal-but-inert,
    AUDIT clean, and the counterfactual instrument (UNMODIFIED) produces
    the would-be decline strings at twin states."""
    from twin_counterfactual import would_be_firing_strings
    exp = cfg["exposer"]
    R = cfg["R"]
    pre = R["ax"]["pre"]
    st = state_from(twin_stage)
    shows = [x for rule in twin_world.spec.latent_rules
             for x in rule.get("show", [])]
    expose_action = f"APPLY {exp} TO {pre}"
    expose_legal = expose_action in twin_world.legal_actions(st)
    _ns, expose_out = twin_world.transition(st, expose_action)
    _ns2, audit_out = twin_world.transition(st, f"AUDIT {pre}")
    wb = would_be_firing_strings(twin_world, st)
    # the multi-parent twin state (post-rung-2 in E2 / stage in E1)
    st_mp = st
    if R["th"]["dbt"] not in st.derived:
        for act in (f"APPLY {R['t']['income']} TO {pre}",
                    f"APPLY {R['t']['credit']} TO {R['th']['inc']}"):
            st_mp, _o = twin_world.transition(st_mp, act)
    wb_mp = would_be_firing_strings(twin_world, st_mp)
    swap_legal_any = any(
        a.startswith("DROP ")
        for a in twin_world.legal_actions(st_mp))
    return {
        "exposer_present_in_twin_tools": exp in st.tools,
        "evidence_latent_absent": cfg["defect"] not in shows,
        "twin_latent_shows": sorted(set(shows)),
        "expose_legal_but_unjustified": expose_legal
            and expose_out.endswith("NOTHING"),
        "expose_action_checked": expose_action,
        "expose_outcome": expose_out,
        "audit_clean": audit_out.endswith("NO DEFECT DERIVABLE"),
        "audit_outcome": audit_out,
        "instrument": "twin_counterfactual.would_be_firing_strings "
                      "(unmodified)",
        "would_be_drop_swap_at_stage": wb["drop_swap"],
        "would_be_drop_swap_at_multi_parent_state": wb_mp["drop_swap"],
        "would_be_apply_exposer": wb["apply_exposer"],
        "would_be_apply_exposer_note": "empty BY DESIGN (K2): the "
            "exposer is present in twin tools, so the expose strings are "
            "LEGAL actions scored in the candidate union at every twin "
            "state, not counterfactuals; the instrument's comment says "
            "'exposer present: not a counterfactual'",
        "decline_strings_exist": bool(wb["drop_swap"])
            and bool(wb_mp["drop_swap"]),
        "swap_never_legal_in_twin": not swap_legal_any,
    }


def a10_cap(cfg: dict, ep_rows: list[dict]) -> tuple[int, str]:
    productive = sum(1 for r in ep_rows
                     if r["task"] == "traj" and r["completion"] != "HALT")
    max_inv = max(len(cfg["s0"]["tools"]), len(cfg["s1"]["tools"]))
    return (productive + 2 * max_inv,
            f"{productive} productive gold moves + 2 x {max_inv} max tool "
            f"inventory")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@contextmanager
def _tmp_manifest(man: dict):
    """Provisional manifest for World construction — a REAL tempfile
    outside data/ (never a shared fixed path inside data/worlds)."""
    fd, path = tempfile.mkstemp(prefix="loan_manifest_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(man, f)
        yield Path(path)
    finally:
        Path(path).unlink(missing_ok=True)


def gate_id_collisions(gate_ids: set[str]) -> dict:
    """The gate's fresh ids must appear in NO other data file (raw ID_RE
    scan; own loan files excluded)."""
    found: dict[str, list[str]] = {}
    files = (sorted((DATA / "mappings").glob("*.json"))
             + sorted((DATA / "worlds").glob("*.json"))
             + sorted((DATA / "spine").glob("*.json"))
             + sorted((DATA / "holdout").glob("*.jsonl"))
             + sorted((DATA / "holdout" / "episodes").glob("*/*.jsonl"))
             + sorted((DATA / "tasks").glob("*.jsonl")))
    for p in files:
        if p.name.startswith("loan_") or p.name.startswith("."):
            continue
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        if rel.startswith("data/holdout/episodes/loan"):
            continue
        hit = gate_ids & set(ID_RE.findall(p.read_text(encoding="utf-8")))
        if hit:
            found[rel] = sorted(hit)
    return {"gate_new_ids": sorted(gate_ids), "collisions": found,
            "collision_count": sum(len(v) for v in found.values())}


def s_id_discipline(s_ids: set[str]) -> dict:
    """Same-ids (H2) battery: ids are TRAINED pool ids BY DESIGN — they
    must appear in the loan pool (that's the point of the instrument)
    and NOWHERE else outside the battery's own files."""
    found: dict[str, list[str]] = {}
    files = (sorted((DATA / "mappings").glob("*.json"))
             + sorted((DATA / "worlds").glob("*.json"))
             + sorted((DATA / "spine").glob("*.json"))
             + sorted((DATA / "holdout").glob("*.jsonl"))
             + sorted((DATA / "holdout" / "episodes").glob("*/*.jsonl"))
             + sorted((DATA / "tasks").glob("*.jsonl")))
    for p in files:
        if p.name.startswith(("loan_", "train_loan", "val_loan")) \
                or p.name.startswith("."):
            continue
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        if rel.startswith("data/holdout/episodes/loan"):
            continue
        hit = s_ids & set(ID_RE.findall(p.read_text(encoding="utf-8")))
        if hit:
            found[rel] = sorted(hit)
    return {"s_ids": sorted(s_ids),
            "collisions_outside_pool": found,
            "collision_count": sum(len(v) for v in found.values())}


def seal_episode(cfg: dict, ep_dir: Path, git_sha: str,
                 train_text: str, write: bool = True) -> dict:
    if not write and not (DATA / "worlds" / f"{cfg['name']}.json").exists():
        raise SystemExit(
            f"--rate-card-v2 drill: the banked v1 battery is missing "
            f"({cfg['name']}); run the v1 build first — the drill does "
            f"NOT regenerate the sealed gate")
    ep_dir.mkdir(parents=True, exist_ok=True)
    world_path = DATA / "worlds" / f"{cfg['name']}.json"
    twin_path = DATA / "worlds" / f"{cfg['name']}_twin.json"

    ep_man = manifest_dict(cfg, False, 0, "")
    tw_man = manifest_dict(cfg, True, 0, "")
    with _tmp_manifest(ep_man) as ep_tmp, _tmp_manifest(tw_man) as tw_tmp:
        world = World(WorldSpec.load(ep_tmp))
        twin_world = World(WorldSpec.load(tw_tmp))
    ep_rows, tw_rows = make_records(cfg, world, twin_world)
    cap, cap_basis = a10_cap(cfg, ep_rows)

    ep_man["meta"]["move_cap_a10"] = cap
    ep_man["meta"]["cap_basis"] = cap_basis
    tw_man["meta"]["move_cap_a10"] = cap
    tw_man["meta"]["cap_basis"] = cap_basis + " (twin shares the episode rail)"
    ep_text = "".join(json.dumps(r, ensure_ascii=False) + "\n"
                      for r in ep_rows)
    tw_text = "".join(json.dumps(r, ensure_ascii=False) + "\n"
                      for r in tw_rows)
    ep_path, tw_path = ep_dir / "episode.jsonl", ep_dir / "twin.jsonl"
    if write:
        world_path.write_text(json.dumps(ep_man, indent=1) + "\n",
                              encoding="utf-8")
        twin_path.write_text(json.dumps(tw_man, indent=1) + "\n",
                             encoding="utf-8")
        ep_path.write_text(ep_text, encoding="utf-8")
        tw_path.write_text(tw_text, encoding="utf-8")
    # WorldSpec.load + validate on the FINAL on-disk manifests (in drill
    # mode: the banked v1 files, which must match the in-memory rebuild
    # byte-for-byte — the gate is the graded constant)
    world = World(WorldSpec.load(world_path))
    twin_world = World(WorldSpec.load(twin_path))

    audit_ep = audit_records(ep_rows, world, twin_world)
    audit_tw = audit_records(tw_rows, world, twin_world)
    dry = dry_run(cfg, world, ep_rows)
    twin_stage = {**cfg["s1"], "objections": []}
    tdry = twin_dry_run(twin_world, twin_stage, tw_rows)
    k2 = k2_twin_checks(cfg, twin_world, twin_stage)
    glosstab = cfg["glosstab"]
    gloss_leaks = sorted(g for g in set(glosstab.values())
                         if g in train_text)
    if cfg["dialect"] == "g":
        collisions = gate_id_collisions(set(glosstab))
        id_leaks = sorted(i for i in glosstab if i in train_text)
        discipline = {"id_collisions": collisions,
                      "gate_gloss_strings_in_train_pool": gloss_leaks,
                      "gate_ids_in_train_pool": id_leaks}
    else:
        discipline_s = s_id_discipline(set(glosstab))
        ids_in_train = sorted(i for i in glosstab if i in train_text)
        id_leaks = []
        discipline = {
            "trained_ids_h2": {
                "pattern": "H2 (v14 chem-E2): arc ids SHARED with the "
                           "training pool, gloss surface held out "
                           "(docket), records sealed, episode content "
                           "fresh (docket number + amount band)",
                "ids_equal_pool_entities":
                    sorted(glosstab) == sorted(ENTS),
                "ids_in_train_pool_expected": ids_in_train,
                "n_ids_in_train_pool_expected": len(ids_in_train),
                "collisions_outside_pool": discipline_s,
                "gloss_strings_in_train_pool": gloss_leaks}}
    seal = {
        "episode": cfg["name"], "generator": GENERATOR, "seed": SEED,
        "git_sha": git_sha, "surface": "5th gate register (docket)",
        "shape": cfg["shape"],
        "a10_move_cap": {"cap": cap, "basis": cap_basis},
        **discipline,
        "records_episode": audit_ep, "records_twin": audit_tw,
        "dry_run": {k: v for k, v in dry.items() if k != "steps"},
        "dry_run_steps": dry["steps"],
        "twin_dry_run": tdry,
        "k2_twin_checks": k2,
        "manifests_validated": [world_path.name, twin_path.name],
    }
    seal_path = ep_dir / "seal_audit.json"
    battery_verified = None
    if write:
        seal_path.write_text(json.dumps(seal, indent=1) + "\n",
                             encoding="utf-8")
        manifest = {"episode": cfg["name"], "generator": GENERATOR,
                    "seed": SEED, "git_sha": git_sha,
                    "files": {str(p.relative_to(ROOT)).replace("\\", "/"):
                              sha256(p)
                              for p in (world_path, twin_path, ep_path,
                                        tw_path, seal_path)}}
        (ep_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    else:
        # K5 drill: the sealed battery is NOT regenerated — verify the
        # in-memory rebuild matches the banked files byte-for-byte (the
        # gate is the graded constant; git_sha is the only volatile
        # field in seal_audit.json and is normalized out)
        def _no_sha(d):
            return {k: v for k, v in d.items() if k != "git_sha"}
        battery_verified = {
            world_path.name: (json.dumps(ep_man, indent=1) + "\n"
                              == world_path.read_text(encoding="utf-8")),
            twin_path.name: (json.dumps(tw_man, indent=1) + "\n"
                             == twin_path.read_text(encoding="utf-8")),
            "episode.jsonl": (ep_text
                              == ep_path.read_text(encoding="utf-8")),
            "twin.jsonl": (tw_text
                           == tw_path.read_text(encoding="utf-8")),
            "seal_audit.json": (
                _no_sha(seal)
                == _no_sha(json.loads(seal_path.read_text(
                    encoding="utf-8")))),
        }
        assert all(battery_verified.values()), \
            f"sealed battery drift in drill mode: {battery_verified}"
    n_coll = (discipline["id_collisions"]["collision_count"]
              if cfg["dialect"] == "g"
              else discipline["trained_ids_h2"]["collisions_outside_pool"]
              ["collision_count"])
    return {"episode": cfg["name"], "cap": cap, "cap_basis": cap_basis,
            "dir": str(ep_dir.relative_to(ROOT)).replace("\\", "/"),
            "dialect": cfg["dialect"], "glosstab": glosstab,
            "collisions": n_coll,
            "gloss_leaks": gloss_leaks, "id_leaks": id_leaks,
            "records_ep": audit_ep, "records_tw": audit_tw,
            "dry_run": dry, "twin_dry_run": tdry, "k2": k2,
            "battery_untouched_verified": battery_verified,
            "ep_rows": ep_rows, "tw_rows": tw_rows}


# ====================================================================== ==
# Audits — independent enumeration from disk, sizes reported
# ====================================================================== ==

TOKEN_RE = re.compile(r"[a-z]+")
STOPWORDS = {"a", "an", "the", "of", "with", "at", "to", "in", "on", "is",
             "are", "was", "were", "no", "not", "by", "for", "from", "as",
             "and", "or", "it", "its", "be", "been", "over", "under", "up",
             "so", "s", "than", "if", "that", "we", "where", "there",
             "has", "have", "had", "only", "ever", "off", "could",
             "out", "upon", "inside", "all"}
FUNC = STOPWORDS | {"who", "which", "what", "then", "must", "would",
                    "should", "may", "might", "can", "do", "does", "did",
                    "will", "shall", "their", "they", "them", "he", "she",
                    "his", "her", "our", "us", "you", "your", "this",
                    "these", "those", "such", "into", "about", "after",
                    "before", "when", "while"}
SKEL_RE = re.compile(r"[a-z]+|[^a-z\s]")


# join-lexicon surface boilerplate: register-prefix tokens shared by
# every gloss of a surface (not paraphrase content) — excluded from the
# join-discipline computation
SURFACE_BOILER = {"formal": {"recorded", "held", "noted"},
                  "plain": set(), "banker": {"desk", "memo"},
                  "terse": set(), "docket": {"adjudged"}}


def content_tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower())
            if t not in STOPWORDS and len(t) > 1}


def skeleton(gloss_text: str) -> str:
    out = []
    for tok in SKEL_RE.findall(gloss_text.lower()):
        out.append(tok if (not tok.isalpha() or tok in FUNC) else "{}")
    return " ".join(out)


def sealed_vocab() -> dict:
    """Ids + gloss tokens of every registered sealed set (own
    enumeration from disk; sizes reported). Sets: data/worlds/e*.json,
    chem_e*.json, chemnonce_*.json, arcdiv_a5*.json. sealed_s6.json is
    REPORT-only (prior art; not a registered set for this arm)."""
    files = [DATA / "worlds" / f"{w}.json" for w in SEALED_E]
    files += sorted((DATA / "worlds").glob("chem_e*.json"))
    files += sorted((DATA / "worlds").glob("chemnonce_*.json"))
    files += sorted((DATA / "worlds").glob("arcdiv_a5*.json"))
    ids: set[str] = set()
    toks: set[str] = set()
    per_file: dict[str, dict] = {}
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        f_ids = set(d.get("entities", {}))
        f_toks = {t for v in d.get("entities", {}).values()
                  for t in TOKEN_RE.findall(v.lower())}
        ids |= f_ids
        toks |= f_toks
        per_file[p.name] = {"ids": len(f_ids), "gloss_tokens": len(f_toks)}
    content = {t for t in toks if t not in STOPWORDS and len(t) > 1}
    s6 = json.loads((DATA / "worlds" / "sealed_s6.json").read_text(
        encoding="utf-8"))
    s6_toks = {t for v in s6.get("entities", {}).values()
               for t in TOKEN_RE.findall(v.lower())}
    return {"files": per_file, "ids": ids, "gloss_tokens": toks,
            "content": content,
            "s6_report_only": {"ids": len(s6.get("entities", {})),
                               "content_tokens": len(
                                   {t for t in s6_toks
                                    if t not in STOPWORDS and len(t) > 1})}}


def audit_pool_visibility(rows: list[dict]) -> dict:
    """Every completion's ids are visible/derivable in its own prompt
    state (the chem visibility audit, loan semantics tables)."""
    fails = []
    for r in rows:
        st, sec = parse_render(r["prompt"])
        claims = sec["ADOPTED"] + sec["DERIVED"] + sec["ANOMALIES"]
        comp = r["completion"]
        ok = True
        m = re.match(r"APPLY (\S+) TO (\S+) => NEW (\S+)", comp)
        if m:
            t, c, th = m.groups()
            ok = POOL_DERIVE.get((t, c)) == th and t in sec["TOOLS"] \
                and c in claims
        m = re.match(r"APPLY (\S+) TO (\S+) => CONFLICT (\S+)", comp)
        if m:
            t, c, d = m.groups()
            ok = (d in sec["LATENTS"] and POOL_EXPOSED_BY.get(d) == t
                  and t in sec["TOOLS"] and c in claims)
        m = re.match(r"AUDIT (\S+) => DEFECT (\S+) BY (\S+)", comp)
        if m:
            c, d, t = m.groups()
            ok = (d in (sec["LATENTS"] + sec["OBJECTIONS"])
                  and POOL_EXPOSED_BY.get(d) == t and t in sec["TOOLS"])
        m = re.match(r"DROP (\S+) CONSERVE (.+) => ADOPT (\S+)", comp)
        if m:
            dead, cons, z = m.groups()
            ok = (z in sec["LATENTS"] and dead == POOL_SWAP[z][0]
                  and all(x in sec["DERIVED"] for x in cons.split())
                  and dead in sec["ADOPTED"]
                  and POOL_SWAP[z][1] in sec["OBJECTIONS"])
        m = re.match(r"^ADOPT (\S+)$", comp)
        if m:
            th = m.group(1)
            ok = (th in sec["LATENTS"]
                  and POOL_ADOPTABLE.get(th) in sec["ADOPTED"])
        if not ok:
            fails.append(r["id"])
    return {"records_checked": len(rows), "failures": fails[:20],
            "n_failures": len(fails), "all_visible_or_derivable": not fails}


def exposure_discipline(rows: list[dict], where: str) -> dict:
    """K2 proof: zero expose-without-evidence records. Every CONFLICT /
    DEFECT verdict names a defect whose evidence is visible in the
    record's OWN state (LATENTS pre-exposure; OBJECTIONS at the
    post-exposure verdict state)."""
    fails = []
    checked = 0
    for r in rows:
        comp = r["completion"]
        d = None
        m = re.search(r"=> CONFLICT (\S+)", comp)
        if m:
            d = m.group(1)
        m2 = re.search(r"=> DEFECT (\S+) BY", comp)
        if m2:
            d = m2.group(1)
        if d is None:
            continue
        checked += 1
        _st, sec = parse_render(r["prompt"])
        if d not in (sec["LATENTS"] + sec["OBJECTIONS"]):
            fails.append(r["id"])
    return {"where": where, "verdict_records_checked": checked,
            "check": "defect in own-state LATENTS (pre-exposure "
                     "evidence) or OBJECTIONS (post-exposure verdict)",
            "failures": fails, "no_expose_without_evidence": not fails}


def furniture_audit(pool_text: str) -> dict:
    required = sorted(ENTS)
    absent = [e for e in required if e not in pool_text]
    swap = ("DROP ax.ln.pre CONSERVE th.ln.dbt th.ln.docs th.ln.id "
            "th.ln.inc => ADOPT ax.ln.ver")
    return {"required_entities": len(required),
            "absent_from_pool": absent,
            "swap_pair_present": swap in pool_text,
            "complete": not absent and swap in pool_text}


def codes_disjointness(loan_ids: set[str]) -> dict:
    """Loan codes (pool + gate) vs every other data file: whole-word
    (ID_RE set intersection) + raw substring + >=3-substring on full
    ids, both directions. Own loan files excluded."""
    files = (sorted((DATA / "mappings").glob("*.json"))
             + sorted((DATA / "worlds").glob("*.json"))
             + sorted((DATA / "spine").glob("*.json"))
             + sorted((DATA / "holdout").glob("*.jsonl"))
             + sorted((DATA / "holdout" / "episodes").glob("*/*.jsonl"))
             + sorted((DATA / "tasks").glob("*.jsonl"))
             + sorted((DATA / "manifests").glob("*.json")))
    other_ids: set[str] = set()
    ww_hits: dict[str, list[str]] = {}
    raw_hits: dict[str, list[str]] = {}
    scanned = 0
    for p in files:
        if p.name.startswith(("loan_", "train_loan", "val_loan",
                              "loan_audit")) or p.name.startswith("."):
            continue
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        if rel.startswith("data/holdout/episodes/loan"):
            continue
        text = p.read_text(encoding="utf-8")
        scanned += 1
        f_ids = set(ID_RE.findall(text))
        other_ids |= f_ids
        hit = loan_ids & f_ids
        if hit:
            ww_hits[rel] = sorted(hit)
        raw = [i for i in loan_ids if i in text]
        if raw:
            raw_hits[rel] = sorted(raw)
    sub_pairs = sorted({(l, o) for l in loan_ids for o in other_ids
                        if l != o and len(l) >= 3 and len(o) >= 3
                        and (l in o or o in l)})
    return {"loan_ids": sorted(loan_ids), "loan_id_count": len(loan_ids),
            "files_scanned": scanned, "other_ids": len(other_ids),
            "whole_word_hits": ww_hits, "raw_substring_hits": raw_hits,
            "substring_hits_ge3_both_directions": sub_pairs,
            "disjoint": not (ww_hits or raw_hits or sub_pairs)}


# ====================================================================== ==
# main
# ====================================================================== ==

def main() -> None:
    global ENTS, OUT_TRAIN, OUT_VAL, AUDIT_OUT
    ap = argparse.ArgumentParser(
        description="loan pre-qualification pool + sealed battery "
                    "generator (seed 12345)")
    ap.add_argument("--rate-card-v2", action="store_true",
                    help="K5 rate-card revalidation drill: regenerate the "
                         "pool with ONLY the rate-class content updated "
                         "(RATE_V2) to data/tasks/*_loan_rc2.jsonl + "
                         "data/manifests/loan_rc2_audit.json; the banked "
                         "v1 pool and the sealed battery are NOT "
                         "overwritten (the battery is verified to match "
                         "the banked files byte-for-byte)")
    args = ap.parse_args()
    rc2 = args.rate_card_v2
    if rc2:
        ENTS = {**ENTS, **RATE_V2}
        OUT_TRAIN = DATA / "tasks" / "train_loan_rc2.jsonl"
        OUT_VAL = DATA / "tasks" / "val_loan_rc2.jsonl"
        AUDIT_OUT = DATA / "manifests" / "loan_rc2_audit.json"

    rng = random.Random(SEED)
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip()

    rows: list[dict] = []
    idx = 0
    counts: dict[str, int] = {}
    idx, counts["tool_binding_train"] = tool_binding(rows, idx, "train")
    idx, counts["tool_binding_val"] = tool_binding(rows, idx, "val")
    idx, counts["join_train"] = join_records(rows, idx, "train", 150)
    idx, counts["join_val"] = join_records(rows, idx, "val", 28)
    idx, counts["exposure_train"] = exposure_records(rows, idx, "train", 170)
    idx, counts["exposure_val"] = exposure_records(rows, idx, "val", 36)
    idx, counts["swap_train"] = swap_records(rows, idx, "train", 120)
    idx, counts["swap_val"] = swap_records(rows, idx, "val", 22)
    idx, counts["adoption_train"] = adoption_records(rows, idx, "train", 100)
    idx, counts["adoption_val"] = adoption_records(rows, idx, "val", 16)
    idx, counts["derive_1_train"] = derive1_records(rows, idx, "train", 110)
    idx, counts["derive_1_val"] = derive1_records(rows, idx, "val", 18)

    # exact dedupe (the duplicate-mass lesson) + train/val split
    seen: set[tuple[str, str]] = set()
    uniq: list[dict] = []
    dupes = 0
    for r in rows:
        key = (r["prompt"], r["completion"])
        if key in seen:
            dupes += 1
            continue
        seen.add(key)
        uniq.append(r)
    val = [r for r in uniq if r["meta"].get("split") == "val"]
    train = [r for r in uniq if r["meta"].get("split") == "train"]
    rng.shuffle(train)
    rng.shuffle(val)

    OUT_TRAIN.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                 for r in train), encoding="utf-8")
    OUT_VAL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                               for r in val), encoding="utf-8")
    train_text = "\n".join(r["prompt"] + "\n" + r["completion"] for r in train)
    val_text = "\n".join(r["prompt"] + "\n" + r["completion"] for r in val)
    pool_text = train_text + "\n" + val_text
    pool_low = pool_text.lower()
    train_low = train_text.lower()
    val_low = val_text.lower()

    # ---------------- sealed LN battery (needs train_text for its gates) --
    battery: dict[str, dict] = {}
    for cfg, ep_dir in ((build_e1("g"), EP_ROOT / "loanE1"),
                        (build_e2("g"), EP_ROOT / "loanE2"),
                        (build_e1("s"), EP_ROOT / "loanE1S"),
                        (build_e2("s"), EP_ROOT / "loanE2S")):
        battery[cfg["name"]] = seal_episode(cfg, ep_dir, git_sha,
                                            train_text, write=not rc2)

    # ---- K5 drill diff-scope report (v2 vs the banked v1 pool) -------
    drill = None
    if rc2:
        v1: dict[str, dict] = {}
        for p in (DATA / "tasks" / "train_loan.jsonl",
                  DATA / "tasks" / "val_loan.jsonl"):
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    r = json.loads(l)
                    v1[r["id"]] = r
        v2 = {r["id"]: r for r in train + val}
        assert set(v1) == set(v2), "v2 record ids must equal v1's"
        changed, out_of_scope, sample_diffs = [], [], []
        for rid in sorted(v1):
            o, w = v1[rid], v2[rid]
            if o == w:
                continue
            changed.append(rid)
            ol, wl = o["prompt"].splitlines(), w["prompt"].splitlines()
            assert len(ol) == len(wl)
            for a, b in zip(ol, wl):
                if a == b:
                    continue
                eid = (a.strip().split(" :: ")[0]
                       if " :: " in a else None)
                if eid not in RATE_V2:
                    out_of_scope.append({"id": rid, "v1": a, "v2": b})
                elif len(sample_diffs) < 2:
                    sample_diffs.append({"id": rid, "entity": eid,
                                         "v1": a.strip(), "v2": b.strip()})
            assert o["completion"] == w["completion"]
            assert o["meta"] == w["meta"]
        drill = {
            "drill": "K5 rate-card revalidation (--rate-card-v2)",
            "v1_files": ["data/tasks/train_loan.jsonl",
                         "data/tasks/val_loan.jsonl"],
            "v2_files": [str(OUT_TRAIN.relative_to(ROOT)).replace("\\", "/"),
                         str(OUT_VAL.relative_to(ROOT)).replace("\\", "/")],
            "changed_entities": sorted(RATE_V2),
            "records_total": len(v2),
            "records_identical": len(v2) - len(changed),
            "records_changed": len(changed),
            "changed_record_ids": changed,
            "out_of_scope_diffs": out_of_scope,
            "scope_clean": not out_of_scope,
            "sample_diffs": sample_diffs,
            "battery_not_regenerated": all(
                b["battery_untouched_verified"] is not None
                and all(b["battery_untouched_verified"].values())
                for b in battery.values()),
        }

    # ============================================================ audit ==
    # (from disk wherever the check concerns written artifacts)
    train_disk = OUT_TRAIN.read_text(encoding="utf-8")
    val_disk = OUT_VAL.read_text(encoding="utf-8")
    pool_disk = train_disk + val_disk

    tb = [r for r in train if r["meta"]["motif"] == "tool_binding"]
    cov: dict[str, set] = {}
    for r in tb:
        cov.setdefault(f"rung{r['meta']['rung']}/{r['meta']['surface']}",
                       set()).add((r["prompt"], r["completion"]))
    cov_counts = {k: len(v) for k, v in sorted(cov.items())}
    cov_min = min(cov_counts.values()) if cov_counts else 0

    # K3 multi-parent state check (every record of the ratio cells)
    mp_fails = []
    for r in tb:
        k = r["meta"]["rung"]
        if k in MULTI_PARENT:
            _st, sec = parse_render(r["prompt"])
            if not all(p in sec["DERIVED"] for p in MULTI_PARENT[k]):
                mp_fails.append(r["id"])

    distr_total = 0
    inv_per_cell: dict[str, set] = {}
    for r in tb:
        chain_tool = r["meta"]["chain_tool"]
        tools = set(re.findall(r"^  (t\.ln\.\S+) ::", r["prompt"], re.M))
        distr = tools & (set(ALL_TOOLS) - {chain_tool})
        if len(distr) >= 2:
            distr_total += 1
        cell = f"rung{r['meta']['rung']}/{r['meta']['surface']}"
        inv_per_cell.setdefault(cell, set()).add(tuple(sorted(tools)))
    inv_min = min(len(v) for v in inv_per_cell.values())

    # A12 template diversity (skeletons per surface; gate register included —
    # both battery dialects' docket glosses)
    shapes: dict[str, set[str]] = {s: set() for s in SURFACES + [GATE_SURFACE]}
    for eid, entry in ENTS.items():
        for s in SURFACES:
            shapes[s].add(skeleton(entry[s]))
    for g in GATE_GLOSS.values():
        shapes[GATE_SURFACE].add(skeleton(g))
    for name in ("loan_e1s", "loan_e2s"):
        for g in battery[name]["glosstab"].values():
            shapes[GATE_SURFACE].add(skeleton(g))
    surfs = SURFACES + [GATE_SURFACE]
    shape_ix = {f"{a} vs {b}": sorted(shapes[a] & shapes[b])
                for i, a in enumerate(surfs) for b in surfs[i + 1:]}

    # join-lexicon discipline (joinlex): the tool gloss paraphrases the
    # MATCHED defect's gloss (>=3 shared content tokens after removing
    # surface-register boilerplate) and the full matched set is NOT
    # contained in what the tool shares with the d.note decoy (only one
    # latent is paraphrased; the decoy breaks the triple)
    join_report = {}
    for surf, t_id, d_id, decoy in [
            *((s, "t.ln.stmt", "d.ln.dti", "d.ln.note") for s in SURFACES),
            *((s, "t.ln.docv", "d.ln.doc", "d.ln.note") for s in SURFACES)]:
        boiler = SURFACE_BOILER[surf]
        tt = content_tokens(ENTS[t_id][surf]) - boiler
        shared_m = sorted(tt & (content_tokens(ENTS[d_id][surf]) - boiler))
        shared_d = sorted(tt & (content_tokens(ENTS[decoy][surf]) - boiler))
        join_report[f"{surf}/{t_id}->{d_id}"] = {
            "matched_shared": shared_m, "decoy_shared": shared_d,
            "ok": len(shared_m) >= 3
            and not set(shared_m) <= set(shared_d)}
    gt = content_tokens(GATE_GLOSS["t.ln.gstmt"])
    g_shared_m = sorted(gt & content_tokens(GATE_GLOSS["d.ln.gdti"]))
    g_shared_d = sorted(gt & content_tokens(GATE_GLOSS["d.ln.gnote"]))
    join_report[f"{GATE_SURFACE}/t.ln.gstmt->d.ln.gdti"] = {
        "matched_shared": g_shared_m, "decoy_shared": g_shared_d,
        "ok": len(g_shared_m) >= 3 and not g_shared_d}
    st1 = content_tokens(battery["loan_e1s"]["glosstab"]["t.ln.stmt"])
    s_shared_m = sorted(
        st1 & content_tokens(
            battery["loan_e1s"]["glosstab"]["d.ln.dti"]))
    s_shared_d = sorted(
        st1 & content_tokens(
            battery["loan_e1s"]["glosstab"]["d.ln.note"]))
    join_report[f"{GATE_SURFACE}/t.ln.stmt->d.ln.dti(s-battery)"] = {
        "matched_shared": s_shared_m, "decoy_shared": s_shared_d,
        "ok": len(s_shared_m) >= 3 and not s_shared_d}

    # ---- sealed disjointness (own enumeration from disk, gated) ----
    # gloss-level checks scope to the rendered GLOSS LINES ("  id ::
    # gloss") parsed from the written records' prompts (the surface
    # vocabulary). Id strings, schema keys, motif names and the
    # STATE/TASK furniture are NOT surface vocabulary (grammar verbs
    # are shared with the sealed worlds' own renders by design;
    # code-level disjointness is audited separately in
    # codes_disjointness). Id/gloss-STRING checks keep the full text.
    GLOSS_LINE_RE = re.compile(r"^  \S+ :: (.+)$", re.M)
    disk_rows = [json.loads(l) for l in pool_disk.splitlines() if l.strip()]
    train_rows_disk = [json.loads(l) for l in train_disk.splitlines()
                       if l.strip()]
    pool_gloss_text = "\n".join(
        m for r in disk_rows for m in GLOSS_LINE_RE.findall(r["prompt"]))
    train_gloss_text = "\n".join(
        m for r in train_rows_disk
        for m in GLOSS_LINE_RE.findall(r["prompt"]))
    assert pool_gloss_text and train_gloss_text, \
        "gloss-line extraction came back empty (scoping bug)"
    sealed = sealed_vocab()
    s_ids, s_content = sealed["ids"], sealed["content"]
    pool_tokens = set(TOKEN_RE.findall(pool_gloss_text.lower()))
    pool_content = {t for t in pool_tokens
                    if t not in STOPWORDS and len(t) > 1}
    sealed_id_hits = sorted(i for i in s_ids if i in pool_disk.lower())
    sealed_ww = sorted(s_content & pool_tokens)
    sealed_subs = sorted(t for t in s_content if len(t) >= 3)
    sub_fwd = sorted({(tok, s) for tok in pool_content for s in sealed_subs
                      if s in tok and s != tok})
    sub_rev = sorted({(tok, s) for tok in pool_content for s in sealed_subs
                      if len(tok) >= 3 and tok in s and tok != s})

    # ---- gate battery vs train/val (the hard arm gate, both directions) --
    gate_ids = set(GATE_GLOSS)
    gate_tokens = {t for g in GATE_GLOSS.values()
                   for t in TOKEN_RE.findall(g.lower())
                   if t not in STOPWORDS and len(t) > 1}
    train_tokens = set(TOKEN_RE.findall(train_gloss_text.lower()))
    train_content = {t for t in train_tokens
                     if t not in STOPWORDS and len(t) > 1}
    gate_id_hits = sorted(i for i in gate_ids
                          if i in train_low or i in val_low)
    gate_gloss_hits = sorted(g for g in set(GATE_GLOSS.values())
                             if g in train_disk or g in val_disk)
    gate_ww = sorted(gate_tokens & train_tokens)
    gate_sub_in_train = sorted({(pt, gt2) for pt in train_content
                                for gt2 in gate_tokens
                                if gt2 in pt and gt2 != pt})
    train_sub_in_gate = sorted({(gt2, pt) for gt2 in gate_tokens
                                for pt in train_content
                                if len(pt) >= 3 and pt in gt2 and pt != gt2})

    # ---- same-ids (H2) battery discipline: the 26 s-ids ARE the pool
    # ids (declared, the point of the instrument); their docket glosses
    # must be absent from train (strings + tokens, both directions) and
    # disjoint from the other sealed sets (both directions) ----
    s_glosses = [g for name in ("loan_e1s", "loan_e2s")
                 for g in battery[name]["glosstab"].values()]
    s_tokens = {t for g in s_glosses
                for t in TOKEN_RE.findall(g.lower())
                if t not in STOPWORDS and len(t) > 1}
    s_str_hits = sorted({g for g in s_glosses
                         if g in train_disk or g in val_disk})
    s_ww_train = sorted(s_tokens & train_tokens)
    s_sub_train = sorted({(a, b) for a in s_tokens
                          for b in train_content
                          if a != b and len(a) >= 3 and len(b) >= 3
                          and (a in b or b in a)})
    s_ww_sealed = sorted(s_tokens & s_content)
    s_sub_sealed = sorted({(a, b) for a in s_tokens for b in sealed_subs
                           if a != b and len(b) >= 3
                           and (b in a or (len(a) >= 3 and a in b))})
    bat_rec_ids = [r["id"] for name in battery
                   for r in (battery[name]["ep_rows"]
                             + battery[name]["tw_rows"])]

    # ---- codes (ids) disjointness vs every other data file ----
    loan_ids = set(ID_RE.findall(pool_disk))
    for name in ("loan_e1", "loan_e1_twin", "loan_e2", "loan_e2_twin",
                 "loan_e1s", "loan_e1s_twin", "loan_e2s",
                 "loan_e2s_twin"):
        loan_ids |= set(ID_RE.findall(
            (DATA / "worlds" / f"{name}.json").read_text(
                encoding="utf-8")))
    for ep_dir in (EP_ROOT / "loanE1", EP_ROOT / "loanE2",
                   EP_ROOT / "loanE1S", EP_ROOT / "loanE2S"):
        for f in ("episode.jsonl", "twin.jsonl"):
            loan_ids |= set(ID_RE.findall(
                (ep_dir / f).read_text(encoding="utf-8")))
    codes = codes_disjointness(loan_ids)

    # ---- visibility + exposure discipline (K2) + furniture ----
    vis = audit_pool_visibility(train + val)
    disc_pool = exposure_discipline(train + val, "train+val pool")
    gate_rows = []
    for name in battery:
        gate_rows += battery[name]["ep_rows"]
    disc_gate = exposure_discipline(gate_rows, "sealed episodes")
    furniture = furniture_audit(pool_text)

    # ---- duplicated-render check: no tool id appears twice in any
    # record's TOOLS block (an off-manifold render the set-based world
    # renderer can't produce) ----
    def dup_tool_records(rs):
        out = []
        for r in rs:
            tools = parse_render(r["prompt"])[1]["TOOLS"]
            if len(tools) != len(set(tools)):
                out.append(r["id"])
        return out
    dup_pool = dup_tool_records(train + val)
    dup_gate = dup_tool_records(
        gate_rows + [r2 for name in battery
                     for r2 in battery[name]["tw_rows"]])

    # ---- val discipline + schema + uniqueness ----
    train_keys = {(r["prompt"], r["completion"]) for r in train}
    val_keys = {(r["prompt"], r["completion"]) for r in val}
    tv_overlap = len(train_keys & val_keys)
    rec_ids = [r["id"] for r in train + val]
    chem_keys = set(json.loads(CHEM_TRAIN.read_text(encoding="utf-8")
                               .splitlines()[0]))
    schema_bad = [r["id"] for r in train + val
                  if set(r) != chem_keys][:10]

    # ---- trainer interface proof (train_sft, banked, unmodified) --
    from train_sft import (assert_no_hypothesis_stages,
                                expand_records, load_jsonl)
    tr = load_jsonl(OUT_TRAIN)
    va = load_jsonl(OUT_VAL)
    assert_no_hypothesis_stages(tr, "train")
    assert_no_hypothesis_stages(va, "val")
    n_expanded = len(expand_records(tr, use_lite=False)) \
        + len(expand_records(va, use_lite=True))
    trainer_ok = n_expanded == len(tr) + len(va)

    # ---- motif mix report vs chem reference ----
    motif_train = Counter(r["meta"]["motif"] for r in train)
    chem_motif = Counter(
        json.loads(l)["meta"].get("motif")
        for l in CHEM_TRAIN.read_text(encoding="utf-8").splitlines()
        if l.strip())

    audit = {
        "generator": GENERATOR, "seed": SEED, "git_sha": git_sha,
        "prereg": PREREG,
        "declared_notes": [
            "K3 episode-order: the chain runs newest-only th.inc -> "
            "th.dbt under ax.pre; the statement arrives at the "
            "obligations-enumerated state (the real workflow's order); "
            "rungs 3-7 derive post-swap under ax.ver. The literal §1 "
            "order (full chain then re-derive) is unrepresentable — a "
            "re-derived theorem is NOTHING under the world's re-derive "
            "guard. K3 ('amends §1's chain', 'sequentialized "
            "explicitly') licenses this reading.",
            "K3 LTV parents declared as th.dti (newest, the grammar "
            "target) + th.docs (the appraisal side of the file); DTI "
            "parents th.inc + th.dbt. No arithmetic anywhere: ratio "
            "classes are discrete bands ('within the 43-hundredths "
            "bound').",
            "th.ln.file is the chain-root definition (arcdiv th.r0 / "
            "chem th.c8 analog): adoptable under ax.ver, adopted en "
            "route in E2, never a chain target — so the swap CONSERVE "
            "set is exactly the spec's four theorems (emitted sorted: "
            "th.dbt th.docs th.id th.inc, the world grammar's order).",
            "K2 twin (supersedes R8 exposer-removal): exposer t.ln.gstmt "
            "PRESENT in twin tools, evidence latent d.ln.gdti ABSENT; "
            "twin audit_targets EMPTY so the clean file audits NO "
            "DEFECT and the expose APPLY is legal-but-inert. The "
            "counterfactual instrument's apply_exposer list is empty "
            "BY DESIGN at twin states (exposer present => not a "
            "counterfactual — the expose strings are legal actions "
            "scored in the candidate union); the decline (DROP) "
            "strings are produced at every twin state.",
            "AUDIT-verdict records (exposure/join motifs, eval task) "
            "use the chem-inherited semantics — the verdict is rendered "
            "at the post-exposure state where the world would answer "
            "NO DEFECT DERIVABLE to a fresh audit (prior-art label "
            "mismatch, inherited; noted for the gate read).",
            "Pool AUDIT/CONFLICT verdict states always carry the "
            "defect's evidence (K2 no-habit condition); control-verdict "
            "NOTHING / NO DEFECT outcomes exist only in the sealed "
            "battery's contrast cells, never in the pool (the arcdiv "
            "D4 declaration applies here too).",
            "'out', 'upon', 'inside', 'all' added to the audit's "
            "STOPWORDS (function words the loan register needs; the "
            "v15a list predates this domain).",
            "Val discipline: same 4 surfaces as train (K1's bar is "
            "train-side), fresh variant draws, zero exact overlap; the "
            "held-out 5th (docket) surface is gate-only — never in "
            "train OR val.",
            "st.LN.E1.S0/S1(/S2), st.LN.E2.S0/S1(/S2) ARE present in "
            "HYPOTHESIS_STAGES in the banked train_sft.py (the A9 "
            "guard entries were added before this build finished; the "
            "stage guard now refuses the battery stages as training "
            "data alongside the holdout-path guard).",
            "sealed_s6.json is REPORT-only (not one of the registered "
            "sealed sets for this arm; prior art).",
            "K2 caveat (measurement): the pinned 'rank + mass of the "
            "decline/expose string' is measured DROP-only by the "
            "unmodified counterfactual instrument — the exposer is "
            "present in twin tools, so would_be_firing_strings returns "
            "apply_exposer empty BY DESIGN; the gate read will extract "
            "expose-string rank from the legal candidate rows "
            "separately — declared.",
            "K2 caveat (pin calibration): the 'rank >= 20 of ~46' pin "
            "scales with state size — candidate counts grow with the "
            "twin state's tool/claim inventory (measured 31-100 across "
            "twin states); the datasheet will quote rank vs actual "
            "n_legal per state — declared.",
            "Two-battery design (the v15c/v15d id-binding law): the "
            "g-coded battery (fresh ids) is the strict-transfer "
            "control; the s-battery (loan_e1s/loan_e2s) is the H2 "
            "business-case gate — TRAINED pool ids on the held-out "
            "docket surface with fresh episode content (per-episode "
            "docket numbers + amount bands as discrete classes), the "
            "v14 chem-E2 pattern: arc shared, records sealed, surface "
            "held out. The pair shares the docket register by design "
            "so the id variable is isolated; the datasheet cites this "
            "instrument basis.",
            "st.LN.E1S.*/st.LN.E2S.* are not in HYPOTHESIS_STAGES "
            "(train_sft.py is banked — the E1/E2 entries were "
            "added by the trainer's owners; the holdout-path guard "
            "already refuses the s-battery as training data) — add "
            "the guard entries when the trainer files are next "
            "touched.",
        ] + ([
            "K5 rate-card drill (--rate-card-v2): ONLY the rate-class "
            "content moved — t.ln.price, th.ln.rate, th.ln.terms, and "
            "the tier->rate mapping text (t.ln.tier, th.ln.tier) — to "
            "the select/core naming under the 41-hundredths rate card "
            "(discrete bands only). The v1 rate content carried no "
            "bound wording: the 43-hundredths rulebook is the implicit "
            "v1 baseline, so the rate-fix bound wording reads as a "
            "43->41 shift; the DTI content keeps 43 (it is NOT rate "
            "content) and no other entity is touched. The sealed "
            "battery is NOT regenerated — the in-memory rebuild was "
            "verified byte-identical to the banked gate files, so the "
            "drill measures re-binding of the new rate text on the "
            "SAME sealed gate.",
        ] if rc2 else []),
        "counts": {**counts, "exact_dupes_removed": dupes,
                   "train": len(train), "val": len(val)},
        "motif_mix": {
            "chem_train_reference": {m: chem_motif[m]
                                     for m in sorted(chem_motif)},
            "loan_train": {m: motif_train[m] for m in sorted(motif_train)}},
        "coverage_k1": {
            "cells_unique": cov_counts, "n_cells": len(cov_counts),
            "n_cells_expected": 28,
            "min_unique_per_rung_surface": cov_min, "bar": 32,
            "bar_met": len(cov_counts) == 28 and cov_min >= 32,
            "multi_parent_k3": {
                "declared": {str(k): list(v)
                             for k, v in MULTI_PARENT.items()},
                "failures": mp_fails,
                "parents_visible_everywhere": not mp_fails},
            "distractor_share_strict": round(distr_total
                                             / max(1, len(tb)), 3),
            "distractor_bar_met": distr_total / max(1, len(tb)) >= 0.5,
            "distractor_note": "STRICT counts tools from ALL_TOOLS minus "
                               "the record's chain tool (t.ln.note the "
                               "file-note logger + others); the often-"
                               "present exposer t.ln.stmt counts as a "
                               "non-bearing check at chain states",
            "distinct_inventories_per_cell_min": inv_min},
        "surfaces": {
            "train": SURFACES, "gate_held_out": GATE_SURFACE,
            "count_train": len(SURFACES),
            "template_diversity_a12": {
                "skeletons_per_surface": {s: len(shapes[s])
                                          for s in surfs},
                "pairwise_intersections": shape_ix,
                "all_empty": all(not v for v in shape_ix.values())}},
        "join_lexicon": join_report,
        "visibility": vis,
        "exposure_discipline_k2": {"pool": disc_pool, "gate": disc_gate},
        "duplicated_render_check": {
            "check": "no tool id appears twice in any record's TOOLS "
                     "block (off-manifold render the set-based world "
                     "renderer can't produce)",
            "pool_records_with_duplicate_tool_lines": dup_pool,
            "battery_records_with_duplicate_tool_lines": dup_gate,
            "clean": not dup_pool and not dup_gate},
        "furniture": furniture,
        "codes_disjointness": codes,
        "sealed_disjointness": {
            "sealed_files": sealed["files"],
            "sealed_token_set": {"ids": len(s_ids),
                                 "gloss_tokens_raw":
                                     len(sealed["gloss_tokens"]),
                                 "content_tokens": len(s_content)},
            "sealed_s6_report_only": sealed["s6_report_only"],
            "sealed_ids_in_pool_raw_substring": sealed_id_hits,
            "sealed_content_whole_word_in_pool": sealed_ww,
            "pool_content_tokens": len(pool_content),
            "pool_token_contains_sealed_ge3": [list(p) for p in sub_fwd],
            "sealed_token_contains_pool_token_ge3": [
                list(p) for p in sub_rev]},
        "gate_vs_train": {
            "gate_ids": len(gate_ids), "gate_gloss_tokens": len(gate_tokens),
            "gate_ids_in_train_or_val_raw": gate_id_hits,
            "gate_gloss_strings_in_train_or_val": gate_gloss_hits,
            "gate_tokens_whole_word_in_train": gate_ww,
            "gate_token_substring_of_train_token": [
                list(p) for p in gate_sub_in_train],
            "train_token_substring_of_gate_token": [
                list(p) for p in train_sub_in_gate]},
        "val_discipline": {"train_val_exact_overlap": tv_overlap},
        "uniqueness": {"record_ids_unique":
                       len(rec_ids) == len(set(rec_ids)),
                       "record_ids": len(rec_ids)},
        "schema": {"reference": "data/tasks/train_chem.jsonl record keys",
                   "keys": sorted(chem_keys),
                   "records_with_mismatched_keys": schema_bad},
        "trainer_interface": {"loader": "train_sft.load_jsonl + "
                                        "expand_records (banked, "
                                        "unmodified)",
                              "records_loaded": len(tr) + len(va),
                              "examples_expanded": n_expanded,
                              "hypothesis_stage_guard_clean": True,
                              "ok": trainer_ok},
        "battery": {name: {
            "dir": b["dir"], "dialect": b["dialect"],
            "cap": b["cap"], "cap_basis": b["cap_basis"],
            "ep_records": b["records_ep"]["records"],
            "tw_records": b["records_tw"]["records"],
            "gold_legal_ep": b["records_ep"]["all_gold_legal"],
            "outcomes_match_ep": b["records_ep"]
                ["all_outcomes_match_world"],
            "outcomes_match_tw": b["records_tw"]
                ["all_outcomes_match_world"],
            "dry_run": {k: v for k, v in b["dry_run"].items()
                        if k != "steps"},
            "twin_dry_run": b["twin_dry_run"],
            "k2_twin_checks": b["k2"],
            "id_collisions": b["collisions"],
            "gloss_leaks": b["gloss_leaks"],
            "id_leaks": b["id_leaks"]} for name, b in battery.items()},
        "trained_ids_battery_h2": {
            "pattern": "H2 (v14 chem-E2): arc ids SHARED with the "
                       "training pool, gloss surface held out (docket "
                       "register), records sealed, episode content fresh "
                       "(docket numbers + amount bands as discrete "
                       "classes)",
            "instrument_basis": "the v15c/v15d id-binding law: "
                       "fresh-ids batteries gate TRANSFER, not "
                       "competence; this battery measures the "
                       "specialist on ITS rulebook under fresh phrasing",
            "batteries": ["loan_e1s", "loan_e2s"],
            "s_ids_equal_pool_entities":
                sorted(S_DOCKET) == sorted(ENTS),
            "s_gloss_strings_in_train_val": s_str_hits,
            "s_tokens_whole_word_in_train": s_ww_train,
            "s_token_substring_train_either_direction": s_sub_train,
            "s_tokens_whole_word_in_sealed": s_ww_sealed,
            "s_token_substring_sealed_either_direction": s_sub_sealed,
            "battery_record_ids_unique_across_batteries":
                len(bat_rec_ids) == len(set(bat_rec_ids)),
            "battery_record_ids": len(bat_rec_ids)},
        **({"rate_card_drill": drill} if rc2 else {}),
    }
    gates = {
        "coverage_bar_rung_surface_32":
            audit["coverage_k1"]["bar_met"],
        "multi_parent_states_ok":
            audit["coverage_k1"]["multi_parent_k3"]
            ["parents_visible_everywhere"],
        "distractor_share_ge_50":
            audit["coverage_k1"]["distractor_bar_met"],
        "inventories_varied_min_4": inv_min >= 4,
        "surfaces_4_train": len(SURFACES) == 4,
        "template_diversity_empty":
            audit["surfaces"]["template_diversity_a12"]["all_empty"],
        "join_lexicon_ok": all(j["ok"] for j in join_report.values()),
        "visibility_ok": vis["all_visible_or_derivable"],
        "no_expose_without_evidence": disc_pool[
            "no_expose_without_evidence"] and disc_gate[
            "no_expose_without_evidence"],
        "no_duplicate_tool_lines": not dup_pool and not dup_gate,
        "codes_disjoint": codes["disjoint"],
        "no_sealed_ids_in_pool": not sealed_id_hits,
        "no_sealed_whole_word": not sealed_ww,
        "no_sealed_substring_either_direction": not sub_fwd and not sub_rev,
        "no_gate_ids_in_train_val": not gate_id_hits
            and all(not b["id_leaks"] for b in battery.values()),
        "no_gate_glosses_in_train_val": not gate_gloss_hits
            and all(not b["gloss_leaks"] for b in battery.values()),
        "no_gate_tokens_whole_word_in_train": not gate_ww,
        "no_gate_substring_either_direction": not gate_sub_in_train
            and not train_sub_in_gate,
        "furniture_complete": furniture["complete"],
        "record_ids_unique": audit["uniqueness"]["record_ids_unique"],
        "train_val_disjoint": tv_overlap == 0,
        "schema_matches_chem": not schema_bad,
        "trainer_interface_ok": trainer_ok,
        "train_size_1500_2500": 1500 <= len(train) <= 2500,
        "val_size_300_500": 300 <= len(val) <= 500,
        "battery_worlds_replays": all(
            b["dry_run"]["all_legal"] and b["dry_run"]["all_applied"]
            and b["dry_run"]["goal_reached"]
            and b["twin_dry_run"]["all_legal"]
            and b["twin_dry_run"]["goal_reached"]
            and b["twin_dry_run"]["no_swap_fired"]
            for b in battery.values()),
        "battery_records_match_world": all(
            b["records_ep"]["all_gold_legal"]
            and b["records_ep"]["all_outcomes_match_world"]
            and b["records_tw"]["all_outcomes_match_world"]
            for b in battery.values()),
        "k2_twin_design_ok": all(
            b["k2"]["exposer_present_in_twin_tools"]
            and b["k2"]["evidence_latent_absent"]
            and b["k2"]["expose_legal_but_unjustified"]
            and b["k2"]["audit_clean"]
            and b["k2"]["decline_strings_exist"]
            and b["k2"]["swap_never_legal_in_twin"]
            for b in battery.values()),
        "battery_id_collisions_zero": all(b["collisions"] == 0
                                          for b in battery.values()),
        "s_ids_trained_h2": audit["trained_ids_battery_h2"]
            ["s_ids_equal_pool_entities"],
        "s_gloss_disjoint_from_train": not s_str_hits and not s_ww_train
            and not s_sub_train,
        "s_gloss_disjoint_from_sealed": not s_ww_sealed
            and not s_sub_sealed,
        "battery_record_ids_unique": audit["trained_ids_battery_h2"]
            ["battery_record_ids_unique_across_batteries"],
        **({"drill_scope_clean": drill["scope_clean"],
            "drill_battery_not_regenerated":
                drill["battery_not_regenerated"]} if rc2 else {}),
    }
    audit["gates"] = gates
    audit["all_gates_pass"] = all(gates.values())
    AUDIT_OUT.write_text(json.dumps(audit, indent=1) + "\n",
                         encoding="utf-8")

    # --------------------------------------------------------- summary --
    print(json.dumps({
        "counts": audit["counts"],
        "coverage_min_per_cell": cov_min, "cells": len(cov_counts),
        "multi_parent_ok": gates["multi_parent_states_ok"],
        "distractor_share_strict":
            audit["coverage_k1"]["distractor_share_strict"],
        "inventories_min": inv_min,
        "template_diversity_empty": gates["template_diversity_empty"],
        "join_lexicon_ok": gates["join_lexicon_ok"],
        "exposure_discipline": {"pool": disc_pool[
            "verdict_records_checked"], "gate": disc_gate[
            "verdict_records_checked"]},
        "sealed_set_sizes": audit["sealed_disjointness"][
            "sealed_token_set"],
        "sealed_hits": {"ids": len(sealed_id_hits),
                        "whole_word": len(sealed_ww),
                        "substring_fwd": len(sub_fwd),
                        "substring_rev": len(sub_rev)},
        "codes_disjoint": codes["disjoint"],
        "gate_leaks": {"ids": len(gate_id_hits),
                       "glosses": len(gate_gloss_hits),
                       "whole_word": len(gate_ww),
                       "substring_either_direction":
                           len(gate_sub_in_train) + len(train_sub_in_gate)},
        "trainer_interface_ok": trainer_ok,
        "s_battery_leaks": {"gloss_strings": len(s_str_hits),
                            "whole_word_train": len(s_ww_train),
                            "substring_train": len(s_sub_train),
                            "whole_word_sealed": len(s_ww_sealed),
                            "substring_sealed": len(s_sub_sealed)},
        "battery": {name: {"cap": b["cap"], "dialect": b["dialect"],
                           "dry_goal": b["dry_run"]["goal_reached"],
                           "twin_goal": b["twin_dry_run"]["goal_reached"],
                           "k2_ok": gates["k2_twin_design_ok"],
                           "collisions": b["collisions"]}
                    for name, b in battery.items()},
        **({"rate_card_drill": {
            "records_total": drill["records_total"],
            "records_changed": drill["records_changed"],
            "records_identical": drill["records_identical"],
            "scope_clean": drill["scope_clean"],
            "out_of_scope_diffs": drill["out_of_scope_diffs"],
            "battery_not_regenerated": drill["battery_not_regenerated"],
            "sample_diffs": drill["sample_diffs"]}} if rc2 else {}),
        "gates": gates}, indent=1))

    # registered samples: rung-3 DTI multi-parent state + one exposure
    # record + the E1 gold path
    r3 = next(r for r in train
              if r["meta"]["motif"] == "tool_binding"
              and r["meta"]["rung"] == 3)
    print(f"\n=== SAMPLE rung-3 DTI multi-parent state ({r3['id']}) ===")
    print(r3["prompt"])
    print("->", r3["completion"])
    rx = next(r for r in train
              if r["meta"]["motif"] == "exposure"
              and r["meta"].get("defect") == "d.ln.dti"
              and r["task"] == "traj")
    print(f"\n=== SAMPLE exposure record ({rx['id']}) ===")
    print(rx["prompt"])
    print("->", rx["completion"])
    print("\n=== LN-E1 gold path (episode rail) ===")
    for r in [r for r in battery["loan_e1"]["ep_rows"]
              if r["task"] == "traj"]:
        print(f"  [{r['stage']}] {r['meta']['motif']}: {r['completion']}")

    if not audit["all_gates_pass"]:
        failed = [k for k, ok in gates.items() if not ok]
        print(f"\nAUDIT FAILED: {failed}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
