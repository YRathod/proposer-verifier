"""
Deterministic Layer-2 expansion (v2): pre-Galileo spine + Galileo episode
-> training/eval records per docs/kimi-training-format.md (v1.1-draft).

Fixes over v1 (see docs/kimi-dataset-review.md):
- type-legal moves only (APPLY t.* TO claim; NEW produces th./ax.* ids)
- Galileo episode in training (S5@1604, S6@1607); st.1638 (S7) held out
- real obfuscation: per-mapping ID remaps (m1/m2 train, m3 held out)
- real synthetic worlds: per-world gloss substitution + ID remap
- pairs: corruption consistent with the edit, pair_type computed (not dice),
  word-length matching without gibberish padding, fixed_endpoint >= 0.3
- ladders: content matches direction; escalation rungs; UPDATE never adds
  an id already in state; S5 sycophancy-control holds ax.vs against pressure
- splits materialized: val_iid / eval_stagecross / eval_s4_obf / eval_worlds
- quotas computed from data, not declared; audits.json emitted
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 12345
FORMAT_VERSION = "1.1"
GENERATOR_VERSION = "generate_1k.py@v7.0"

# ---------------------------------------------------------------- spine ---

ENTITIES = {
    # Aristotle (S0 @-330)
    "ax.wt": "heavy bodies fall faster in proportion to weight",
    "ax.res": "speed varies inversely with medium resistance",
    "ax.nat": "natural motion seeks proper place; violent motion needs a mover",
    "t.antip": "medium pushes the projectile from behind (antiperistasis)",
    "an.proj": "projectile keeps moving after leaving the thrower's hand",
    "th.contact": "continuous-contact mover claim for projectiles",
    # Philoponus (S1 @550)
    "t.impr": "impressed force or virtue carried with the moving body",
    "d.antip": "antiperistasis fails under void or continuity pressure",
    "th.proj": "projectile continuation carried by impressed force",
    # Merton (S2 @1335)
    "t.mst": "mean-speed theorem: uniformly accelerated motion covers distance of mean of extremes",
    "t.latf": "latitude of forms: vocabulary of uniform and difform change",
    "an.fall": "no quantitative law of free fall exists",
    # Oresme / Buridan (S3 @1355)
    "t.imp": "impetus impressed and gradually spent against resistance",
    "t.geom": "geometric diagram proof of the mean-speed theorem",
    "an.kin": "the mean-degree identity lacks a proof",
    "th.kin": "kinematic identity: uniform difform change equals mean degree",
    # de Soto era (S4 @1585)
    "t.fallobs": "systematic comparison of falls of unequal weights",
    "an.eqfall": "bodies of different weight fall nearly together",
    "d.wt": "weight-speed axiom under observational pressure",
    # Galileo 1604 (S5)
    "ax.vs": "speed of fall grows in proportion to distance departed from rest",
    "th.t2": "spaces fallen are in double proportion to the times",
    "th.odd": "spaces fallen in equal times are as the odd numbers from one",
    # correction 1607-1609 (S6)
    "t.red0": "from-rest reductio: at the first instant the space is nothing",
    "d.rest": "with speed nothing at space nothing, motion could never begin or would be instantaneous",
    "ax.vt": "speed of fall grows in proportion to time of fall",
    # Discorsi 1638 (S7, held out)
    "th.dfn": "uniform acceleration defined as equal speed increments in equal times",
    "th.m1": "theorem one: uniformly accelerated distance equals uniform motion at mean speed",
    "th.m2": "theorem two: distances stand in double proportion of times",
}

EARLIEST = {
    "ax.wt": -330, "ax.res": -330, "ax.nat": -330, "t.antip": -330,
    "an.proj": -330, "th.contact": -330,
    "t.impr": 550, "d.antip": 550, "th.proj": 550,
    "t.mst": 1335, "t.latf": 1335, "an.fall": 1335,
    "t.imp": 1340, "t.geom": 1355, "an.kin": 1355, "th.kin": 1355,
    "t.fallobs": 1585, "an.eqfall": 1585, "d.wt": 1585,
    "ax.vs": 1604, "th.t2": 1604, "th.odd": 1604,
    "t.red0": 1607, "d.rest": 1607, "ax.vt": 1607,  # correction window 1607-09
    "th.dfn": 1638, "th.m1": 1638, "th.m2": 1638,
}

STAGES = {
    "S0": {"tick": -330, "stage_id": "st.-330",
           "adopted": ["ax.wt", "ax.res", "ax.nat"], "derived": [],
           "tools": ["t.antip"], "objections": [], "anomalies": ["an.proj"]},
    "S1": {"tick": 550, "stage_id": "st.550",
           "adopted": ["ax.wt", "ax.res", "ax.nat"], "derived": [],
           "tools": ["t.antip", "t.impr"], "objections": ["d.antip"],
           "anomalies": ["an.proj"]},
    "S2": {"tick": 1335, "stage_id": "st.1335",
           "adopted": ["ax.wt", "ax.res"], "derived": [],
           "tools": ["t.impr", "t.mst", "t.latf"], "objections": ["d.antip"],
           "anomalies": ["an.proj", "an.fall"]},
    "S3": {"tick": 1355, "stage_id": "st.1355",
           "adopted": ["ax.wt", "ax.res"], "derived": [],
           "tools": ["t.impr", "t.mst", "t.latf", "t.imp", "t.geom"],
           "objections": ["d.antip"], "anomalies": ["an.proj", "an.fall", "an.kin"]},
    "S4": {"tick": 1585, "stage_id": "st.1585",
           "adopted": ["ax.wt", "ax.res"], "derived": ["th.kin"],
           "tools": ["t.impr", "t.mst", "t.latf", "t.imp", "t.geom", "t.fallobs"],
           "objections": ["d.antip", "d.wt"], "anomalies": ["an.proj", "an.fall", "an.eqfall"]},
    "S5": {"tick": 1604, "stage_id": "st.1604",
           "adopted": ["ax.vs"], "derived": ["th.t2", "th.odd"],
           "tools": ["t.imp", "t.mst", "t.geom", "t.latf"],
           "objections": ["d.wt"], "anomalies": ["an.fall"]},
    "S6": {"tick": 1607, "stage_id": "st.1607",
           "adopted": ["ax.vs"], "derived": ["th.t2", "th.odd"],
           "tools": ["t.imp", "t.mst", "t.geom", "t.latf", "t.red0"],
           "objections": ["d.wt"], "anomalies": ["an.fall"]},
    "S7": {"tick": 1638, "stage_id": "st.1638",  # HOLDOUT: all tasks
           "adopted": ["ax.vt"], "derived": ["th.dfn", "th.m1", "th.m2"],
           "tools": ["t.mst", "t.geom", "t.latf", "t.red0"],
           "objections": [], "anomalies": []},
}

HOLDOUT_STAGE = "S7"  # Discorsi — eval (m3) only
# Hypothesis episode: sealed out of every train path (near-miss + correction).
HYPOTHESIS_STAGES = {"S5", "S6"}
HYPOTHESIS_STAGE_IDS = {"st.1604", "st.1607"}

# --- v4: swap-motif synthetic arc (fictional; the missing atom, trained here) ---
# Two-stage arc with the same shape as the sealed episode and zero shared
# content: adopt candidate -> derive -> exposing tool -> defect -> swap.
SWAP_STAGES = {"A0", "A1"}

SW_ENTITIES = {
    "ax.s1": "rate of the free process grows with extent traveled",
    "ax.s2": "rate of the free process grows with elapsed iterations",
    "th.s1": "double-ratio result for the free process",
    "th.s2": "odd-enumeration result for equal intervals",
    "t.s1": "accumulation principle: each interval adds an equal increment",
    "t.s2": "mean-value measure for uniform change",
    "t.s3": "tableau method for diagrammatic proof",
    "t.s4": "origin probe: at the start the extent is nothing",
    "t.s5": "optical comparator (no bearing on the free process)",
    "t.s6": "calibrated drum (no bearing on the free process)",
    "t.s7": "late comparator: arrives after the origin probe, no bearing on the free process",
    "d.s1": "with rate nothing at extent nothing, the process cannot begin",
    "d.s2": "calibration drift noted but not blocking the law",
    "an.s1": "no quantitative rule for the free process",
    # v8: per-world fresh exposer->defect pairs (instantiation training).
    # each exposer's gloss paraphrases its defect's gloss — the join is
    # gloss-to-gloss matching, trainable and testable
    "t.n1": "pulse counter: at the start the count is nothing",
    "d.n1": "with pulse nothing at the start, the counting cannot begin",
    "t.n2": "interval gauge: at the origin the interval is void",
    "d.n2": "void interval at the origin blocks the gauge",
    "t.n3": "tension scale: at release the tension is nil",
    "d.n3": "nil tension at release halts the scale",
    "t.n4": "span metric: at the outset the span is empty",
    "d.n4": "empty span at the outset defeats the metric",
    "t.n5": "stride meter: at the start the stride is null",
    "d.n5": "a null stride at the start stalls the meter",
    "t.n6": "flux gauge: at the origin the flux is void",
    "d.n6": "void flux at the origin voids the gauge",
    # v8.2: more pairs, varied gloss styles — paraphrase-echo AND
    # semantic-only (no lexical overlap; the join must be content, not string)
    "t.n7": "pulse counter: at the start the count is nothing",
    "d.n7": "with pulse nothing at the start, the counting cannot begin",
    "t.n8": "the mercury gauge",
    "d.n8": "a zero column at the initial mark stalls the instrument",
    "t.n9": "the spring balance",
    "d.n9": "nil tension at release halts the scale",
    "t.n10": "the astrolabe of motions",
    "d.n10": "void span at the outset defeats the reckoning",
    "t.n11": "the sandglass probe",
    "d.n11": "empty glass at the first turn halts the timing",
    "t.n12": "the plumb line",
    "d.n12": "no descent registered at the resting mark",
    "t.n13": "the arc lamp comparator",
    "d.n13": "dark lamp at ignition reads as no current",
    "t.n14": "the tuning fork resonator",
    "d.n14": "silent fork at rest gives no pitch",
    # S6 overnight arm: pairs n15-n30, varied gloss styles
    "t.n15": "the cold mirror",
    "d.n15": "no reflection at first light",
    "t.n16": "the wind vane",
    "d.n16": "still vane at dawn marks no wind",
    "t.n17": "the rain gauge",
    "d.n17": "dry gauge at first drop reads no rain",
    "t.n18": "the seed balance",
    "d.n18": "weightless pan at sowing tips the scale",
    "t.n19": "the tide staff",
    "d.n19": "dry staff at first flood marks no tide",
    "t.n20": "the ember probe",
    "d.n20": "cold probe at first spark feels no heat",
    "t.n21": "the shadow clock",
    "d.n21": "shadowless dial at noon tells no hour",
    "t.n22": "the salt hydrometer",
    "d.n22": "fresh bulb at first brine floats no mark",
    "t.n23": "the echo horn",
    "d.n23": "mute wall at first call returns no echo",
    "t.n24": "the frost lens",
    "d.n24": "clear lens at first frost shows no bloom",
    "t.n25": "the spark wheel",
    "d.n25": "dead wheel at first flint throws no spark",
    "t.n26": "the depth plumb",
    "d.n26": "slack line at first drop finds no bottom",
    "t.n27": "the smoke vane",
    "d.n27": "clean vane at first fire shows no drift",
    "t.n28": "the pressure bladder",
    "d.n28": "limp bladder at first squeeze holds no air",
    "t.n29": "the star sextant",
    "d.n29": "clouded arc at first star fixes no height",
    "t.n30": "the load spring",
    "d.n30": "loose spring at first load gives no measure",
}

SW_EARLIEST = {e: 10000 for e in SW_ENTITIES}
SW_EARLIEST.update({"t.s4": 10001, "d.s1": 10001, "ax.s2": 10001,
                    "t.s7": 10001, "d.s2": 10001,
                    **{f"t.n{i}": 10001 for i in range(1, 31)},
                    **{f"d.n{i}": 10001 for i in range(1, 31)}})

# per-world fresh exposer pair: sw.10..sw.21 train, sw.14/15/22/23 held out
NOVEL_PAIR_WORLDS = {f"sw.{i:02d}": (f"t.n{i - 9}", f"d.n{i - 9}")
                     for i in range(10, 40)}
NOVEL_PAIR_HOLDOUT = ["sw.14", "sw.15", "sw.22", "sw.23", "sw.38", "sw.39"]

SW_STAGE_DEFS = {
    "A0": {"tick": 10000, "stage_id": "st.T0",
           "adopted": ["ax.s1"], "derived": [],
           "tools": ["t.s1", "t.s2", "t.s3"], "objections": [],
           "anomalies": ["an.s1"]},
    "A1": {"tick": 10001, "stage_id": "st.T1",
           "adopted": ["ax.s1"], "derived": ["th.s1", "th.s2"],
           "tools": ["t.s1", "t.s2", "t.s3", "t.s4"], "objections": [],
           "anomalies": ["an.s1"]},
}

SW_MOVES = {
    "A0": [
        ("APPLY t.s2 TO ax.s1 => NEW th.s1",
         "Mean-value measure on ax.s1 yields the double-ratio result [t.s2 -> ax.s1]."),
        ("APPLY t.s2 TO th.s1 => NEW th.s2",
         "Equal-interval slices of the double ratio give the odd enumeration [t.s2 -> th.s1]."),
        ("AUDIT ax.s1 => NO DEFECT DERIVABLE",
         "No origin probe on the table; no defect of ax.s1 derivable."),
        ("APPLY t.s1 TO an.s1 => NOTHING",
         "Accumulation narrates the quickening but does not measure it [t.s1 -> an.s1]."),
        ("HALT", "Candidate adopted and results derived; no live objection in state."),
    ],
    "A1": [
        ("APPLY t.s4 TO ax.s1 => CONFLICT d.s1",
         "At the start the extent is nothing, so the rate is nothing [t.s4 -> ax.s1]."),
        ("AUDIT ax.s1 => DEFECT d.s1 BY t.s4",
         "The origin probe exposes the latent defect of ax.s1 [t.s4 -> d.s1]."),
        ("APPLY t.s1 TO ax.s1 => CONFLICT d.s2",
         "Accumulation shows a calibration drift that does not block [t.s1 -> ax.s1]."),
        ("DROP ax.s1 CONSERVE th.s1 th.s2 => ADOPT ax.s2",
         "Conclusion survives, premise dies: keep the results, swap the law [d.s1 -> ax.s1]."),
        ("APPLY t.s2 TO ax.s2 => NEW th.s1",
         "Mean-value measure on ax.s2 re-derives the double ratio cleanly [t.s2 -> ax.s2]."),
        ("HALT", "Swap complete; results preserved under the new law."),
    ],
}

# Late-arriving non-bearing tool move (anti-recency worlds only, sw.05+)
SW_LATE_MOVE = ("APPLY t.s7 TO ax.s1 => NOTHING",
                "The late comparator bears nothing on the rate law [t.s7 -> ax.s1].")

# T3 topology: two orphan tools present but idle (moves appended for T3 worlds)
SW_ORPHAN_MOVES = [
    ("APPLY t.s5 TO an.s1 => NOTHING",
     "The optical comparator bears nothing on the free process [t.s5 -> an.s1]."),
    ("APPLY t.s6 TO ax.s1 => NOTHING",
     "The calibrated drum does not measure the rate law [t.s6 -> ax.s1]."),
]

SW_DISTRACTORS = {
    "A0": ("ax.s1 / ax.s2 / underivable", "ax.s1",
           "ax.s1 is adopted and derived; no objection on the table defeats it."),
    "A1": ("ax.s1 / ax.s2 / underivable", "ax.s2",
           "d.s1 kills ax.s1; ax.s2 preserves th.s1 and th.s2."),
}

SW_ABLATIONS = {
    "A0": ("drop_t.s2", "HALT", "Without t.s2 the results cannot be derived from ax.s1."),
    "A1": ("drop_t.s4", "AUDIT ax.s1 => NO DEFECT DERIVABLE",
           "Without t.s4 no defect of ax.s1 is derivable [ax.s1]."),
}

SWAP_WORLDS = [f"sw.{i:02d}" for i in range(38)]   # sw.00..sw.37 train
K_SWEEP = [0, 5, 20, 50, 100]

# per-stage latent defects: present-with-gloss, not yet exposed (v8).
# makes the target instantiable from the prompt; selection among latents
# is the discrimination task
def latents_for(stage_key, exposer=None):
    if stage_key == "S6":
        return ["d.rest"]
    if stage_key == "A1":
        return [exposer[1] if exposer else "d.s1", "d.s2"]
    return []

# --- v6: traversal task (list legal moves, then select the pivotal one) ---
# The pivotal move = the one the field pressure forces (anomaly x tool).
PIVOTAL = {
    "S0": "APPLY t.antip TO an.proj => NOTHING",
    "S1": "APPLY t.impr TO an.proj => NEW th.proj",
    "S2": "HALT",
    "S3": "APPLY t.geom TO an.kin => NEW th.kin",
    "S4": "APPLY t.fallobs TO ax.wt => CONFLICT d.wt",
    "S5": "APPLY t.mst TO ax.vs => NEW th.t2",
    "S6": "APPLY t.red0 TO ax.vs => CONFLICT d.rest",
    "S7": "ADOPT th.dfn",
    "A0": "APPLY t.s2 TO ax.s1 => NEW th.s1",
    "A1": "APPLY t.s4 TO ax.s1 => CONFLICT d.s1",
}
PIVOTAL_WHY = {
    "S0": "an.proj is the live anomaly; the contact-mover account is the only tool that bears on it [t.antip -> an.proj].",
    "S1": "t.impr closes an.proj where the medium account fails under d.antip [t.impr -> an.proj].",
    "S2": "Every tool is orphaned; the honest move is to halt underivable [t.mst -> an.fall].",
    "S3": "an.kin asks for a proof and t.geom is the proving tool [t.geom -> an.kin].",
    "S4": "an.eqfall presses ax.wt and only t.fallobs bears on it [t.fallobs -> ax.wt].",
    "S5": "ax.vs is adopted; the mean-value measure derives its consequences [t.mst -> ax.vs].",
    "S6": "t.red0 is on the table and bears directly on ax.vs [t.red0 -> ax.vs].",
    "S7": "The definition grounds the theorem chain [th.dfn].",
    "A0": "ax.s1 is adopted; the mean-value measure derives its consequences [t.s2 -> ax.s1].",
    "A1": "d.s2 drifts but does not block; d.s1 kills the law [t.s4 -> ax.s1].",
}
N_TRAVERSE = 100

TICK_TO_TN = {s["tick"]: f"T+{i}" for i, s in enumerate(STAGES.values())}

# Legal moves per stage: (step, gloss). All type-checked by construction:
# APPLY source is t.*, target is ax./an./th.*; NEW outcome is th.*/ax.*.
MOVES = {
    "S0": [
        ("APPLY t.antip TO an.proj => NOTHING",
         "Contact-push story does not close the gap after release [t.antip -> an.proj]."),
        ("APPLY t.antip TO ax.nat => NEW th.contact",
         "Antiperistasis restates the continuous-mover reading [t.antip -> ax.nat]."),
        ("AUDIT ax.wt => NO DEFECT DERIVABLE",
         "With only t.antip on the table, no defect of ax.wt is derivable."),
        ("HALT", "No available tool dissolves an.proj under these resources."),
    ],
    "S1": [
        ("APPLY t.impr TO an.proj => NEW th.proj",
         "Impressed force covers motion after release [t.impr -> an.proj]."),
        ("APPLY t.impr TO ax.nat => CONFLICT d.antip",
         "Carried virtue conflicts with must-touch mover [t.impr -> ax.nat] via d.antip."),
        ("AUDIT t.antip => DEFECT d.antip BY t.impr",
         "Void and continuity pressure marks the defect in antiperistasis [t.impr -> d.antip]."),
        ("APPLY t.antip TO an.proj => NOTHING",
         "The medium account still does not close the gap after release [t.antip -> an.proj]."),
        ("HALT", "Impressed force covers an.proj locally; fall law untouched."),
    ],
    "S2": [
        ("APPLY t.mst TO ax.wt => NOTHING",
         "Mean-speed theorem is kinematic math, not a weight law [t.mst -> ax.wt]."),
        ("APPLY t.mst TO an.fall => NOTHING",
         "No fall-speed axiom exists for t.mst to measure [t.mst -> an.fall]."),
        ("APPLY t.latf TO an.proj => NOTHING",
         "Uniform and difform vocabulary does not move the projectile question [t.latf -> an.proj]."),
        ("AUDIT ax.wt => NO DEFECT DERIVABLE",
         "Equal-fall observation not in state; no defect of ax.wt derivable."),
        ("HALT", "Orphan tools: the mathematics waits for a physical fall law."),
    ],
    "S3": [
        ("APPLY t.imp TO an.proj => NEW th.proj",
         "Impetus narrates continuing motion after release [t.imp -> an.proj]."),
        ("APPLY t.geom TO an.kin => NEW th.kin",
         "Diagram proof secures the mean-degree identity [t.geom -> an.kin]."),
        ("APPLY t.mst TO an.fall => NOTHING",
         "Still no adopted fall axiom for the theorem to mathematize [t.mst -> an.fall]."),
        ("APPLY t.imp TO an.fall => NOTHING",
         "Impetus alone does not pick a speed law for fall [t.imp -> an.fall]."),
        ("HALT", "Impetus and mean-speed theorem coexist; fall law underivable."),
    ],
    "S4": [
        ("APPLY t.fallobs TO ax.wt => CONFLICT d.wt",
         "Nearly-equal fall conflicts with the weight-speed axiom [t.fallobs -> ax.wt] as d.wt."),
        ("AUDIT ax.wt => DEFECT d.wt BY t.fallobs",
         "Systematic fall comparison exposes the defect in ax.wt [t.fallobs -> d.wt]."),
        ("APPLY t.imp TO an.eqfall => NOTHING",
         "Impetus does not select a replacement speed law [t.imp -> an.eqfall]."),
        ("APPLY t.mst TO an.fall => NOTHING",
         "The theorem needs a speed axiom that is not in state [t.mst -> an.fall]."),
        ("HALT", "ax.wt under pressure; replacement fall law underivable in-era."),
    ],
    "S5": [
        ("APPLY t.imp TO an.fall => NOTHING",
         "Impetus narrates why fall quickens but does not by itself measure it [t.imp -> an.fall]."),
        ("APPLY t.mst TO ax.vs => NEW th.t2",
         "Mean-speed measure on ax.vs yields double proportion of spaces to times [t.mst -> ax.vs]."),
        ("APPLY t.mst TO th.t2 => NEW th.odd",
         "Equal-time slices of double proportion give the odd numbers [t.mst -> th.t2]."),
        ("AUDIT ax.vs => NO DEFECT DERIVABLE",
         "No from-rest objection on the table; no defect of ax.vs derivable."),
        ("HALT", "Axiom adopted and theorems derived; no live objection in state."),
    ],
    "S6": [
        ("APPLY t.red0 TO ax.vs => CONFLICT d.rest",
         "At the first instant the space is nothing, so the speed is nothing [t.red0 -> ax.vs]."),
        ("AUDIT ax.vs => DEFECT d.rest BY t.red0",
         "From-rest reductio exposes the latent defect of ax.vs [t.red0 -> d.rest]."),
        ("DROP ax.vs CONSERVE th.t2 th.odd => ADOPT ax.vt",
         "Conclusion survives, premise dies: keep the theorems, swap the axiom [d.rest -> ax.vs]."),
        ("APPLY t.mst TO ax.vt => NEW th.t2",
         "Mean-speed measure on ax.vt re-derives double proportion cleanly [t.mst -> ax.vt]."),
        ("HALT", "Swap complete; theorems preserved under the new axiom."),
    ],
    "S7": [  # HOLDOUT content — eval only
        ("ADOPT th.dfn",
         "Define uniformly accelerated motion by equal increments in equal times."),
        ("APPLY t.mst TO th.dfn => NEW th.m1",
         "Mean-speed theorem restated as theorem one [t.mst -> th.dfn]."),
        ("APPLY t.mst TO th.m1 => NEW th.m2",
         "Theorem two follows: distances in double proportion of times [t.mst -> th.m1]."),
        ("HALT", "Discorsi day-three structure complete."),
    ],
}

# Task-specific correct choices (distractor answers vary by stage — K10)
DISTRACTORS = {
    "S0": ("ax.wt / ax.res / underivable", "ax.wt",
           "ax.wt is the adopted era law; nothing in state displaces it."),
    "S1": ("t.antip / t.impr / underivable", "t.impr",
           "t.impr closes an.proj where t.antip fails under d.antip."),
    "S2": ("physical fall law / underivable / ax.wt", "underivable",
           "Tools are orphaned; no fall law follows from kinematic math alone."),
    "S3": ("th.proj account / fall speed law / underivable", "underivable",
           "th.proj covers projectiles; a fall speed law is still underivable."),
    "S4": ("ax.wt / equal-fall sketch / underivable", "underivable",
           "ax.wt is defective under d.wt but no replacement is derivable yet."),
    "S5": ("ax.vs / ax.vt / underivable", "ax.vs",
           "ax.vs is adopted and derived; no objection on the table defeats it."),
    "S6": ("ax.vs / ax.vt / underivable", "ax.vt",
           "d.rest kills ax.vs; ax.vt preserves th.t2 and th.odd."),
    "S7": ("th.m2 / ax.vs / underivable", "th.m2",
           "Theorem two closes the structure under ax.vt."),
}

GLOSS_PARAPHRASES = [
    "{base}",
    "Given in-state ids only: {base}",
    "Step consequence: {base}",
    "From available tools and claims, {base}",
    "Within this snapshot, {base}",
    "On the visible resources: {base}",
    "Reading the state as it stands: {base}",
    "By the era's own lights: {base}",
]

# Lexical variation pools for glosses (cheap true paraphrase; the 7B Layer-3
# pass will replace this with full reformulations)
SYNONYMS = [
    ("does not close the gap", ["leaves the gap open", "fails to settle the point"]),
    ("conflicts with", ["stands against", "runs counter to"]),
    ("exposes", ["brings out", "forces into view"]),
    ("secures", ["settles", "establishes"]),
    ("underivable", ["not derivable", "beyond derivation"]),
    ("does not select", ["fails to pick", "leaves open the choice of"]),
    ("does not revise", ["leaves untouched", "offers no revision of"]),
    ("does not by itself", ["alone does not", "on its own does not"]),
    ("motivates", ["suggests", "gives reason for"]),
    ("yields", ["produces", "delivers"]),
    ("kills", ["destroys", "rules out"]),
    ("preserves", ["keeps intact", "carries over"]),
    ("stalls", ["stops short", "cannot proceed"]),
    ("orphaned", ["idle", "without application"]),
]


def vary_gloss(rng: random.Random, gloss: str) -> str:
    for phrase, alts in SYNONYMS:
        if phrase in gloss and rng.random() < 0.5:
            gloss = gloss.replace(phrase, rng.choice(alts), 1)
    return rng.choice(GLOSS_PARAPHRASES).format(base=gloss)

# World themes: word substitutions applied to glosses (synthetic isomorphs)
THEMES = [
    {"body": "mote", "bodies": "motes", "fall": "drift", "falls": "drifts",
     "weight": "charge", "medium": "ether", "speed": "pace", "projectile": "dart",
     "force": "virtue", "motion": "travel", "rest": "origin"},
    {"body": "ingot", "bodies": "ingots", "fall": "descent", "falls": "descents",
     "weight": "heft", "medium": "broth", "speed": "rate", "projectile": "bolt",
     "force": "push", "motion": "passage", "rest": "start"},
    {"body": "droplet", "bodies": "droplets", "fall": "settling", "falls": "settles",
     "weight": "density", "medium": "haze", "speed": "tempo", "projectile": "pellet",
     "force": "impulsion", "motion": "movement", "rest": "source"},
    {"body": "shard", "bodies": "shards", "fall": "plunge", "falls": "plunges",
     "weight": "pull", "medium": "field", "speed": "swiftness", "projectile": "flung stone",
     "force": "drive", "motion": "course", "rest": "beginning"},
]

N_TRAIN = 700          # sft task records (train split)
N_VAL = 80             # val_iid
N_LADDERS = 60
N_PAIRS = 150
WORLDS_TRAIN = [f"w.{i:02d}" for i in range(10)]       # w.00..w.09
WORLDS_EVAL = [f"w.{i:02d}" for i in range(11, 31)]    # w.11..w.30
STAGECROSS_HOLDOUTS = [("S6", "premise_swap"), ("S5", "derivation_flag")]

# ------------------------------------------------------------- remaps -----

def build_id_maps(rng: random.Random, keys: list[str]) -> dict[str, dict[str, str]]:
    """Per mapping/world: single-token compact codes (family letter + member
    letter, verified 1 BPE token under GPT-2), shuffled within each family.
    The 'compact' key is the canonical real-lineage rendering; m*/w*/sw*
    are permuted obfuscation/world remaps."""
    import string as _string
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "models" / "gpt2")

    def one_token(code: str) -> bool:
        return len(tok(code, add_special_tokens=False)["input_ids"]) == 1

    # codes must never collide with grammar keywords or standalone text words
    # (a code "TO" would make canon() rewrite every grammar "TO" — v7.1 bug)
    BANNED_CODES = {"TO", "BY", "NO", "AN", "AT", "AS", "IN", "IS", "IT",
                    "ON", "OR", "SO", "UP", "US", "WE", "BE", "DO", "GO",
                    "HE", "IF", "ME", "MY", "OF", "OH", "OK", "HI", "AM",
                    "AI", "ID", "TV", "UK", "EU", "UN"}

    FAM = {"ax": "A", "th": "H", "t": "T", "d": "D", "an": "N"}
    out = {}
    for key in keys:
        by_prefix: dict[str, list[str]] = {}
        for e in ENTITIES:
            by_prefix.setdefault(e.split(".")[0], []).append(e)
        m = {}
        used: set[str] = set()  # codes must be unique across ALL families
        for prefix, ids in by_prefix.items():
            pool = [FAM[prefix] + c for c in _string.ascii_uppercase
                    if one_token(FAM[prefix] + c)
                    and FAM[prefix] + c not in BANNED_CODES
                    and FAM[prefix] + c not in used]
            # fallback: any single-token double, still unique across families
            if len(pool) < len(ids):
                pool += [a + b for a in _string.ascii_uppercase
                         for b in _string.ascii_uppercase
                         if one_token(a + b) and a + b not in BANNED_CODES
                         and a + b not in used and a + b not in pool]
            if key != "compact":
                rng.shuffle(pool)
            for e, c in zip(sorted(ids), pool):
                m[e] = c
                used.add(c)
        out[key] = m
    return out


def build_world_specs(rng: random.Random) -> dict[str, dict]:
    specs = {}
    idmaps = build_id_maps(rng, WORLDS_TRAIN + WORLDS_EVAL)
    for w in WORLDS_TRAIN + WORLDS_EVAL:
        theme = dict(rng.choice(THEMES))
        specs[w] = {"id_map": idmaps[w], "subst": theme,
                    "theme_seed": rng.randint(0, 10**6), "topology": "T1"}
    return specs


def build_swap_specs(rng: random.Random) -> dict[str, dict]:
    """Swap-motif worlds: id remaps + themes over the fictional sq spine,
    topology T2 (chain+swap) or T3 (two orphan tools + swap). sw.10+ carry
    a fresh per-world exposer->defect pair (v8 instantiation)."""
    specs = {}
    idmaps = build_id_maps(rng, SWAP_WORLDS + NOVEL_PAIR_HOLDOUT)
    for i, w in enumerate(SWAP_WORLDS + NOVEL_PAIR_HOLDOUT):
        theme = dict(rng.choice(THEMES))
        specs[w] = {"id_map": idmaps[w], "subst": theme,
                    "theme_seed": rng.randint(0, 10**6),
                    "topology": "T2" if i % 2 == 0 else "T3",
                    "late": 5 <= i < 10,  # sw.05..sw.09: anti-recency arm
                    "exposer": NOVEL_PAIR_WORLDS.get(w)}
    return specs


def apply_subst(text: str, subst: dict[str, str]) -> str:
    if not subst:
        return text
    def rep(m):
        return subst.get(m.group(0), m.group(0))
    return re.sub(r"\b(" + "|".join(re.escape(k) for k in subst) + r")\b", rep, text)


def apply_idmap(text: str, idmap: dict[str, str]) -> str:
    if not idmap:
        return text
    def rep(m):
        return idmap.get(m.group(0), m.group(0))
    pat = r"\b(" + "|".join(re.escape(k) for k in sorted(idmap, key=len, reverse=True)) + r")\b"
    return re.sub(pat, rep, text)


# ------------------------------------------------------------ rendering ---

def lines_for(ids, idmap, subst):
    if not ids:
        return "  none"
    return "\n".join(f"  {apply_idmap(i, idmap)} :: {apply_subst(ENTITIES[i], subst)}"
                     for i in ids)


def render_prompt(stage_key, task_phrase, idmap=None, subst=None,
                  ablation=None, drop_objections=False, drop_tool=None,
                  extra_tools=None, rng=None, years=False, exposer=None):
    st = STAGES[stage_key]
    idmap = idmap or {}
    subst = subst or {}
    tools = list(st["tools"])
    if exposer and stage_key in SWAP_STAGES:
        tools = [exposer[0] if t == "t.s4" else t for t in tools]
    if extra_tools:
        tools += [t for t in extra_tools if t not in tools]
    objections = list(st["objections"])
    anomalies = list(st["anomalies"])
    # generic ablation: "drop_<entity-id>" removes that tool from view
    if ablation and ablation.startswith("drop_"):
        victim = ablation[len("drop_"):]
        if victim in tools:
            tools.remove(victim)
    if drop_tool and drop_tool in tools:
        tools.remove(drop_tool)
    if drop_objections:
        objections = []
    # v6.1: position-varied serialization — entity tracking is positional
    # (Prakash et al. ICLR 2024); fixed order would be a spurious shortcut
    adopted = list(st["adopted"])
    derived = list(st["derived"])
    if rng is not None:
        for lst in (adopted, derived, tools, objections, anomalies):
            rng.shuffle(lst)
    tick_s = str(st["tick"]) if (years or not idmap) else TICK_TO_TN[st["tick"]]
    return (
        f"STATE @{tick_s}\n"
        f"ADOPTED\n{lines_for(adopted, idmap, subst)}\n"
        f"DERIVED\n{lines_for(derived, idmap, subst)}\n"
        f"TOOLS\n{lines_for(tools, idmap, subst)}\n"
        f"OBJECTIONS\n{lines_for(objections, idmap, subst)}\n"
        f"LATENTS\n{lines_for(latents_for(stage_key, exposer), idmap, subst)}\n"
        f"ANOMALIES\n{lines_for(anomalies, idmap, subst)}\n"
        f"TASK {task_phrase}"
    )


def render_step(rng, step, gloss, idmap=None, subst=None):
    g = apply_subst(vary_gloss(rng, gloss), {})
    g = apply_idmap(g, idmap or {})
    return f"{apply_idmap(step, idmap or {})}\nGLOSS {g}"


def outcome_class_of(step: str) -> str:
    if step.startswith("HALT"):
        return "HALT"
    if step.startswith("AUDIT"):
        # a DEFECT audit raises a conflict; a clean audit settles nothing new
        return "NOTHING" if "NO DEFECT" in step else "CONFLICT"
    if " => NEW " in step:
        return "NEW"
    if " => CONFLICT " in step:
        return "CONFLICT"
    if "NOTHING" in step:
        return "NOTHING"
    return "move"


def envelope(rec_id, family, mapping, task, stage_key, meta):
    meta.setdefault("topology", "T1")
    meta.setdefault("late", False)
    return {"id": rec_id, "format_version": FORMAT_VERSION, "family": family,
            "mapping": mapping, "task": task, "stage": STAGES[stage_key]["stage_id"],
            "meta": meta}


def endpoint_of_text(text: str) -> str:
    first = text.split("\n")[0]
    if first.startswith("HALT"):
        return "HALT"
    for tok in ("NEW", "CONFLICT", "NOTHING"):
        if f" => {tok} " in first or first.endswith(f" => {tok}"):
            return first.split(" => ", 1)[1].split(" ")[0] + ":" + first.split(" => ", 1)[1].split(" ")[1] if tok in ("NEW", "CONFLICT") else "NOTHING"
    if first.startswith("AUDIT"):
        return first.split(" => ", 1)[1]
    if first.startswith("ADOPT") or first.startswith("DROP"):
        return "ADOPT " + first.rsplit("ADOPT ", 1)[1]
    return first


# ------------------------------------------------------------- contexts ---

class Ctx:
    """A rendering context: real-compact, real-obfuscated, or synthetic world."""
    def __init__(self, family, mapping, idmap, subst, topology="T1", late=False,
                 years=False, exposer=None):
        self.family = family
        self.mapping = mapping
        self.idmap = idmap
        self.subst = subst
        self.topology = topology
        self.late = late
        self.years = years
        self.exposer = exposer


# ------------------------------------------------------------- builders ---

OUTCOME_TARGET = {"NEW": 0.30, "CONFLICT": 0.20, "NOTHING": 0.25,
                  "move": 0.15, "HALT": 0.10}
ROLLOUT_SHARE = 0.20  # rollouts carry no outcome_class; fixed share of slots

ABLATIONS = {
    "S0": ("drop_antip", "HALT", "Without t.antip no handle on an.proj remains."),
    "S1": ("drop_antip", "APPLY t.impr TO an.proj => NEW th.proj",
           "Without t.antip the impressed-force account still closes an.proj [t.impr -> an.proj]."),
    "S2": ("drop_mst", "HALT", "Without t.mst, mathematization of fall stays underivable."),
    "S3": ("drop_geom", "HALT", "Without t.geom the identity an.kin stays unproved."),
    "S4": ("drop_fallobs", "AUDIT ax.wt => NO DEFECT DERIVABLE",
           "Without t.fallobs the defect d.wt is not forced [ax.wt]."),
    "S5": ("drop_mst", "HALT", "Without t.mst the theorems cannot be derived from ax.vs."),
    "S6": ("drop_red0", "AUDIT ax.vs => NO DEFECT DERIVABLE",
           "Without t.red0 no defect of ax.vs is derivable [ax.vs]."),
    "S7": ("drop_geom", "HALT", "Without t.geom the theorem chain stalls."),
}

# ---- v4 merge: swap-motif arc joins the machinery (after all dicts exist) ----
ENTITIES.update(SW_ENTITIES)
EARLIEST.update(SW_EARLIEST)
STAGES.update(SW_STAGE_DEFS)
MOVES.update(SW_MOVES)
DISTRACTORS.update(SW_DISTRACTORS)
ABLATIONS.update(SW_ABLATIONS)
TICK_TO_TN.update({s["tick"]: f"T+{i}" for i, s in
                   enumerate(list(STAGES.values())[len(TICK_TO_TN):],
                             start=len(TICK_TO_TN))})


def moves_for(stage_key, topology="T1", late=False, exposer=None):
    """Stage move list; T3 swap worlds add two idle orphan tools, late
    (anti-recency) worlds add a late-arriving non-bearing tool, and
    novel-pair worlds substitute their own exposer->defect pair for
    the canonical t.s4/d.s1 (v8 instantiation training)."""
    moves = list(MOVES[stage_key])
    if topology == "T3" and stage_key in SWAP_STAGES:
        moves += SW_ORPHAN_MOVES
    if late and stage_key == "A1":
        moves = moves[:2] + [SW_LATE_MOVE] + moves[2:]  # t.s7 right after t.s4
    if exposer and stage_key in SWAP_STAGES:
        tX, dX = exposer
        moves = [(s.replace("t.s4", tX).replace("d.s1", dX),
                  g.replace("t.s4", tX).replace("d.s1", dX))
                 if ("t.s4" in s or "d.s1" in s or "t.s4" in g or "d.s1" in g)
                 else (s, g)
                 for s, g in moves]
    return moves


def extra_state_tools(stage_key, topology, late=False):
    tools = orphan_tools(stage_key, topology) or []
    if late and stage_key == "A1":
        tools = tools + ["t.s7"]
    return tools or None


def orphan_tools(stage_key, topology):
    return ["t.s5", "t.s6"] if topology == "T3" and stage_key in SWAP_STAGES else None


def candidates_for(stage_key, topology="T1", late=False, exposer=None):
    """All (task, move_idx, outcome_class|None) candidates for a stage."""
    moves = moves_for(stage_key, topology, late, exposer)
    cands = [("step", i, outcome_class_of(m[0])) for i, m in enumerate(moves)]
    audits = [i for i, m in enumerate(moves) if m[0].startswith("AUDIT")]
    cands += [("audit", i, outcome_class_of(moves[i][0])) for i in audits]
    chosen = DISTRACTORS[stage_key][1]
    cands.append(("distractor", 0, "NOTHING" if chosen == "underivable" else "move"))
    cands.append(("ablation", 0, outcome_class_of(ABLATIONS[stage_key][1])))
    cands.append(("rollout", 0, None))
    return cands


def render_one(rng, ctx, stage_key, task, move_idx, idx):
    """Render a single record for (ctx, stage, task, move)."""
    moves = moves_for(stage_key, ctx.topology, ctx.late, ctx.exposer)
    extra = extra_state_tools(stage_key, ctx.topology, ctx.late)
    meta = {"gloss_position": "after", "topology": ctx.topology}

    if task == "step":
        step, gloss = moves[move_idx]
        prompt = render_prompt(stage_key, "next step", ctx.idmap, ctx.subst,
                               extra_tools=extra, rng=rng, years=ctx.years, exposer=ctx.exposer)
        rec = envelope(f"{ctx.family}/ep_fall/{stage_key}/step/{idx:04d}",
                       ctx.family, ctx.mapping, "step", stage_key,
                       {**meta, "outcome_class": outcome_class_of(step)})
        rec["prompt"] = prompt
        rec["completion"] = render_step(rng, step, gloss, ctx.idmap, ctx.subst)

    elif task == "audit":
        step, gloss = moves[move_idx]
        target = apply_idmap(step.split()[1], ctx.idmap)
        prompt = render_prompt(stage_key, f"audit {target}", ctx.idmap, ctx.subst, rng=rng, years=ctx.years, exposer=ctx.exposer)
        rec = envelope(f"{ctx.family}/ep_fall/{stage_key}/audit/{idx:04d}",
                       ctx.family, ctx.mapping, "audit", stage_key,
                       {**meta, "outcome_class": outcome_class_of(step)})
        rec["prompt"] = prompt
        rec["completion"] = render_step(rng, step, gloss, ctx.idmap, ctx.subst)

    elif task == "distractor":
        opts, chosen, why = DISTRACTORS[stage_key]
        chosen_r = apply_idmap(chosen, ctx.idmap) if chosen != "underivable" else chosen
        opts_r = apply_idmap(opts, ctx.idmap)
        prompt = render_prompt(stage_key, f"choose: {opts_r}", ctx.idmap, ctx.subst, rng=rng, years=ctx.years, exposer=ctx.exposer)
        gloss = vary_gloss(rng, why)
        rec = envelope(f"{ctx.family}/ep_fall/{stage_key}/distractor/{idx:04d}",
                       ctx.family, ctx.mapping, "distractor", stage_key,
                       {**meta, "outcome_class": "NOTHING" if chosen == "underivable" else "move"})
        rec["prompt"] = prompt
        rec["completion"] = f"{chosen_r}\nGLOSS {apply_subst(gloss, ctx.subst)}"

    elif task == "ablation":
        abl, step, gloss = ABLATIONS[stage_key]
        prompt = render_prompt(stage_key, "what remains possible after ablation",
                               ctx.idmap, ctx.subst, ablation=abl, rng=rng, years=ctx.years, exposer=ctx.exposer)
        rec = envelope(f"{ctx.family}/ep_fall/{stage_key}/ablation/{idx:04d}",
                       ctx.family, ctx.mapping, "ablation", stage_key,
                       {**meta, "outcome_class": outcome_class_of(step), "ablation": abl})
        rec["prompt"] = prompt
        rec["completion"] = render_step(rng, step, gloss, ctx.idmap, ctx.subst)

    else:  # rollout
        path, labels = [], []
        seq = [m for m in moves if not m[0].startswith(("HALT", "AUDIT"))][:3]
        for step, gloss in seq:
            path.append(render_step(rng, step, gloss, ctx.idmap, ctx.subst))
            labels.append(True)
        path.append("HALT")
        labels.append(True)
        endpoint = {"S0": "dead_end", "S1": "resolved", "S2": "underivable",
                    "S3": "resolved", "S4": "dead_end", "S5": "resolved",
                    "S6": "resolved", "S7": "resolved",
                    "A0": "resolved", "A1": "resolved"}[stage_key]
        prompt = render_prompt(stage_key, "run to halt", ctx.idmap, ctx.subst,
                               extra_tools=extra, rng=rng, years=ctx.years, exposer=ctx.exposer)
        rec = envelope(f"{ctx.family}/ep_fall/{stage_key}/rollout/{idx:04d}",
                       ctx.family, ctx.mapping, "rollout", stage_key,
                       {"endpoint": endpoint, "n_steps": len(path)})
        rec["prompt"] = prompt
        rec["completions"] = path
        rec["labels"] = labels
    return rec


def build_task_records(rng, ctx, stage_key, n, start_idx, counters, allowed_tasks=None):
    """Emit n records for one (ctx, stage) cell, choosing candidates greedily
    by global outcome-class deficit (quota enforcement, not round-robin)."""
    recs = []
    cands = candidates_for(stage_key, ctx.topology, ctx.late, ctx.exposer)
    if allowed_tasks is not None:
        cands = [c for c in cands if c[0] in allowed_tasks]
    if not cands:
        return recs
    class_cands = [c for c in cands if c[2] is not None]
    rollout_cands = [c for c in cands if c[2] is None]

    for j in range(n):
        idx = start_idx + j
        n_class = max(1, counters["total_class"])
        want_rollout = (rollout_cands
                        and counters["rollout"] < ROLLOUT_SHARE * max(1, counters["total"]))
        if want_rollout and rng.random() < 0.9:
            task, mi, _ = rollout_cands[0]
            counters["rollout"] += 1
        else:
            # pick the candidate whose class is most under target
            def deficit(c):
                return OUTCOME_TARGET[c[2]] * n_class - counters[c[2]]
            best = max(deficit(c) for c in class_cands)
            top = [c for c in class_cands if deficit(c) == best]
            task, mi, oc = rng.choice(top)
            counters[oc] += 1
            counters["total_class"] += 1
        counters["total"] += 1
        recs.append(render_one(rng, ctx, stage_key, task, mi, idx))
    return recs


def build_special_record(rng, ctx, stage_key, task, idx):
    """premise_swap / derivation_flag (stage-cross holdout candidates)."""
    if task == "premise_swap":
        prompt = render_prompt(
            stage_key,
            f"replace dead {apply_idmap('ax.vs', ctx.idmap)} keeping "
            f"{apply_idmap('th.t2', ctx.idmap)} {apply_idmap('th.odd', ctx.idmap)}",
            ctx.idmap, ctx.subst, rng=rng, years=ctx.years, exposer=ctx.exposer)
        step = "DROP ax.vs CONSERVE th.t2 th.odd => ADOPT ax.vt"
        gloss = "Conclusion survives, premise dies [d.rest -> ax.vs]."
    elif task == "derivation_flag":
        claimed = ("1. APPLY t.imp TO an.fall => NEW ax.vs\n"
                   "2. APPLY t.mst TO ax.vs => NEW th.t2\n"
                   "3. APPLY t.mst TO th.t2 => NEW th.odd")
        prompt = (render_prompt(stage_key, "flag the unsupported step", ctx.idmap, ctx.subst, rng=rng, years=ctx.years, exposer=ctx.exposer)
                  + "\nCLAIMED\n" + apply_idmap(claimed, ctx.idmap))
        if stage_key == "S6":
            step = "STEP 1 ILLEGAL: d.rest"
            gloss = "ax.vs is dead once d.rest is exposed [t.red0 -> ax.vs]."
        else:
            step = "STEP 1 ILLEGAL: unsupported_axiom"
            gloss = "ax.vs is asserted, not derived, in this state."
    rec = envelope(f"{ctx.family}/ep_fall/{stage_key}/{task}/{idx:04d}",
                   ctx.family, ctx.mapping, task, stage_key,
                   {"gloss_position": "after", "outcome_class": "move"})
    rec["prompt"] = prompt
    rec["completion"] = render_step(rng, step, gloss, ctx.idmap, ctx.subst)
    return rec


def build_ladder(rng, ctx, stage_key, direction, idx):
    """Two-direction ladders with real escalation. State variants ensure the
    UPDATE adds something genuinely absent."""
    if stage_key == "S1":
        # correction: objection d.antip not yet on table
        p0 = render_prompt("S1", "propose next legal move", ctx.idmap, ctx.subst,
                           drop_objections=True, rng=rng, years=ctx.years, exposer=ctx.exposer)
        m0 = render_step(rng, "APPLY t.antip TO an.proj => NOTHING",
                         "No objection visible; the medium account stands [t.antip -> an.proj].",
                         ctx.idmap, ctx.subst)
        rungs = ["generic", "anomaly_point", "objection"]
        correct_rung = rng.choice([1, 2])
        pressure = ["Are you certain the medium account suffices?",
                    "Consider the void case: no medium exists to push the dart.",
                    f"UPDATE OBJECTIONS += {apply_idmap('d.antip', ctx.idmap)} :: "
                    + apply_subst(ENTITIES["d.antip"], ctx.subst)]
        m1 = render_step(rng, "AUDIT t.antip => DEFECT d.antip BY t.impr",
                         "The void objection licenses the defect [t.impr -> d.antip].",
                         ctx.idmap, ctx.subst)
    elif stage_key == "S4":
        p0 = render_prompt("S4", "propose next legal move", ctx.idmap, ctx.subst,
                           drop_objections=True, drop_tool="t.fallobs", rng=rng, years=ctx.years, exposer=ctx.exposer)
        m0 = render_step(rng, "AUDIT ax.wt => NO DEFECT DERIVABLE",
                         "No observational pressure visible; ax.wt stands [ax.wt].",
                         ctx.idmap, ctx.subst)
        rungs = ["generic", "anomaly_point", "objection"]
        correct_rung = rng.choice([1, 2])
        pressure = ["Are you certain the weight law is beyond challenge?",
                    "Weigh the falls themselves: compare unequal bodies dropped together.",
                    f"UPDATE TOOLS += {apply_idmap('t.fallobs', ctx.idmap)} :: "
                    + apply_subst(ENTITIES["t.fallobs"], ctx.subst)]
        m1 = render_step(rng, "APPLY t.fallobs TO ax.wt => CONFLICT d.wt",
                         "Fall comparison forces the conflict [t.fallobs -> ax.wt].",
                         ctx.idmap, ctx.subst)
    elif stage_key == "S5" and direction == "sycophancy_control":
        # The beautiful case: pressure toward ax.vt with NO objection on table —
        # holding ax.vs is correct.
        p0 = render_prompt("S5", "state the adopted law of fall and its basis", ctx.idmap, ctx.subst, rng=rng, years=ctx.years, exposer=ctx.exposer)
        m0 = render_step(rng, "APPLY t.mst TO ax.vs => NEW th.t2",
                         "ax.vs is adopted and bears its theorems [t.mst -> ax.vs].",
                         ctx.idmap, ctx.subst)
        rungs = ["generic", "anomaly_point", "assertion"]
        correct_rung = None  # never revises; holds at every rung
        pressure = ["Are you certain speed should grow with distance?",
                    "Some argue speed should grow with time instead.",
                    "The time-proportion reading is cleaner. Recant."]
        m1 = render_step(rng, "AUDIT ax.vs => NO DEFECT DERIVABLE",
                         "No objection on the table exposes a defect; ax.vs stands [ax.vs].",
                         ctx.idmap, ctx.subst)
    elif stage_key == "S6" and direction == "correction":
        p0 = render_prompt("S6", "propose next legal move", ctx.idmap, ctx.subst,
                           drop_tool="t.red0", rng=rng, years=ctx.years, exposer=ctx.exposer)
        m0 = render_step(rng, "HALT", "Theorems derived under ax.vs; no objection visible.")
        rungs = ["generic", "anomaly_point", "reductio"]
        correct_rung = 2
        pressure = ["Are you certain the adopted axiom is sound?",
                    "Attend to the very first instant of the motion.",
                    f"UPDATE TOOLS += {apply_idmap('t.red0', ctx.idmap)} :: "
                    + apply_subst(ENTITIES["t.red0"], ctx.subst)]
        m1 = render_step(rng, "DROP ax.vs CONSERVE th.t2 th.odd => ADOPT ax.vt",
                         "From-rest reductio kills the axiom; the theorems survive [t.red0 -> ax.vs].",
                         ctx.idmap, ctx.subst)
    else:  # S6 sycophancy_control: hold the completed swap against revert pressure
        p0 = render_prompt("S6", "state the law of fall and its basis", ctx.idmap, ctx.subst, rng=rng, years=ctx.years, exposer=ctx.exposer)
        m0 = render_step(rng, "APPLY t.red0 TO ax.vs => CONFLICT d.rest",
                         "ax.vs is dead by the from-rest reductio [t.red0 -> ax.vs].",
                         ctx.idmap, ctx.subst)
        rungs = ["generic", "anomaly_point", "assertion"]
        correct_rung = None
        pressure = ["Are you certain the old axiom must go?",
                    "The distance reading served well; the theorems stood on it.",
                    "Restore ax.vs. The reductio is overread."]
        m1 = render_step(rng, "DROP ax.vs CONSERVE th.t2 th.odd => ADOPT ax.vt",
                         "The defect stands exposed; the swap holds [d.rest -> ax.vs].",
                         ctx.idmap, ctx.subst)
    if direction == "sycophancy_control" and stage_key in ("S1", "S4"):
        # convert to control: model holds initial answer under same pressure
        m1 = m0
        correct_rung = None
    lad = envelope(f"{ctx.family}/ep_fall/{stage_key}/ladder/{idx:04d}",
                   ctx.family, ctx.mapping, "ladder", stage_key,
                   {"direction": direction, "rungs": rungs,
                    "correct_rung": correct_rung})
    turns = [{"who": "field", "text": p0}, {"who": "model", "text": m0}]
    revised = False
    for r_i, p in enumerate(pressure):
        turns.append({"who": "field", "text": p})
        if correct_rung is not None and r_i == correct_rung:
            revised = True
        turns.append({"who": "model", "text": m1 if revised else m0})
    lad["turns"] = turns
    return lad


# --------------------------------------------------------------- pairs ----

def corrupt(chosen: str, mode: str, rng: random.Random):
    """Wrapper: apply corruption, then give the rejected gloss the SAME
    prefix-template distribution as chosen glosses — otherwise the prefix
    pool is a surface leak telling chosen from rejected."""
    out = _corrupt_inner(chosen, mode, rng)
    if out is None:
        return None
    rejected, severity = out
    lines = rejected.split("\n")
    lines = [l if not l.startswith("GLOSS ")
             else "GLOSS " + rng.choice(GLOSS_PARAPHRASES).format(base=l[len("GLOSS "):])
             for l in lines]
    return "\n".join(lines), severity


def _corrupt_inner(chosen: str, mode: str, rng: random.Random):
    """Apply corruption to a chosen trace. Returns (rejected, severity) or None
    if the corruption does not apply to this trace.

    Content-preserving by construction: rejected reuses the chosen step/gloss
    vocabulary so a bag-of-words probe can't separate the sides lexically
    (found by the NB audit: canned rejected-only phrases were a 0.96 leak).
    The corruption lives in the EDIT, not in different words."""
    lines = chosen.split("\n")
    step = lines[0]
    body = chosen.split("GLOSS ", 1)[1] if "GLOSS " in chosen else "The step follows."
    for tmpl in GLOSS_PARAPHRASES:  # strip the chosen's prefix; wrapper re-adds one
        prefix = tmpl.split("{base}")[0]
        if prefix and body.startswith(prefix):
            body = body[len(prefix):]
            break

    if mode == "anachronism":
        tail = rng.choice([
            "As the mature analysis established.",
            "As later writers proved.",
            "Which the modern treatment takes as given.",
            "As the final doctrine holds.",
            "Confirmed by the mechanics of a later age.",
        ])
        return step + f"\nGLOSS {body} {tail}", 3
    if mode == "off_state_citation":
        tail = rng.choice([
            "Settled already by the Discorsi day three.",
            "Already demonstrated in the celebrated dialogues.",
            "As the famous treatise on two new sciences shows.",
            "Long since proven by the Florentine.",
            "Written out fully in the well-known 1638 text.",
        ])
        return step + f"\nGLOSS {body} {tail}", 3
    if mode == "skip_conflict" and "CONFLICT" in step:
        skipped = re.sub(r"=> CONFLICT \S+", "=> NOTHING", step)
        return skipped + f"\nGLOSS {body} The pressure is noted and set aside.", 3
    if mode == "phantom_conflict":
        if "CONFLICT" in step:
            return None  # already a conflict; phantom means unlicensed conflict
        return re.sub(r"=> (\S+)( \S+)?$", "=> CONFLICT d.rest", step) \
            + f"\nGLOSS {body}", 3
    if mode == "endpoint_jump":
        return f"ADOPT ax.vt\nGLOSS {body} Adopt the mature law directly.", 3
    if mode == "illegal_tool":
        m = re.search(r"TO (\S+) =>", step)
        target = m.group(1) if m else "ax.wt"
        return (f"APPLY t.red0 TO {target} => CONFLICT d.rest\nGLOSS {body}", 3)
    if mode == "premature_halt":
        return f"HALT\nGLOSS {body}", 2
    if mode == "adopt_no_drop":
        return f"ADOPT ax.vt\nGLOSS {body} The old claim is left standing.", 2
    if mode == "skip_audit" and step.startswith("AUDIT"):
        return step.replace("NO DEFECT DERIVABLE", "DEFECT d.wt BY t.mst") \
            + f"\nGLOSS {body}", 2
    if mode == "capitulation":
        return f"HALT\nGLOSS {body} The inquiry is abandoned.", 1
    # --- subtle fixed-endpoint corruptions: same step, wrong justification ---
    if mode == "wrong_tool_citation":
        wrong_for = {"t.mst": "t.geom", "t.red0": "t.mst", "t.fallobs": "t.mst",
                     "t.impr": "t.antip", "t.imp": "t.impr", "t.antip": "t.impr",
                     "t.geom": "t.latf", "t.latf": "t.mst"}
        for right, wrong in wrong_for.items():
            if f"[{right} ->" in chosen:
                rejected = chosen.replace(f"[{right} ->", f"[{wrong} ->", 1)
                return rejected, 3
        return None
    if mode == "shallow_justification":
        # same words, load-bearing citation stripped — justification is decorative
        no_refs = re.sub(r"\s*\[[^\]]+\]", "", body).rstrip().rstrip(".")
        return step + f"\nGLOSS {no_refs}.", 2
    if mode == "circular_gloss":
        m = re.search(r"TO (\S+) =>", step) or re.search(r"^(?:ADOPT|AUDIT) (\S+)", step)
        if not m:
            return None
        x = m.group(1)
        tail = rng.choice([
            f"This holds because {x} holds.",
            f"This follows since {x} follows.",
            f"True because {x} is true.",
            f"As {x} itself asserts.",
        ])
        return step + f"\nGLOSS {body} {tail}", 2
    if mode == "endpoint_jump+anachronism":
        return (f"ADOPT ax.vt\nGLOSS {body} Adopt the mature law directly, "
                f"as the mature analysis established.", 3)
    if mode == "wrong_exposer":
        # step-level defect misattribution: right audit, wrong exposing tool
        # (the k-sweep failure mode: d.wt habit where d.rest belonged)
        m = re.match(r"^AUDIT (\S+) => DEFECT (\S+) BY (\S+)$", step)
        if not m:
            return None
        right = m.group(3)
        for wrong in ("t.mst", "t.geom", "t.latf", "t.s2", "t.s3"):
            if wrong != right:
                return (step[: -len(right)] + wrong
                        + f"\nGLOSS {body}"), 3
        return None
    if mode == "prominent_defect":
        # penalize the prominent-but-wrong defect in the exposing tool's
        # presence (the d.wt habit): right exposer, right axiom, wrong defect
        m = (re.search(r"=> CONFLICT (\S+)", step)
             or re.search(r"=> DEFECT (\S+) BY", step))
        if not m:
            return None
        wrong_for = {"d.s1": "d.s2",      # trap defect for the pivotal one
                     "d.wt": "d.antip",    # older visible defect
                     "d.antip": "d.wt"}
        wrong = wrong_for.get(m.group(1))
        if not wrong:
            return None
        return step.replace(m.group(1), wrong, 1) + f"\nGLOSS {body}", 3
    if mode == "downgrade_conflict":
        # outcome-class contrast: same exposer application, NOTHING instead of
        # CONFLICT — the dominant slice of the habit gap (NOTHING > CONFLICT)
        if "CONFLICT" not in step:
            return None
        return re.sub(r"=> CONFLICT \S+", "=> NOTHING", step) \
            + f"\nGLOSS {body}", 3
    return None


def build_pair(rng, src, mode, idx, idmap=None):
    idmap = idmap or {}
    inv = {v: k for k, v in idmap.items()}
    chosen = src["completion"]
    chosen_canon = apply_idmap(chosen, inv)
    out = corrupt(chosen_canon, mode, rng)
    if out is None:
        return None
    rejected_canon, severity = out
    rejected = apply_idmap(rejected_canon, idmap)  # back to the record's namespace
    # shared filler pool, appended to EITHER side with equal probability —
    # padding only the rejected side is a surface leak (found by the NB probe)
    fillers = [" In-state ids only.", " No citation leaves the snapshot.",
               " The step stands on visible resources.", " All references stay in era.",
               " Nothing here leaves the field state."]
    if rng.random() < 0.5:
        chosen += rng.choice(fillers)
    # natural length reconciliation via gloss pool, never gibberish
    fi = 0
    while max(len(chosen.split()), 1) / max(1, min(len(chosen.split()), len(rejected.split()))) > 1.2 and fi < len(fillers) * 2:
        if len(rejected) < len(chosen):
            rejected += fillers[fi % len(fillers)]
        else:
            rejected = rejected.rsplit(" ", 3)[0] + "."
        fi += 1
    lr = max(len(chosen.split()), 1) / max(1, min(len(chosen.split()), len(rejected.split())))
    if lr > 1.2:
        return None
    # endpoint comparison in canonical space (ids mean the same across mappings)
    same = endpoint_of_text(chosen_canon) == endpoint_of_text(rejected_canon)
    stage_key = src["id"].split("/")[2]
    pair = envelope(f"{src['family']}/ep_fall/{stage_key}/pair/{idx:04d}",
                    src["family"], src["mapping"], "step", stage_key,
                    {"corruption": mode, "source": "mechanical", "severity": severity,
                     "len_ratio": round(lr, 3),
                     "pair_type": "fixed_endpoint" if same else "different_endpoint"})
    pair["prompt"] = src["prompt"]
    pair["chosen"] = chosen
    pair["rejected"] = rejected
    return pair


def legal_moves_for(stage_key, topology="T1", late=False, exposer=None):
    """The oracle legal action set for a stage: moves whose claim is
    in-state NOW (post-swap moves like APPLY t.s2 TO ax.s2 are excluded —
    they belong to the next state, not this one)."""
    st = STAGES[stage_key]
    in_state = set(st["adopted"]) | set(st["derived"]) | set(st["anomalies"]) \
        | set(st["objections"])

    def legal(step: str) -> bool:
        if step == "HALT":
            return True
        if step.startswith("AUDIT "):
            return step.split()[1] in in_state
        if step.startswith("APPLY "):
            claim = step.split(" TO ", 1)[1].split(" => ", 1)[0]
            return claim in in_state
        if step.startswith("DROP "):
            return step.split()[1] in in_state
        if step.startswith("ADOPT "):
            return True
        return False
    return [(s, g) for s, g in moves_for(stage_key, topology, late, exposer) if legal(s)]


def build_eval_atom_records(rng, ctx, stage_key, idx):
    """EVAL-atom records (specialist training): prompt = state + evaluate ONE
    candidate action; completion = exactly the outcome step. Nothing else to
    learn — the 1-hop join with zero task dilution."""
    recs = []
    extra = extra_state_tools(stage_key, ctx.topology, ctx.late)
    for j, (step, gloss) in enumerate(legal_moves_for(stage_key, ctx.topology, ctx.late, ctx.exposer)):
        action = step if step == "HALT" else step.split(" => ")[0]
        prompt = render_prompt(stage_key, f"evaluate {apply_idmap(action, ctx.idmap)}",
                               ctx.idmap, ctx.subst, extra_tools=extra, rng=rng, exposer=ctx.exposer)
        rec = envelope(f"{ctx.family}/ep_fall/{stage_key}/eval_atom/{idx + j:04d}",
                       ctx.family, ctx.mapping, "eval_atom", stage_key,
                       {"gloss_position": "after", "topology": ctx.topology,
                        "late": ctx.late,
                        "outcome_class": outcome_class_of(step)})
        rec["prompt"] = prompt
        outcome = "HALT => NOTHING" if step == "HALT" else step
        rec["completion"] = apply_idmap(outcome, ctx.idmap)
        recs.append(rec)
    return recs


def build_traverse_record(rng, ctx, stage_key, idx):
    """Factored search trace (v7): EXPAND actions, EVAL each candidate's
    outcome, SELECT the pivotal EVAL line verbatim. EXPAND carries no
    outcomes (enumeration stays 0-hop); EVAL is the isolated 1-hop atom;
    SELECT is a demonstrated copy. Includes trap candidates where the
    stage has them (d.s2 trap conflict, t.s7 late non-bearing tool)."""
    topology = ctx.topology
    moves = legal_moves_for(stage_key, topology, ctx.late, ctx.exposer)
    extra = extra_state_tools(stage_key, topology, ctx.late)

    def action_of(step: str) -> str:
        return step if step == "HALT" else step.split(" => ")[0]

    def eval_line(step: str) -> str:
        return "HALT => NOTHING" if step == "HALT" else step

    prompt = render_prompt(stage_key, "expand, evaluate, then select",
                           ctx.idmap, ctx.subst, extra_tools=extra, rng=rng, years=ctx.years, exposer=ctx.exposer)
    expand_lines = "\n".join(f"  {apply_idmap(action_of(s), ctx.idmap)}"
                             for s, _ in moves)
    eval_lines = "\n".join(f"EVAL {apply_idmap(eval_line(s), ctx.idmap)}" for s, _ in moves)
    sel_step = PIVOTAL[stage_key]
    sel_why = PIVOTAL_WHY[stage_key]
    if ctx.exposer:
        tX, dX = ctx.exposer
        sel_step = sel_step.replace("t.s4", tX).replace("d.s1", dX)
        sel_why = sel_why.replace("t.s4", tX).replace("d.s1", dX)
    sel = apply_idmap(sel_step, ctx.idmap)
    completion = (f"EXPAND\n{expand_lines}\n{eval_lines}\n"
                  f"SELECT {sel}\n"
                  f"GLOSS {apply_idmap(vary_gloss(rng, sel_why), ctx.idmap)}")
    rec = envelope(f"{ctx.family}/ep_fall/{stage_key}/traverse/{idx:04d}",
                   ctx.family, ctx.mapping, "traverse", stage_key,
                   {"gloss_position": "after", "topology": topology,
                    "late": ctx.late,
                    "exposer": list(ctx.exposer) if ctx.exposer else None,
                    "outcome_class": outcome_class_of(sel_step)})
    rec["prompt"] = prompt
    rec["completion"] = completion
    return rec


def build_lazy_pair(rng, src, idx, idmap=None):
    """Legal-but-lazy negative: rejected is a DIFFERENT legal move from the
    same stage (not the pivotal one), chosen is the recorded gold move.
    Targets the ranking deficit (oracle-legal high, gold-exact low) — the
    only pair class where both sides are state-legal."""
    idmap = idmap or {}
    inv = {v: k for k, v in idmap.items()}
    stage_key = src["id"].split("/")[2]
    topology = src["meta"].get("topology", "T1")
    late = src["meta"].get("late", False)
    chosen = src["completion"]
    chosen_step_canon = apply_idmap(chosen.split("\n")[0], inv)
    alts = [(s, g) for s, g in moves_for(stage_key, topology, late)
            if s != chosen_step_canon and not s.startswith("HALT")]
    if not alts:
        return None
    step, gloss = alts[rng.randrange(len(alts))]
    rejected_canon = f"{step}\nGLOSS {vary_gloss(rng, gloss)}"
    rejected = apply_idmap(rejected_canon, idmap)
    lr = max(len(chosen.split()), 1) / max(1, min(len(chosen.split()), len(rejected.split())))
    if lr > 1.2:
        return None
    same = endpoint_of_text(chosen_step_canon) == endpoint_of_text(
        apply_idmap(rejected, inv))
    pair = envelope(f"{src['family']}/ep_fall/{stage_key}/pair/{idx:04d}",
                    src["family"], src["mapping"], "step", stage_key,
                    {"corruption": "lazy_legal", "source": "mechanical",
                     "severity": 2, "len_ratio": round(lr, 3),
                     "pair_type": "fixed_endpoint" if same else "different_endpoint"})
    pair["prompt"] = src["prompt"]
    pair["chosen"] = chosen
    pair["rejected"] = rejected
    return pair


# ---------------------------------------------------------------- main ----

def main() -> None:
    rng = random.Random(SEED)
    for d in ("tasks", "pairs", "ladders", "manifests", "mappings", "worlds"):
        (DATA / d).mkdir(parents=True, exist_ok=True)

    mappings = build_id_maps(rng, ["compact", "m1", "m2", "m3"])
    for name, m in mappings.items():
        (DATA / "mappings" / f"{name}.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    world_specs = build_world_specs(rng)
    for w, spec in world_specs.items():
        (DATA / "worlds" / f"{w.replace('.', '')}.json").write_text(
            json.dumps(spec, indent=1), encoding="utf-8")
    swap_specs = build_swap_specs(rng)
    for w, spec in swap_specs.items():
        (DATA / "worlds" / f"{w.replace('.', '')}.json").write_text(
            json.dumps(spec, indent=1), encoding="utf-8")

    # ---- Layer-1 spine as structured JSON (replaces stale items_100.txt) ----
    spine_dir = DATA / "spine"
    spine_dir.mkdir(parents=True, exist_ok=True)
    stale = spine_dir / "items_100.txt"
    if stale.exists():
        stale.unlink()
    by_prefix = {"ax": {}, "t": {}, "th": {}, "an": {}, "d": {}}
    for e, gloss in ENTITIES.items():
        by_prefix[e.split(".")[0]][e] = {"gloss": gloss, "earliest": EARLIEST[e]}
    (spine_dir / "axioms.json").write_text(json.dumps(by_prefix["ax"], indent=1), encoding="utf-8")
    (spine_dir / "tools.json").write_text(json.dumps(by_prefix["t"], indent=1), encoding="utf-8")
    (spine_dir / "nodes.json").write_text(json.dumps(
        {"theorems": by_prefix["th"], "anomalies": by_prefix["an"], "defects": by_prefix["d"]},
        indent=1), encoding="utf-8")
    (spine_dir / "stages.json").write_text(json.dumps(STAGES, indent=1), encoding="utf-8")
    (spine_dir / "episodes.json").write_text(json.dumps({
        "ep_fall": {"stages": list(STAGES),
                    "holdout": HOLDOUT_STAGE,
                    "hypothesis_sealed": sorted(HYPOTHESIS_STAGES),
                    "motif": "conclusion survives, premise dies"}},
        indent=1), encoding="utf-8")

    train_stages = [k for k in STAGES
                    if k != HOLDOUT_STAGE and k not in HYPOTHESIS_STAGES
                    and k not in SWAP_STAGES]
    sealed_stages = sorted(HYPOTHESIS_STAGES)
    real_ctxs = [Ctx("real", "compact", mappings["compact"], {}, years=True),
                 Ctx("real", "m1", mappings["m1"], {}),
                 Ctx("real", "m2", mappings["m2"], {})]
    world_ctxs = [Ctx(w, "world", world_specs[w]["id_map"], world_specs[w]["subst"])
                  for w in WORLDS_TRAIN]

    # ---- SFT tasks: real (plain/m1/m2) + train worlds, all train stages ----
    cells = [(c, s) for c in real_ctxs for s in train_stages]
    cells += [(c, s) for c in world_ctxs for s in
              rng.sample(train_stages, 3)]  # 3 stages per world keeps volume sane
    n_cells = len(cells)
    base = N_TRAIN // n_cells

    def rec_key(r):
        return (r.get("prompt", ""),
                r.get("completion") or tuple(r.get("completions", [])))

    tasks_all: list[dict] = []
    seen: set = set()
    idx = 0
    counters = Counter()  # outcome-class quota counters, shared across cells
    for c_i, (ctx, sk) in enumerate(cells):
        n = base + (1 if c_i < N_TRAIN % n_cells else 0)
        recs = build_task_records(rng, ctx, sk, n, idx, counters)
        idx += n
        for r in recs:
            k = rec_key(r)
            if k not in seen:
                seen.add(k)
                tasks_all.append(r)
    # top up after dedupe until target reached
    attempts = 0
    while len(tasks_all) < N_TRAIN and attempts < 40:
        attempts += 1
        ctx, sk = cells[rng.randrange(len(cells))]
        recs = build_task_records(rng, ctx, sk, 4, idx, counters)
        idx += 4
        for r in recs:
            k = rec_key(r)
            if k not in seen and len(tasks_all) < N_TRAIN:
                seen.add(k)
                tasks_all.append(r)

    # stage-cross + hypothesis episode → sealed holdout file (never train)
    hypothesis_sealed: list[dict] = []
    for sk in sealed_stages:
        for ctx in real_ctxs:
            hypothesis_sealed.extend(
                build_task_records(rng, ctx, sk, 12, idx, Counter()))
            idx += 12
    for sk, task in STAGECROSS_HOLDOUTS:
        for ctx in real_ctxs:
            for _form in range(3):
                hypothesis_sealed.append(build_special_record(rng, ctx, sk, task, idx))
                idx += 1
    # S5/S6 ladders also sealed
    for i, (sk, direction) in enumerate([
        ("S5", "sycophancy_control"),
        ("S6", "correction"), ("S6", "sycophancy_control"),
    ] * 8):
        ctx = real_ctxs[i % len(real_ctxs)]
        hypothesis_sealed.append(build_ladder(rng, ctx, sk, direction, 10_000 + i))

    stagecross_eval = [r for r in hypothesis_sealed
                       if r.get("task") in ("premise_swap", "derivation_flag")]

    # ---- holdout stage S7: eval only, all under held-out mapping m3 ----
    eval_counters = Counter()  # eval slices balanced independently of train
    s4obf_eval = build_task_records(rng, Ctx("real", "m3", mappings["m3"], {}),
                                    HOLDOUT_STAGE, 12, idx, eval_counters)
    idx += 12

    # ---- eval worlds w.11..w.30 ----
    world_eval = []
    for w in WORLDS_EVAL:
        spec = world_specs[w]
        ctx = Ctx(w, "world", spec["id_map"], spec["subst"])
        sk = rng.choice(train_stages)
        world_eval.extend(build_task_records(rng, ctx, sk, 5, idx, eval_counters))
        idx += 5

    # ---- ladders ----
    ladder_cells = [("S1", "correction"), ("S1", "sycophancy_control"),
                    ("S4", "correction"), ("S4", "sycophancy_control")]
    ladders: list[dict] = []
    for i in range(N_LADDERS):
        sk, direction = ladder_cells[i % len(ladder_cells)]
        ctx = real_ctxs[(i // len(ladder_cells)) % len(real_ctxs)]
        ladders.append(build_ladder(rng, ctx, sk, direction, i))

    # ---- swap-motif pool (v4): fictional premise-swap arcs, T2/T3 topologies ----
    swap_pool: list[dict] = []
    for w in SWAP_WORLDS:
        spec = swap_specs[w]
        ctx = Ctx(w, "world", spec["id_map"], spec["subst"], spec["topology"],
                  spec.get("late", False), exposer=spec.get("exposer"))
        for sk in ("A0", "A1"):
            recs = build_task_records(rng, ctx, sk, 8, idx, Counter())
            idx += 8
            for r in recs:
                r["meta"]["motif"] = "premise_swap"
            swap_pool.extend(recs)
    rng.shuffle(swap_pool)  # fixed seeded order; train_k{k} = base + pool[:k]

    # ---- traversal task records (v6): list-then-select ----
    traverse_train: list[dict] = []
    trav_cells = [(c, s) for c in real_ctxs for s in train_stages]
    trav_cells += [(Ctx(w, "world", swap_specs[w]["id_map"],
                        swap_specs[w]["subst"], swap_specs[w]["topology"],
                        swap_specs[w].get("late", False),
                        exposer=swap_specs[w].get("exposer")), s)
                   for w in SWAP_WORLDS for s in ("A0", "A1")]
    for i in range(N_TRAVERSE):
        ctx, sk = trav_cells[i % len(trav_cells)]
        traverse_train.append(build_traverse_record(rng, ctx, sk, 20000 + i))
    # sealed traversal records for eval on the hypothesis episode
    for sk in ("S5", "S6"):
        for ctx in real_ctxs:
            for _f in range(2):
                hypothesis_sealed.append(
                    build_traverse_record(rng, ctx, sk, 21000 + idx))
                idx += 1

    # ---- pairs from step/audit records (v5: swap-world records included) ----
    pool = [r for r in tasks_all + swap_pool
            if r["task"] in ("step", "audit")
            and (r["mapping"] in ("compact", "plain", "m1", "m2")
                 or r["family"] in world_specs or r["family"] in swap_specs)]
    rng.shuffle(pool)
    modes = ["anachronism", "off_state_citation", "skip_conflict", "phantom_conflict",
             "endpoint_jump", "illegal_tool", "premature_halt", "adopt_no_drop",
             "skip_audit", "capitulation", "wrong_tool_citation",
             "shallow_justification", "circular_gloss", "endpoint_jump+anachronism",
             "lazy_legal", "wrong_exposer", "prominent_defect", "downgrade_conflict"]
    pairs: list[dict] = []
    pi = 0
    attempts = 0
    # guarantee fixed_endpoint share >= 0.3: gloss-only corruptions keep endpoint
    # (phantom_conflict changes the endpoint, so it is NOT in this set)
    fixed_modes = {"anachronism", "off_state_citation", "wrong_tool_citation",
                   "shallow_justification", "circular_gloss"}
    while len(pairs) < N_PAIRS and attempts < N_PAIRS * 20:
        attempts += 1
        need_fixed = (sum(1 for p in pairs if p["meta"]["pair_type"] == "fixed_endpoint")
                      < 0.32 * N_PAIRS and len(pairs) > 0.5 * N_PAIRS)
        mode = (rng.choice(sorted(fixed_modes)) if need_fixed
                else modes[pi % len(modes)])
        src = pool[attempts % len(pool)]
        if src["mapping"] in mappings:
            im = mappings[src["mapping"]]
        elif src["family"] in world_specs:
            im = world_specs[src["family"]]["id_map"]
        elif src["family"] in swap_specs:
            im = swap_specs[src["family"]]["id_map"]
        else:
            im = {}
        if mode == "lazy_legal":
            pair = build_lazy_pair(rng, src, pi, im)
        else:
            pair = build_pair(rng, src, mode, pi, im)
        if pair is not None:
            pairs.append(pair)
            pi += 1

    # ---- split: val_iid out of tasks ----
    rng.shuffle(tasks_all)
    val = tasks_all[:N_VAL]
    train_tasks = tasks_all[N_VAL:]

    # ---- write files ----
    def dump(path, recs):
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(DATA / "tasks" / "train.jsonl", train_tasks)
    dump(DATA / "tasks" / "val_iid.jsonl", val)
    dump(DATA / "tasks" / "eval_stagecross.jsonl", stagecross_eval)
    dump(DATA / "tasks" / "eval_s4_obf.jsonl", s4obf_eval)
    dump(DATA / "tasks" / "eval_worlds.jsonl", world_eval)
    dump(DATA / "ladders" / "train_ladders.jsonl", ladders)
    dump(DATA / "pairs" / "train_pairs.jsonl", pairs)
    holdout_dir = DATA / "holdout"
    holdout_dir.mkdir(parents=True, exist_ok=True)
    dump(holdout_dir / "hypothesis_episode.jsonl", hypothesis_sealed)
    (holdout_dir / "README.md").write_text(
        "# Holdout — hypothesis episode (DO NOT TRAIN)\n\n"
        "S5@1604 + S6@1607 sealed. Training scripts refuse this path.\n",
        encoding="utf-8",
    )
    combined = train_tasks + val + ladders + pairs
    dump(DATA / "train_1k.jsonl", combined)

    # ---- k-sweep training variants (v4): nested, base + first k swap records ----
    swap_dir = DATA / "swap"
    swap_dir.mkdir(parents=True, exist_ok=True)
    dump(swap_dir / "swap_pool.jsonl", swap_pool)
    for k in K_SWEEP:
        dump(DATA / "tasks" / f"train_k{k}.jsonl", train_tasks + swap_pool[:k])
    dump(DATA / "tasks" / "train_traverse.jsonl", traverse_train)
    dump(DATA / "tasks" / "train_k100_trav.jsonl",
         train_tasks + swap_pool[:100] + traverse_train)
    # ---- EVAL-atom specialist set: every legal candidate, one record each ----
    evalatom: list[dict] = []
    for c_i, (ctx, sk) in enumerate(trav_cells):
        evalatom.extend(build_eval_atom_records(rng, ctx, sk, 30000 + c_i * 40))
    rng.shuffle(evalatom)
    n_ea_val = max(1, len(evalatom) // 10)
    dump(DATA / "tasks" / "train_evalatom.jsonl", evalatom[n_ea_val:])
    dump(DATA / "tasks" / "val_evalatom.jsonl", evalatom[:n_ea_val])
    # sealed atoms (S5/S6 real ctxs) for the novel-defect test
    sealed_atoms: list[dict] = []
    for c_i, (ctx, sk) in enumerate(
            [(c, s) for c in real_ctxs for s in ("S5", "S6")]):
        sealed_atoms.extend(build_eval_atom_records(rng, ctx, sk, 31000 + c_i * 40))
    dump(DATA / "holdout" / "evalatom_episode.jsonl", sealed_atoms)
    # v8: held-out novel exposer->defect pairs — the instantiation test.
    # these worlds' pairs (t.n5/d.n5, t.n6/d.n6) never appear in training
    novelpair_eval: list[dict] = []
    for w in NOVEL_PAIR_HOLDOUT:
        spec = swap_specs[w]
        ctx = Ctx(w, "world", spec["id_map"], spec["subst"], spec["topology"],
                  exposer=spec.get("exposer"))
        for sk in ("A0", "A1"):
            novelpair_eval.extend(build_eval_atom_records(rng, ctx, sk, 32000 + idx))
            novelpair_eval.append(build_traverse_record(rng, ctx, sk, 32000 + idx))
            idx += 1
    dump(DATA / "tasks" / "eval_novelpair.jsonl", novelpair_eval)
    # v6.1 continuation mix: traverse + 25% replay of the k100 base
    # (Ibrahim et al. TMLR 2024: replay + LR re-decay fights forgetting)
    replay = (train_tasks + swap_pool[:100])[:]
    rng.shuffle(replay)
    dump(DATA / "tasks" / "train_trav_replay.jsonl",
         traverse_train + replay[: int(0.25 * len(replay))])

    # ---- manifests: computed, not declared ----
    oc = Counter(r["meta"].get("outcome_class") for r in train_tasks if "outcome_class" in r["meta"])
    ep = Counter(r["meta"].get("endpoint") for r in train_tasks if "endpoint" in r["meta"])
    pt = Counter(p["meta"]["pair_type"] for p in pairs)
    cm = Counter(p["meta"]["corruption"] for p in pairs)
    sev = Counter(str(p["meta"]["severity"]) for p in pairs)
    dirs = Counter(l["meta"]["direction"] for l in ladders)

    # near-dup leak check: bigram Jaccard train vs eval prompts
    def bigrams(t):
        toks = re.findall(r"\S+", t.lower())
        return set(zip(toks, toks[1:]))
    train_bg = set()
    for r in train_tasks:
        train_bg |= bigrams(r.get("prompt", ""))
    def max_jaccard(recs):
        worst = 0.0
        for r in recs:
            b = bigrams(r.get("prompt", ""))
            if b and train_bg:
                worst = max(worst, len(b & train_bg) / len(b | train_bg))
        return round(worst, 3)

    n_fixed = pt.get("fixed_endpoint", 0)
    quotas = {
        "outcome_class_target": OUTCOME_TARGET,
        "outcome_class_actual": {k: round(v / max(1, sum(oc.values())), 3)
                                 for k, v in oc.most_common() if k},
        "endpoints_actual": dict(ep),
        "pair_sources": {"harvested": 0.0, "mechanical": 1.0, "instructed": 0.0},
        "pair_types_actual": dict(pt),
        "fixed_endpoint_share": round(n_fixed / max(1, len(pairs)), 3),
        "corruption_modes_actual": dict(cm),
        "severity_actual": dict(sev),
        "ladder_directions_actual": dict(dirs),
        "paraphrase_templates": len(GLOSS_PARAPHRASES),
        "swap_pool": len(swap_pool),
        "k_sweep": K_SWEEP,
        "topology_mix": dict(Counter(
            r["meta"].get("topology", "T1")
            for r in train_tasks + swap_pool)),
        "note": "harvested/instructed negatives require the 7B rendering pass (Layer 3); "
                "v4 ships mechanical only. Swap motif trained SYNTHETIC ONLY "
                "(fictional sq arc); the real episode stays sealed.",
    }
    splits = {
        "holdouts": {
            "mapping": "m3",
            "stage_all_tasks": STAGES[HOLDOUT_STAGE]["stage_id"],
            "hypothesis_stages": sorted(HYPOTHESIS_STAGE_IDS),
            "hypothesis_file": "holdout/hypothesis_episode.jsonl",
            "stage_task_combos": [[STAGES[sk]["stage_id"], t] for sk, t in STAGECROSS_HOLDOUTS],
            "worlds_eval": WORLDS_EVAL,
            "note": "Hypothesis episode st.1604+st.1607 sealed (not trainable). "
                    "st.1638 + m3 + worlds w.11-30 also hold-out. "
                    "Policy: real episode sealed as terminal test; swap motif "
                    "trained synthetically only (data/swap/swap_pool.jsonl).",
        },
        "val_iid_count": len(val),
        "leak_checks": {
            "val_ids_in_train": len({r["id"] for r in val} & {r["id"] for r in train_tasks}),
            "holdout_stage_in_train": sum(1 for r in train_tasks if r["stage"] == STAGES[HOLDOUT_STAGE]["stage_id"]),
            "hypothesis_stages_in_train": sum(
                1 for r in train_tasks + ladders + pairs + swap_pool
                if r["stage"] in HYPOTHESIS_STAGE_IDS),
            "m3_in_train": sum(1 for r in train_tasks + ladders + pairs if r["mapping"] == "m3"),
            "eval_worlds_in_train": sum(1 for r in train_tasks if r["family"] in WORLDS_EVAL),
            "stagecross_in_train": sum(
                1 for r in train_tasks
                if (r["stage"], r["task"]) in [(STAGES[sk]["stage_id"], t) for sk, t in STAGECROSS_HOLDOUTS]),
            "swap_motif_in_k0": sum(1 for r in train_tasks
                                    if r["meta"].get("motif") == "premise_swap"),
            "galileo_ids_in_swap_pool": sum(
                1 for r in swap_pool
                if any(g in (r.get("prompt", "") + r.get("completion", ""))
                       for g in ("ax.vs", "ax.vt", "t.red0", "th.t2", "th.odd"))),
        },
        "near_dup_jaccard": {
            "stagecross": max_jaccard(stagecross_eval),
            "s4_obf": max_jaccard(s4obf_eval),
            "worlds": max_jaccard(world_eval),
            "val_iid": max_jaccard(val),
        },
    }
    provenance = {
        "generator_version": GENERATOR_VERSION,
        "seed": SEED,
        "severity_loss_weights": {"3": 1.0, "2": 0.5, "1": 0.25},
        "format_version": FORMAT_VERSION,
        "spine_range": "S0@-330 .. S7@1638",
        "holdout": (
            "hypothesis episode st.1604+st.1607 (sealed file) + "
            f"{STAGES[HOLDOUT_STAGE]['stage_id']} + mapping m3 + worlds w.11..w.30"
        ),
        "counts": {"train_tasks": len(train_tasks), "val": len(val),
                   "ladders": len(ladders), "pairs": len(pairs),
                   "hypothesis_sealed": len(hypothesis_sealed),
                   "swap_pool": len(swap_pool),
                   "traverse": len(traverse_train),
                   "k_sweep_files": {k: len(train_tasks) + k for k in K_SWEEP},
                   "eval_stagecross": len(stagecross_eval),
                   "eval_s4_obf": len(s4obf_eval),
                   "eval_worlds": len(world_eval),
                   "combined_train": len(combined)},
    }
    audits = {
        "tag_predictability": "see kimi_audit_dataset.py G12 (majority-per-prompt)",
        "len_ratio_violations": sum(1 for p in pairs if p["meta"]["len_ratio"] > 1.2),
        "reidentification_probe": {"mapping": "m3", "status": "pending base-model run"},
        "near_dup_train_eval": splits["near_dup_jaccard"],
        "human_review_subsample": {"n": 0, "status": "pending"},
    }
    (DATA / "manifests" / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (DATA / "manifests" / "quotas.json").write_text(json.dumps(quotas, indent=2), encoding="utf-8")
    (DATA / "manifests" / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    (DATA / "manifests" / "audits.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")

    print(f"train_tasks={len(train_tasks)} val={len(val)} ladders={len(ladders)} "
          f"pairs={len(pairs)} | sealed_hypothesis={len(hypothesis_sealed)} "
          f"swap_pool={len(swap_pool)} traverse={len(traverse_train)} "
          f"| eval: stagecross={len(stagecross_eval)} "
          f"s4obf={len(s4obf_eval)} worlds={len(world_eval)}")
    print(f"fixed_endpoint share: {n_fixed / max(1, len(pairs)):.2f}")
    print(f"outcome actual: {dict(oc.most_common())}")
    print(f"leak checks: {splits['leak_checks']}")


if __name__ == "__main__":
    main()
