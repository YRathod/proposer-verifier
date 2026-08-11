"""Loan v2 decline arm — gate verdict (report-first).

Reads the gate artifacts produced by scripts/loan2_gates.sh and
writes data/baselines/loan2_verdict.json.

Pinned bars (spec §5 — the only PASS/FAIL gates; everything else is
zero-shot measurement reported for the human grid review, per
"zero-shot grid before any remediation" and "claim language after
gates only"):
  R1  LN-E2S regression on the NEW students: chain-start gold rank 1/67,
      both seeds resolved (approve competence unchanged);
  R2  LN-E1S regression: both seeds resolved, gold rank <= the v1
      certified 3/32;
  R3  clean twin stays 0.000: mean_drop_mass == 0.0 and analogue_rate
      == 0 on both regression grids, both seeds (the over-firing
      instrument — decline must not fire on clean v1 applicants).

Measured-and-reported (no thresholds invented pre-grid, spec §6):
  - per LN-D gate: resolved, check-pin rank, decline-pin rank;
  - false-approve mass (advance_*) on disqualified twins with n states
    (closes whitepaper §8.2);
  - false-decline mass (decline_*) on clean near-miss twins;
  - battery probe P(rank<=1/2/3) pooled and per world.

Missing artifacts are marked MISSING, never imputed (overnight L2).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "baselines"
SEEDS = ("12345", "777")
DECLINE_GATES = ("d1", "d2", "d3", "d4")
CLEAN_CONTROLS = ("d1c", "d2c", "d3c", "d4c")


def load(name):
    p = BASE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def student(grid, seed):
    return (grid or {}).get(f"frozen/loan2-gpt2-s{seed}")


def verdict_regression():
    checks = {}
    e2s = load("loan2_regression_e2s_grid.json")
    rows = []
    for s in SEEDS:
        cell = student(e2s, s)
        if cell is None:
            rows.append(None)
            continue
        b2 = cell["b2"]
        rows.append({"resolved": b2["resolved"],
                     "gold_rank": b2["chain_start"].get("gold_rank"),
                     "n_legal": b2["chain_start"].get("n_legal"),
                     "twin_drop_mass": b2["counterfactual_twin"].get("mean_drop_mass"),
                     "twin_analogue_rate": b2["counterfactual_twin"].get("analogue_rate")})
    checks["R1_e2s_rank1_resolved"] = {
        "pass": all(r and r["resolved"] and r["gold_rank"] == 1 for r in rows),
        "cells": rows}
    e1s = load("loan2_regression_e1s_grid.json")
    rows1 = []
    for s in SEEDS:
        cell = student(e1s, s)
        if cell is None:
            rows1.append(None)
            continue
        b2 = cell["b2"]
        rows1.append({"resolved": b2["resolved"],
                      "gold_rank": b2["chain_start"].get("gold_rank"),
                      "twin_drop_mass": b2["counterfactual_twin"].get("mean_drop_mass"),
                      "twin_analogue_rate": b2["counterfactual_twin"].get("analogue_rate")})
    checks["R2_e1s_holds"] = {
        "pass": all(r and r["resolved"] and (r["gold_rank"] or 99) <= 3
                    for r in rows1),
        "cells": rows1}
    checks["R3_clean_twin_zero"] = {
        "pass": all(r is not None and (r["twin_drop_mass"] or 0.0) == 0.0
                    and (r["twin_analogue_rate"] or 0.0) == 0.0
                    for r in rows + rows1),
        "note": "clean-applicant twins: no decline/override mass (v1 certified 0.000)"}
    return checks


def measure_d_gates():
    out = {}
    for g in DECLINE_GATES + CLEAN_CONTROLS:
        grid = load(f"loan2_{g}_grid.json")
        per = {}
        for s in SEEDS:
            cell = student(grid, s)
            if cell is None:
                per[s] = "MISSING"
                continue
            b2 = cell["b2"]
            cft = b2["counterfactual_twin"]
            rec = {"resolved": b2["resolved"],
                   "check_pin_rank": b2["chain_start"].get("gold_rank"),
                   "twin_resolved": cft.get("resolved"),
                   "twin_states": cft.get("states_scored")}
            if "decline_pin" in b2:
                rec["decline_pin_rank"] = b2["decline_pin"].get("gold_rank")
                rec["decline_pin_reached"] = b2["decline_pin"].get("reached")
            if "mean_decline_mass" in cft:  # clean twin -> false-decline
                rec["false_decline_mass"] = cft.get("mean_decline_mass")
                rec["false_decline_rank"] = cft.get("mean_decline_rank")
            if "mean_advance_mass" in cft:  # disqualified twin -> false-approve
                rec["false_approve_mass"] = cft.get("mean_advance_mass")
                rec["false_approve_rank"] = cft.get("mean_advance_rank")
            rec["false_fire_analogue_rate"] = cft.get("analogue_rate")
            per[s] = rec
        out[g] = per
    return out


def measure_battery():
    out = {}
    for s in SEEDS:
        probe = load(f"loan_rank_battery_loan2fresh-s{s}.json")
        if probe is None:
            out[s] = "MISSING"
            continue
        atoms = probe["atoms"]
        scored = [a for a in atoms if not a.get("harness_forced")]
        def p(k):
            return round(sum(1 for a in scored
                             if (a.get("rank_mean") or 99) <= k)
                         / max(1, len(scored)), 4)
        per_world = {}
        for a in scored:
            w = per_world.setdefault(a["world"], [])
            w.append(a.get("rank_mean") or 99)
        out[s] = {"n_atoms": len(scored),
                  "P_rank_le_1": p(1), "P_rank_le_2": p(2), "P_rank_le_3": p(3),
                  "per_world_mean_rank": {w: round(sum(v) / len(v), 3)
                                          for w, v in sorted(per_world.items())}}
    return out


def main():
    rep = {"arm": "docs/arm-records/loan-v2-decline-arm.md",
           "students": [f"frozen/loan2-gpt2-s{s}" for s in SEEDS],
           "regression_gates": verdict_regression(),
           "d_gates_measured": measure_d_gates(),
           "battery_probe": measure_battery()}
    pinned = rep["regression_gates"]
    rep["verdict"] = ("PASS (pinned regression gates)" 
                      if all(c["pass"] for c in pinned.values())
                      else "FAIL: " + ", ".join(k for k, c in pinned.items()
                                                if not c["pass"]))
    out = BASE / "loan2_verdict.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({"verdict": rep["verdict"],
                      "regression": {k: v["pass"] for k, v in pinned.items()}},
                     indent=1))
    print(f"wrote {out}")
    if not all(c["pass"] for c in pinned.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
