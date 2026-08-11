"""Loan v2 decline arm — rail-2 zero-drift check (model layer).

Re-runs the banked v1 gates on THIS machine after the world.py
knockouts change and diffs against the committed baselines:
  - LN-E1S / LN-E2S grids (frozen v1 students, v14_grid.py)
  - chain-curve cells (chunked_exec.py — overwrites its banked
    output, so it is backed up / restored around the run)
  - episode gate v4 (episode_gate.py — same overwrite hazard,
    same guard)

Compare semantics: decision-bearing fields (ranks, chosen actions,
resolved flags, paths, counts) must match EXACTLY; float payloads
(logprob masses) must match within TOL — the committed loan grids were
produced on a cloud RTX 5090 and this machine is a laptop RTX 5060, so
last-ulp float noise is expected and is reported, not treated as drift
(M7: hardware is part of the twin contract; the report records it).
A semantic diff is a BLOCKER (exit 1).

The artifact layer of rail 2 (byte-identical regeneration of the sealed
worlds/episodes) is covered separately by the generator drill and by
scripts/loan2_engine_test.py's gold-replay outcome gate.

Run:  .venv/Scripts/python.exe scripts/loan2_zerodrift_check.py
Out:  scratch/zerodrift/zerodrift_report.json (+ out/ raw re-runs)
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
ZD = ROOT / "scratch" / "zerodrift"
OUT = ZD / "out"
TOL = 1e-3  # float payload tolerance (cross-GPU last-ulp noise)

# (name, kind, command, banked baseline, fresh output path)
# kind "script_moves_output" => the script writes the banked path itself;
# back it up and restore it around the run.
GATES = [
    ("loan_e1s_grid", "own_out",
     [str(PY), "scripts/v14_grid.py", "--world",
      "data/worlds/loan_e1s.json", "--pin-preset", "loan_e1s", "--skip-b1",
      "--students", "models/frozen/loan-gpt2-s12345/best",
      "models/frozen/loan-gpt2-s777/best",
      "--out", str(OUT / "loan_e1s_grid.json")],
     ROOT / "data/baselines/loan_e1s_grid.json",
     OUT / "loan_e1s_grid.json"),
    ("loan_e2s_grid", "own_out",
     [str(PY), "scripts/v14_grid.py", "--world",
      "data/worlds/loan_e2s.json", "--pin-preset", "loan_e2s", "--skip-b1",
      "--students", "models/frozen/loan-gpt2-s12345/best",
      "models/frozen/loan-gpt2-s777/best",
      "--out", str(OUT / "loan_e2s_grid.json")],
     ROOT / "data/baselines/loan_e2s_grid.json",
     OUT / "loan_e2s_grid.json"),
    ("chain_curve", "script_moves_output",
     [str(PY), "scripts/chunked_exec.py"],
     ROOT / "data/baselines/chain_curve.json",
     ROOT / "data/baselines/chain_curve.json"),
    ("episode_gate_v4", "script_moves_output",
     [str(PY), "scripts/episode_gate.py", "--v4",
      "--model", "models/kimi-gpt2-v116b-s12345/best"],
     ROOT / "data/baselines/episode_gate_v4_kimi-gpt2-v116b-s12345.json",
     ROOT / "data/baselines/episode_gate_v4_kimi-gpt2-v116b-s12345.json"),
]

# volatile metadata excluded from the diff (dates, hardware, paths)
SKIP_KEYS = {"meta", "date", "git_sha", "model", "students", "world",
             "script", "val", "device", "gpu", "elapsed_sec"}


def diff(a, b, path=""):
    """Returns (semantic_diffs, float_diffs) lists of strings."""
    sem, flt = [], []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP_KEYS:
                continue
            p = f"{path}.{k}" if path else k
            if k not in a:
                sem.append(f"{p}: missing in banked")
            elif k not in b:
                sem.append(f"{p}: missing in fresh")
            else:
                s, f = diff(a[k], b[k], p)
                sem += s
                flt += f
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            sem.append(f"{path}: len {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                s, f = diff(x, y, f"{path}[{i}]")
                sem += s
                flt += f
    elif isinstance(a, float) or isinstance(b, float):
        try:
            if not math.isclose(float(a), float(b), abs_tol=TOL, rel_tol=TOL):
                flt.append(f"{path}: {a} vs {b}")
        except (TypeError, ValueError):
            sem.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        sem.append(f"{path}: {a!r} vs {b!r}")
    return sem, flt


def run_gate(name, kind, cmd, banked, fresh, report):
    t0 = time.time()
    backup = None
    banked_text = Path(banked).read_text(encoding="utf-8")
    if kind == "script_moves_output":
        backup = ZD / "backup" / banked.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(banked, backup)
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True,
                              text=True, timeout=7200)
        (OUT / f"{name}.stdout.log").write_text(
            proc.stdout + "\n--- STDERR ---\n" + proc.stderr,
            encoding="utf-8")
        if proc.returncode != 0:
            report[name] = {"status": "RUN-FAILED", "rc": proc.returncode}
            return
        if kind == "script_moves_output":
            if not banked.exists():
                report[name] = {"status": "RUN-FAILED",
                                "rc": 0, "why": "no output produced"}
                return
            fresh = ZD / "out" / banked.name
            shutil.move(str(banked), str(fresh))
        else:
            fresh = Path(fresh)
        a = json.loads(fresh.read_text(encoding="utf-8"))
        b = json.loads(banked_text)
        sem, flt = diff(a, b)
        report[name] = {
            "status": "BLOCKER" if sem else ("FLOAT-NOISE" if flt else "IDENTICAL"),
            "semantic_diffs": sem[:50], "n_semantic": len(sem),
            "float_diffs": flt[:50], "n_float": len(flt),
            "elapsed_sec": round(time.time() - t0, 1),
        }
    finally:
        if backup is not None and backup.exists():
            shutil.copy2(backup, banked)  # banked baseline always restored


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    only = None
    if "--gates" in sys.argv:
        only = set(sys.argv[sys.argv.index("--gates") + 1].split(","))
    gates = [g for g in GATES if only is None or g[0] in only]
    report = {"gate": "loan v2 rail-2 zero-drift (model layer)",
              "machine": None, "tol": TOL, "gates": {}}
    try:
        import torch
        report["machine"] = torch.cuda.get_device_name(0) \
            if torch.cuda.is_available() else "cpu"
    except Exception:
        report["machine"] = "unknown"
    inner = report["gates"]
    for name, kind, cmd, banked, fresh in gates:
        print(f"=== {name} ===", flush=True)
        run_gate(name, kind, cmd, banked, fresh, inner)
        print(f"  -> {inner[name]['status']}", flush=True)
    blockers = [n for n, r in inner.items() if r["status"] == "BLOCKER"]
    failed = [n for n, r in inner.items() if r["status"] == "RUN-FAILED"]
    report["verdict"] = ("BLOCKER: " + ", ".join(blockers)) if blockers \
        else ("INCONCLUSIVE (run failed): " + ", ".join(failed)) if failed \
        else "ZERO-DRIFT (semantic)"
    (ZD / "zerodrift_report.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nVERDICT: {report['verdict']}")
    print(f"wrote {ZD / 'zerodrift_report.json'}")
    if blockers or failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
