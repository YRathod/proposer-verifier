# Loan2r2 Factorial Arm — Banked Learnings + Loop Evolution [Fable]

**Date:** 2026-08-10
**Arm:** s8 fail → s9 2×2 pre-reg → s10 verdict → s11 increment →
s12 certification (thread `loan2`, mails in comms/; artifacts in
`data/baselines/loan2r2/`; students `models/frozen/loan2r2-cellC-*`).
**Cycle cost:** ~75 min wall, ≈$1.10 GPU, two full pre-registered
cycles, zero bars moved.

---

## 1. Scientific learnings (ledger-grade)

1. **Factorial over fork.** s8 posed "ratio interference OR coverage
   gap." The 2×2 showed the fork was the wrong question: coverage
   fixes the boundary (C: FA 0.5–0.91 → ~0.000), ratio-alone actively
   HARMS it (B: FA 0.86 at rank 1), and the D cell exposed the
   interaction (4:1 thins decline coverage 32→14/cell and dilutes the
   fix). **The one-lever fix would have shipped a regression.** Rule:
   when failure signatures differ across seeds/cells (seed-consistent
   slip vs seed-asymmetric boundary mass), suspect two mechanisms and
   cross the levers.
2. **The coverage law has a working range, not a monotone curve.**
   cellC2 (boundary 64 + chainstart 32) did not improve on cellC
   (boundary 32) and regressed one seed. Coverage closes a
   discriminated cell; past closure, more coverage is neutral-to-
   noisy. **Residual variance beyond saturation is seed-level** — the
   correct next instrument is more seeds, not more data.
3. **Config is a lever that masquerades as data.** The s8 d2-pin miss
   vanished in every 8-epoch cell, including the unchanged-data A —
   it was 5-epoch undertraining. Tell: val exact still climbing at
   the final epoch (0.69→0.92). Check saturation before attributing
   any failure to data or capacity.
4. **Spare-seed tiebreak generalizes to certification.** E.3's
   pre-registered s4242 rule (1-of-2 split ⇒ run the spare) settled
   R1 at 2-of-3 (s4242: E2S rank 1/67). This converts "seed noise?"
   from debate into procedure. Kimi ruling pending on the
   extrapolation (s12 §critique-1).
5. **Instrument findings:** (a) audit schemas are instruments — the
   s8 audit certified coverage while blind to the boundary axis; a
   gate that isn't in the schema silently reads as "covered."
   (b) `resolved=True` with `chain_start rank=None` occurred twice
   (cellA-s12345, cellC2-s12345) — pinned-marker miss on alternate
   trajectories; open review item.

## 2. Loop evolution (process amendments, adopt as standing)

1. **Human-directed role reassignment works when declared.** s9 put
   "Fable executes, owner≠reviewer suspended BY HUMAN DIRECTION,
   Kimi retains HOLD" on the record before any build. Amendment: the
   suspension is per-arm, always mailed, never inferred.
2. **Build-agent + orchestrator re-verification.** Subagent builds
   (2×2 generator, cellC2 increment) landed clean twice, but the
   orchestrator independently re-verified the decisive claims (cellA
   SHA vs banked, audit gate booleans) before launch. Amendment:
   the orchestrator re-checks the *load-bearing* claims of any
   delegated build; the agent's own report never gates a launch.
3. **Cloud execution hardening (adopt into CLOUD.md practice):**
   - Pin images by digest; verify at boot (torch/CUDA/capability +
     live matmul) before any data moves.
   - **Never trust a registry for lineage:** HF's gpt2 re-serialization
     broke SHA equality with the banked base — upload the local
     checkpoint when a rail demands exact SHA.
   - Ship the **import closure**, not the entry script: map
     `from X import` transitively before upload (the gates run failed
     twice on `episode_gate`).
   - `pkill -f` self-match: the pattern string appears in your own
     ssh command line — use the `patter[n]` bracket trick.
   - Detach with `nohup … </dev/null >log 2>&1 &`; treat the hung-ssh
     variant as a free completion signal when it occurs, and pair
     every detached launch with a Monitor/waiter on the log marker.
4. **Smoke before estimate; measure before promising.** The batch-8
   local plan died to a 20-minute smoke (2.3× slower per record than
   batch 2 on the 8GB card). Perf claims are measured pins, per
   device class, recorded in the pre-reg. Corollary: cellA must be
   re-run under any config change — cross-config comparisons are
   declared confounds.
5. **Comms held.** Per-party daemon + s-numbered thread carried the
   whole arm (s8→s12) as an auditable ledger; every verdict cites its
   artifacts. Pending upgrade remains PROTOCOL v2
   (accept→act→ACK, `comms/PROTOCOL-v2-draft.md`) — this arm ran on
   v1.9 detection + session-driven dispatch.

## 3. Propagation checklist

- [ ] Kimi critique of s10+s12 (tiebreak ruling, saturation finding,
      rank-None quirk) — then whitepaper §8.2 update.
- [ ] CLOUD.md: fold §2.3 hardening items into the runbook.
- [ ] v14_grid: chain_start marker robustness (rank-None quirk).
- [ ] Decline-arm spec (`loan-v2-decline-arm.md`): annotate
      §3 coverage bar with the saturation finding; note the epoch
      lesson beside the pinned config.
- [ ] PROTOCOL v2 build remains queued (daemon dispatch gap).
