"""Corrected whitepaper figures (banker's-green identity), replacing the
Gemini drafts whose content predated the falsification pass."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

GREEN = "#1E5C45"
GREEN_DEEP = "#14402F"
INK = "#1B241F"
SOFT = "#46534B"
CARD = "#EDF1EC"
RULE = "#9DB3A6"
OUT = Path("docs/insight/figures")
OUT.mkdir(parents=True, exist_ok=True)
SANS = "DejaVu Sans"


def box(ax, x, y, w, h, title, lines, fc="white", ec=GREEN, tfs=10.5, bfs=8.6, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.008",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 0.03, title, ha="center", va="top", fontsize=tfs,
            fontweight="bold", color=GREEN_DEEP, family=SANS)
    if lines:
        ax.text(x + w / 2, y + h - 0.115, "\n".join(lines), ha="center", va="top",
                fontsize=bfs, color=INK, family=SANS, linespacing=1.45)


def arrow(ax, x1, y1, x2, y2, style="-|>", lw=1.8):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=15, lw=lw, color=GREEN_DEEP))


# ================= Figure 1: architecture =================
fig, ax = plt.subplots(figsize=(11, 6.2), dpi=200)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

# input (top-left)
box(ax, 0.02, 0.70, 0.23, 0.24, "Applicant case",
    ["encoded into the symbolic", "line grammar (demo:", "generated in-grammar)"], fc=CARD)

# harness (center)
box(ax, 0.29, 0.36, 0.35, 0.58, "Layer 1 — Verifier harness", [])
ax.text(0.465, 0.852, "deterministic · the trusted computing base",
        ha="center", fontsize=8.4, color=SOFT, family=SANS, style="italic")
sub = [("Legal-action\nenumerator", 0.315, 0.63), ("Credit-policy\nverifier", 0.475, 0.63),
       ("State & frontier\nrenderer", 0.315, 0.42), ("Replayable\naudit logger", 0.475, 0.42)]
for t, sx, sy in sub:
    ax.add_patch(FancyBboxPatch((sx, sy), 0.14, 0.17, boxstyle="round,pad=0.007,rounding_size=0.006",
                                fc="white", ec=RULE, lw=1.1))
    ax.text(sx + 0.07, sy + 0.085, t, ha="center", va="center", fontsize=8.6,
            color=INK, family=SANS, linespacing=1.35)

# model (right)
box(ax, 0.76, 0.44, 0.22, 0.42, "Layer 2 —\n124M specialist",
    ["", "", "GPT-2-Small-scale", "action ranker", "", "proposes only:", "never computes,", "never finalizes"])

# outputs (bottom)
box(ax, 0.29, 0.05, 0.35, 0.20, "Outputs",
    ["pre-qualification terms + replayable", "audit log mapped to policy predicates"], fc=CARD)

# arrows
arrow(ax, 0.25, 0.80, 0.285, 0.76)
arrow(ax, 0.645, 0.72, 0.755, 0.72)
ax.text(0.70, 0.785, "compact state\nsnapshot", ha="center", fontsize=8.0, color=SOFT,
        family=SANS, linespacing=1.3)
arrow(ax, 0.755, 0.56, 0.645, 0.56)
ax.text(0.70, 0.475, "ranked candidate\nactions", ha="center", fontsize=8.0, color=SOFT,
        family=SANS, linespacing=1.3)
arrow(ax, 0.465, 0.345, 0.465, 0.26)
ax.text(0.49, 0.30, "verified transitions only", ha="left", fontsize=8.2,
        color=SOFT, family=SANS, style="italic")

ax.text(0.02, 0.0, "The model ranks; the harness enumerates, verifies, executes, and logs. An out-of-policy "
        "action or fabricated figure cannot enter the record (structural).",
        fontsize=8.8, color=SOFT, family=SANS, style="italic")
fig.savefig(OUT / "fig1_architecture.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ================= Figure 2: delivery pipeline =================
fig, ax = plt.subplots(figsize=(11, 2.6), dpi=200)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

steps = [
    ("1 · Rule capture", ["written credit policy", "→ symbolic line grammar"]),
    ("2 · Coverage", ["synthetic data, ≥ 32 unique", "renders per (rung × surface)"]),
    ("3 · Local SFT", ["GPT-2 Small 124M · 237 s from", "base (123 s warm-start)"]),
    ("4 · Sealed gate", ["sealed-battery re-gate +", "machine-generated datasheet"]),
]
w, h, gap, x0, y0 = 0.222, 0.44, 0.024, 0.010, 0.38
for i, (t, lines) in enumerate(steps):
    x = x0 + i * (w + gap)
    box(ax, x, y0, w, h, t, lines, fc=CARD if i == 3 else "white", tfs=10, bfs=8.2)
    if i:
        arrow(ax, x - gap - 0.004, y0 + h / 2, x + 0.001, y0 + h / 2)

ax.text(0.010, 0.06, "Measured policy-change cycle (rate-card reprice): retrain + sealed re-gate + datasheet "
        "= 304 s end-to-end, gated by model change management.",
        fontsize=8.8, color=SOFT, family=SANS, style="italic")
fig.savefig(OUT / "fig2_pipeline.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("done")
