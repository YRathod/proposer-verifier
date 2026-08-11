"""v3 Figure 2: the loan state machine with the decline branch."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

GREEN = "#1E5C45"; GREEN_DEEP = "#14402F"; INK = "#1B241F"; SOFT = "#46534B"
CARD = "#EDF1EC"; AMBER = "#8A671E"; AMBER_BG = "#F3EBD8"
SANS = "DejaVu Sans"
OUT = Path("docs/insight/figures")

fig, ax = plt.subplots(figsize=(11, 4.8), dpi=200)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

def rung(x, y, w, h, label, fc="white", ec=GREEN, tc=INK, fs=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.006",
                                fc=fc, ec=ec, lw=1.5))
    ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=fs,
            color=tc, family=SANS, fontweight="bold" if bold else "normal")

def arr(x1, y1, x2, y2, color=GREEN_DEEP, lw=1.7, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=13, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))

# ---- layout constants: two aligned rows sharing the same x-grid ----
CH_Y = 0.66         # qualification chain row
DC_Y = 0.14         # decline row
x0, w, gap, h = 0.205, 0.095, 0.011, 0.14
def cx(i): return x0 + i * (w + gap)          # left edge of column i
def ccx(i): return cx(i) + w / 2              # center x of column i

# ---- belief-revision annotation ABOVE the chain (own band, no overlap) ----
ax.text(0.60, 0.925, "belief revision  ·  audit exposes a defect  →  premise swap "
        "(conserve verified facts)  →  re-derive",
        ha="center", va="center", fontsize=7.8, color=SOFT, family=SANS, style="italic")
# a soft loop arrow over the chain to signal the revision cycle
ax.add_patch(FancyArrowPatch((ccx(3), CH_Y + h), (ccx(1), CH_Y + h),
             arrowstyle="-|>", mutation_scale=11, lw=1.2, color=SOFT,
             connectionstyle="arc3,rad=-0.35", linestyle=(0, (4, 2))))

# ---- intake box, vertically centered on the chain row ----
rung(0.02, CH_Y + 0.005, 0.135, h - 0.01, "Applicant\ncase", fc=CARD)
arr(0.155, CH_Y + h/2, x0 - 0.004, CH_Y + h/2)

# ---- the qualification chain ----
chain = ["Income", "Obligations", "DTI", "LTV", "Tier", "Rate"]
for i, c in enumerate(chain):
    rung(cx(i), CH_Y, w, h, c)
    if i:
        arr(cx(i) - gap - 0.002, CH_Y + h/2, cx(i) + 0.002, CH_Y + h/2)
# terms terminal
rung(cx(6), CH_Y, 0.115, h, "TERMS", fc=CARD, ec=GREEN, tc=GREEN_DEEP, bold=True)
arr(cx(6) - gap - 0.002, CH_Y + h/2, cx(6) + 0.002, CH_Y + h/2)

# ---- breach branch: drops from mid-chain to the decline row ----
BR = ccx(2)                                   # branch under the DTI column
arr(BR, CH_Y - 0.004, BR, DC_Y + h + 0.004, color=AMBER, lw=1.9)
ax.text(BR + 0.02, (CH_Y + DC_Y + h) / 2 + 0.02, "breach at any rung",
        ha="left", va="center", fontsize=7.6, color=AMBER, family=SANS, style="italic")

# ---- decline row, aligned to the same grid ----
rung(cx(1), DC_Y, 0.20, h, "hard-floor breach\n(KNOCKOUT surfaces)",
     fc=AMBER_BG, ec=AMBER, tc=AMBER)
kx = cx(1) + 0.20
rung(kx + 0.03, DC_Y, 0.27, h, "DECLINE CITING\n<exact outstanding reasons>",
     fc="white", ec=AMBER, tc=AMBER, bold=True)
arr(kx + 0.002, DC_Y + h/2, kx + 0.03 - 0.002, DC_Y + h/2, color=AMBER)
nx = kx + 0.03 + 0.27
rung(nx + 0.03, DC_Y, 0.165, h, "adverse-action\nnotice (Reg B)",
     fc=AMBER_BG, ec=AMBER, tc=AMBER)
arr(nx + 0.002, DC_Y + h/2, nx + 0.03 - 0.002, DC_Y + h/2, color=AMBER)

# ---- structural-guarantee footnote ----
ax.text(0.02, 0.015, "Structural guarantee:  the terms chain is gated on zero outstanding knockouts "
        "— no approval can execute while a breach stands. The reason set is harness-composed; "
        "the model never writes it.",
        fontsize=8.0, color=SOFT, family=SANS, style="italic")

fig.savefig(OUT / "fig3_decline_statemachine.png", bbox_inches="tight", facecolor="white", pad_inches=0.15)
print("wrote fig3")
