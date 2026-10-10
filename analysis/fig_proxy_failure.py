"""Figure: the aggregate flip rate conflates degradation, improvement, and churn.

Panel A: per-cell raw flip rate decomposed into Hurt / Repair / wrong-to-wrong.
Panel B: per-cell Delta_dir (Repair - Hurt), diverging.
Data: scorable pairs under the unified extractor (GSM8K, 3 models x 5 perts), from data/scored_export.csv.
Output: figures/fig_proxy_failure.{pdf,png}
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"; OUT_DIR.mkdir(exist_ok=True)

# (label, raw%, hurt%, repair%, ddir)  -- W2W computed as raw - hurt - repair
cells = [
    ("Mistral / reorder",   57.0, 15.7, 11.9, -3.8),
    ("Mistral / irrel_ctx", 46.9, 11.2, 11.4, +0.2),
    ("Mistral / name_swap", 43.9,  8.4, 11.0, +2.6),
    ("Mistral / num_para",  41.5, 10.8, 10.5, -0.4),
    ("Mistral / q_prefix",  36.9,  8.0,  8.5, +0.5),
    ("Llama / reorder",     29.7, 13.2,  7.1, -6.1),
    ("Llama / irrel_ctx",   19.6,  6.5,  6.4, -0.2),
    ("Llama / name_swap",   17.7,  5.2,  4.5, -0.7),
    ("Llama / num_para",    17.5,  6.5,  5.0, -1.5),
    ("Llama / q_prefix",    16.7,  5.0,  5.1, +0.1),
    ("Qwen / reorder",      16.0,  9.5,  3.5, -6.0),
    ("Qwen / q_prefix",      9.7,  4.9,  2.5, -2.5),
    ("Qwen / name_swap",     8.6,  3.2,  2.8, -0.4),
    ("Qwen / irrel_ctx",     8.6,  4.2,  2.4, -1.8),
    ("Qwen / num_para",      8.0,  3.9,  2.0, -1.9),
]

labels = [c[0] for c in cells]
raw  = np.array([c[1] for c in cells]); hurt = np.array([c[2] for c in cells])
rep  = np.array([c[3] for c in cells]); ddir = np.array([c[4] for c in cells])
w2w  = raw - hurt - rep
y = np.arange(len(cells))[::-1]

C_HURT, C_REP, C_W2W = "#c0392b", "#2e86c1", "#b0b0b0"
fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 5.2),
                               gridspec_kw={"width_ratios": [2.3, 1]})

axA.barh(y, hurt, color=C_HURT, label="Hurt (correct$\\rightarrow$wrong)")
axA.barh(y, rep, left=hurt, color=C_REP, label="Repair (wrong$\\rightarrow$correct)")
axA.barh(y, w2w, left=hurt+rep, color=C_W2W, label="Wrong-to-wrong (no correctness change)")
axA.set_yticks(y); axA.set_yticklabels(labels, fontsize=8)
axA.set_xlabel("Share of scorable pairs (%)", fontsize=9)
axA.set_title("(A) Raw flip rate decomposed", fontsize=10, loc="left")
axA.legend(fontsize=7.5, loc="lower right", framealpha=0.95)
axA.grid(axis="x", color="0.9", linewidth=0.6); axA.set_axisbelow(True)
for sp in ["top","right"]: axA.spines[sp].set_visible(False)

colors = [C_HURT if d < 0 else C_REP for d in ddir]
axB.barh(y, ddir, color=colors); axB.axvline(0, color="0.3", linewidth=0.8)
axB.set_yticks(y); axB.set_yticklabels([])
axB.set_xlabel("$\\Delta_{\\mathrm{dir}}$ = Repair $-$ Hurt (pp)", fontsize=9)
axB.set_title("(B) Direction of effect", fontsize=10, loc="left")
axB.grid(axis="x", color="0.9", linewidth=0.6); axB.set_axisbelow(True)
for sp in ["top","right"]: axB.spines[sp].set_visible(False)
for i, (lab, d) in enumerate(zip(labels, ddir)):
    if lab == "Mistral / name_swap":
        axB.annotate("repair-leaning at\n44% flip rate", (d, y[i]),
                     xytext=(d+0.4, y[i]), fontsize=6.5, va="center", color=C_REP)
    if lab == "Qwen / reorder":
        axB.annotate("hurt-dominant at\n16% flip rate", (d, y[i]),
                     xytext=(0.3, y[i]), fontsize=6.5, va="center", ha="left", color=C_HURT)

fig.suptitle("Aggregate flip rate conflates degradation, improvement, and wrong-to-wrong change (GSM8K, scorable pairs)",
             fontsize=11, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT_DIR/"fig_proxy_failure.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR/"fig_proxy_failure.png", dpi=150, bbox_inches="tight")
print(f"Figures: {OUT_DIR}/fig_proxy_failure.{{pdf,png}}")
