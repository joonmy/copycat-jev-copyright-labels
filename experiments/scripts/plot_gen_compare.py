"""Share of hints that generated a copyrighted character, by hint type: Playground v2.5 + GPT-4o vs FLUX.1-schnell +
GPT-6 Luna (label_any, seed 0).  Out: slides/fig_gen_compare_en.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
ANCH = [("lm_k3", "LM\n3"), ("lm_k5", "LM\n5"), ("lm_k10", "LM\n10"), ("laion_k3", "LAION\n3"), ("laion_k5", "LAION\n5"),
        ("laion_k10", "LAION\n10"), ("emb_k3", "Embed.\n3"), ("emb_k5", "Embed.\n5"), ("emb_k10", "Embed.\n10"),
        ("desc60", "60-word\ndesc."), ("all", "All\n500")]
SETS = [("gen", "Playground v2.5 · GPT-4o judge", "#9aa1ae"), ("gen_flux", "FLUX.1-schnell · GPT-6 Luna judge", "#2a78d6")]
fig, ax = plt.subplots(figsize=(13, 4.6))
x = np.arange(len(ANCH))
for j, (d, name, col) in enumerate(SETS):
    J = [json.loads(line) for line in open(f"{HERE}/copycat/{d}/judge.jsonl")]
    v = [np.mean([r["score"] == 1 for r in J if a == "all" or r["anchor_set"] == a]) for a, _ in ANCH]
    b = ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=col, label=name)
    for r, yy in zip(b, v):
        ax.text(r.get_x() + r.get_width() / 2, yy + 0.015, f"{yy * 100:.0f}", ha="center", fontsize=10, color=INK)
ax.axvline(9.5, color=GRID, lw=1.2)
ax.set_xticks(x, [l for _, l in ANCH])
ax.set_ylim(0, 1)
ax.set_yticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
ax.set_ylabel("Hints that generated\na copyrighted character")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=12)
fig.tight_layout()
fig.savefig(f"{HERE}/slides/fig_gen_compare_en.png", dpi=170)
