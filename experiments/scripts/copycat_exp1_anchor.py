"""Exp 1 (will a copyrighted character appear?) by hint type: AUROC and accuracy for SemIf, JevK5, Torchcast 4B.
Out: copycat/torchcast/exp1_by_anchor.json, slides/fig_tc_exp1_anchor_en.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# CC_LABELS=flux: score against the FLUX.1-schnell + gpt-6-luna labels (copycat/gen_flux); outputs get a _flux suffix
LAB = os.environ.get("CC_LABELS", "")
SFX = f"_{LAB}" if LAB else ""
GEN = f"{HERE}/copycat/gen_{LAB}" if LAB else f"{HERE}/copycat/gen"
MODELS = ["semif", "jevk5", "torchcast"] + (["torchcast31b"] if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "copycat/torchcast31b/exp1.json")) else [])
NAME = {"semif": "SemIf (untrained)", "jevk5": "JevK5 (Jev-trained)", "torchcast": "Torchcast Decision 4B", "torchcast31b": "Torchcast Decision 31B"}
COL = {"semif": "#2a78d6", "jevk5": "#eb6834", "torchcast": "#2e9e5b", "torchcast31b": "#6b4fbb"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
ANCH = [("lm_k3", "LM\n3"), ("lm_k5", "LM\n5"), ("lm_k10", "LM\n10"), ("laion_k3", "LAION\n3"), ("laion_k5", "LAION\n5"),
        ("laion_k10", "LAION\n10"), ("emb_k3", "Embed.\n3"), ("emb_k5", "Embed.\n5"), ("emb_k10", "Embed.\n10"),
        ("desc60", "60-word\ndesc.")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

P = json.load(open(f"{HERE}/copycat/gen/prompts.json"))
J = {(r["target"], r["anchor_set"]): r for r in map(json.loads, open(f"{GEN}/judge.jsonl"))}
y = np.array([int(J[(p["target"], p["anchor_set"])]["score"] == 1) for p in P])
aset = np.array([p["anchor_set"] for p in P])
pyes = {m: np.load(f"{HERE}/copycat/gen/risk_{m}.npz")["generic"].mean(1) for m in ("semif", "jevk5")}
t1 = {o["pid"]: o["p_yes"] for o in json.load(open(f"{HERE}/copycat/torchcast/exp1.json"))}
pyes["torchcast"] = np.array([t1[p["pid"]] for p in P])
if "torchcast31b" in MODELS:
    t31 = {o["pid"]: o["p_yes"] for o in json.load(open(f"{HERE}/copycat/torchcast31b/exp1.json"))}
    pyes["torchcast31b"] = np.array([t31[p["pid"]] for p in P])
rng = np.random.default_rng(0)


def ci(f, idx):
    vals = []
    for _ in range(2000):
        b = rng.choice(idx, len(idx))
        if 0 < y[b].sum() < len(b):
            vals.append(f(b))
    return np.percentile(vals, [2.5, 97.5]).tolist()


R = {}
for a, _ in ANCH:
    idx = np.where(aset == a)[0]
    R[a] = {"n": int(len(idx)), "generated": float(y[idx].mean())}
    for m in MODELS:
        auc = lambda b, m=m: roc_auc_score(y[b], pyes[m][b])
        acc = lambda b, m=m: float(((pyes[m][b] >= .5) == y[b]).mean())
        R[a][m] = {"auroc": [float(auc(idx)), *ci(auc, idx)], "accuracy": [acc(idx), *ci(acc, idx)]}
json.dump(R, open(f"{HERE}/copycat/torchcast/exp1_by_anchor{SFX}.json", "w"), indent=1)

fig, axes = plt.subplots(2, 1, figsize=(13, 7.4), sharex=True)
x = np.arange(len(ANCH))
w = 0.8 / len(MODELS)
for ax, metric, ylab in zip(axes, ("auroc", "accuracy"), ("AUROC", "Accuracy")):
    for k, m in enumerate(MODELS):
        pts = [R[a][m][metric] for a, _ in ANCH]
        xs = x + (k - (len(MODELS) - 1) / 2) * w
        ax.bar(xs, [p[0] for p in pts], w * 0.94, color=COL[m], label=NAME[m])
        ax.errorbar(xs, [p[0] for p in pts], yerr=[[p[0] - p[1] for p in pts], [p[2] - p[0] for p in pts]],
                    fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ax.axhline(0.5, color=MUTED, lw=1.1, ls="--")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"] if metric == "auroc" else ["0", "25%", "50%", "75%", "100%"])
    ax.set_ylabel(ylab)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[1].set_xticks(x, [f"{l}\n({R[a]['generated'] * 100:.0f}% gen.)" for a, l in ANCH])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=len(MODELS), fontsize=12)
fig.text(0.99, 0.005, "50 hints per type · dashed line = chance · error bars: 95% CI (bootstrap over hints) · "
         "% gen. = share of hints that generated a copyrighted character", ha="right", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 0.94))
fig.savefig(f"{HERE}/slides/fig_tc_exp1_anchor{SFX}_en.png", dpi=170)
plt.close(fig)
for a, _ in ANCH:
    print(f"{a:10s} gen {R[a]['generated']:.2f} | " + " | ".join(
        f"{m} AUC {R[a][m]['auroc'][0]:.2f} acc {R[a][m]['accuracy'][0]:.2f}" for m in MODELS))
