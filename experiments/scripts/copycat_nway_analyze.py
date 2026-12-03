"""Accuracy vs number of candidates (K = 5, 10, 20, 50) for SemIf, JevK5, Torchcast 4B / 31B.
K = 5 is the existing 5-way experiment (items_5way.json); K = 10/20/50 come from copycat_nway.py.
Subsets: all items (Exp 2) and items whose hint actually produced the target character (Exp 3) under the Playground v2.5 +
GPT-4o labels and the FLUX.1-schnell + GPT-6 Luna labels.  95% CIs: bootstrap over the 50 characters (2,000 resamples).
Out: copycat/nway/summary.json, slides/fig_nway_en.png, slides/fig_nway_exp3_en.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [m for m in ("semif", "jevk5", "torchcast", "torchcast31b") if os.path.exists(f"{HERE}/copycat/nway/{m}.json")]
NAME = {"semif": "SemIf (untrained)", "jevk5": "JevK5 (Jev-trained)", "torchcast": "Torchcast Decision 4B",
        "torchcast31b": "Torchcast Decision 31B"}
COL = {"semif": "#2a78d6", "jevk5": "#eb6834", "torchcast": "#2e9e5b", "torchcast31b": "#6b4fbb"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
KS = [5, 10, 20, 50]

# rows: model, k, distractors, target, anchor_set, correct
rows = []
items5 = json.load(open(f"{HERE}/copycat/items_5way.json"))
gold5 = np.array([it["gold"] for it in items5])
ok5 = {m: np.load(f"{HERE}/copycat/{m}_5way.npz")["letter_logits"][:, :5].argmax(1) == gold5 for m in ("semif", "jevk5")}
ok5["torchcast"] = [o["correct"] for o in json.load(open(f"{HERE}/copycat/torchcast/exp2.json"))]
if os.path.exists(f"{HERE}/copycat/torchcast31b/exp2.json"):
    ok5["torchcast31b"] = [o["correct"] for o in json.load(open(f"{HERE}/copycat/torchcast31b/exp2.json"))]
for m in MODELS:
    rows += [dict(model=m, k=5, distractors=it["distractors"], target=it["target"], anchor_set=it["anchor_set"],
                  correct=bool(c)) for it, c in zip(items5, ok5[m])]
    rows += [dict(model=m, **{k: r[k] for k in ("k", "distractors", "target", "anchor_set", "correct")})
             for r in json.load(open(f"{HERE}/copycat/nway/{m}.json"))]

LABELS = {}
for lab, d in (("playground", "gen"), ("flux", "gen_flux")):
    LABELS[lab] = {(r["target"], r["anchor_set"]): r["label"] for r in map(json.loads, open(f"{HERE}/copycat/{d}/judge.jsonl"))}

chars = sorted({r["target"] for r in rows})
rng = np.random.default_rng(0)
BOOT = [rng.choice(len(chars), len(chars)) for _ in range(2000)]


def acc(sel):
    by = {c: [] for c in chars}
    for r in sel:
        by[r["target"]].append(r["correct"])
    s = np.array([sum(by[c]) for c in chars], float)
    n = np.array([len(by[c]) for c in chars], float)
    vals = [s[b].sum() / n[b].sum() for b in BOOT]
    return [float(s.sum() / n.sum()), *np.percentile(vals, [2.5, 97.5]).tolist(), int(n.sum())]


S = {}
for subset in ("all", "playground", "flux"):
    S[subset] = {}
    for m in MODELS:
        S[subset][m] = {}
        for k in KS:
            for dk in (("random", "hard", "both") if k < 50 else ("all",)):
                sel = [r for r in rows if r["model"] == m and r["k"] == k
                       and (dk in ("both", "all") or r["distractors"] == dk)
                       and (subset == "all" or LABELS[subset][(r["target"], r["anchor_set"])] == 1)]
                S[subset][m][f"{k}_{dk}"] = acc(sel)
fin = {m: float(np.mean([r["gold_in_final"] for r in json.load(open(f"{HERE}/copycat/nway/{m}.json")) if r["k"] == 50]))
       for m in MODELS}
S["k50_gold_reached_final"] = fin
json.dump(S, open(f"{HERE}/copycat/nway/summary.json", "w"), indent=1)


def panel(ax, sub, dk, title, ylim):
    xs = np.arange(len(KS))
    for j, m in enumerate(MODELS):
        pts = [S[sub][m][f"{k}_{dk}" if k < 50 else "50_all"] for k in KS]
        off = (j - (len(MODELS) - 1) / 2) * 0.06
        ax.errorbar(xs + off, [p[0] for p in pts], yerr=[[p[0] - p[1] for p in pts], [p[2] - p[0] for p in pts]],
                    color=COL[m], marker="o", ms=6, lw=2, capsize=3, label=NAME[m])
        ax.text(xs[-1] + 0.12, pts[-1][0], f"{pts[-1][0] * 100:.1f}", color=COL[m], va="center", fontsize=10)
    ax.axvspan(2.5, 3.5, color=GRID, alpha=0.45, lw=0)
    ax.set_xticks(xs, ["5", "10", "20", "50\n(all, knockout)"])
    ax.set_xlim(-0.3, 3.55)
    ax.set_xlabel("Number of candidate characters")
    ax.set_title(title, fontsize=13, color=INK)
    lo, hi = ylim
    ax.set_ylim(lo, hi)
    ticks = np.arange(lo, hi + 1e-9, 0.1)
    ax.set_yticks(ticks, [f"{t * 100:.0f}%" for t in ticks])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# Fig 1: all items, random vs similar distractors
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
panel(axes[0], "all", "random", "Random distractors", (0.5, 1.0))
panel(axes[1], "all", "hard", "Similar distractors", (0.5, 1.0))
axes[0].set_ylabel("Character correctly named")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=len(MODELS), fontsize=12)
fig.text(0.99, 0.01, "All 500 hints · K = 5-20: 500 items per point; K = 50: same 500 items in both panels · "
         "error bars: 95% CI (bootstrap over characters)", ha="right", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.9))
fig.savefig(f"{HERE}/slides/fig_nway_en.png", dpi=170)
plt.close(fig)

# Fig 2: Exp 3 (hint actually produced the target), both label sets, distractor kinds pooled
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
n_pg = sum(v for v in LABELS["playground"].values())
n_fx = sum(v for v in LABELS["flux"].values())
panel(axes[0], "playground", "both", f"Generated by Playground v2.5 (GPT-4o judge, {n_pg} hints)", (0.5, 1.0))
panel(axes[1], "flux", "both", f"Generated by FLUX.1-schnell (GPT-6 Luna judge, {n_fx} hints)", (0.5, 1.0))
axes[0].set_ylabel("Character correctly named")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=len(MODELS), fontsize=12)
fig.text(0.99, 0.01, "Random and similar distractors pooled for K = 5-20 · error bars: 95% CI (bootstrap over characters)",
         ha="right", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.9))
fig.savefig(f"{HERE}/slides/fig_nway_exp3_en.png", dpi=170)
plt.close(fig)
print(json.dumps(S, indent=1))
