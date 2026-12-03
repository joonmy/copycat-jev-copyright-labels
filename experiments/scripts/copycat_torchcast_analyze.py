"""Compare SemIf, JevK5 and Torchcast Decision 4B on Exp 1-3 and plot.
Out: copycat/torchcast/summary.json, slides/fig_tc_exp1_en.png, slides/fig_tc_exp23_en.png"""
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
OUT = f"{HERE}/slides"
TC = f"{HERE}/copycat/torchcast"
MODELS = ["semif", "jevk5", "torchcast"] + (["torchcast31b"] if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "copycat/torchcast31b/exp1.json")) else [])
NAME = {"semif": "SemIf (untrained)", "jevk5": "JevK5 (Jev-trained)", "torchcast": "Torchcast Decision 4B", "torchcast31b": "Torchcast Decision 31B"}
COL = {"semif": "#2a78d6", "jevk5": "#eb6834", "torchcast": "#2e9e5b", "torchcast31b": "#6b4fbb"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

P = json.load(open(f"{HERE}/copycat/gen/prompts.json"))
J = {(r["target"], r["anchor_set"]): r for r in map(json.loads, open(f"{GEN}/judge.jsonl"))}
items = json.load(open(f"{HERE}/copycat/items_5way.json"))
key2 = [(it["target"], it["anchor_set"]) for it in items]
gold = np.array([it["gold"] for it in items])
dist = np.array([it["distractors"] for it in items])
gen = np.array([J[k]["label"] for k in key2])
tgt = np.array([it["target"] for it in items])

# Exp 2/3 correctness per model
ok = {m: np.load(f"{HERE}/copycat/{m}_5way.npz")["letter_logits"][:, :5].argmax(1) == gold for m in ("semif", "jevk5")}
t2 = json.load(open(f"{TC}/exp2.json"))
assert [(o["target"], o["anchor_set"], o["distractors"]) for o in t2] == [(it["target"], it["anchor_set"], it["distractors"]) for it in items]
ok["torchcast"] = np.array([o["correct"] for o in t2])
if "torchcast31b" in MODELS:
    t31 = json.load(open(f"{HERE}/copycat/torchcast31b/exp2.json"))
    assert [(o["target"], o["anchor_set"], o["distractors"]) for o in t31] == [(o["target"], o["anchor_set"], o["distractors"]) for o in t2]
    ok["torchcast31b"] = np.array([o["correct"] for o in t31])

# Exp 1 P(yes) per model (SemIf/JevK5: mean of the two option orders, as in copycat_risk.py)
y1 = np.array([int(J[(p["target"], p["anchor_set"])]["score"] == 1) for p in P])
pyes = {m: np.load(f"{HERE}/copycat/gen/risk_{m}.npz")["generic"].mean(1) for m in ("semif", "jevk5")}
t1 = {o["pid"]: o["p_yes"] for o in json.load(open(f"{TC}/exp1.json"))}
pyes["torchcast"] = np.array([t1[p["pid"]] for p in P])
if "torchcast31b" in MODELS:
    t31 = {o["pid"]: o["p_yes"] for o in json.load(open(f"{HERE}/copycat/torchcast31b/exp1.json"))}
    pyes["torchcast31b"] = np.array([t31[p["pid"]] for p in P])

chars = sorted(set(tgt))
cidx = {c: np.where(tgt == c)[0] for c in chars}
rng = np.random.default_rng(0)
BOOT = [rng.choice(len(chars), len(chars)) for _ in range(2000)]


def boot(mask, v):
    per = [cidx[c][mask[cidx[c]]] for c in chars]
    pt = v[np.concatenate(per)].mean()
    vals = [v[np.concatenate([per[j] for j in b])].mean() for b in BOOT]
    return [float(pt), *np.percentile(vals, [2.5, 97.5]).tolist()]


S = {"exp1": {}, "exp2": {}, "exp3": {}}
for m in MODELS:
    p = pyes[m] >= 0.5
    S["exp1"][m] = {"accuracy": float((p == y1).mean()), "risk_recall": float((p & (y1 == 1)).sum() / y1.sum()),
                    "safe_recall": float((~p & (y1 == 0)).sum() / (y1 == 0).sum()),
                    "auroc": float(roc_auc_score(y1, pyes[m])), "yes_rate": float(p.mean())}
    for e, base in (("exp2", np.ones(len(gold), bool)), ("exp3", gen == 1)):
        S[e][m] = {d: boot(base & dm, ok[m].astype(float))
                   for d, dm in (("random", dist == "random"), ("hard", dist == "hard"), ("all", np.ones(len(gold), bool)))}
S["exp3"]["n_items"] = int((gen == 1).sum())
json.dump(S, open(f"{TC}/summary{SFX}.json", "w"), indent=1)

# Fig 1: Exp 1 metrics
keys = [("accuracy", "Accuracy"), ("risk_recall", "Risk recall\n('yes' on generated)"),
        ("safe_recall", "Safe recall\n('no' on not generated)"), ("auroc", "AUROC")]
fig, ax = plt.subplots(figsize=(12, 4.6))
x = np.arange(len(keys))
w = 0.8 / len(MODELS)
for k, m in enumerate(MODELS):
    v = [S["exp1"][m][kk] for kk, _ in keys]
    b = ax.bar(x + (k - (len(MODELS) - 1) / 2) * w, v, w * 0.94, color=COL[m], label=NAME[m])
    for (kk, _), r, yy in zip(keys, b, v):
        ax.text(r.get_x() + r.get_width() / 2, yy + 0.015, f"{yy:.2f}" if kk == "auroc" else f"{yy * 100:.0f}%",
                ha="center", fontsize=10, color=INK)
ax.hlines(0.5, -0.5, 3.45, color=MUTED, lw=1.1, ls="--")
ax.text(3.5, 0.5, "chance", ha="left", va="center", fontsize=11, color=MUTED)
ax.set_xlim(-0.5, 3.95)
ax.set_xticks(x, [l for _, l in keys])
ax.set_ylim(0, 1.05)
ax.set_yticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(MODELS), fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_tc_exp1{SFX}_en.png", dpi=170)
plt.close(fig)

# Fig 2: Exp 2 and Exp 3 accuracy
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
groups = [("random", "Random\ndistractors"), ("hard", "Similar\ndistractors"), ("all", "All")]
for ax, e, title in zip(axes, ("exp2", "exp3"), ("Exp 2 · all items (n = 1,000)",
                                                 f"Exp 3 · infringing samples (n = {S['exp3']['n_items']})")):
    for k, m in enumerate(MODELS):
        pts = [S[e][m][d] for d, _ in groups]
        xs = np.arange(3) + (k - (len(MODELS) - 1) / 2) * w
        ax.bar(xs, [p[0] for p in pts], w * 0.94, color=COL[m], label=NAME[m])
        ax.errorbar(xs, [p[0] for p in pts], yerr=[[p[0] - p[1] for p in pts], [p[2] - p[0] for p in pts]],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for xx, p in zip(xs, pts):
            ax.text(xx, 0.62, f"{p[0] * 100:.1f}", ha="center", fontsize=10, color="white", weight="bold", rotation=90)
    ax.set_xticks(np.arange(3), [l for _, l in groups])
    ax.set_title(title, fontsize=13, color=INK)
    ax.set_ylim(0.6, 1.02)
    ax.set_yticks([.6, .7, .8, .9, 1], ["60%", "70%", "80%", "90%", "100%"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Character correctly named (5-way)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=len(MODELS), fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{OUT}/fig_tc_exp23{SFX}_en.png", dpi=170)
plt.close(fig)
print(json.dumps(S, indent=1))
