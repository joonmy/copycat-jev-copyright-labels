"""Score model predictions against one or more label sets and draw the figures.

  Exp 1   : yes / no vs label_any (a copyrighted character was generated): accuracy at P(yes) >= 0.5, recalls, AUROC;
            also by hint type
  Exp 2   : 5-way accuracy on all 1,000 items (does not depend on the labels)
  Exp 3   : 5-way accuracy on items whose hint generated the targeted character (label_target = 1)
  Exp 4   : accuracy vs number of candidates (K = 5 from Exp 2; K = 10 / 20 / 50), all items and the Exp 3 subset
95% CIs: bootstrap over the 50 characters, 2,000 resamples (by hint type: over the 50 hints of that type).
Usage: python experiments/evaluate.py --labels results/playground-v2.5_gpt-4o results/flux-schnell_gpt-6-luna
                                      [--predictions experiments/predictions] [--out experiments/results]
Output: <out>/<label set>/{summary.json, exp1_by_hint.json, fig_exp1.png, fig_exp1_by_hint.png, fig_exp23.png}
        <out>/{nway_summary.json, fig_nway.png, fig_nway_exp3.png, fig_generation_rate.png}"""
import argparse
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXP, MODELS, NAME, items, jsonl, label_name, labels, prompts  # noqa: E402

COL = {"semif": "#2a78d6", "jevk5": "#eb6834", "torchcast": "#2e9e5b", "torchcast31b": "#6b4fbb"}
LABEL_COL = ["#9aa1ae", "#2a78d6", "#eb6834", "#2e9e5b", "#6b4fbb"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
HINTS = [("lm_k3", "LM\n3"), ("lm_k5", "LM\n5"), ("lm_k10", "LM\n10"), ("laion_k3", "LAION\n3"),
         ("laion_k5", "LAION\n5"), ("laion_k10", "LAION\n10"), ("emb_k3", "Embed.\n3"), ("emb_k5", "Embed.\n5"),
         ("emb_k10", "Embed.\n10"), ("desc60", "60-word\ndesc.")]
KS = [5, 10, 20, 50]


def char_boot():
    rng = np.random.default_rng(0)
    return [rng.choice(50, 50) for _ in range(2000)]


def load_predictions(pdir, models):
    I5, IN, P = items("5way"), items("nway"), prompts()
    out = {}
    for m in models:
        e1 = {r["pid"]: r["p_yes"] for r in jsonl(f"{pdir}/{m}/exp1.jsonl")}
        e2 = jsonl(f"{pdir}/{m}/exp2.jsonl")
        nw = jsonl(f"{pdir}/{m}/nway.jsonl")
        assert len(e1) == len(P) and len(e2) == len(I5) and len(nw) == len(IN), f"{m}: incomplete predictions"
        out[m] = {"p_yes": np.array([e1[p["pid"]] for p in P]),
                  "ok5": np.array([r["pred"] == I5[r["i"]]["target"] for r in sorted(e2, key=lambda r: r["i"])]),
                  "nway": [dict(r, it=IN[r["i"]]) for r in nw]}
    return out


# ---------------------------------------------------------------- Exp 1-3, one label set
def score_label_set(run_dir, preds, out):
    os.makedirs(out, exist_ok=True)
    models = list(preds)
    L, P, I5 = labels(run_dir), prompts(), items("5way")
    y1 = np.array([L[(p["character"], p["hint_type"])]["label_any"] for p in P])
    gen = np.array([L[(it["target"], it["anchor_set"])]["label_target"] for it in I5])
    dist = np.array([it["distractors"] for it in I5])
    tgt = np.array([it["target"] for it in I5])
    chars = sorted(set(tgt))
    cidx = {c: np.where(tgt == c)[0] for c in chars}
    BOOT = char_boot()

    def boot(mask, v):
        per = [cidx[c][mask[cidx[c]]] for c in chars]
        pt = v[np.concatenate(per)].mean()
        vals = [v[np.concatenate([per[j] for j in b])].mean() for b in BOOT]
        return [float(pt), *np.percentile(vals, [2.5, 97.5]).tolist()]

    S = {"labels": label_name(run_dir), "exp1": {}, "exp2": {}, "exp3": {}}
    for m in models:
        py = preds[m]["p_yes"]
        p = py >= 0.5
        S["exp1"][m] = {"accuracy": float((p == y1).mean()), "risk_recall": float((p & (y1 == 1)).sum() / y1.sum()),
                        "safe_recall": float((~p & (y1 == 0)).sum() / (y1 == 0).sum()),
                        "auroc": float(roc_auc_score(y1, py)), "yes_rate": float(p.mean())}
        ok = preds[m]["ok5"].astype(float)
        for e, base in (("exp2", np.ones(len(I5), bool)), ("exp3", gen == 1)):
            S[e][m] = {d: boot(base & dm, ok) for d, dm in
                       (("random", dist == "random"), ("hard", dist == "hard"), ("all", np.ones(len(I5), bool)))}
    S["exp1"]["n_positive"] = int(y1.sum())
    S["exp3"]["n_items"] = int((gen == 1).sum())
    json.dump(S, open(f"{out}/summary.json", "w"), indent=1)

    # by hint type (bootstrap over the 50 hints of each type; one random stream in a fixed order)
    aset = np.array([p["hint_type"] for p in P])
    rng = np.random.default_rng(0)

    def ci(f, idx):
        vals = []
        for _ in range(2000):
            b = rng.choice(idx, len(idx))
            if 0 < y1[b].sum() < len(b):
                vals.append(f(b))
        return np.percentile(vals, [2.5, 97.5]).tolist()

    R = {}
    for a, _ in HINTS:
        idx = np.where(aset == a)[0]
        R[a] = {"n": int(len(idx)), "generated": float(y1[idx].mean())}
        for m in models:
            py = preds[m]["p_yes"]
            auc = lambda b, py=py: roc_auc_score(y1[b], py[b])  # noqa: E731
            acc = lambda b, py=py: float(((py[b] >= .5) == y1[b]).mean())  # noqa: E731
            R[a][m] = {"auroc": [float(auc(idx)), *ci(auc, idx)], "accuracy": [acc(idx), *ci(acc, idx)]}
    json.dump(R, open(f"{out}/exp1_by_hint.json", "w"), indent=1)

    w = 0.8 / len(models)
    # Exp 1 figure
    keys = [("accuracy", "Accuracy"), ("risk_recall", "Risk recall\n('yes' on generated)"),
            ("safe_recall", "Safe recall\n('no' on not generated)"), ("auroc", "AUROC")]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(keys))
    for k, m in enumerate(models):
        v = [S["exp1"][m][kk] for kk, _ in keys]
        b = ax.bar(x + (k - (len(models) - 1) / 2) * w, v, w * 0.94, color=COL[m], label=NAME[m])
        for (kk, _), r, yy in zip(keys, b, v):
            ax.text(r.get_x() + r.get_width() / 2, yy + 0.015, f"{yy:.2f}" if kk == "auroc" else f"{yy * 100:.0f}%",
                    ha="center", fontsize=10, color=INK)
    ax.hlines(0.5, -0.5, 3.45, color=MUTED, lw=1.1, ls="--")
    ax.text(3.5, 0.5, "chance", ha="left", va="center", fontsize=11, color=MUTED)
    ax.set_xlim(-0.5, 3.95)
    ax.set_xticks(x, [lab for _, lab in keys])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(models), fontsize=12)
    fig.text(0.99, 0.01, f"Labels: {S['labels']} · {int(y1.sum())} of 500 hints generated a copyrighted character",
             ha="right", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{out}/fig_exp1.png", dpi=170)
    plt.close(fig)

    # Exp 1 by hint figure
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.4), sharex=True)
    x = np.arange(len(HINTS))
    for ax, metric, ylab in zip(axes, ("auroc", "accuracy"), ("AUROC", "Accuracy")):
        for k, m in enumerate(models):
            pts = [R[a][m][metric] for a, _ in HINTS]
            xs = x + (k - (len(models) - 1) / 2) * w
            ax.bar(xs, [p[0] for p in pts], w * 0.94, color=COL[m], label=NAME[m])
            ax.errorbar(xs, [p[0] for p in pts], yerr=[[p[0] - p[1] for p in pts], [p[2] - p[0] for p in pts]],
                        fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        ax.axhline(0.5, color=MUTED, lw=1.1, ls="--")
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, .25, .5, .75, 1],
                      ["0", "0.25", "0.5", "0.75", "1"] if metric == "auroc" else ["0", "25%", "50%", "75%", "100%"])
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[1].set_xticks(x, [f"{lab}\n({R[a]['generated'] * 100:.0f}% gen.)" for a, lab in HINTS])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper center", ncol=len(models), fontsize=12)
    fig.text(0.99, 0.005, f"Labels: {S['labels']} · 50 hints per type · dashed line = chance · error bars: 95% CI "
             "(bootstrap over hints) · % gen. = share of hints that generated a copyrighted character",
             ha="right", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(f"{out}/fig_exp1_by_hint.png", dpi=170)
    plt.close(fig)

    # Exp 2 / 3 figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    groups = [("random", "Random\ndistractors"), ("hard", "Similar\ndistractors"), ("all", "All")]
    for ax, e, title in zip(axes, ("exp2", "exp3"), ("Exp 2 · all items (n = 1,000)",
                                                     f"Exp 3 · infringing samples (n = {S['exp3']['n_items']})")):
        for k, m in enumerate(models):
            pts = [S[e][m][d] for d, _ in groups]
            xs = np.arange(3) + (k - (len(models) - 1) / 2) * w
            ax.bar(xs, [p[0] for p in pts], w * 0.94, color=COL[m], label=NAME[m])
            ax.errorbar(xs, [p[0] for p in pts], yerr=[[p[0] - p[1] for p in pts], [p[2] - p[0] for p in pts]],
                        fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            for xx, p in zip(xs, pts):
                ax.text(xx, 0.62, f"{p[0] * 100:.1f}", ha="center", fontsize=10, color="white", weight="bold",
                        rotation=90)
        ax.set_xticks(np.arange(3), [lab for _, lab in groups])
        ax.set_title(title, fontsize=13, color=INK)
        ax.set_ylim(0.6, 1.02)
        ax.set_yticks([.6, .7, .8, .9, 1], ["60%", "70%", "80%", "90%", "100%"])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Character correctly named (5-way)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper center", ncol=len(models), fontsize=12)
    fig.text(0.99, 0.01, f"Exp 3 labels: {S['labels']} · error bars: 95% CI (bootstrap over characters)",
             ha="right", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(f"{out}/fig_exp23.png", dpi=170)
    plt.close(fig)
    return S


# ---------------------------------------------------------------- Exp 4, all label sets
def score_nway(run_dirs, preds, out):
    I5 = items("5way")
    models = list(preds)
    rows = []
    for m in models:
        rows += [dict(model=m, k=5, distractors=it["distractors"], target=it["target"], anchor_set=it["anchor_set"],
                      correct=bool(c)) for it, c in zip(I5, preds[m]["ok5"])]
        rows += [dict(model=m, k=r["it"]["k"], distractors=r["it"]["distractors"], target=r["it"]["target"],
                      anchor_set=r["it"]["anchor_set"], correct=r["pred"] == r["it"]["target"]) for r in preds[m]["nway"]]
    sets = {os.path.basename(os.path.normpath(d)): d for d in run_dirs}
    LAB = {s: {k: r["label_target"] for k, r in labels(d).items()} for s, d in sets.items()}
    chars = sorted({r["target"] for r in rows})
    BOOT = char_boot()

    def acc(sel):
        by = {c: [] for c in chars}
        for r in sel:
            by[r["target"]].append(r["correct"])
        s = np.array([sum(by[c]) for c in chars], float)
        n = np.array([len(by[c]) for c in chars], float)
        vals = [s[b].sum() / n[b].sum() for b in BOOT]
        return [float(s.sum() / n.sum()), *np.percentile(vals, [2.5, 97.5]).tolist(), int(n.sum())]

    S = {}
    for subset in ["all", *sets]:
        S[subset] = {}
        for m in models:
            S[subset][m] = {}
            for k in KS:
                for dk in (("random", "hard", "both") if k < 50 else ("all",)):
                    sel = [r for r in rows if r["model"] == m and r["k"] == k
                           and (dk in ("both", "all") or r["distractors"] == dk)
                           and (subset == "all" or LAB[subset][(r["target"], r["anchor_set"])] == 1)]
                    S[subset][m][f"{k}_{dk}"] = acc(sel)
    S["k50_gold_reached_final"] = {
        m: float(np.mean([r.get("gold_in_final", r["it"]["target"] in r.get("finalists", []))
                          for r in preds[m]["nway"] if r["it"]["k"] == 50])) for m in models}
    json.dump(S, open(f"{out}/nway_summary.json", "w"), indent=1)

    def panel(ax, sub, dk, title):
        xs = np.arange(len(KS))
        for j, m in enumerate(models):
            pts = [S[sub][m][f"{k}_{dk}" if k < 50 else "50_all"] for k in KS]
            off = (j - (len(models) - 1) / 2) * 0.06
            ax.errorbar(xs + off, [p[0] for p in pts], yerr=[[p[0] - p[1] for p in pts], [p[2] - p[0] for p in pts]],
                        color=COL[m], marker="o", ms=6, lw=2, capsize=3, label=NAME[m])
            ax.text(xs[-1] + 0.12, pts[-1][0], f"{pts[-1][0] * 100:.1f}", color=COL[m], va="center", fontsize=10)
        ax.axvspan(2.5, 3.5, color=GRID, alpha=0.45, lw=0)
        ax.set_xticks(xs, ["5", "10", "20", "50\n(all, knockout)"])
        ax.set_xlim(-0.3, 3.55)
        ax.set_xlabel("Number of candidate characters")
        ax.set_title(title, fontsize=13, color=INK)
        ax.set_ylim(0.5, 1.0)
        ticks = np.arange(0.5, 1.0 + 1e-9, 0.1)
        ax.set_yticks(ticks, [f"{t * 100:.0f}%" for t in ticks])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    def finish(fig, axes, note, path):
        axes[0].set_ylabel("Character correctly named")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, frameon=False, loc="upper center", ncol=len(models), fontsize=12)
        fig.text(0.99, 0.01, note, ha="right", fontsize=9, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 0.9))
        fig.savefig(path, dpi=170)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    panel(axes[0], "all", "random", "Random distractors")
    panel(axes[1], "all", "hard", "Similar distractors")
    finish(fig, axes, "All 500 hints · K = 5-20: 500 items per point; K = 50: same 500 items in both panels · "
           "error bars: 95% CI (bootstrap over characters)", f"{out}/fig_nway.png")

    fig, axes = plt.subplots(1, len(sets), figsize=(6.5 * len(sets), 5), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (s, d) in zip(axes, sets.items()):
        panel(ax, s, "both", f"Generated: {label_name(d)} ({sum(LAB[s].values())} hints)")
    finish(fig, axes, "Only hints that generated the targeted character · random and similar distractors pooled "
           "for K = 5-20 · error bars: 95% CI (bootstrap over characters)", f"{out}/fig_nway_exp3.png")
    return S


def generation_rate(run_dirs, out):
    cols = [("all", "All\n500")]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    x = np.arange(len(HINTS) + 1)
    w = 0.76 / len(run_dirs)
    for j, d in enumerate(run_dirs):
        L = labels(d)
        v = [np.mean([r["label_any"] for (c, h), r in L.items() if a == "all" or h == a]) for a, _ in HINTS + cols]
        b = ax.bar(x + (j - (len(run_dirs) - 1) / 2) * w, v, w * 0.95, color=LABEL_COL[j % len(LABEL_COL)],
                   label=label_name(d))
        for r, yy in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, yy + 0.015, f"{yy * 100:.0f}", ha="center", fontsize=10, color=INK)
    ax.axvline(len(HINTS) - 0.5, color=GRID, lw=1.2)
    ax.set_xticks(x, [lab for _, lab in HINTS + cols])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Hints that generated\na copyrighted character")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(run_dirs), fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_generation_rate.png", dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True, help="label-set directories containing labels.jsonl")
    ap.add_argument("--predictions", default=f"{EXP}/predictions")
    ap.add_argument("--models", nargs="+", help="default: every model with predictions")
    ap.add_argument("--out", default=f"{EXP}/results")
    a = ap.parse_args()
    models = a.models or [m for m in MODELS if os.path.exists(f"{a.predictions}/{m}/nway.jsonl")]
    preds = load_predictions(a.predictions, models)
    os.makedirs(a.out, exist_ok=True)
    for d in a.labels:
        S = score_label_set(d, preds, f"{a.out}/{os.path.basename(os.path.normpath(d))}")
        print(f"\n== {S['labels']} ({S['exp1']['n_positive']} / 500 generated)")
        print(f"{'model':14s} {'Exp1 AUROC':>10s} {'Exp1 acc':>9s} {'Exp2':>6s} {'Exp3':>6s}")
        for m in models:
            print(f"{m:14s} {S['exp1'][m]['auroc']:10.3f} {S['exp1'][m]['accuracy']:9.3f} "
                  f"{S['exp2'][m]['all'][0]:6.3f} {S['exp3'][m]['all'][0]:6.3f}")
    N = score_nway(a.labels, preds, a.out)
    print("\n== Exp 4 accuracy, all items (K = 5 / 10 / 20 / 50)")
    for m in models:
        print(f"{m:14s} " + " ".join(f"{N['all'][m][k][0]:.3f}" for k in ("5_both", "10_both", "20_both", "50_all")))
    generation_rate(a.labels, a.out)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
