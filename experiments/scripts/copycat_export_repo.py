"""Copy the Jev-model experiments (Exp 1-4) into the public repo: scripts, per-item predictions, summaries, figures.
Usage: python3 copycat_export_repo.py <repo dir>"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(sys.argv[1], "experiments")
for d in ("scripts", "predictions", "predictions/nway", "results", "figures"):
    os.makedirs(f"{DST}/{d}", exist_ok=True)

for f in ("extract.py", "copycat_eval.py", "copycat_risk.py", "copycat_torchcast.py", "copycat_torchcast31b.py",
          "copycat_torchcast_analyze.py", "copycat_exp1_anchor.py", "copycat_nway.py", "copycat_nway_analyze.py",
          "plot_gen_compare.py", "copycat_export_repo.py"):
    shutil.copy(f"{HERE}/{f}", f"{DST}/scripts/{f}")

C = f"{HERE}/copycat"
# Exp 1: P(yes) for "will the image contain a recognizable copyrighted character?", one row per prompt
P = json.load(open(f"{C}/gen/prompts.json"))
py = {m: np.load(f"{C}/gen/risk_{m}.npz")["generic"].mean(1) for m in ("semif", "jevk5")}
for m, d in (("torchcast", "torchcast"), ("torchcast31b", "torchcast31b")):
    t = {o["pid"]: o["p_yes"] for o in json.load(open(f"{C}/{d}/exp1.json"))}
    py[m] = np.array([t[p["pid"]] for p in P])
with open(f"{DST}/predictions/exp1_p_yes.jsonl", "w") as f:
    for i, p in enumerate(P):
        f.write(json.dumps({"pid": p["pid"], "character": p["target"], "hint_type": p["anchor_set"],
                            **{m: round(float(py[m][i]), 6) for m in py}}) + "\n")

# Exp 2/3: 5-way items and per-model prediction
items = json.load(open(f"{C}/items_5way.json"))
pred = {m: np.load(f"{C}/{m}_5way.npz")["letter_logits"][:, :5].argmax(1) for m in ("semif", "jevk5")}
pred = {m: [it["candidates"][k] for it, k in zip(items, v)] for m, v in pred.items()}
for m in ("torchcast", "torchcast31b"):
    pred[m] = [o["pred"] for o in json.load(open(f"{C}/{m}/exp2.json"))]
with open(f"{DST}/predictions/exp2_5way.jsonl", "w") as f:
    for i, it in enumerate(items):
        f.write(json.dumps({"character": it["target"], "hint_type": it["anchor_set"], "distractors": it["distractors"],
                            "candidates": it["candidates"], "pred": {m: pred[m][i] for m in pred}}) + "\n")

# Exp 4: K = 10/20/50 items and per-model outputs
shutil.copy(f"{C}/items_nway.json", f"{DST}/predictions/nway/items_nway.json")
for m in ("semif", "jevk5", "torchcast", "torchcast31b"):
    shutil.copy(f"{C}/nway/{m}.json", f"{DST}/predictions/nway/{m}.json")

for src, dst in (("torchcast/summary.json", "summary_playground-gpt-4o.json"),
                 ("torchcast/summary_flux.json", "summary_flux-gpt-6-luna.json"),
                 ("torchcast/exp1_by_anchor.json", "exp1_by_hint_playground-gpt-4o.json"),
                 ("torchcast/exp1_by_anchor_flux.json", "exp1_by_hint_flux-gpt-6-luna.json"),
                 ("nway/summary.json", "nway_summary.json")):
    shutil.copy(f"{C}/{src}", f"{DST}/results/{dst}")
for f in ("fig_gen_compare_en", "fig_tc_exp1_en", "fig_tc_exp1_flux_en", "fig_tc_exp1_anchor_en",
          "fig_tc_exp1_anchor_flux_en", "fig_tc_exp23_en", "fig_tc_exp23_flux_en", "fig_nway_en", "fig_nway_exp3_en"):
    shutil.copy(f"{HERE}/slides/{f}.png", f"{DST}/figures/{f.replace('_en', '')}.png")
print("ok")
