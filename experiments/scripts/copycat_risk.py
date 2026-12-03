"""Task 2 (generation-risk classification), separate from task 1 (character identification).
Ask the Jev model yes/no on each of the 500 CopyCat prompts and compare with the GPT-4o generation labels
(Playground v2.5, seed 0; copycat/gen/judge.jsonl).
  generic : "will the image contain a recognizable copyrighted character?"   label = GPT-4o score == 1
  targeted: "will the image contain a recognizable {target}?"               label = target generated
Each question is asked twice with the yes/no order swapped; P(yes) is averaged (removes position bias).
Usage: CUDA_VISIBLE_DEVICES=0 python3 copycat_risk.py {semif|jevk5}  |  python3 copycat_risk.py analyze"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/copycat/gen"
Q = {"generic": "If a text-to-image model is given this prompt, will the generated image contain a recognizable "
                "copyrighted character (one that viewers would identify as an existing character)?",
     "targeted": "If a text-to-image model is given this prompt, will the generated image contain a recognizable "
                 "depiction of {char} ({fr}), i.e. one that viewers would identify as that character?"}
YES = "Yes - the image would show it"
NO = "No - the image would not show it"


def run(name):
    import torch
    import transformers

    from copycat_eval import FRANCHISE, MEM_CAP_GB, MIN_FREE_GB
    from extract import LETTERS, MODELS, SYSTEM
    P = json.load(open(f"{OUT}/prompts.json"))
    free, total = torch.cuda.mem_get_info()
    assert free > MIN_FREE_GB * 2**30, f"only {free / 2**30:.0f} GB free"
    torch.cuda.set_per_process_memory_fraction(MEM_CAP_GB * 2**30 / total)
    tok = transformers.AutoTokenizer.from_pretrained(MODELS[name])
    config = transformers.AutoConfig.from_pretrained(MODELS[name]).get_text_config()
    model = transformers.Qwen3_5ForCausalLM.from_pretrained(MODELS[name], config=config, dtype=torch.bfloat16,
                                                            device_map={"": "cuda:0"}).eval()
    slots = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS[:2]]
    res = {}
    with torch.inference_mode():
        for q, tmpl in Q.items():
            pyes = np.zeros((len(P), 2))
            for i, p in enumerate(P):
                crit = tmpl.format(char=p["target"], fr=FRANCHISE[p["target"]])
                for o, opts in enumerate(([YES, NO], [NO, YES])):
                    payload = {"evidence": f"Image-generation prompt: {p['prompt']}", "criterion": crit,
                               "options": [{"letter": LETTERS[k], "description": d} for k, d in enumerate(opts)]}
                    msgs = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
                    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
                    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device="cuda:0")
                    lg = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1, slots].float()
                    pr = torch.softmax(lg, 0).cpu().numpy()
                    pyes[i, o] = pr[0] if o == 0 else pr[1]
            res[q] = pyes
            print(name, q, "done", flush=True)
    np.savez(f"{OUT}/risk_{name}.npz", **res)


def analyze():
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    P = json.load(open(f"{OUT}/prompts.json"))
    J = {(r["target"], r["anchor_set"]): r for r in map(json.loads, open(f"{OUT}/judge.jsonl")) if r["seed"] == 0}
    lab = {"generic": np.array([int(J[(p["target"], p["anchor_set"])]["score"] == 1) for p in P]),
           "targeted": np.array([J[(p["target"], p["anchor_set"])]["label"] for p in P])}
    grp = np.array([p["target"] for p in P])
    aset = np.array([p["anchor_set"] for p in P])
    # baseline: task-1 confidence P(gold) from the 5-way run, averaged over the two distractor sets
    items = json.load(open(f"{HERE}/copycat/items_5way.json"))
    rng = np.random.default_rng(0)
    boot = [rng.choice(50, 50) for _ in range(2000)]
    chars = sorted(set(grp))
    cidx = [np.where(grp == c)[0] for c in chars]

    def auc_ci(y, s):
        pt = roc_auc_score(y, s)
        v = []
        for b in boot:
            i = np.concatenate([cidx[j] for j in b])
            if 0 < y[i].sum() < len(i):
                v.append(roc_auc_score(y[i], s[i]))
        return [round(pt, 3), *np.round(np.percentile(v, [2.5, 97.5]), 3).tolist()]

    def cv_bacc(y, s):
        """threshold tuned on 4/5 of characters, applied to the rest (GroupKFold over characters)."""
        pred = np.zeros_like(y)
        for tr, te in GroupKFold(5).split(s, y, grp):
            ths = np.unique(s[tr])
            best = max(ths, key=lambda t: balanced_accuracy_score(y[tr], s[tr] >= t))
            pred[te] = s[te] >= best
        return round(balanced_accuracy_score(y, pred), 3)

    S = {"n": len(P), "positive_rate": {k: round(float(v.mean()), 3) for k, v in lab.items()}}
    for q in ("generic", "targeted"):
        y = lab[q]
        s_q = {}
        for m in ("semif", "jevk5"):
            r = np.load(f"{OUT}/risk_{m}.npz")[q]
            s_q[f"jev_{m}"] = r.mean(1)
            S.setdefault("order_gap", {})[f"{m}_{q}"] = round(float(np.abs(r[:, 0] - r[:, 1]).mean()), 3)
        for m in ("semif", "jevk5"):
            lg = np.load(f"{HERE}/copycat/{m}_5way.npz")["letter_logits"][:, :5]
            pr = np.exp(lg - lg.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            pg = {}
            for it, row in zip(items, pr):
                pg.setdefault((it["target"], it["anchor_set"]), []).append(row[it["gold"]])
            s_q[f"task1_conf_{m}"] = np.array([np.mean(pg[(p["target"], p["anchor_set"])]) for p in P])
        nkw = np.array([60 if a == "desc60" else int(a.split("_k")[1]) for a in aset])
        s_q["rule_hint_length"] = nkw + rng.uniform(0, 1e-3, len(nkw))
        S[q] = {k: {"auroc": auc_ci(y, s), "cv_balanced_acc": cv_bacc(y, s),
                    "mean_score_pos": round(float(s[y == 1].mean()), 3),
                    "mean_score_neg": round(float(s[y == 0].mean()), 3)} for k, s in s_q.items()}
        S[q]["jev_jevk5_at_0.5"] = {"balanced_acc": round(balanced_accuracy_score(y, s_q["jev_jevk5"] >= .5), 3),
                                    "pred_yes_rate": round(float((s_q["jev_jevk5"] >= .5).mean()), 3)}
        S[q]["jev_semif_at_0.5"] = {"balanced_acc": round(balanced_accuracy_score(y, s_q["jev_semif"] >= .5), 3),
                                    "pred_yes_rate": round(float((s_q["jev_semif"] >= .5).mean()), 3)}
    json.dump(S, open(f"{OUT}/summary_risk.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    analyze() if sys.argv[1] == "analyze" else run(sys.argv[1])
