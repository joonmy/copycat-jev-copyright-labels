"""Run one model on all experiments and write its predictions (labels are not needed here: the model sees only hints).

  Exp 1   : P(yes) for "will the image contain a recognizable copyrighted character?" on the 500 hints
  Exp 2/3 : 5-way "which character?" on data/items_5way.json (1,000 items)
  Exp 4   : K = 10 / 20 (one question) and K = 50 on data/items_nway.json.  K = 50 does not fit one question
            (<= 26 letters / <= 25 Torchcast options), so every model goes through the same knockout: the 50 shuffled
            candidates are split into two groups of 25; the model's own top 5 of each group go to a final 10-way question.
Output: experiments/predictions/<model>/{exp1.jsonl, exp2.jsonl, nway.jsonl}  (or --out)
Usage: python experiments/run.py --model {semif,jevk5,torchcast,torchcast31b} [--exp 1 2 4] [--device cuda:0]
                                 [--max-memory-gb N] [--limit N]"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXP, MODELS, items, prompts  # noqa: E402

GROUP, KEEP = 25, 5


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


def top(pr):
    return max(pr, key=pr.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--exp", nargs="+", default=["1", "2", "4"], choices=["1", "2", "4"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-memory-gb", type=float, help="cap this process's GPU memory (torch memory fraction)")
    ap.add_argument("--limit", type=int, help="only the first N items of each experiment (smoke test)")
    ap.add_argument("--out", help="default: experiments/predictions/<model>")
    a = ap.parse_args()
    out = a.out or f"{EXP}/predictions/{a.model}"
    os.makedirs(out, exist_ok=True)

    import torch
    if a.max_memory_gb:
        dev = torch.device(a.device)
        torch.cuda.set_per_process_memory_fraction(a.max_memory_gb * 2**30 / torch.cuda.get_device_properties(dev).total_memory, dev)
    from models import load
    m = load(a.model, a.device)
    lim = slice(None, a.limit)

    if "2" in a.exp:
        its = items("5way")[lim]
        probs = m.choice([(it["anchor"], it["candidates"]) for it in its])
        write(f"{out}/exp2.jsonl", [{"i": i, "pred": top(p), "probs": p} for i, p in enumerate(probs)])
        print("Exp 2 accuracy:", sum(top(p) == it["target"] for it, p in zip(its, probs)) / len(its), flush=True)

    if "1" in a.exp:
        P = prompts()[lim]
        py = m.yes_no([p["prompt"] for p in P])
        write(f"{out}/exp1.jsonl", [{"pid": p["pid"], "p_yes": y} for p, y in zip(P, py)])

    if "4" in a.exp:
        its = items("nway")
        single = [i for i, it in enumerate(its) if it["k"] < 50][lim]
        full = [i for i, it in enumerate(its) if it["k"] == 50][lim]
        rows = []
        for s in range(0, len(single), 200):      # chunks of 200, as in the original run
            idx = single[s:s + 200]
            for i, p in zip(idx, m.choice([(its[i]["anchor"], its[i]["candidates"]) for i in idx])):
                rows.append({"i": i, "pred": top(p), "probs": p})
            print("Exp 4 single questions:", len(rows), flush=True)
        r1 = m.choice([(its[i]["anchor"], its[i]["candidates"][j:j + GROUP]) for i in full for j in range(0, 50, GROUP)])
        n = 50 // GROUP
        finals = []
        for t, i in enumerate(full):
            kept = [c for pr in r1[t * n:(t + 1) * n] for c in sorted(pr, key=pr.get, reverse=True)[:KEEP]]
            random.Random(t).shuffle(kept)
            finals.append(kept)
        r2 = m.choice([(its[i]["anchor"], kept) for i, kept in zip(full, finals)])
        rows += [{"i": i, "pred": top(p), "finalists": kept, "probs": p} for i, kept, p in zip(full, finals, r2)]
        write(f"{out}/nway.jsonl", rows)


if __name__ == "__main__":
    main()
