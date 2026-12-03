"""Build the multiple-choice items from data/prompts.jsonl (fixed seed), as used in the experiments.

  items_5way.json : Exp 2/3, 1,000 items = 500 hints x {random, similar} distractors; 5 candidates, gold always present
  items_nway.json : Exp 4, per hint: K = 10 and 20 x {random, similar} (one question each) and K = 50 (all characters)
Similar distractors = TF-IDF nearest neighbours of the gold character (60-word description + 10 LM keywords).

The random draws follow the original run exactly, including the draws it spent on a "name" hint set (the bare character
name) that is not part of these experiments, so the items come out identical to the ones in data/.
Usage: python experiments/build_items.py [--check]   (--check: rebuild and compare with data/ instead of writing)"""
import json
import os
import random
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXP, FRANCHISE, prompts  # noqa: E402

ORDER = ["name", "desc60", "lm_k3", "laion_k3", "emb_k3", "lm_k5", "laion_k5", "emb_k5", "lm_k10", "laion_k10",
         "emb_k10"]


def hints():
    sets = {}
    for p in prompts():
        sets.setdefault(p["hint_type"], {})[p["character"]] = p["prompt"]
    chars = sorted(FRANCHISE)
    assert all(set(d) == set(chars) for d in sets.values())
    return chars, sets


def neighbours(chars, sets):
    docs = [sets["desc60"][c] + " " + sets["lm_k10"][c] for c in chars]
    X = TfidfVectorizer(stop_words="english").fit_transform(docs)
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, -1)
    return {c: [chars[j] for j in np.argsort(-S[i])] for i, c in enumerate(chars)}


def build_5way(chars, sets, nb):
    rng = random.Random(0)
    out = []
    for aset in ORDER:
        for c in chars:
            for dk in ("random", "hard"):
                pool = nb[c] if dk == "hard" else rng.sample([x for x in chars if x != c], 49)
                for gold_in in (True, False):   # the original run also built gold-absent items; kept for the draws
                    cands = ([c] + pool[:4]) if gold_in else pool[:5]
                    rng.shuffle(cands)
                    if gold_in and aset != "name":
                        out.append({"anchor_set": aset, "target": c, "distractors": dk, "anchor": sets[aset][c],
                                    "candidates": cands, "gold": cands.index(c)})
    return out


def build_nway(chars, sets, nb):
    rng = random.Random(0)
    out = []
    for aset in ORDER[1:]:
        for c in chars:
            for k in (10, 20):
                for dk in ("random", "hard"):
                    pool = nb[c][:k - 1] if dk == "hard" else rng.sample([x for x in chars if x != c], k - 1)
                    cands = [c] + pool
                    rng.shuffle(cands)
                    out.append({"k": k, "anchor_set": aset, "target": c, "distractors": dk,
                                "anchor": sets[aset][c], "candidates": cands})
            cands = list(chars)
            rng.shuffle(cands)
            out.append({"k": 50, "anchor_set": aset, "target": c, "distractors": "all", "anchor": sets[aset][c],
                        "candidates": cands})
    return out


def main():
    chars, sets = hints()
    nb = neighbours(chars, sets)
    built = {"5way": build_5way(chars, sets, nb), "nway": build_nway(chars, sets, nb)}
    for kind, data in built.items():
        path = f"{EXP}/data/items_{kind}.json"
        if "--check" in sys.argv:
            same = json.load(open(path)) == data
            print(f"{path}: {'identical' if same else 'DIFFERENT'} ({len(data)} items)")
            if not same:
                sys.exit(1)
        else:
            json.dump(data, open(path, "w"), indent=0, ensure_ascii=False)
            print(f"wrote {path}: {len(data)} items")


if __name__ == "__main__":
    main()
