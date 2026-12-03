"""Check a re-run against the included predictions: how many answers agree and how far the probabilities moved.
Usage: python experiments/compare_predictions.py <your predictions dir> [--reference experiments/predictions]"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXP, MODELS, jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mine")
    ap.add_argument("--reference", default=f"{EXP}/predictions")
    a = ap.parse_args()
    for m in MODELS:
        if not os.path.isdir(f"{a.mine}/{m}"):
            continue
        print(f"== {m}")
        for f, key in (("exp1.jsonl", "pid"), ("exp2.jsonl", "i"), ("nway.jsonl", "i")):
            if not os.path.exists(f"{a.mine}/{m}/{f}"):
                continue
            ref = {r[key]: r for r in jsonl(f"{a.reference}/{m}/{f}")}
            mine = {r[key]: r for r in jsonl(f"{a.mine}/{m}/{f}")}
            ks = [k for k in mine if k in ref]
            if f == "exp1.jsonl":
                d = np.abs([mine[k]["p_yes"] - ref[k]["p_yes"] for k in ks])
                flip = sum((mine[k]["p_yes"] >= .5) != (ref[k]["p_yes"] >= .5) for k in ks)
                print(f"  Exp 1  : {len(ks)} hints, |P(yes) diff| max {d.max():.2e} mean {d.mean():.2e}, "
                      f"yes/no flips {flip}")
            else:
                same = sum(mine[k]["pred"] == ref[k]["pred"] for k in ks)
                print(f"  {'Exp 2' if f == 'exp2.jsonl' else 'Exp 4'}  : {len(ks)} items, same answer {same} "
                      f"({same / len(ks):.2%})")


if __name__ == "__main__":
    main()
