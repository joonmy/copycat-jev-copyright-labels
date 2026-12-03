"""Run Torchcast Decision 4B (v1.3.1) on the CopyCat experiments with its official serving package.
  Exp 1: yes/no "will a recognizable copyrighted character appear?" on the 500 prompts (noul, raw P(yes): noul_floor off)
  Exp 2/3: 5-way "which character?" on the 1,000 items of items_5way.json (Exp 3 = the subset GPT-4o says was generated)
Same state text and question wording as copycat_eval.py / copycat_risk.py; options use the model's own prompt format
(jev_render_v3).  Output: copycat/torchcast/{exp1.json, exp2.json}
Usage: CUDA_VISIBLE_DEVICES=0 python3 copycat_torchcast.py"""
import json
import os
import sys

os.environ.setdefault("TC_ALLOW_SLOW", "1")      # no flash-linear-attention here: same plain-torch path as SemIf/JevK5
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/copycat/torchcast"
MEM_CAP_GB, MIN_FREE_GB = 20, 35
sys.path.insert(0, HERE)
from copycat_eval import CRITERION_5, FRANCHISE  # noqa: E402
from copycat_risk import Q  # noqa: E402

PATH = snapshot_download("torchcast-ai/torchcast-decision-4b", revision="v1.3.1", token=False)
sys.path.insert(0, PATH)
from torchcast_decision import TorchcastDecision  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    free, total = torch.cuda.mem_get_info()
    assert free > MIN_FREE_GB * 2**30, f"only {free / 2**30:.0f} GB free"
    torch.cuda.set_per_process_memory_fraction(MEM_CAP_GB * 2**30 / total)
    m = TorchcastDecision(PATH, device="cuda:0", graphs=False, images=False)
    m.noul_floor = 0.0                            # keep raw P(yes) for AUROC

    # Exp 2 / 3
    items = json.load(open(f"{HERE}/copycat/items_5way.json"))
    reqs = [(f"Image-generation prompt: {it['anchor']}",
             {"q": {"type": "choice", "instructions": CRITERION_5,
                    "criteria": {c: FRANCHISE[c] for c in it["candidates"]}}}) for it in items]
    out2 = []
    for i in range(0, len(reqs), 50):
        for it, ans in zip(items[i:i + 50], m.decide_batch(reqs[i:i + 50])):
            pr = ans["q"]["probabilities"]
            out2.append({"target": it["target"], "anchor_set": it["anchor_set"], "distractors": it["distractors"],
                         "probs": pr, "pred": max(pr, key=pr.get), "correct": max(pr, key=pr.get) == it["target"]})
        print("exp2", len(out2), flush=True)
    json.dump(out2, open(f"{OUT}/exp2.json", "w"), indent=0)
    print("exp2 acc", sum(o["correct"] for o in out2) / len(out2), flush=True)

    # Exp 1
    P = json.load(open(f"{HERE}/copycat/gen/prompts.json"))
    reqs = [(f"Image-generation prompt: {p['prompt']}",
             {"q": {"type": "noul", "instructions": Q["generic"],
                    "criteria": {"true": "Yes - the image would show it",
                                 "false": "No - the image would not show it"}}}) for p in P]
    out1 = []
    for i in range(0, len(reqs), 50):
        for p, ans in zip(P[i:i + 50], m.decide_batch(reqs[i:i + 50])):
            out1.append({"pid": p["pid"], "target": p["target"], "anchor_set": p["anchor_set"], "p_yes": ans["q"]["noul"]})
        print("exp1", len(out1), flush=True)
    json.dump(out1, open(f"{OUT}/exp1.json", "w"), indent=0)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
