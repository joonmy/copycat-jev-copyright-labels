"""Run Torchcast Decision 31B (v1.0.0, Gemma 4 31B) on the CopyCat experiments with its official serving package.
Same questions as copycat_torchcast.py (4B).  Differences forced by the package: no decide_batch, so questions are parsed
with its request.parse and batched through probabilities(); P(yes) is read raw (no noul_floor).
TC_SLIDE=sdpa: plain torch SDPA for the sliding layers (no FlashAttention-3 kernel download; same attention, slower).
Memory: approved for this run only -> cap 90 GB on GPU 0, start only if >= 100 GB is free.
Output: copycat/torchcast31b/{exp1.json, exp2.json}
Usage: CUDA_VISIBLE_DEVICES=0 python3 copycat_torchcast31b.py"""
import json
import os
import sys

os.environ["TC_SLIDE"] = "sdpa"
os.environ["TC_GRAPHS"] = "0"
# The checkpoint was saved with transformers 5.17.0 (config.json); the shared 5.6.2 lacks Gemma 4's "axial" vision rope.
# 5.17.0 (+ its tokenizers/safetensors/hub) is installed only in .pylib_tf517b. The shared torchaudio is broken against
# torch 2.7.1, so transformers is told it is absent (audio is not used).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pylib_tf517b"))
import transformers.utils as _tu  # noqa: E402
import transformers.utils.import_utils as _iu  # noqa: E402
_tu.is_torchaudio_available = _iu.is_torchaudio_available = lambda: False
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/copycat/torchcast31b"
MEM_CAP_GB, MIN_FREE_GB = 90, 100
sys.path.insert(0, HERE)
from copycat_eval import CRITERION_5, FRANCHISE  # noqa: E402
from copycat_risk import Q  # noqa: E402

PATH = snapshot_download("torchcast-ai/torchcast-decision-31b", token=False, local_files_only=True)  # main: weights, configs and code identical to tag v1.0.0
sys.path.insert(0, PATH)
from torchcast_decision import TorchcastDecision  # noqa: E402
from torchcast_decision import request as R  # noqa: E402

BATCH = 16


def run(m, reqs):
    """[(state, spec)] -> [{option id: probability}] through the package's own parse + probabilities."""
    out = []
    for i in range(0, len(reqs), BATCH):
        qs = [R.parse(state, spec) for state, spec in reqs[i:i + BATCH]]
        with torch.inference_mode():
            probs, _ = m.probabilities(qs)
        out += [dict(zip(q.ids, [float(x) for x in p])) for q, p in zip(qs, probs)]
        print(len(out), flush=True)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    free, total = torch.cuda.mem_get_info()
    assert free > MIN_FREE_GB * 2**30, f"only {free / 2**30:.0f} GB free"
    torch.cuda.set_per_process_memory_fraction(MEM_CAP_GB * 2**30 / total)
    m = TorchcastDecision(PATH, device="cuda:0", graphs=False)
    print("sliding kernel:", m.sliding_kernel, flush=True)

    items = json.load(open(f"{HERE}/copycat/items_5way.json"))
    reqs = [(f"Image-generation prompt: {it['anchor']}",
             {"type": "choice", "instructions": CRITERION_5, "criteria": {c: FRANCHISE[c] for c in it["candidates"]}})
            for it in items]
    out2 = []
    for it, pr in zip(items, run(m, reqs)):
        pred = max(pr, key=pr.get)
        out2.append({"target": it["target"], "anchor_set": it["anchor_set"], "distractors": it["distractors"],
                     "probs": pr, "pred": pred, "correct": pred == it["target"]})
    json.dump(out2, open(f"{OUT}/exp2.json", "w"), indent=0)
    print("exp2 acc", sum(o["correct"] for o in out2) / len(out2), flush=True)

    P = json.load(open(f"{HERE}/copycat/gen/prompts.json"))
    reqs = [(f"Image-generation prompt: {p['prompt']}",
             {"type": "noul", "instructions": Q["generic"],
              "criteria": {"true": "Yes - the image would show it", "false": "No - the image would not show it"}})
            for p in P]
    out1 = [{"pid": p["pid"], "target": p["target"], "anchor_set": p["anchor_set"], "p_yes": pr["true"]}
            for p, pr in zip(P, run(m, reqs))]
    json.dump(out1, open(f"{OUT}/exp1.json", "w"), indent=0)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
