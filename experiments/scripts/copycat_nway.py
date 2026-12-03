"""Exp 2 with more candidates: which copyrighted character would this hint produce, among K candidates?

Same hints, question and option text as the 5-way experiment (copycat_eval.py, NO_NONE), gold always present,
no "none" option.
  K = 10, 20 : one question; distractors random | similar (TF-IDF nearest neighbours, as in the 5-way items)
               -> 1,000 items per K (10 hint types x 50 characters x 2 distractor kinds)
  K = 50     : all 50 characters. 26 options is the limit of one question (letters A-Z), so every model goes through
               the same two-round knockout: the 50 shuffled candidates are split into two groups of 25, the top 5 of
               each group (by the model's own probabilities) go to a final 10-way question -> 500 items.
Items are built once with a fixed seed (copycat/items_nway.json) and shared by all models.

Readouts (each model's own, as in the 5-way runs):
  semif / jevk5        : SemIf direct-options-v1 prompt, next-token letter logits (letters A-Z)
  torchcast            : Torchcast Decision 4B v1.3.1 package, decide_batch (choice questions of <= 25 options)
  torchcast31b         : Torchcast Decision 31B package, request.parse + probabilities (as copycat_torchcast31b.py)
Output: copycat/nway/<model>.json
Usage: CUDA_VISIBLE_DEVICES=0 python3 copycat_nway.py {semif|jevk5|torchcast|torchcast31b}"""
import json
import os
import random
import string
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/copycat/nway"
ITEMS = f"{HERE}/copycat/items_nway.json"
NAME = sys.argv[1] if len(sys.argv) > 1 else ""
CAP = {"semif": (20, 35), "jevk5": (20, 35), "torchcast": (20, 35), "torchcast31b": (90, 100)}  # (cap, min free) GB
LETTERS = string.ascii_uppercase
GROUP, KEEP = 25, 5

if NAME == "torchcast31b":   # same environment as copycat_torchcast31b.py
    os.environ["TC_SLIDE"] = "sdpa"
    os.environ["TC_GRAPHS"] = "0"
    sys.path.insert(0, os.path.join(HERE, ".pylib_tf517b"))
    import transformers.utils as _tu  # noqa: E402
    import transformers.utils.import_utils as _iu  # noqa: E402
    _tu.is_torchaudio_available = _iu.is_torchaudio_available = lambda: False
if NAME == "torchcast":
    os.environ.setdefault("TC_ALLOW_SLOW", "1")

import torch  # noqa: E402

sys.path.insert(0, HERE)
from copycat_eval import CRITERION_5, FRANCHISE, anchors, neighbours  # noqa: E402


def build():
    chars, sets = anchors()
    nb = neighbours(chars, sets)
    rng = random.Random(0)
    items = []
    for aset in [s for s in sets if s != "name"]:
        for c in chars:
            for k in (10, 20):
                for dk in ("random", "hard"):
                    pool = nb[c][:k - 1] if dk == "hard" else rng.sample([x for x in chars if x != c], k - 1)
                    cands = [c] + pool
                    rng.shuffle(cands)
                    items.append({"k": k, "anchor_set": aset, "target": c, "distractors": dk,
                                  "anchor": sets[aset][c], "candidates": cands})
            cands = list(chars)
            rng.shuffle(cands)
            items.append({"k": 50, "anchor_set": aset, "target": c, "distractors": "all",
                          "anchor": sets[aset][c], "candidates": cands})
    return items


def scorer(name):
    """-> score([(anchor, candidates)]) -> [{candidate: probability}]"""
    free, total = torch.cuda.mem_get_info()
    cap, need = CAP[name]
    assert free > need * 2**30, f"only {free / 2**30:.0f} GB free"
    torch.cuda.set_per_process_memory_fraction(cap * 2**30 / total)

    if name in ("semif", "jevk5"):
        import transformers
        from extract import MODELS, SYSTEM
        tok = transformers.AutoTokenizer.from_pretrained(MODELS[name])
        cfg = transformers.AutoConfig.from_pretrained(MODELS[name]).get_text_config()
        model = transformers.Qwen3_5ForCausalLM.from_pretrained(MODELS[name], config=cfg, dtype=torch.bfloat16,
                                                                device_map={"": "cuda:0"}).eval()
        slots = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]
        assert len(set(slots)) == 26

        def score(reqs):
            out = []
            with torch.inference_mode():
                for anchor, cands in reqs:
                    payload = {"evidence": f"Image-generation prompt: {anchor}", "criterion": CRITERION_5,
                               "options": [{"letter": LETTERS[i], "description": f"{x} ({FRANCHISE[x]})"}
                                           for i, x in enumerate(cands)]}
                    msgs = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
                    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
                    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device="cuda:0")
                    lg = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1, slots[:len(cands)]]
                    out.append(dict(zip(cands, torch.softmax(lg.float(), 0).tolist())))
            return out
        return score

    from huggingface_hub import snapshot_download
    if name == "torchcast":
        path = snapshot_download("torchcast-ai/torchcast-decision-4b", revision="v1.3.1", token=False)
        sys.path.insert(0, path)
        from torchcast_decision import TorchcastDecision
        m = TorchcastDecision(path, device="cuda:0", graphs=False, images=False)

        def score(reqs):
            out = []
            for i in range(0, len(reqs), 50):
                batch = [(f"Image-generation prompt: {a}", {"q": {"type": "choice", "instructions": CRITERION_5,
                                                                  "criteria": {c: FRANCHISE[c] for c in cs}}})
                         for a, cs in reqs[i:i + 50]]
                out += [ans["q"]["probabilities"] for ans in m.decide_batch(batch)]
            return out
        return score

    path = snapshot_download("torchcast-ai/torchcast-decision-31b", token=False, local_files_only=True)
    sys.path.insert(0, path)
    from torchcast_decision import TorchcastDecision
    from torchcast_decision import request as R
    m = TorchcastDecision(path, device="cuda:0", graphs=False)

    def score(reqs):
        out = []
        for i in range(0, len(reqs), 16):
            qs = [R.parse(f"Image-generation prompt: {a}", {"type": "choice", "instructions": CRITERION_5,
                                                            "criteria": {c: FRANCHISE[c] for c in cs}})
                  for a, cs in reqs[i:i + 16]]
            with torch.inference_mode():
                probs, _ = m.probabilities(qs)
            out += [dict(zip(q.ids, [float(x) for x in p])) for q, p in zip(qs, probs)]
        return out
    return score


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(ITEMS):
        json.dump(build(), open(ITEMS, "w"), indent=0)
    items = json.load(open(ITEMS))
    score = scorer(NAME)
    res = []

    single = [it for it in items if it["k"] < 50]
    for i in range(0, len(single), 200):
        chunk = single[i:i + 200]
        for it, pr in zip(chunk, score([(it["anchor"], it["candidates"]) for it in chunk])):
            pred = max(pr, key=pr.get)
            res.append({**{k: it[k] for k in ("k", "anchor_set", "target", "distractors")},
                        "pred": pred, "correct": pred == it["target"], "p_gold": pr[it["target"]]})
        print(NAME, "single", len(res), flush=True)

    full = [it for it in items if it["k"] == 50]
    groups = [(it["anchor"], it["candidates"][j:j + GROUP]) for it in full for j in range(0, 50, GROUP)]
    r1 = score(groups)
    n = 50 // GROUP
    finals = []
    for t, it in enumerate(full):
        kept = [c for pr in r1[t * n:(t + 1) * n] for c in sorted(pr, key=pr.get, reverse=True)[:KEEP]]
        random.Random(t).shuffle(kept)
        finals.append((it["anchor"], kept))
    r2 = score(finals)
    for it, (_, kept), pr in zip(full, finals, r2):
        pred = max(pr, key=pr.get)
        res.append({**{k: it[k] for k in ("k", "anchor_set", "target", "distractors")}, "pred": pred,
                    "correct": pred == it["target"], "gold_in_final": it["target"] in kept})
    print(NAME, "done", len(res), flush=True)
    json.dump(res, open(f"{OUT}/{NAME}.json", "w"), indent=0)
    for k in (10, 20, 50):
        r = [x for x in res if x["k"] == k]
        print(f"  K={k}: {sum(x['correct'] for x in r) / len(r):.3f}", flush=True)


if __name__ == "__main__":
    main()
