"""Extract last-position hidden states (all layers) + answer-letter logits on fast-decisions.

SemIf and JevK5 share one prompt (SemIf direct-options-v1, reproduced by jevk5.prompt.messages);
only the weights differ: SemIf = frozen Qwen3.5-4B, JevK5 = Qwen3.5-4B + merged LoRA.

Usage: CUDA_VISIBLE_DEVICES=3 python3 extract.py {semif|jevk5}
"""
import glob
import json
import os
import sys

import numpy as np
import torch
import transformers

HUB = os.path.expanduser("~/.cache/huggingface/hub")
MODELS = {
    "semif": f"{HUB}/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "jevk5": f"{HUB}/models--alibiserikbay--JevK5/snapshots/c4f7fdb3aeab5582336406e78d3bef11bf98833d",
}
DATA = f"{HUB}/datasets--fastino--fast-decisions/snapshots/35afb79a0f611a1db44380e855ac2a821b0a4da1"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features")

LETTERS = "ABCDEFGHIJKLMNOP"
SYSTEM = (
    "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)


def criterion(task: str, labels: list[str]) -> str:
    name = task.replace("_", " ")
    if sorted(labels) == ["no", "yes"]:
        return f"Decide the '{name}' flag for this text: does it apply (yes) or not (no)?"
    return f"Which '{name}' label best describes this text?"


def items():
    """One item per single-label head with 2-16 options."""
    out, skipped = [], {"multi_label": 0, "over16": 0}
    for path in sorted(glob.glob(f"{DATA}/*.jsonl")):
        domain = os.path.basename(path)[:-6]
        for r, line in enumerate(open(path)):
            row = json.loads(line)
            for head in row["output"]["classifications"]:
                if head.get("multi_label"):
                    skipped["multi_label"] += 1
                    continue
                if len(head["labels"]) > len(LETTERS):
                    skipped["over16"] += 1
                    continue
                out.append({
                    "domain": domain, "row": f"{domain}/{r}", "task": head["task"],
                    "text": row["input"], "labels": head["labels"],
                    "gold": head["labels"].index(head["true_label"][0]),
                })
    return out, skipped


def main(name: str):
    os.makedirs(OUT, exist_ok=True)
    data, skipped = items()
    print(f"{len(data)} items, skipped {skipped}", flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(MODELS[name])
    config = transformers.AutoConfig.from_pretrained(MODELS[name])
    cls = transformers.AutoModelForCausalLM
    if config.model_type in {"qwen3_5", "qwen3_5_text"}:
        cls, config = transformers.Qwen3_5ForCausalLM, config.get_text_config()
    model = cls.from_pretrained(MODELS[name], config=config, dtype=torch.bfloat16,
                                device_map={"": "cuda:0"}).eval()
    slots = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(s) == 1 for s in slots)
    slots = [s[0] for s in slots]

    H, L, ntok = [], [], []
    with torch.inference_mode():
        for i, it in enumerate(data):
            payload = {"evidence": it["text"], "criterion": criterion(it["task"], it["labels"]),
                       "options": [{"letter": LETTERS[k], "description": d}
                                   for k, d in enumerate(it["labels"])]}
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
            ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device="cuda:0")
            o = model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            # hidden_states: embeddings + one per layer, last position only
            H.append(torch.stack([h[0, -1] for h in o.hidden_states]).float().cpu().numpy().astype(np.float16))
            logit = o.logits[0, -1, slots].float().cpu().numpy()
            logit[len(it["labels"]):] = -np.inf
            L.append(logit)
            ntok.append(ids.shape[1])
            if i % 500 == 0:
                print(i, ids.shape[1], flush=True)
    np.savez_compressed(f"{OUT}/{name}.npz", hidden=np.stack(H), letter_logits=np.stack(L),
                        n_tokens=np.array(ntok))
    meta = [{k: v for k, v in it.items() if k != "text"} for it in data]
    json.dump({"items": meta, "skipped": skipped, "model": MODELS[name]}, open(f"{OUT}/meta.json", "w"))
    acc = np.mean(np.argmax(np.stack(L), 1) == np.array([it["gold"] for it in data]))
    print(f"{name}: baseline letter-logit accuracy {acc:.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
