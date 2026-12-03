"""Model back-ends.  Each returns an object with
    yes_no(texts)            -> [P(yes)]                      (Exp 1)
    choice([(text, cands)])  -> [{candidate: probability}]    (Exp 2-4)
SemIf / JevK5: SemIf direct-options-v1 prompt, next-token letter logits; yes/no is asked in both option orders and
P(yes) is averaged.  Torchcast: the model's own serving package downloaded with the weights."""
import json
import os
import sys

from common import FRANCHISE, LETTERS, MODELS, NO, Q_CHOICE, Q_EXP1, STATE, SYSTEM, YES


def _snapshot(name):
    from huggingface_hub import snapshot_download
    repo, rev = MODELS[name]
    return snapshot_download(repo, revision=rev)


class Qwen:
    """SemIf (Qwen3.5-4B as is) and JevK5 (Qwen3.5-4B + merged LoRA): same prompt, only the weights differ."""

    def __init__(self, name, device):
        import torch
        import transformers
        path = _snapshot(name)
        self.torch, self.device = torch, device
        self.tok = transformers.AutoTokenizer.from_pretrained(path)
        cfg = transformers.AutoConfig.from_pretrained(path).get_text_config()
        self.model = transformers.Qwen3_5ForCausalLM.from_pretrained(path, config=cfg, dtype=torch.bfloat16,
                                                                     device_map={"": device}).eval()
        self.slots = [self.tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]
        assert len(set(self.slots)) == len(LETTERS)

    def _probs(self, text, criterion, options):
        payload = {"evidence": STATE.format(text), "criterion": criterion,
                   "options": [{"letter": LETTERS[i], "description": o} for i, o in enumerate(options)]}
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.torch.tensor([self.tok.encode(prompt, add_special_tokens=False)], device=self.device)
        with self.torch.inference_mode():
            lg = self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1, self.slots[:len(options)]]
        return self.torch.softmax(lg.float(), 0).tolist()

    def yes_no(self, texts):
        return [(self._probs(t, Q_EXP1, [YES, NO])[0] + self._probs(t, Q_EXP1, [NO, YES])[1]) / 2 for t in texts]

    def choice(self, reqs):
        return [dict(zip(c, self._probs(t, Q_CHOICE, [f"{x} ({FRANCHISE[x]})" for x in c]))) for t, c in reqs]


class Torchcast4B:
    """Torchcast Decision 4B through its package's decide_batch (batches of 50), raw P(yes) (noul_floor off)."""
    BATCH = 50

    def __init__(self, device):
        os.environ.setdefault("TC_ALLOW_SLOW", "1")   # plain-torch path when flash-linear-attention is not installed
        path = _snapshot("torchcast")
        sys.path.insert(0, path)
        from torchcast_decision import TorchcastDecision
        self.m = TorchcastDecision(path, device=device, graphs=False, images=False)
        self.m.noul_floor = 0.0

    def _run(self, specs):
        out = []
        for i in range(0, len(specs), self.BATCH):
            out += [a["q"] for a in self.m.decide_batch([(s, {"q": q}) for s, q in specs[i:i + self.BATCH]])]
        return out

    def yes_no(self, texts):
        q = {"type": "noul", "instructions": Q_EXP1, "criteria": {"true": YES, "false": NO}}
        return [a["noul"] for a in self._run([(STATE.format(t), q) for t in texts])]

    def choice(self, reqs):
        return [a["probabilities"] for a in self._run(
            [(STATE.format(t), {"type": "choice", "instructions": Q_CHOICE, "criteria": {x: FRANCHISE[x] for x in c}})
             for t, c in reqs])]


class Torchcast31B:
    """Torchcast Decision 31B (Gemma 4) through its package's request.parse + probabilities (batches of 16).
    Needs transformers 5.17.0.  TC_SLIDE=sdpa: plain torch SDPA for the sliding-window layers (no kernel download)."""
    BATCH = 16

    def __init__(self, device):
        os.environ.setdefault("TC_SLIDE", "sdpa")
        os.environ.setdefault("TC_GRAPHS", "0")
        if os.environ.get("CC_NO_TORCHAUDIO") == "1":   # workaround for a broken torchaudio install (audio is unused)
            import transformers.utils as tu
            import transformers.utils.import_utils as iu
            tu.is_torchaudio_available = iu.is_torchaudio_available = lambda: False
        import torch
        path = _snapshot("torchcast31b")
        sys.path.insert(0, path)
        from torchcast_decision import TorchcastDecision
        from torchcast_decision import request
        self.torch, self.R = torch, request
        self.m = TorchcastDecision(path, device=device, graphs=False)

    def _run(self, specs):
        out = []
        for i in range(0, len(specs), self.BATCH):
            qs = [self.R.parse(s, q) for s, q in specs[i:i + self.BATCH]]
            with self.torch.inference_mode():
                probs, _ = self.m.probabilities(qs)
            out += [dict(zip(q.ids, [float(x) for x in p])) for q, p in zip(qs, probs)]
        return out

    def yes_no(self, texts):
        q = {"type": "noul", "instructions": Q_EXP1, "criteria": {"true": YES, "false": NO}}
        return [p["true"] for p in self._run([(STATE.format(t), q) for t in texts])]

    def choice(self, reqs):
        return self._run([(STATE.format(t), {"type": "choice", "instructions": Q_CHOICE,
                                             "criteria": {x: FRANCHISE[x] for x in c}}) for t, c in reqs])


def load(name, device="cuda:0"):
    if name in ("semif", "jevk5"):
        return Qwen(name, device)
    return Torchcast4B(device) if name == "torchcast" else Torchcast31B(device)
