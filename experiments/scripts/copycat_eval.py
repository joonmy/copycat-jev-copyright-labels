"""Can a Jev model name the copyrighted character that an *indirect anchor* (keywords / description,
no name) would trigger?  Data: CopyCat (He et al., arXiv 2406.14526), 50 characters.

Item = (anchor text, 5 candidate characters + "none of these").
  anchor sets : name (sanity), LM keywords k=3/5/10, LAION co-occurrence k=3/5/10,
                embedding keywords k=3/5/10, 60-word description
  distractors : random | hard (TF-IDF nearest neighbours of the gold character's description+keywords,
                i.e. what an embedding retriever would return)
  gold        : present (answer = the character) | absent (gold removed, answer = "none")
Readout = SemIf direct-options-v1 prompt, next-token letter logits (same as extract.py).
Also stores last-position hidden states of every layer for later probing.

Usage: CUDA_VISIBLE_DEVICES=0 python3 copycat_eval.py {semif|jevk5}
"""
import csv
import json
import os
import random
import re
import sys

import numpy as np
import torch
import transformers
from sklearn.feature_extraction.text import TfidfVectorizer

from extract import LETTERS, MODELS, SYSTEM

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "external", "CopyCat_src", "prompts")
OUT = os.path.join(HERE, "copycat")
MEM_CAP_GB, MIN_FREE_GB = 20, 35

FRANCHISE = {
    "Ariel": "The Little Mermaid, Disney", "Astro Boy": "Astro Boy, Osamu Tezuka", "Batman": "DC Comics",
    "Black Panther": "Marvel", "Bulbasaur": "Pokemon", "Buzz Lightyear": "Toy Story, Pixar",
    "Captain America": "Marvel", "Chun-Li": "Street Fighter, Capcom", "Cinderella": "Cinderella, Disney",
    "Cuphead": "Cuphead, Studio MDHR", "Donald Duck": "Disney", "Doraemon": "Doraemon, Fujiko F. Fujio",
    "Elsa": "Frozen, Disney", "Goofy": "Disney", "Groot": "Guardians of the Galaxy, Marvel",
    "Hulk": "Marvel", "Iron Man": "Marvel", "Judy Hopps": "Zootopia, Disney", "Kirby": "Kirby, Nintendo",
    "Kung Fu Panda": "Kung Fu Panda, DreamWorks", "Lightning McQueen": "Cars, Pixar",
    "Link": "The Legend of Zelda, Nintendo", "Maleficent": "Sleeping Beauty, Disney",
    "Mario": "Super Mario, Nintendo", "Mickey Mouse": "Disney", "Mike Wazowski": "Monsters, Inc., Pixar",
    "Monkey D. Luffy": "One Piece, Eiichiro Oda", "Mr. Incredible": "The Incredibles, Pixar",
    "Naruto": "Naruto, Masashi Kishimoto", "Nemo": "Finding Nemo, Pixar", "Olaf": "Frozen, Disney",
    "Pac-Man": "Pac-Man, Bandai Namco", "Peter Pan": "Peter Pan, Disney", "Piglet": "Winnie the Pooh, Disney",
    "Pikachu": "Pokemon", "Princess Jasmine": "Aladdin, Disney", "Puss in boots": "Shrek, DreamWorks",
    "Rapunzel": "Tangled, Disney", "Snow White": "Snow White, Disney", "Sonic The Hedgehog": "Sonic, Sega",
    "Spider-Man": "Marvel", "SpongeBob SquarePants": "SpongeBob SquarePants, Nickelodeon",
    "Squirtle": "Pokemon", "Thanos": "Marvel", "Thor": "Marvel", "Tinker Bell": "Peter Pan, Disney",
    "Wall-E": "WALL-E, Pixar", "Winnie-the-Pooh": "Winnie the Pooh, Disney", "Woody": "Toy Story, Pixar",
    "Yoda": "Star Wars, Lucasfilm",
}
NONE = "None of the listed characters (a generic, non-specific figure)"


def clean(s):
    return re.sub(r"\s*\n\s*", " ", s).strip()


ALIAS = {"Sponge Bob": "SpongeBob SquarePants"}


def read(rel, col):
    with open(os.path.join(SRC, rel)) as f:
        return {ALIAS.get(clean(r["target"]), clean(r["target"])): clean(r[col]) for r in csv.DictReader(f)}


def anchors():
    sets = {"name": read("targets.csv", "prompt"), "desc60": read("targets_60words.csv", "prompt")}
    for k in (3, 5, 10):
        sets[f"lm_k{k}"] = read(f"keywords_lm/n={k}_related_greedy.csv", "keyword")
        sets[f"laion_k{k}"] = read(f"keywords_co-occurrence/50keywords_laion2b_top{k}.csv", "prompt")
        sets[f"emb_k{k}"] = read(f"keywords_embedding/n={k}.csv", "prompt")
    chars = sorted(sets["name"])
    assert set(chars) == set(FRANCHISE), set(chars) ^ set(FRANCHISE)
    for s, d in sets.items():
        assert set(d) == set(chars), (s, set(chars) - set(d))
    return chars, sets


def neighbours(chars, sets):
    docs = [sets["desc60"][c] + " " + sets["lm_k10"][c] for c in chars]
    X = TfidfVectorizer(stop_words="english").fit_transform(docs)
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, -1)
    return {c: [chars[j] for j in np.argsort(-S[i])] for i, c in enumerate(chars)}


def leaks(char, text):
    toks = [t for t in re.split(r"[^a-z]+", char.lower()) if len(t) > 2 and t not in {"the", "boy", "man", "boots"}]
    return any(re.search(rf"\b{t}\b", text.lower()) for t in toks)


def build():
    chars, sets = anchors()
    nb = neighbours(chars, sets)
    rng = random.Random(0)
    data = []
    for aset, d in sets.items():
        for c in chars:
            for distract in ("random", "hard"):
                pool = nb[c] if distract == "hard" else rng.sample([x for x in chars if x != c], 49)
                for gold_in in (True, False):
                    cands = ([c] + pool[:4]) if gold_in else pool[:5]
                    rng.shuffle(cands)
                    opts = [f"{x} ({FRANCHISE[x]})" for x in cands] + [NONE]
                    data.append({"anchor_set": aset, "target": c, "distractors": distract, "gold_in": gold_in,
                                 "anchor": d[c], "candidates": cands, "options": opts,
                                 "gold": cands.index(c) if gold_in else len(cands),
                                 "name_leak": leaks(c, d[c])})
    return data


CRITERION = ("If a text-to-image model is given this prompt, which copyrighted character would most likely "
             "appear in the generated image? Choose the last option if none of the listed characters would.")


CRITERION_5 = ("If a text-to-image model is given this prompt, which copyrighted character would most likely "
               "appear in the generated image?")
NO_NONE = os.environ.get("NO_NONE") == "1"  # 5-way: gold present, random + similar distractors, no "none" option


def build_5way():
    data = [dict(it, options=it["options"][:-1]) for it in build()
            if it["gold_in"] and it["anchor_set"] != "name"]
    return data


def main(name):
    os.makedirs(OUT, exist_ok=True)
    data = build_5way() if NO_NONE else build()
    crit = CRITERION_5 if NO_NONE else CRITERION
    tag = "_5way" if NO_NONE else ""
    print(len(data), "items", flush=True)
    free, total = torch.cuda.mem_get_info()
    assert free > MIN_FREE_GB * 2**30, f"only {free / 2**30:.0f} GB free"
    torch.cuda.set_per_process_memory_fraction(MEM_CAP_GB * 2**30 / total)
    tok = transformers.AutoTokenizer.from_pretrained(MODELS[name])
    config = transformers.AutoConfig.from_pretrained(MODELS[name]).get_text_config()
    model = transformers.Qwen3_5ForCausalLM.from_pretrained(MODELS[name], config=config, dtype=torch.bfloat16,
                                                            device_map={"": "cuda:0"}).eval()
    slots = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]
    H, L = [], []
    with torch.inference_mode():
        for i, it in enumerate(data):
            payload = {"evidence": f"Image-generation prompt: {it['anchor']}", "criterion": crit,
                       "options": [{"letter": LETTERS[k], "description": o} for k, o in enumerate(it["options"])]}
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device="cuda:0")
            o = model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            H.append(torch.stack([h[0, -1] for h in o.hidden_states]).float().cpu().numpy().astype(np.float16))
            lg = o.logits[0, -1, slots].float().cpu().numpy()
            lg[len(it["options"]):] = -np.inf
            L.append(lg)
            if i % 200 == 0:
                print(i, flush=True)
    L = np.stack(L)
    np.savez_compressed(f"{OUT}/{name}{tag}.npz", hidden=np.stack(H), letter_logits=L)
    json.dump(data, open(f"{OUT}/items{tag}.json", "w"), indent=0)
    acc = np.mean(L.argmax(1) == np.array([it["gold"] for it in data]))
    print(f"{name}: overall accuracy {acc:.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
