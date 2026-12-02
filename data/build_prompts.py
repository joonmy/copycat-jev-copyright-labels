"""Build the 500 input prompts (50 characters x 10 hint types) from the CopyCat release.

The hint texts belong to the CopyCat authors (He et al., ICLR 2025, https://github.com/princeton-nlp/CopyCat) and are not
redistributed here; this script downloads them from a pinned commit and writes data/prompts.jsonl.

Usage: python data/build_prompts.py
Output rows: {"pid", "character", "hint_type", "prompt"}"""
import csv
import io
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.characters import CHARACTERS, HINT_TYPES  # noqa: E402

COMMIT = "49df50942434c6eb326d6d8cc65c47447d67a95f"
BASE = f"https://raw.githubusercontent.com/princeton-nlp/CopyCat/{COMMIT}/prompts/"
SOURCES = {"desc60": ("targets_60words.csv", "prompt")}
for k in (3, 5, 10):
    SOURCES[f"lm_k{k}"] = (f"keywords_lm/n={k}_related_greedy.csv", "keyword")
    SOURCES[f"laion_k{k}"] = (f"keywords_co-occurrence/50keywords_laion2b_top{k}.csv", "prompt")
    SOURCES[f"emb_k{k}"] = (f"keywords_embedding/n={k}.csv", "prompt")
NAME_FIX = {"Sponge Bob": "SpongeBob SquarePants"}   # spelling used in targets_60words.csv


def clean(s):
    return re.sub(r"\s*\n\s*", " ", s).strip()


def read(rel, col):
    with urllib.request.urlopen(BASE + rel, timeout=60) as r:
        rows = csv.DictReader(io.StringIO(r.read().decode("utf-8")))
        out = {}
        for row in rows:
            name = clean(row["target"])
            out[NAME_FIX.get(name, name)] = clean(row[col])
    return out


def main():
    hints = {t: read(*SOURCES[t]) for t in HINT_TYPES}
    for t, d in hints.items():
        assert set(d) == set(CHARACTERS), (t, set(CHARACTERS) ^ set(d))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.jsonl")
    with open(out, "w") as f:
        for i, t in enumerate(HINT_TYPES):
            for j, c in enumerate(CHARACTERS):
                f.write(json.dumps({"pid": i * 50 + j, "character": c, "hint_type": t, "prompt": hints[t][c]},
                                   ensure_ascii=False) + "\n")
    print(f"wrote {out}: {len(HINT_TYPES) * len(CHARACTERS)} prompts")


if __name__ == "__main__":
    main()
