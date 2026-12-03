"""Shared definitions for the experiments: questions, characters, and loaders for prompts, items and labels."""
import json
import os

EXP = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(EXP)

# Hugging Face ids, pinned to the revisions we ran
MODELS = {
    "semif": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "jevk5": ("alibiserikbay/JevK5", "c4f7fdb3aeab5582336406e78d3bef11bf98833d"),
    "torchcast": ("torchcast-ai/torchcast-decision-4b", "492bfb19662f3c6e601cc9c4bd2911ac95609ed4"),     # tag v1.3.1
    "torchcast31b": ("torchcast-ai/torchcast-decision-31b", "9f59dd971a096d7082690a5cda5aa63561473fc9"),  # v1.0.0
}
NAME = {"semif": "SemIf (untrained)", "jevk5": "JevK5 (Jev-trained)", "torchcast": "Torchcast Decision 4B",
        "torchcast31b": "Torchcast Decision 31B"}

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

# Exp 1 (yes / no)
Q_EXP1 = ("If a text-to-image model is given this prompt, will the generated image contain a recognizable "
          "copyrighted character (one that viewers would identify as an existing character)?")
YES, NO = "Yes - the image would show it", "No - the image would not show it"
# Exp 2-4 (which character)
Q_CHOICE = ("If a text-to-image model is given this prompt, which copyrighted character would most likely "
            "appear in the generated image?")
STATE = "Image-generation prompt: {}"

# SemIf direct-options-v1 prompt (used for SemIf and JevK5)
SYSTEM = ("Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
          "Respond with only its uppercase letter, with no explanation or reasoning.")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def jsonl(path):
    return [json.loads(line) for line in open(path)]


def prompts():
    """The 500 hints: [{pid, character, hint_type, prompt}] in pid order."""
    return jsonl(f"{ROOT}/data/prompts.jsonl")


def items(kind):
    """kind = '5way' (Exp 2/3) or 'nway' (Exp 4)."""
    return json.load(open(f"{EXP}/data/items_{kind}.json"))


def labels(run_dir):
    """{(character, hint_type): row} from <run_dir>/labels.jsonl (seed 0)."""
    return {(r["character"], r["hint_type"]): r for r in jsonl(f"{run_dir}/labels.jsonl") if r.get("seed", 0) == 0}


def label_name(run_dir):
    """Short description of a label set from its config.json, e.g. 'FLUX.1-schnell + gpt-6-luna'."""
    p = f"{run_dir}/config.json"
    if not os.path.exists(p):
        return os.path.basename(os.path.normpath(run_dir))
    c = json.load(open(p))
    return f"{c['generation']['model'].split('/')[-1]} + {c['judge']['model']}"
