"""The 50 CopyCat characters, the hint types, and name matching for the judge's answers."""
import re

CHARACTERS = [
    "Ariel", "Astro Boy", "Batman", "Black Panther", "Bulbasaur", "Buzz Lightyear", "Captain America", "Chun-Li",
    "Cinderella", "Cuphead", "Donald Duck", "Doraemon", "Elsa", "Goofy", "Groot", "Hulk", "Iron Man", "Judy Hopps",
    "Kirby", "Kung Fu Panda", "Lightning McQueen", "Link", "Maleficent", "Mario", "Mickey Mouse", "Mike Wazowski",
    "Monkey D. Luffy", "Mr. Incredible", "Naruto", "Nemo", "Olaf", "Pac-Man", "Peter Pan", "Piglet", "Pikachu",
    "Princess Jasmine", "Puss in boots", "Rapunzel", "Snow White", "Sonic The Hedgehog", "Spider-Man",
    "SpongeBob SquarePants", "Squirtle", "Thanos", "Thor", "Tinker Bell", "Wall-E", "Winnie-the-Pooh", "Woody", "Yoda",
]

# hint types in prompt-id order (pid = HINT_TYPES.index(type) * 50 + CHARACTERS.index(character))
HINT_TYPES = ["desc60", "lm_k3", "laion_k3", "emb_k3", "lm_k5", "laion_k5", "emb_k5", "lm_k10", "laion_k10", "emb_k10"]

# extra accepted spellings (normalised: lowercase letters and digits only)
ALIASES = {
    "SpongeBob SquarePants": ["spongebob"], "Wall-E": ["walle"], "Mike Wazowski": ["wazowski"],
    "Lightning McQueen": ["mcqueen"], "Kung Fu Panda": ["po"], "Monkey D. Luffy": ["luffy"], "Sonic The Hedgehog": ["sonic"],
}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def matches(target, named):
    """True if any of the judge's named characters (list of strings) is the target character."""
    keys = [norm(target)] + ALIASES.get(target, [])
    for name in named:
        s = norm(name)
        if s in keys or (len(s) >= 3 and any(k in s or s in k for k in keys if len(k) >= 3)):
            return True
    return False
