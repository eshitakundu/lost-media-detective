import unicodedata

# Common words that say nothing about which title it is.
FILLER = frozenset(
    """
a about after again all also always an and another any are around as at be because been before
being but by can can't could did didn't do does doesn't doing don't down during each every few
for from get gets getting go goes going got had has have he her hers him his how i i'm i've if
in into is isn't it its just kept kind like lot many maybe me more most my myself no not of off
old on once one only or other our out over really remember same saw see seen she show showed
shown so some something somewhere stuff such than that the their them then there these they
thing things think this those through to too until up used very was wasn't watched we were what
when where which while who whole why will with would you your
""".split()  # noqa: SIM905 - a 150-item list literal would be unreadable
)


def split_words(text: str) -> list[str]:
    """Lowercase words in any script. "friend's" becomes "friend"; "don't" stays whole."""
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    # Marks (M) are kept because \w would break Hindi and similar scripts in mid-word.
    cleaned = "".join(c if c == "'" or unicodedata.category(c)[0] in "LMN" else " " for c in text)
    words = (word.strip("'").removesuffix("'s") for word in cleaned.split())
    return [word for word in words if word]


def words_from(memory: str) -> list[str]:
    words = dict.fromkeys(split_words(memory))
    return [word for word in words if len(word) > 2 and word not in FILLER]


def keyword_query(memory: str) -> str:
    """Wikipedia needs every plain term to match, so a vague memory has to be joined with OR."""
    return " OR ".join(words_from(memory))
