import re

from src.queries import split_words
from src.schemas import Candidate, Clues, SearchHit

YEAR = re.compile(r"(?<!\d)((?:1[89]|20)\d\d)(s?)\b")


def fuse(result_lists: list[list[SearchHit]]) -> list[SearchHit]:
    """Reciprocal rank fusion: pages found early and by several searches come first."""
    # Web search can return a Wikipedia page without its page_id, so match those by URL.
    ids = {hit.url: hit.page_id for hits in result_lists for hit in hits if hit.page_id}

    def key(hit: SearchHit) -> int | str:
        return hit.page_id or ids.get(hit.url, hit.url)

    found: dict[int | str, SearchHit] = {}
    scores: dict[int | str, float] = {}
    for hits in result_lists:
        for rank, page in enumerate(dict.fromkeys(map(key, hits)), start=1):
            scores[page] = scores.get(page, 0) + 1 / (60 + rank)
        for hit in hits:
            found.setdefault(key(hit), hit)
    return sorted(found.values(), key=lambda hit: -scores[key(hit)])


def label_by_rules(hits: list[SearchHit], clues: Clues) -> list[Candidate]:
    """Say which clues appear in each hit, without a model. Keeps the search order.

    Sorting by the number of matched words did worse than search order on the dev cases:
    the search engine favours rare words, while counting treats every word the same.
    """
    return [_label(hit, clues, 1 / rank) for rank, hit in enumerate(hits, start=1)]


def _label(hit: SearchHit, clues: Clues, score: float) -> Candidate:
    candidate = Candidate(**hit.model_dump(exclude={"query"}), score=score)
    text = f"{hit.title} {hit.snippet}"
    for keyword in dict.fromkeys(clues.keywords):
        (candidate.matched if _contains(text, keyword) else candidate.unknown).append(keyword)

    years = _years_in(text)
    if years and (clues.earliest_year or clues.latest_year):
        earliest, latest = clues.earliest_year or 0, clues.latest_year or 9999
        if not any(earliest <= year <= latest for year in years):
            candidate.conflicting.append(_year_conflict(years, clues))
    return candidate


def _contains(text: str, phrase: str) -> bool:
    """Whole words only, so "rat" does not match "narrative"."""
    words = " ".join(split_words(phrase))
    return bool(words) and f" {words} " in f" {' '.join(split_words(text))} "


def _years_in(text: str) -> set[int]:
    years = set()
    for year, decade in YEAR.findall(text):
        years.update(range(int(year), int(year) + (10 if decade else 1)))
    return years


def _year_conflict(years: set[int], clues: Clues) -> str:
    remembered = f"{clues.earliest_year or 'any'}-{clues.latest_year or 'any'}"
    return f"remembered {remembered}, but the years in the text are {min(years)}-{max(years)}"
