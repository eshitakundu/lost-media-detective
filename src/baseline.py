from src.queries import keyword_query, words_from
from src.rank import label_by_rules
from src.schemas import Candidate, Clues, SearchProvider


def run_baseline(memory: str, search: SearchProvider) -> list[Candidate]:
    """One keyword search and no AI: the result the full system has to beat."""
    hits = search.search(keyword_query(memory))
    return label_by_rules(hits, Clues(keywords=words_from(memory)))
