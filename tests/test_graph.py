import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.graph import MAX_ROUNDS, investigate
from src.schemas import SearchError, SearchHit

MEMORY = "creepy rabbit cartoon in a forest around 2012"
CLUES = {
    "keywords": ["rabbit", "forest", "creepy cartoon"],
    "earliest_year": 2010,
    "latest_year": 2014,
    "searches": ["animated rabbit forest"],
    "possible_titles": ["Rabbit Film"],
}
STRONG = {"verdicts": [{"number": 1, "fit": "strong", "matched": [1, 2]}]}
NOTHING = {"verdicts": [], "next_searches": ["horror rabbit short"], "question": "Was it 2D?"}


def model(*answers) -> FakeListChatModel:
    return FakeListChatModel(
        responses=[a if isinstance(a, str) else json.dumps(a) for a in answers]
    )


class FakeSearch:
    def __init__(self, titles=(), error=False):
        self.titles, self.error, self.queries = titles, error, []

    def search(self, query):
        self.queries.append(query)
        if self.error:
            raise SearchError("Wikipedia is down")
        return [
            SearchHit(title=t, url=f"https://x.com/{t}", query=query, source="fake")
            for t in self.titles
        ]


def test_strong_evidence_stops_after_one_round():
    result = investigate(MEMORY, model(CLUES, STRONG), FakeSearch(["Rabbit Film"]))
    assert (result.status, result.rounds) == ("possible match", 1)
    assert result.candidates[0].matched == ["rabbit", "forest"]
    assert "creepy cartoon" in result.candidates[0].unknown
    assert result.question is None


def test_always_stops_when_search_finds_nothing():
    search = FakeSearch()
    rounds = [{**NOTHING, "next_searches": [f"search {n}"]} for n in range(MAX_ROUNDS + 2)]
    result = investigate(MEMORY, model(CLUES, *rounds), search)
    assert (result.status, result.rounds) == ("not found yet", MAX_ROUNDS)
    assert result.question == "Was it 2D?"
    assert len(search.queries) == len(set(search.queries))


def test_stops_early_when_there_is_nothing_new_to_search():
    repeat = {"verdicts": [], "next_searches": ["RABBIT  film"]}
    assert investigate(MEMORY, model(CLUES, repeat), FakeSearch()).rounds == 1


def test_model_cannot_invent_a_result():
    invented = {"verdicts": [{"number": 9, "fit": "strong", "matched": [1, 2, 99]}]}
    result = investigate(MEMORY, model(CLUES, invented), FakeSearch(["Real Page"]))
    assert result.status == "not found yet"
    assert [c.url for c in result.candidates] == ["https://x.com/Real Page"]


def test_strong_label_without_matched_clues_is_not_a_match():
    bare = {"verdicts": [{"number": 1, "fit": "strong", "matched": []}]}
    assert investigate(MEMORY, model(CLUES, bare), FakeSearch(["A"])).status == "not found yet"


def test_conflicting_wins_over_matched():
    both = {"verdicts": [{"number": 1, "fit": "possible", "matched": [1], "conflicting": [1]}]}
    candidate = investigate(MEMORY, model(CLUES, both), FakeSearch(["A"])).candidates[0]
    assert (candidate.matched, candidate.conflicting) == ([], ["rabbit"])


def test_broken_model_falls_back_to_rules_and_never_claims_a_match():
    result = investigate(MEMORY, model("junk"), FakeSearch(["Creepy rabbit cartoon forest 2012"]))
    assert (result.clues_from, result.judged_by) == ("rules", "rules")
    assert result.status == "not found yet"
    assert result.candidates and len(result.errors) == 2


def test_failure_in_round_two_keeps_round_one():
    first = {
        "verdicts": [{"number": 1, "fit": "possible", "matched": [1]}],
        "next_searches": ["another search"],
    }
    result = investigate(MEMORY, model(CLUES, first, "junk", "junk"), FakeSearch(["A"]))
    assert (result.rounds, result.judged_by) == (2, "model")
    assert result.candidates[0].matched == ["rabbit"]
    assert result.errors == ["Weighing evidence failed: OutputParserException"]


def test_junk_answer_is_retried():
    result = investigate(MEMORY, model("junk", CLUES, STRONG), FakeSearch(["Rabbit Film"]))
    assert (result.clues_from, result.status) == ("model", "possible match")


def test_failed_search_is_reported_not_hidden():
    result = investigate(MEMORY, model(CLUES, {"verdicts": []}), FakeSearch(error=True))
    assert result.status == "not found yet"
    assert "Wikipedia is down" in result.errors


def test_backwards_years_are_swapped():
    clues = {**CLUES, "earliest_year": 2014, "latest_year": 2010}
    result = investigate(MEMORY, model(clues, STRONG), FakeSearch(["A"]))
    assert (result.clues.earliest_year, result.clues.latest_year) == (2010, 2014)


@pytest.mark.parametrize("memory", ["   ", "x" * 4001])
def test_unusable_memory_is_rejected(memory):
    with pytest.raises(ValueError):
        investigate(memory, model(CLUES), FakeSearch())
