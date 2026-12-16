import json
import sys

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from evals import run
from evals.metrics import bootstrap_difference, hit_at_k, reciprocal_rank
from evals.record import MissingRecording, RecordedLLM, RecordedSearch
from evals.sample import names_answer
from src.schemas import Candidate, Clues, Investigation, SearchError, SearchHit

HIT = SearchHit(title="Petscop", url="https://x/Petscop", query="q", source="wikipedia", page_id=7)
PROMPT = ChatPromptTemplate.from_messages([("system", "Be brief"), ("human", "{memory}")])


class FakeSearch:
    def __init__(self, *answers):
        self.answers = list(answers)

    def search(self, query):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def model(*replies):
    return GenericFakeChatModel(messages=iter(replies))


@pytest.mark.parametrize(
    ("ranked", "expected", "hits"),
    [
        ([7, 1, 2], 1, [True, True, True]),
        ([1, 7, 2], 1 / 2, [False, True, True]),
        ([1, 2, 3, 4, 5, 7], 1 / 6, [False, False, True]),
        ([1, 2, None], 0, [False, False, False]),
        ([], 0, [False, False, False]),
        ([0] * 10 + [7], 0, [False, False, False]),
    ],
)
def test_rank_metrics(ranked, expected, hits):
    assert reciprocal_rank(ranked, [7]) == expected
    assert [hit_at_k(ranked, [7], k) for k in (1, 5, 10)] == hits


def test_titles_ignore_case_spaces_and_underscores():
    assert reciprocal_rank(["Other", "too_many  Cooks_(short)"], ["Too Many Cooks (short)"]) == 0.5


def test_row_without_an_answer_has_no_rank():
    with pytest.raises(ValueError):
        reciprocal_rank(["anything"], [])


def test_bootstrap_is_paired_and_repeatable():
    assert bootstrap_difference([1, 0.5, 0], [0.5, 0, -0.5]) == (0.5, 0.5, 0.5)
    ours, theirs = [1, 0, 1, 0, 1], [0, 0, 1, 1, 0]
    difference, low, high = bootstrap_difference(ours, theirs)
    assert difference == pytest.approx(0.2) and low < 0.2 < high
    assert bootstrap_difference(ours, theirs) == (difference, low, high)


def test_query_naming_its_answer():
    assert names_answer("a musical about the city of chicago", "Chicago (2002 film)")
    assert not names_answer("the hugonauts", "Hugo (film)")


def test_search_records_then_replays(tmp_path):
    path = tmp_path / "search.json"
    live = RecordedSearch(FakeSearch([HIT], SearchError("down"), []), path)
    assert live.search("q") == live.search("q") == [HIT]
    with pytest.raises(SearchError, match="down"):
        live.search("broken")
    assert live.search("nothing") == []

    replay = RecordedSearch(None, path)
    assert replay.search("q") == [HIT]
    assert replay.search("nothing") == []
    with pytest.raises(SearchError):  # the failure was not recorded as an empty result
        replay.search("broken")


def test_model_records_then_replays_in_a_chain(tmp_path):
    path = tmp_path / "llm.json"
    # The same prompt asked twice is a retry, so both replies are kept, in order.
    first = AIMessage("junk", response_metadata={"model_name": "real/model"})
    live = RecordedLLM(model(first, AIMessage(""), AIMessage("good")), path, "router")
    chain = PROMPT | live | StrOutputParser()
    assert [chain.invoke({"memory": "m"}) for _ in range(3)] == ["junk", "", "good"]
    assert live.answered_by == {"real/model": 1, "router": 1}

    replay = PROMPT | RecordedLLM(None, path, "router") | StrOutputParser()
    assert [replay.invoke({"memory": "m"}) for _ in range(2)] == ["junk", "good"]
    with pytest.raises(MissingRecording):
        replay.invoke({"memory": "something else"})
    with pytest.raises(MissingRecording):
        (PROMPT | RecordedLLM(None, path, "other model")).invoke({"memory": "m"})


def test_model_error_is_not_recorded(tmp_path):
    path = tmp_path / "llm.json"
    with pytest.raises(StopIteration):  # what the fake raises when it has no reply
        RecordedLLM(model(), path, "router").invoke("hello")
    assert not path.exists()


def test_run_shows_failures_and_replays_the_same(tmp_path, monkeypatch, capsys):
    cases = [
        {"id": "a", "split": "dev", "memory": "fine", "gold": ["petscop"]},
        {"id": "b", "split": "dev", "memory": "crash", "gold": ["Petscop"]},
        {"id": "c", "split": "dev", "memory": "outage", "gold": []},
        {"id": "d", "split": "dev", "memory": "honest", "gold": []},
        {"id": "e", "split": "test", "memory": "other split", "gold": []},
    ]
    (tmp_path / "cases.jsonl").write_text("\n".join(map(json.dumps, cases)), encoding="utf-8")

    def investigate(memory, llm, search):
        llm.invoke(memory)
        if memory == "crash":
            raise RuntimeError("boom")
        hits = search.search(memory) if memory == "fine" else []
        return Investigation(
            memory=memory,
            status="possible match" if hits else "not found yet",
            clues=Clues(),
            clues_from="model",
            judged_by="rules" if memory == "outage" else "model",
            candidates=[Candidate(**hit.model_dump(exclude={"query"})) for hit in hits],
            errors=["search down"] if memory == "outage" else [],
        )

    fake_model = model(*"1234")
    object.__setattr__(fake_model, "model_name", "router")
    monkeypatch.setattr(run, "DATA", tmp_path)
    monkeypatch.setattr("src.llm.get_llm", lambda: fake_model)
    monkeypatch.setattr("src.sources.WikipediaSearch", lambda: FakeSearch([HIT]))
    monkeypatch.setattr("src.baseline.run_baseline", lambda memory, search: [])
    monkeypatch.setattr("src.graph.investigate", investigate)

    command = ["run", "--set", "cases", "--split", "dev"]
    monkeypatch.setattr(sys, "argv", command)
    run.main()
    live = capsys.readouterr().out
    assert "| baseline | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 2/2 | 2/2 | 0 | 0 |" in live
    # The outage row also says "not found yet", but gets no credit for it.
    assert "| agent | 4 | 0.500 | 0.500 | 0.500 | 0.500 | 0/2 | 1/2 | 1 | 1 |" in live
    assert "PROBLEM b agent: RuntimeError: boom" in live
    assert "PROBLEM c agent: search down" in live
    assert "judged_by fell back to rules on 1 rows: c" in live

    results = tmp_path / "results" / "cases-dev.json"
    before = results.read_bytes()
    monkeypatch.setattr("src.llm.get_llm", None)
    monkeypatch.setattr(sys, "argv", [*command, "--replay"])
    run.main()
    assert capsys.readouterr().out == live
    assert results.read_bytes() == before
