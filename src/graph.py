"""The investigation loop.

read_clues -> search -> weigh --> report
                ^         |
                +---------+  weak evidence, a new search to try, and rounds left
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.clues import clean_memory, extract_clues
from src.judge import is_strong, judge
from src.queries import keyword_query, words_from
from src.rank import fuse, label_by_rules
from src.schemas import (
    Candidate,
    Clues,
    Investigation,
    SearchError,
    SearchHit,
    SearchProvider,
)

MAX_ROUNDS = 3
MAX_SEARCHES_PER_ROUND = 8
HITS_PER_TITLE_GUESS = 3
MAX_CANDIDATES = 10
DEFAULT_QUESTION = "Do you remember a name, a spoken line, or roughly what year it was?"


class State(TypedDict, total=False):
    memory: str
    clues: Clues
    clues_from: str
    judged_by: str
    queued: list[str]
    tried: list[str]
    results: list[list[SearchHit]]
    candidates: list[Candidate]
    rounds: int
    question: str
    errors: list[str]


def new_searches(wanted: list[str], tried: list[str]) -> list[str]:
    seen = {query.casefold() for query in tried}
    fresh = []
    for query in (" ".join(query.split()) for query in wanted):
        if query and query.casefold() not in seen:
            seen.add(query.casefold())
            fresh.append(query)
    return fresh[:MAX_SEARCHES_PER_ROUND]


def build_graph(llm, search: SearchProvider):
    def read_clues(state: State) -> State:
        memory = state["memory"]
        errors = []
        try:
            clues, clues_from = extract_clues(memory, llm), "model"
        except Exception as error:  # noqa: BLE001 - any model failure falls back to rules
            clues, clues_from = Clues(keywords=words_from(memory)[:8]), "rules"
            errors.append(f"Reading clues failed: {type(error).__name__}")
        wanted = [
            *clues.possible_titles,
            *clues.searches,
            keyword_query(" ".join(clues.keywords)),
            keyword_query(memory),
        ]
        return {
            "clues": clues,
            "clues_from": clues_from,
            "queued": new_searches(wanted, []),
            "tried": [],
            "results": [],
            "rounds": 0,
            "errors": errors,
        }

    def run_searches(state: State) -> State:
        results, errors = list(state["results"]), list(state["errors"])
        for query in state["queued"]:
            try:
                hits = search.search(query)
                # A guessed title is either near the top or wrong. More would crowd out the rest.
                guessed = query in state["clues"].possible_titles
                results.append(hits[:HITS_PER_TITLE_GUESS] if guessed else hits)
            except SearchError as error:
                errors.append(str(error))
        return {
            "results": results,
            "errors": errors,
            "tried": state["tried"] + state["queued"],
            "rounds": state["rounds"] + 1,
        }

    def weigh(state: State) -> State:
        hits = fuse(state["results"])
        try:
            candidates, judgement = judge(
                state["memory"], state["clues"], hits, state["tried"], llm
            )
        except Exception as error:  # noqa: BLE001 - same fallback as above
            failed = {
                "queued": [],
                "errors": state["errors"] + [f"Weighing evidence failed: {type(error).__name__}"],
            }
            if state.get("judged_by") == "model":  # an earlier round still stands
                return failed
            return failed | {
                "candidates": label_by_rules(hits, state["clues"]),
                "judged_by": "rules",
                "question": DEFAULT_QUESTION,
            }
        return {
            "candidates": candidates,
            "judged_by": "model",
            "question": judgement.question.strip() or DEFAULT_QUESTION,
            "queued": new_searches(judgement.next_searches, state["tried"]),
        }

    def decide(state: State) -> str:
        if found(state) or not state["queued"] or state["rounds"] >= MAX_ROUNDS:
            return END
        return "search"

    builder = StateGraph(State)
    builder.add_node("read_clues", read_clues)
    builder.add_node("search", run_searches)
    builder.add_node("weigh", weigh)
    builder.add_edge(START, "read_clues")
    builder.add_edge("read_clues", "search")
    builder.add_edge("search", "weigh")
    builder.add_conditional_edges("weigh", decide, ["search", END])
    return builder.compile()


def found(state: State) -> bool:
    """Only a model that weighed the evidence can call something a match."""
    candidates = state["candidates"]
    return state["judged_by"] == "model" and bool(candidates) and is_strong(candidates[0])


def investigate(memory: str, llm, search: SearchProvider) -> Investigation:
    state = build_graph(llm, search).invoke({"memory": clean_memory(memory)})
    matched = found(state)
    return Investigation(
        memory=state["memory"],
        status="possible match" if matched else "not found yet",
        clues=state["clues"],
        clues_from=state["clues_from"],
        judged_by=state["judged_by"],
        candidates=state["candidates"][:MAX_CANDIDATES],
        searches=state["tried"],
        rounds=state["rounds"],
        question=None if matched else state["question"],
        errors=state["errors"],
    )
