from typing import Literal, Protocol

from pydantic import BaseModel, Field


class Clues(BaseModel):
    """What the model read in the memory. Nothing here is treated as proven."""

    platform: str | None = None
    earliest_year: int | None = None
    latest_year: int | None = None
    keywords: list[str] = Field(default_factory=list)
    uncertain: list[str] = Field(default_factory=list)
    searches: list[str] = Field(default_factory=list)
    possible_titles: list[str] = Field(default_factory=list)


class SearchHit(BaseModel):
    title: str
    url: str
    snippet: str = ""
    query: str
    source: str
    page_id: int | None = None


class Candidate(BaseModel):
    """A search hit plus the reasons for and against it. Score only orders results."""

    title: str
    url: str
    snippet: str = ""
    source: str = ""
    page_id: int | None = None
    score: float = 0
    matched: list[str] = Field(default_factory=list)
    conflicting: list[str] = Field(default_factory=list)
    unknown: list[str] = Field(default_factory=list)


class Investigation(BaseModel):
    memory: str
    status: Literal["possible match", "not found yet"]
    clues: Clues
    clues_from: Literal["model", "rules"]
    judged_by: Literal["model", "rules"]
    candidates: list[Candidate] = Field(default_factory=list)
    searches: list[str] = Field(default_factory=list)
    rounds: int = 0
    question: str | None = None
    errors: list[str] = Field(default_factory=list)


class SearchError(Exception):
    """A search failed. Kept apart from "no results" so a failure never looks like an answer."""


class SearchProvider(Protocol):
    def search(self, query: str) -> list[SearchHit]: ...
