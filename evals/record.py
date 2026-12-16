"""Record searches and model replies once, then replay them with no network or keys."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from threading import Lock

from langchain_core.messages import AIMessage, convert_to_messages
from langchain_core.runnables import Runnable

from src.schemas import SearchError, SearchHit, SearchProvider


class MissingRecording(Exception):
    pass


def write_json(path: Path, data) -> None:
    """Write beside the target, then swap, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    os.replace(partial, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


class RecordedSearch:
    def __init__(self, inner: SearchProvider | None, path: Path):
        self.inner, self.path = inner, path
        self.entries = read_json(path)
        self._lock = Lock()

    def search(self, query: str) -> list[SearchHit]:
        with self._lock:
            if query not in self.entries:
                if self.inner is None:
                    raise SearchError(f"No recording of the search {query!r}")
                hits = self.inner.search(query)  # an error leaves here unrecorded
                self.entries[query] = [hit.model_dump(exclude={"query"}) for hit in hits]
                write_json(self.path, self.entries)
            return [SearchHit(query=query, **hit) for hit in self.entries[query]]


class RecordedLLM(Runnable):
    """Stands in for the chat model in `prompt | llm | parser`.

    The agent asks again with the same prompt after a malformed reply, so each prompt keeps a list
    of replies: the first time it is asked in a run it gets the first one, then the second.
    """

    def __init__(self, inner, path: Path, model: str):
        self.inner, self.path, self.model = inner, path, model
        self.entries = read_json(path)
        self.answered_by: Counter[str] = Counter()
        self._asked: Counter[str] = Counter()
        self._lock = Lock()

    def invoke(self, input, config=None) -> AIMessage:
        prompt = [input] if isinstance(input, str) else input
        messages = (
            prompt.to_messages() if hasattr(prompt, "to_messages") else convert_to_messages(prompt)
        )
        plain = [self.model, [[message.type, message.content] for message in messages]]
        key = hashlib.sha256(json.dumps(plain).encode()).hexdigest()[:20]
        with self._lock:
            replies = self.entries.get(key, {}).get("replies", [])
            if self._asked[key] < len(replies):
                reply = replies[self._asked[key]]
            else:
                if self.inner is None:
                    raise MissingRecording(f"No recording of model reply {key}")
                message = self.inner.invoke(messages, config)
                details = message.response_metadata
                reply = {
                    "answered_by": details.get("model_name") or self.model,
                    "text": message.text,
                }
                # A blank or failed reply is an outage, not an answer, so a rerun asks again.
                if not reply["text"].strip() or details.get("finish_reason") == "error":
                    return message
                entry = self.entries.setdefault(key, {"model": self.model, "replies": []})
                entry["replies"].append(reply)
                write_json(self.path, self.entries)
            self._asked[key] += 1
            self.answered_by[reply["answered_by"]] += 1
        return AIMessage(reply["text"], response_metadata={"model_name": reply["answered_by"]})


def recorded_model(path: Path) -> str:
    """The one model a recording was made with, so a replay needs no settings."""
    models = {entry["model"] for entry in read_json(path).values()}
    if len(models) != 1:
        raise MissingRecording(f"Expected recordings of one model in {path}, found {len(models)}")
    return models.pop()
