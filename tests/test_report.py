import io
import json
import sys
from types import SimpleNamespace

import pytest

import main
from src.report import clean, render
from src.schemas import Candidate, Clues, Investigation, SearchError


def make(**changes) -> Investigation:
    values = {
        "memory": "cartoon with a blue dog",
        "status": "possible match",
        "clues": Clues(
            platform="TV", earliest_year=1994, latest_year=1999, uncertain=["maybe a blue dog"]
        ),
        "clues_from": "model",
        "judged_by": "model",
        "candidates": [
            Candidate(
                title=f"Show {n}",
                url=f"https://example.org/{n}",
                score=0.87,
                matched=["dog"],
                conflicting=["aired 2004"],
                unknown=["blue"],
            )
            for n in range(1, 8)
        ],
        "searches": ["blue dog cartoon 1990s"],
    }
    return Investigation(**values | changes)


@pytest.fixture
def run(monkeypatch):
    """Run the CLI with fake graph, model and search modules."""

    def _run(*args, stdin=None, outcome=None, key="test"):
        def investigate(memory, llm, search):
            assert (llm, search) == ("llm", "search")
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome or make(memory=memory)

        for name, value in {
            "graph": {"investigate": investigate},
            "llm": {"get_llm": lambda: "llm"},
            "sources": {"default_search": lambda: "search"},
        }.items():
            monkeypatch.setitem(sys.modules, f"src.{name}", SimpleNamespace(**value))
        monkeypatch.setenv("OPENROUTER_API_KEY", key)
        monkeypatch.setattr(sys, "argv", ["main.py", *args])
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(stdin or b""), "cp1252"))
        return main.main()

    return _run


def test_match_shows_evidence_but_no_score():
    text = render(make(), colour=False)
    assert "POSSIBLE MATCH" in text
    assert "1994 to 1999" in text
    assert "Uncertain:     maybe a blue dog" in text
    assert "blue dog cartoon 1990s" in text
    assert "https://example.org/5" in text and "https://example.org/6" not in text
    assert "matched:     dog" in text
    assert "conflicting: aired 2004" in text
    assert "unknown:     blue" in text
    assert "87" not in text and "%" not in text
    assert "unavailable" not in text


def test_not_found_shows_weak_leads_question_and_errors():
    text = render(
        make(status="not found yet", question="Which country?", errors=["Wikipedia timed out"]),
        colour=False,
    )
    assert "NOT FOUND YET" in text
    assert "Weak leads (not matches)" in text and "Possible matches" not in text
    assert "Which country?" in text
    assert "Wikipedia timed out" in text


@pytest.mark.parametrize("field", ["clues_from", "judged_by"])
def test_rules_fallback_is_stated(field):
    text = render(make(**{field: "rules"}), colour=False)
    assert text.count("the model was unavailable, so simple rules") == 1


def test_empty_investigation_renders():
    assert "none" in render(make(clues=Clues(), candidates=[], searches=[]), colour=False)


@pytest.mark.parametrize(
    "text",
    [
        "a\x1b[31mb",
        "a\x1b]0;owned\x07b",
        "a\x1b]8;;https://evil.test\x1b\\b",
        "a\x9b2Jb",
        "a\x1bcb",
        "a\x00\x08\u202eb",
    ],
)
def test_clean_strips_escapes(text):
    assert clean(text) == "ab"


def test_untrusted_text_cannot_escape_or_add_lines():
    bad = "x\x1b[2J\r\nStatus: FOUND"
    candidate = Candidate(title=bad, url=bad, matched=[bad], conflicting=[bad], unknown=[bad])
    clues = Clues(platform=bad, keywords=[bad], uncertain=[bad], possible_titles=[bad])
    text = render(
        make(
            memory=bad,
            clues=clues,
            candidates=[candidate],
            searches=[bad],
            question=bad,
            errors=[bad],
        ),
        colour=False,
    )
    assert "\x1b" not in text and "\r" not in text
    assert not any(line.startswith("Status: FOUND") for line in text.splitlines())


def test_colour_only_when_asked():
    assert "\x1b[" in render(make(), colour=True)
    assert "\x1b" not in render(make(), colour=False)


@pytest.mark.parametrize(("no_color", "tty", "expected"), [("", 1, 1), ("1", 1, 0), ("", 0, 0)])
def test_use_colour(monkeypatch, no_color, tty, expected):
    monkeypatch.setenv("NO_COLOR", no_color)
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: bool(tty)))
    assert main.use_colour() is bool(expected)


def test_json_is_the_only_output(run, capsys):
    assert run("--json", "blue dog \u6f22") == 0
    out = capsys.readouterr().out
    assert Investigation.model_validate(json.loads(out)).memory == "blue dog \u6f22"


def test_reads_utf8_from_piped_stdin(run, capsys):
    assert run("--json", stdin="caf\xe9 show\n".encode()) == 0
    assert json.loads(capsys.readouterr().out)["memory"] == "caf\xe9 show"


@pytest.mark.parametrize("args", [[], ["--json"]])
def test_cp1252_console_does_not_crash(run, monkeypatch, args):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, "cp1252"))
    assert run(*args, "\u6f22\u5b57 dog") == 0
    sys.stdout.flush()
    assert b"dog" in raw.getvalue()


@pytest.mark.parametrize(
    ("args", "options", "message"),
    [
        (["  "], {}, "memory is empty"),
        ([], {}, "memory is empty"),
        (["dog " * 2000], {}, "too long"),
        (["dog"], {"key": " "}, "OPENROUTER_API_KEY"),
        (["dog"], {"outcome": SearchError("Wikipedia is down")}, "Wikipedia is down"),
    ],
)
def test_expected_failures_are_one_line(run, capsys, args, options, message):
    assert run(*args, **options) == 2
    out, err = capsys.readouterr()
    assert out == "" and message in err and err.count("\n") == 1


def test_only_strong_results_are_listed_as_matches():
    strong = Candidate(title="Real", url="https://x.org/1", score=3, matched=["dog", "blue"])
    weak = Candidate(title="Other", url="https://x.org/2", score=1)
    text = render(make(candidates=[strong, weak]), colour=False)
    matches, leads = text.split("Weak leads (not matches)")
    assert "1. Real" in matches and "Other" not in matches
    assert "2. Other" in leads
