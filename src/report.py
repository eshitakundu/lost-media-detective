import re
import unicodedata

from src.judge import is_strong
from src.schemas import Candidate, Clues, Investigation

MAX_CANDIDATES = 5
BOLD, DIM, RED, GREEN, YELLOW, CYAN = "1", "2", "31", "32", "33", "36"

# OSC (titles, links), then CSI (colours, cursor moves), then any other two-byte escape.
ANSI = re.compile(
    r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|\x1b[ -/]*[0-~]"
)


def clean(text: str) -> str:
    """Make untrusted text safe to print: one line, no escapes, control or bidi characters."""
    text = " ".join(ANSI.sub("", text).split())
    return "".join(c for c in text if not unicodedata.category(c).startswith("C"))


def years(clues: Clues) -> str:
    first, last = clues.earliest_year, clues.latest_year
    if first and last:
        return str(first) if first == last else f"{first} to {last}"
    if first:
        return f"{first} or later"
    return f"{last} or earlier" if last else ""


def render(investigation: Investigation, colour: bool) -> str:
    """Draw the case file. Our own text is plain ASCII so any console can show it."""

    def paint(text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if colour else text

    def field(label: str, values: list[str], code: str = "") -> None:
        if text := ", ".join(filter(None, map(clean, values))):
            line = f"  {label + ':':<14}{text}"
            lines.append(paint(line, code) if code else line)

    def section(title: str) -> None:
        lines.extend(["", paint(title, BOLD)])

    def show(number: int, candidate: Candidate) -> None:
        lines.append(f"  {number}. {paint(clean(candidate.title) or '(untitled)', BOLD)}")
        lines.append(f"     {paint(clean(candidate.url), CYAN)}")
        for label, values, code in (
            ("matched", candidate.matched, GREEN),
            ("conflicting", candidate.conflicting, RED),
            ("unknown", candidate.unknown, DIM),
        ):
            text = ", ".join(filter(None, map(clean, values))) or "none"
            lines.append(f"     {paint(f'{label + ":":<13}{text}', code)}")

    clues = investigation.clues
    found = investigation.status == "possible match"
    lines = [
        paint("LOST MEDIA CASE FILE", BOLD),
        f"Memory: {clean(investigation.memory)}",
        f"Status: {paint(investigation.status.upper(), GREEN if found else YELLOW)}",
    ]
    if investigation.clues_from == "rules":
        lines.append(
            paint("Note: the model was unavailable, so simple rules read the clues.", YELLOW)
        )
    if investigation.judged_by == "rules":
        lines.append(
            paint("Note: the model was unavailable, so simple rules judged the results.", YELLOW)
        )

    section("Clues understood")
    before = len(lines)
    field("Platform", [clues.platform or ""])
    field("Years", [years(clues)])
    field("Keywords", clues.keywords)
    field("Uncertain", clues.uncertain, YELLOW)
    field("Title guesses", clues.possible_titles, DIM)
    if len(lines) == before:
        lines.append("  none")

    section(f"Searches tried ({len(investigation.searches)})")
    lines.extend(f"  - {clean(query)}" for query in investigation.searches)

    shown = list(enumerate(investigation.candidates[:MAX_CANDIDATES], 1))
    best = [item for item in shown if found and is_strong(item[1])]
    if best:
        section("Possible matches")
        for number, candidate in best:
            show(number, candidate)
    section("Weak leads (not matches)")
    for number, candidate in shown[len(best) :]:
        show(number, candidate)
    if len(shown) == len(best):
        lines.append("  none")

    if investigation.question:
        section("One question that would help")
        lines.append(f"  {clean(investigation.question)}")
    if investigation.errors:
        section("Problems during this run")
        lines.extend(paint(f"  ! {clean(error)}", RED) for error in investigation.errors)
    return "\n".join(lines)
