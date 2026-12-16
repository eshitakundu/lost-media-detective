import argparse
import os
import sys

from src.report import render
from src.schemas import Investigation, SearchError


class UserError(Exception):
    """A problem the user can fix. Shown as one line, never as a traceback."""


def identify(memory: str) -> Investigation:
    """Check the input and setup, then investigate. Shared by the CLI and the MCP server."""
    from src.clues import clean_memory

    try:
        memory = clean_memory(memory)
    except ValueError as error:
        raise UserError(str(error)) from error

    from src.llm import get_llm  # importing this also loads .env

    if not os.getenv("OPENROUTER_API_KEY", "").strip():
        raise UserError("OPENROUTER_API_KEY is missing. Copy .env.example to .env and add it.")

    from src.graph import investigate
    from src.sources import default_search

    try:
        return investigate(memory, get_llm(), default_search())
    except SearchError as error:
        raise UserError(f"Search failed: {error}") from error


def use_colour() -> bool:
    if os.getenv("NO_COLOR") or not sys.stdout.isatty():
        return False
    if os.name == "nt":
        os.system("")  # turns on ANSI support in the old Windows console
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Identify a half-remembered video, film or show.")
    parser.add_argument("memory", nargs="*", help="what you remember (or pipe it in)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON only")
    args = parser.parse_args()

    sys.stdout.reconfigure(errors="replace")  # a cp1252 console cannot print every title
    memory = " ".join(args.memory)
    if not args.memory and not sys.stdin.isatty():
        sys.stdin.reconfigure(encoding="utf-8-sig", errors="replace")
        memory = sys.stdin.read()

    try:
        result = identify(memory)
    except UserError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130

    if args.json:
        print(result.model_dump_json(indent=2, ensure_ascii=True))
    else:
        print(render(result, use_colour()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
