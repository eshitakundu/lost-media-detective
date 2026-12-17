# Lost Media Detective

Someone remembers "a thin green man who loves touching rusty spoons" but not the title. This tool turns a vague memory like that into searches, checks what it finds against each clue, and shows the links. When the evidence isn't there, it says "not found yet" and asks a question instead of guessing.

**Status:** it works from the command line and as an MCP server. The full benchmark run is still to come, so there are no accuracy numbers here yet.

## Example

A real run, shortened:

```text
$ uv run python main.py "old flash cartoon with a thin green man who talks softly and loves touching rusty spoons, very creepy"

Status: POSSIBLE MATCH

Possible matches
  1. Salad Fingers
     https://en.wikipedia.org/wiki/Salad_Fingers
     matched:     flash cartoon, thin green man, talks softly, rusty spoons, creepy
     conflicting: none
     unknown:     none
```

This is an easy one. Many real memories are much harder, and the tool often says "not found yet".

## Run it

You need [uv](https://docs.astral.sh/uv/) and a free key from [OpenRouter](https://openrouter.ai).

```bash
git clone https://github.com/eshitakundu/lost-media-detective.git
cd lost-media-detective
uv sync
cp .env.example .env    # then add your OPENROUTER_API_KEY
uv run python main.py "what you remember"
```

Add `--json` for JSON output. It searches Wikipedia by default. With a `TAVILY_API_KEY` it also searches the web, though that part has only been tested with fake responses so far.

What you type is sent to an AI model provider and used in searches, so leave out anything private.

### As an MCP server

It has one tool, `identify_media`. Add this to your MCP client's config:

```json
{
  "mcpServers": {
    "lost-media-detective": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/lost-media-detective", "python", "mcp_server.py"]
    }
  }
}
```

## How it works

```text
memory → read clues → search → weigh evidence → possible match
                        ↑            │
                        └─ new ideas ┴→ not found yet + a question
```

- **Read clues:** the model pulls out keywords, years, unsure details, search ideas and title guesses.
- **Search:** a title guess is only a search. It counts for nothing until a search finds a page for it.
- **Weigh evidence:** the model picks results by number, so it cannot add a link of its own. Each clue is marked matched, conflicting or unknown.
- **Stop:** at most 3 rounds, with up to 8 searches in each.

Only a strong fit with at least two matched clues is called a possible match. If the model is down, the tool lists what search found and never claims a match.

## Evaluation

`data/` has 80 real "what was that called?" questions from the [TREC 2025 Tip-of-the-Tongue track](https://trec-tot.github.io/guidelines) (20 for tuning, 60 held out) and 30 hand-written cases, six of them with no answer.

The scorer gives an MRR of 0.1114 for the organisers' BM25 run on all 622 test questions, the same as [the paper](https://arxiv.org/html/2601.20671v1). On the 60 held-out questions BM25 gets an MRR@10 of 0.106. That is the number this project has to beat.

```bash
uv run python -m evals.run --set benchmark --split dev
```

[data/README.md](data/README.md) covers the sources, licences and limits.

## Limits

- Without web search it can only find things that have an English Wikipedia page.
- The model may already know a film or show, so a right answer is not always down to the search.
- The default free model is sometimes busy, and a run can then take minutes or fall back to plain search.
- It does not recover or download media, scrape restricted sites or post anywhere.

## Development

```bash
uv run pytest
uv run ruff check
```

Built with Python 3.12, LangGraph, LangChain, Pydantic and OpenRouter. The tests need no keys or network.

## Licence

The code is [MIT](LICENSE). The benchmark questions keep their own licences, listed in [data/README.md](data/README.md).
