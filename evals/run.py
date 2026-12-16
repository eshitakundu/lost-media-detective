"""Compare the agent with plain search on the same recorded results.

uv run python -m evals.run --set benchmark|cases --split dev|test [--replay] [--limit N]
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from evals.metrics import bootstrap_difference, hit_at_k, reciprocal_rank
from evals.record import RecordedLLM, RecordedSearch, recorded_model, write_json

DATA = Path("data")
SYSTEMS = ("baseline", "agent")


def load(name: str, split: str, limit: int | None = None) -> list[dict]:
    with (DATA / f"{name}.jsonl").open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    return [row for row in rows if row["split"] == split][:limit]


def score(candidates, gold: list) -> dict:
    """Benchmark answers are page ids, hand-written cases are titles."""
    by_id = bool(gold) and isinstance(gold[0], int)
    ranked = [c.page_id if by_id else c.title for c in candidates]
    result = {"found": [{"title": c.title, "page_id": c.page_id} for c in candidates[:10]]}
    if gold:
        result["reciprocal_rank"] = reciprocal_rank(ranked, gold)
        result |= {f"hit@{k}": hit_at_k(ranked, gold, k) for k in (1, 5, 10)}
    return result


def run_row(row: dict, llm, search) -> dict:
    from src.baseline import run_baseline
    from src.graph import investigate

    gold = row["gold_page_ids"] if "gold_page_ids" in row else row["gold"]

    def baseline() -> dict:
        candidates = run_baseline(row["memory"], search)
        return score(candidates, gold) | {"not_found": not candidates}

    def agent() -> dict:
        result = investigate(row["memory"], llm, search)
        return score(result.candidates, gold) | {
            "not_found": result.status == "not found yet",
            "errors": result.errors,
            "clues_from": result.clues_from,
            "judged_by": result.judged_by,
        }

    report = {"id": row["id"], "gold": gold}
    for name, system in zip(SYSTEMS, (baseline, agent), strict=True):
        try:
            report[name] = system()
        except Exception as error:  # noqa: BLE001 - one bad row must not end the run
            # A crash scores as a miss and is never counted as "not found".
            report[name] = score([], gold) | {
                "not_found": False,
                "crash": f"{type(error).__name__}: {error}",
            }
    return report


def said_not_found(result: dict) -> bool:
    """Giving up because something broke does not count as honestly saying "not found"."""
    return result["not_found"] and not result.get("errors")


def table(reports: list[dict]) -> str:
    answerable = [r for r in reports if r["gold"]]
    unanswerable = [r for r in reports if not r["gold"]]

    def share(rows, name):
        return f"{sum(said_not_found(r[name]) for r in rows)}/{len(rows)}" if rows else "-"

    lines = [
        (
            "| System | n | MRR@10 | Hit@1 | Hit@5 | Hit@10 | Not found (answerable) "
            "| Not found (unanswerable) | Rows with errors | Crashed |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in SYSTEMS:
        means = [
            f"{mean(r[name][metric] for r in answerable):.3f}" if answerable else "-"
            for metric in ("reciprocal_rank", "hit@1", "hit@5", "hit@10")
        ]
        errors = sum(bool(r[name].get("errors")) for r in reports)
        crashed = sum("crash" in r[name] for r in reports)
        cells = [name, len(reports), *means, share(answerable, name), share(unanswerable, name)]
        lines.append("| " + " | ".join(map(str, [*cells, errors, crashed])) + " |")
    return "\n".join(lines)


def notes(reports: list[dict]) -> list[str]:
    lines = []
    answerable = [r for r in reports if r["gold"]]
    if answerable:
        ours, theirs = (
            [r[name]["reciprocal_rank"] for r in answerable] for name in ("agent", "baseline")
        )
        difference, low, high = bootstrap_difference(ours, theirs)
        lines.append(
            f"Agent minus baseline, MRR@10 on {len(answerable)} answerable rows: "
            f"{difference:+.3f} (95% interval {low:+.3f} to {high:+.3f})"
        )
    claimed = [r for r in reports if not r["agent"]["not_found"] and "crash" not in r["agent"]]
    right = sum(r["agent"].get("hit@1", 0) for r in claimed)
    lines.append(
        f"Said 'possible match' {len(claimed)} times; the first result was right {right:g}"
    )
    for step in ("clues_from", "judged_by"):
        ids = [r["id"] for r in reports if r["agent"].get(step) == "rules"]
        lines.append(f"{step} fell back to rules on {len(ids)} rows: {', '.join(ids) or 'none'}")
    for report in reports:
        for name in SYSTEMS:
            result = report[name]
            for problem in [*result.get("errors", []), *filter(None, [result.get("crash")])]:
                lines.append(f"PROBLEM {report['id']} {name}: {problem}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=["benchmark", "cases"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--replay", action="store_true", help="recordings only, no network")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    run = f"{args.set}-{args.split}"
    searches = DATA / "recordings" / f"{run}-search.json"
    replies = DATA / "recordings" / f"{run}-llm.json"
    if args.replay:
        llm = RecordedLLM(None, replies, recorded_model(replies))
        search = RecordedSearch(None, searches)
    else:
        from src.llm import get_llm, model_name
        from src.sources import WikipediaSearch

        llm = RecordedLLM(get_llm(), replies, model_name())
        # Wikipedia only: answers are Wikipedia pages, and a web search could find the solved post.
        search = RecordedSearch(WikipediaSearch(), searches)

    reports = []
    rows = load(args.set, args.split, args.limit)
    for number, row in enumerate(rows, start=1):
        print(f"{number}/{len(rows)} {row['id']}", flush=True)
        reports.append(run_row(row, llm, search))

    # A partial run gets its own file so it cannot replace the full results.
    suffix = f"-first{args.limit}" if args.limit is not None else ""
    summary = {
        "requested_model": llm.model,
        "answered_by": dict(llm.answered_by.most_common()),
        "rows": reports,
    }
    write_json(DATA / "results" / f"{run}{suffix}.json", summary)
    print("", table(reports), "", *notes(reports), sep="\n")
    print(f"Requested model: {llm.model}. Replies came from: {summary['answered_by']}")


if __name__ == "__main__":
    main()
