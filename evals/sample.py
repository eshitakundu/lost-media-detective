"""Draw the benchmark from the TREC 2025 Tip-of-the-Tongue files (see data/README.md).

uv run python -m evals.sample FOLDER
"""

import csv
import json
import random
import re
import sys
from pathlib import Path

from evals.metrics import normalise

SEED = 2025
OUT = Path("data/benchmark.jsonl")
# 40 does not divide by 3. Films get the extra one because this project is about media.
NIST_COUNTS = {"movie": 14, "celebrity": 13, "landmark": 13}
MOVIE_COUNT = 20


def read_queries(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as lines:
        return {str(row["query_id"]): row["query"] for row in map(json.loads, lines)}


def read_gold(path: Path) -> dict[str, list[int]]:
    """Lines are: query_id, 0, page_id, relevance."""
    gold: dict[str, list[int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        query_id, _, page_id, relevance = line.split()
        if int(relevance) > 0:
            gold.setdefault(query_id, []).append(int(page_id))
    return gold


def read_mapping(path: Path) -> list[dict[str, str]]:
    # The file does not use CSV quoting: two queries start with a literal quote mark.
    with path.open(encoding="utf-8", newline="") as lines:
        return list(csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE))


def names_answer(memory: str, title: str) -> bool:
    title = normalise(re.sub(r"\s*\(.*?\)", "", title))
    return bool(title) and bool(re.search(rf"\b{re.escape(title)}\b", normalise(memory)))


def main(folder: Path) -> None:
    rng = random.Random(SEED)
    queries = read_queries(folder / "testq.jsonl")
    gold = read_gold(folder / "test.qrel")
    mapping = read_mapping(folder / "map.tsv")
    dev_queries = read_queries(folder / "dev2q.jsonl")
    dev_gold = read_gold(folder / "dev2.qrel")

    def draw(ids, count):
        return sorted(rng.sample(sorted(ids), count))

    rows = []

    def add(split, origin, domain, ids, texts, answers):
        for query_id in ids:
            rows.append(
                {
                    "id": query_id,
                    "split": split,
                    "origin": origin,
                    "domain": domain,
                    "memory": texts[query_id],
                    "gold_page_ids": answers[query_id],
                }
            )

    for domain, count in NIST_COUNTS.items():
        pool = [
            row["query_id"] for row in mapping if (row["source"], row["domain"]) == ("nist", domain)
        ]
        add("test", "nist", domain, draw(pool, count), queries, gold)
    pool = [row["query_id"] for row in mapping if row["source"] == "ms-tot"]
    add("test", "ms-tot", "movie", draw(pool, MOVIE_COUNT), queries, gold)
    add("dev", "ms-tot", "movie", draw(dev_queries, MOVIE_COUNT), dev_queries, dev_gold)

    titles = {row["query_id"]: row["rel_doc_title"] for row in mapping}
    for row in rows:
        # TREC publishes titles for the test set only. Scoring uses the page id either way.
        row["gold_title"] = titles[row["id"]] if row["split"] == "test" else None

    with OUT.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    test = [row for row in rows if row["split"] == "test"]
    named = [row for row in test if names_answer(row["memory"], row["gold_title"])]
    print(f"{len(rows)} rows written. {len(named)} of {len(test)} test rows name their own answer:")
    for row in named:
        print(f"  {row['id']} {row['gold_title']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
