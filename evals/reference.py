"""Score the TREC organisers' own BM25 run on our 60 test queries.

uv run python -m evals.reference FOLDER RUN_FILE

FOLDER holds test.qrel. RUN_FILE is run.txt.gz, downloaded from
https://github.com/TREC-ToT/bench/blob/c2bea1df4e02a9d0570f5bfc04a89c633d8be15d/trec25/pyterrier-bm25-retrieval/runs/bm25/test/run.txt.gz
"""

import gzip
import hashlib
import sys
from pathlib import Path
from statistics import mean

from evals.metrics import hit_at_k, reciprocal_rank
from evals.record import write_json
from evals.run import load
from evals.sample import read_gold

PAPER_MRR = 0.1114


def read_run(path: Path) -> dict[str, list[int]]:
    """Ranked page ids per query. Lines are: query_id, Q0, page_id, rank, score, name."""
    ranked: dict[str, list[tuple[float, str]]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            query_id, _, page_id, _, score, _ = line.split()
            ranked.setdefault(query_id, []).append((float(score), page_id))
    # Like trec_eval: order by score, ties by document id, and ignore the rank column.
    return {
        query_id: [int(page_id) for _, page_id in sorted(pages, reverse=True)]
        for query_id, pages in ranked.items()
    }


def summarise(run: dict[str, list[int]], gold: dict[str, list[int]]) -> dict:
    def average(metric, k):
        return round(mean(metric(run.get(q, []), pages, k) for q, pages in gold.items()), 4)

    return {
        "n": len(gold),
        "mrr@1000": average(reciprocal_rank, 1000),
        "mrr@10": average(reciprocal_rank, 10),
        **{f"hit@{k}": average(hit_at_k, k) for k in (1, 5, 10)},
    }


def main(folder: Path, run_file: Path) -> None:
    run = read_run(run_file)
    rows = load("benchmark", "test")
    groups = {
        "all_622_queries": read_gold(folder / "test.qrel"),
        "our_60": {row["id"]: row["gold_page_ids"] for row in rows},
    }
    for origin in ("nist", "ms-tot"):
        groups[f"our_60_{origin}"] = {
            row["id"]: row["gold_page_ids"] for row in rows if row["origin"] == origin
        }
    results = {name: summarise(run, gold) for name, gold in groups.items()}
    reproduced = round(results["all_622_queries"]["mrr@1000"], 4) == PAPER_MRR
    write_json(
        Path("data/results/reference.json"),
        {
            "system": "pyterrier-bm25, TREC 2025 ToT organisers' baseline",
            "run_sha256": hashlib.sha256(run_file.read_bytes()).hexdigest(),
            "paper_mrr": PAPER_MRR,
            "paper_mrr_reproduced": reproduced,
            **results,
        },
    )
    for name, result in results.items():
        print(name, result)
    print(f"Paper's MRR {PAPER_MRR} reproduced: {reproduced}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
