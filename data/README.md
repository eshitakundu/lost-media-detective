# Evaluation data

| File | What it is |
|---|---|
| `benchmark.jsonl` | 80 real "what was that called?" questions from TREC, each with a known Wikipedia page as the answer |
| `cases.jsonl` | Cases written by hand for this project, including some with no answer (`"gold": []`) |
| `recordings/` | Made when you run the evaluation: saved searches and model replies, so a run can be repeated with no keys or network. None are published yet |
| `results/` | Scores for each run, row by row |
| `results/reference.json` | Scores of the TREC organisers' BM25 run on our 60 test questions |

## benchmark.jsonl

| Split | Origin | Domain | Rows |
|---|---|---|---|
| test | `nist` | movie | 14 |
| test | `nist` | celebrity | 13 |
| test | `nist` | landmark | 13 |
| test | `ms-tot` | movie | 20 |
| dev | `ms-tot` | movie | 20 |

The rows were drawn at random with a fixed seed. None were picked or removed by hand.

- `nist` questions were written by NIST assessors who were shown a picture, recognised it and could
  not recall the name. Some of them mention the photo.
- `ms-tot` questions are real posts asking for a film.
- `gold_page_ids` holds the Wikipedia page ID of the answer. Scores use only this.
- `gold_title` is there for reading. TREC publishes titles for the test set only, so it is `null` in
  the dev rows. A few titles lost their accented letters in the source file ("Sagrada Famlia").

Two test questions contain their own answer and were kept: 3300 (Chicago) and 3272 (Tom's
Restaurant). Two answers appear twice in the test split: Stanley Tucci and 28 Liberty Street.

### Source and licence

TREC 2025 Tip-of-the-Tongue track, by Jaime Arguello, Fernando Diaz, To Eun Kim, Maik Fröbe and
Bhaskar Mitra. Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Guidelines](https://trec-tot.github.io/guidelines),
[overview paper](https://arxiv.org/html/2601.20671v1).
Changes made here: we took a sample, joined the questions to their answers and renamed the fields.

The `ms-tot` questions first appeared in Microsoft's
[MS-ToT dataset](https://github.com/microsoft/Tip-of-the-Tongue-Known-Item-Retrieval-Dataset-for-Movie-Identification),
collected from iRememberThisMovie.com. That repository states CC BY-SA 4.0 for its content.

### Rebuild it

Put these five files in one folder under the names on the left.

| Name | Download |
|---|---|
| `testq.jsonl` | [test-2025-queries.jsonl](https://zenodo.org/records/15869078/files/test-2025-queries.jsonl) |
| `test.qrel` | [test-2025-qrel.txt](https://zenodo.org/records/19371398/files/test-2025-qrel.txt) |
| `map.tsv` | [test-2025-query-mapping.tsv](https://zenodo.org/records/18235970/files/test-2025-query-mapping.tsv) |
| `dev2q.jsonl` | [dev2-2025-queries.jsonl](https://zenodo.org/records/15356599/files/dev2-2025-queries.jsonl) |
| `dev2.qrel` | [dev2-2025-qrel.txt](https://zenodo.org/records/15356599/files/dev2-2025-qrel.txt) |

```
uv run python -m evals.sample FOLDER
```

## results/reference.json

This scores the organisers' `pyterrier-bm25` run from
[TREC-ToT/bench](https://github.com/TREC-ToT/bench) with our own code. The exact file is linked in
`evals/reference.py`. On all 622 test questions our code gives an MRR of 0.1114, the same as the
paper. Our system returns at most 10 results, so the number to compare with is `mrr@10` under
`our_60`.

```
uv run python -m evals.reference FOLDER run.txt.gz
```

## Run the evaluation

```
uv run python -m evals.run --set benchmark --split test            # needs an OpenRouter key
uv run python -m evals.run --set benchmark --split test --replay   # recordings only
```

A stopped run continues from its recordings. Failed calls are never saved, so running again retries
them. Searches here use Wikipedia only, because a web search could find the original post with its
answer.

Text from Wikipedia inside `recordings/` is licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each hit has the link to its
article, where the authors are listed.

## Limits

- TREC runs searched a fixed copy of Wikipedia from 2023. We search live Wikipedia, which is newer.
  Pages may have been added, rewritten, merged or deleted, so the comparison with BM25 is close but
  not exact.
- Language models may have seen these films, people and solved posts in training. A right answer may
  come from memory as well as from searching.
- 60 questions is a small sample. Read the interval printed with each result before trusting a
  difference.
- Most questions are about films, and all of them have a Wikipedia page. The scores say nothing
  about media that Wikipedia does not cover.
