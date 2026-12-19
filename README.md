# GST RAG — Indian GST Goods Rates with Citations

A production-style retrieval-augmented generation (RAG) project that answers
Indian GST **goods-rate** questions with citations.

Milestone 1 covers ingestion: downloading the rate table, embedding it
locally, and loading it into Postgres with pgvector. Milestone 2 adds
vector-only search (`retrieval/search.py`). There is no API, UI, hybrid
search, reranking, or LLM yet.

## Dataset credit and licence

Data comes from the Hugging Face dataset
[TechAZsure/gst-rates-india-2026](https://huggingface.co/datasets/TechAZsure/gst-rates-india-2026),
licensed under **CC-BY-4.0**. `rate_table.csv` contains 1,541 goods entries with
description, HSN, GST/CGST/SGST/IGST rate, schedule, serial number,
notification, start date, and change notes. Please credit the dataset authors
when reusing the data, as required by CC-BY-4.0.

## Scope

**Goods rates only, not tax advice.** This project covers GST rates for goods
in the rate table. It does not cover services, exemptions beyond the table, or
individual tax situations, and its answers must not be treated as tax advice.
Consult a qualified tax professional for advice.

## Stack

- Python 3.12 (managed with `uv`)
- Postgres + pgvector via Docker Compose through Colima
- Local embeddings with `sentence-transformers`
  (`all-MiniLM-L6-v2`, 384 dimensions) — no paid APIs and no LLM

## Setup

Install `uv` if needed, then create the environment:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
uv sync
cp .env.example .env
```

Start Colima (if not already running) and Postgres:

```bash
colima start
docker compose up -d
docker compose ps
```

## Ingestion — exact commands

Run from the project root, in order:

```bash
uv run python ingestion/download.py
uv run python ingestion/load.py
```

`download.py` downloads `rate_table.csv`, `test.csv`, and `test_messy.csv`
into `data/raw/` and prints the row count of each file.
`load.py` creates the `gst_entries` table, embeds
description + HSN + rate in batches, and upserts rows so re-running does not
create duplicates. It prints inserted and updated counts.

Verify:

```bash
docker compose exec db psql -U gst -d gst_rag -c "SELECT count(*) FROM gst_entries;"
```

## Search (milestone 2 — vector only)

With Postgres running and ingestion complete, run a search from the project
root:

```bash
uv run python -m retrieval.search "GST rate on butter"
```

Example output (top result):

```text
Query: "GST rate on butter"

#   Score   GST     HSN                    Schedule  Serial   Description
-------------------------------------------------------------------------
1   0.7053  5%      0405                   I         7        Butter and other fats and oils derived from milk, includi...

Details (CGST / SGST / IGST, notification):
  1. CGST 2.5% / SGST 2.5% / IGST 5% | 9/2025-Central Tax (Rate)
```

The CLI prints the top 5 results, best match first, with HSN, GST rate,
schedule, serial number, and notification. Search is vector-only: the query
is embedded with `all-MiniLM-L6-v2` and matched by pgvector cosine distance.
A bare HSN code (for example `0405`) is not matched reliably by embeddings
alone — exact HSN lookup needs lexical matching, planned for a later
hybrid-search milestone.

Run the tests with:

```bash
uv run pytest
```

## Evaluation (milestone 3 — vector-only v1 baseline)

Run the evaluation over all 211 questions in `data/raw/test.csv`
(`prompt` is the question, `hsn` the expected HSN, `gst_rate` the
expected rate):

```bash
uv run python -m eval.run_eval
```

This writes `eval/results/vector_v1.json` (metrics, row count, model,
timestamp, runtime) and `eval/results/vector_v1_failures.csv` (every
question whose expected HSN was not in the top 5, with the returned
top-5 HSNs, rates, and scores). One embedding model instance and one
database connection are reused for the full run; ranking is unchanged.

Baseline results for vector-only v1 (211 questions, k=5):

| Metric | Vector-only v1 |
|---|---|
| Recall@1 | 80.09% |
| Recall@5 | 88.15% |
| MRR | 0.8355 |
| Top-1 exact rate accuracy | 93.84% |
| Top-5 exact rate match rate | 100.00% |
| Failures (HSN not in top 5) | 25 |

HSN comparison preserves leading zeros (for example `0405`) and
requires an identical normalized token: a returned chapter token such
as `84` does not count as a match for expected `8471`, while a label
that itself uses a broad token (for example `28 or 38`) can match it
exactly. The 21 test rows with an empty expected HSN count as HSN
misses and are listed in the failures file.

Known weaknesses: vector-only search is weak for bare HSN codes
(embeddings encode meaning, not digits) and for some everyday phrasings
such as "tax on a laptop computer", where the computers entry does not
reach the top 5. Both point toward lexical/hybrid search in a later
milestone; the test answers were not used to tune this baseline.

## Notes

- Credentials live in `.env` (ignored by Git); `.env.example` shows the keys.
- Later milestones may add search and answers; no Muse API is used yet.
