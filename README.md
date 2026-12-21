# GST RAG — Indian GST Goods Rates with Citations

A production-style retrieval-augmented generation (RAG) project that answers
Indian GST **goods-rate** questions with citations.

Milestone 1 covers ingestion: downloading the rate table, embedding it
locally, and loading it into Postgres with pgvector. Milestone 2 added
vector-only search, milestone 3 added the evaluation harness, and
milestone 4 adds hybrid search with reranking (the CLI default;
`--mode vector` reproduces v1). Milestone 5 adds a FastAPI app with cited extractive answers and a minimal UI. Answers use no LLM by default; an LLM provider can be plugged in later behind `ANSWER_PROVIDER`.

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
  (`all-MiniLM-L6-v2`, 384 dimensions) and local cross-encoder
  reranking — no paid APIs; answers are extractive by default
- FastAPI + uvicorn serving search, cited answers, and a minimal UI

Architecture: ingestion loads the rate table into `gst_entries`
(embedding + search text); hybrid retrieval fuses pgvector cosine
candidates with Postgres full-text/trigram candidates (RRF), reranks
20 candidates with the cross-encoder, and pins exact-HSN matches;
the API builds cited answers only from those retrieved rows.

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

## Search (hybrid by default, vector available)

With Postgres running and ingestion complete, run a search from the project
root. Hybrid search is the default; `--mode vector` reproduces the v1
vector-only ranking, and `--debug` shows vector/lexical ranks, the fusion
score, and the rerank score per result:

```bash
uv run python -m retrieval.search "GST rate on butter"
uv run python -m retrieval.search --mode vector "GST rate on butter"
uv run python -m retrieval.search --debug "0405"
```

Hybrid search combines vector candidates (top 20, embedded from the
query's content words) and lexical candidates (top 20 from Postgres
full-text search plus `pg_trgm` similarity, backed by GIN indexes on
`search_text`, `description`, and `hsn`), merges them with Reciprocal
Rank Fusion, and reranks the merged top 20 with the local cross-encoder
`cross-encoder/ms-marco-MiniLM-L-6-v2` (final score interpolates the
rerank score with the fusion score, and exact HSN matches from a
detected code in the query are pinned first). The reranker is loaded
once per process and cached under the Hugging Face cache
(`~/.cache/huggingface` by default); the first hybrid call pays the
download/load cost and is noticeably slower. Example: a bare `0405`
now returns HSN 0405 (Butter, GST 5%) at rank 1, and "tax on a laptop
computer" returns HSN 8471 in the top 5.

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
schedule, serial number, and notification. Vector mode embeds the query
with `all-MiniLM-L6-v2` and matches by pgvector cosine distance; hybrid
mode is described above.

Run the tests with:

```bash
uv run pytest
```

## Evaluation (v1 baseline kept, v2 hybrid compared)

Run the evaluation over the 211 questions in `data/raw/test.csv` and
the 205 messy/Hinglish questions in `data/raw/test_messy.csv`, in both
modes (`prompt` is the question, `hsn` the expected HSN, `gst_rate`
the expected rate):

```bash
uv run python -m eval.run_eval
```

This writes `eval/results/hybrid_v2.json` and
`eval/results/hybrid_v2_failures.csv` for test.csv, and
`eval/results/hybrid_v2_messy.json` /
`eval/results/hybrid_v2_messy_failures.csv` for the messy set. The
original `eval/results/vector_v1.json` and
`eval/results/vector_v1_failures.csv` baseline files are kept
unchanged. Models are loaded once and reused for the full run.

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

Known v1 weaknesses (fixed in v2): vector-only search is weak for
bare HSN codes (embeddings encode meaning, not digits) and for some
everyday phrasings such as "tax on a laptop computer", where the
computers entry did not reach the top 5. The test answers were not
used to tune either version.

### v1 vs v2 comparison (k=5)

test.csv, all 211 rows:

| Metric | Vector v1 | Hybrid v2 |
|---|---|---|
| Recall@1 | 80.09% | 88.63% |
| Recall@5 | 88.15% | 90.05% |
| MRR | 0.8355 | 0.8934 |
| Top-1 exact rate accuracy | 93.84% | 98.58% |
| Top-5 exact rate match rate | 100.00% | 100.00% |
| Failures (HSN not in top 5) | 25 | 21 |
| Avg latency per query | 0.0271s | 0.1515s |

test.csv, HSN-labelled subset only (190 rows with a non-empty
expected HSN; the other 21 rows are empty-HSN exempt entries that
count as HSN misses above and make up all 21 hybrid failures):

| Metric | Vector v1 | Hybrid v2 |
|---|---|---|
| Recall@1 | 88.95% | 98.42% |
| Recall@5 | 97.89% | 100.00% |
| MRR | 0.9278 | 0.9921 |
| Top-1 exact rate accuracy | 93.16% | 98.95% |
| Top-5 exact rate match rate | 100.00% | 100.00% |

test_messy.csv, all 205 rows:

| Metric | Vector v1 | Hybrid v2 |
|---|---|---|
| Recall@1 | 75.61% | 84.88% |
| Recall@5 | 85.85% | 89.76% |
| MRR | 0.8049 | 0.8715 |
| Top-1 exact rate accuracy | 88.78% | 95.12% |
| Top-5 exact rate match rate | 97.56% | 99.51% |
| Failures (HSN not in top 5) | 29 | 21 |
| Avg latency per query | 0.0190s | 0.1278s |

Hybrid search costs roughly 5-7x the latency of vector-only search
(cross-encoder reranking of 20 candidates per query, plus model load
on the first call in a process), in exchange for the recall gains
above — most visibly on bare HSN codes and filler-heavy questions.

## API and UI (milestone 5)

Start the app (models load once at startup):

```bash
uv run uvicorn api.main:app --port 8000
```

Endpoints:

| Endpoint | Description |
|---|---|
| `GET /health` | `{"status": "ok", "entries": 1541}` |
| `POST /search` | `{"query": "...", "k": 5, "mode": "hybrid"}` → ranked results with rates, HSN, notification, schedule, serial and score |
| `POST /ask` | `{"query": "..."}` → cited extractive answer, or a plain statement of uncertainty with candidate citations when retrieval is weak |
| `GET /` | Minimal single-page UI: one input, an Ask button, answer, citations, and the top-5 table |

Example questions and their actual top results:

1. "GST rate on butter" → rank 1: Butter and other fats and oils
   derived from milk, including ghee; dairy spreads — HSN 0405,
   GST 5%, Notification 9/2025-Central Tax (Rate). `/ask` answers
   confidently with that citation.
2. "tax on a laptop computer" → rank 1: Television set / Computer
   Monitors (HSN 8528, GST 18%); the computers entry (HSN 8471,
   GST 18%) is at rank 4. Because the top score is weak, `/ask`
   plainly says it can't confidently identify a single entry and
   lists the candidates (including 8471) with citations instead of
   guessing.
3. Bare HSN "0405" → rank 1: Butter, HSN 0405, GST 5% (exact-HSN
   detection; vector-only search missed this entirely).

Every request logs query, mode, latency, and top HSN. One `/ask`
round-trip after warm-up measured ~0.13s locally.

### Known limitations

- 21 test rows are exempt entries with no HSN; they count as HSN
  misses in the all-rows metrics even when the rate is right.
- The cross-encoder (`ms-marco-MiniLM-L-6-v2`) is trained on web
  passages, so its scores on legal tariff text are compressed; the
  final score therefore interpolates it with the fusion score, and
  `/ask` falls back to uncertainty on weak top matches like the
  laptop question.
- Rates are coarse (a handful of distinct values), so top-5 rate
  match rates look stronger than HSN retrieval quality alone.
- Goods only: services, place-of-supply, input tax credit, and
  individual situations are out of scope. Not tax advice.

## Notes

- Credentials live in `.env` (ignored by Git); `.env.example` shows the keys.
- Answers are extractive and cited by default; no paid API key is required. A future LLM provider plugs in behind `ANSWER_PROVIDER` without changing the API shape.
