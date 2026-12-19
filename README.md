# GST RAG — Indian GST Goods Rates with Citations

A production-style retrieval-augmented generation (RAG) project that answers
Indian GST **goods-rate** questions with citations.

Milestone 1 covers only ingestion: downloading the rate table, embedding it
locally, and loading it into Postgres with pgvector. There is no search, API,
UI, or LLM yet.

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

## Notes

- Credentials live in `.env` (ignored by Git); `.env.example` shows the keys.
- Later milestones may add search and answers; no Muse API is used yet.
