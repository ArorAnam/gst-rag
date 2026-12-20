"""Load data/raw/rate_table.csv into Postgres + pgvector.

Source columns (inspected 2026-12-19):
  entry_id, schedule, sno, hsn, description, gst_rate, cgst_rate,
  sgst_rate, igst_rate, source, effective_from, amended_by,
  previous_gst_rate, change_note

Mapping to gst_entries:
  id <- entry_id, serial_no <- sno, notification <- source,
  start_date <- effective_from,
  change_notes <- change_note + amended_by + previous_gst_rate

Embeds description + HSN + rate with all-MiniLM-L6-v2 (384 dims)
in batches and upserts on id so re-running does not duplicate rows.
Prints inserted and updated counts.
"""

import os
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "rate_table.csv"
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 64

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS gst_entries (
    id TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    hsn TEXT,
    gst_rate DOUBLE PRECISION,
    cgst DOUBLE PRECISION,
    sgst DOUBLE PRECISION,
    igst DOUBLE PRECISION,
    schedule TEXT,
    serial_no TEXT,
    notification TEXT,
    start_date DATE,
    change_notes TEXT,
    embedding vector(384),
    search_text TEXT
);
"""

UPSERT_SQL = """
INSERT INTO gst_entries (
    id, description, hsn, gst_rate, cgst, sgst, igst, schedule,
    serial_no, notification, start_date, change_notes, embedding, search_text
) VALUES (
    %(id)s, %(description)s, %(hsn)s, %(gst_rate)s, %(cgst)s, %(sgst)s,
    %(igst)s, %(schedule)s, %(serial_no)s, %(notification)s, %(start_date)s,
    %(change_notes)s, %(embedding)s, %(search_text)s
)
ON CONFLICT (id) DO UPDATE SET
    description = EXCLUDED.description,
    hsn = EXCLUDED.hsn,
    gst_rate = EXCLUDED.gst_rate,
    cgst = EXCLUDED.cgst,
    sgst = EXCLUDED.sgst,
    igst = EXCLUDED.igst,
    schedule = EXCLUDED.schedule,
    serial_no = EXCLUDED.serial_no,
    notification = EXCLUDED.notification,
    start_date = EXCLUDED.start_date,
    change_notes = EXCLUDED.change_notes,
    embedding = EXCLUDED.embedding,
    search_text = EXCLUDED.search_text
RETURNING (xmax = 0) AS is_insert;
"""


def clean_text(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def clean_float(value: object) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def clean_date(value: object) -> str | None:
    text = clean_text(value)
    if text is None:
        return None
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date().isoformat()


def build_change_notes(row: pd.Series) -> str | None:
    parts: list[str] = []
    note = clean_text(row.get("change_note"))
    if note:
        parts.append(note)
    amended_by = clean_text(row.get("amended_by"))
    if amended_by:
        parts.append(f"Amended by: {amended_by}")
    previous = clean_text(row.get("previous_gst_rate"))
    if previous:
        parts.append(f"Previous GST rate: {previous}")
    return " | ".join(parts) if parts else None


def build_search_text(description: str, hsn: str | None, gst_rate: float | None) -> str:
    parts = [description]
    if hsn:
        parts.append(f"HSN: {hsn}")
    if gst_rate is not None:
        parts.append(f"GST rate: {gst_rate:g}%")
    return " | ".join(parts)


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise SystemExit("DATABASE_URL is not set (copy .env.example to .env)")

    if not CSV_PATH.exists():
        raise SystemExit(f"Missing {CSV_PATH} - run ingestion/download.py first")

    df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
    print(f"Loaded {len(df)} rows from {CSV_PATH.name}")
    print(f"CSV columns: {list(df.columns)}")

    records: list[dict] = []
    search_texts: list[str] = []
    for _, row in df.iterrows():
        entry_id = clean_text(row.get("entry_id"))
        description = clean_text(row.get("description")) or ""
        if not entry_id:
            continue
        hsn = clean_text(row.get("hsn"))
        gst_rate = clean_float(row.get("gst_rate"))
        search_text = build_search_text(description, hsn, gst_rate)
        search_texts.append(search_text)
        records.append(
            {
                "id": entry_id,
                "description": description,
                "hsn": hsn,
                "gst_rate": gst_rate,
                "cgst": clean_float(row.get("cgst_rate")),
                "sgst": clean_float(row.get("sgst_rate")),
                "igst": clean_float(row.get("igst_rate")),
                "schedule": clean_text(row.get("schedule")),
                "serial_no": clean_text(row.get("sno")),
                "notification": clean_text(row.get("source")),
                "start_date": clean_date(row.get("effective_from")),
                "change_notes": build_change_notes(row),
                "search_text": search_text,
            }
        )

    print(f"Embedding {len(search_texts)} texts with {MODEL_NAME} (batch_size={BATCH_SIZE})...")
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        search_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    if embeddings.shape[1] != 384:
        raise SystemExit(f"Expected 384-dim embeddings, got shape {embeddings.shape}")

    inserted = 0
    updated = 0
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
        conn.commit()
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(CREATE_SQL)
            # Text-search indexes for hybrid retrieval (M4). Data is
            # unchanged; creation is idempotent like the table itself.
            cur.execute(
                "CREATE INDEX IF NOT EXISTS gst_entries_fts_idx ON gst_entries "
                "USING GIN (to_tsvector('english', coalesce(search_text, '') "
                "|| ' ' || coalesce(description, '')))"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS gst_entries_search_text_trgm_idx "
                "ON gst_entries USING GIN (search_text gin_trgm_ops)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS gst_entries_description_trgm_idx "
                "ON gst_entries USING GIN (description gin_trgm_ops)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS gst_entries_hsn_trgm_idx "
                "ON gst_entries USING GIN (hsn gin_trgm_ops)"
            )
            for record, embedding in zip(records, embeddings):
                cur.execute(UPSERT_SQL, {**record, "embedding": embedding})
                is_insert = cur.fetchone()[0]
                if is_insert:
                    inserted += 1
                else:
                    updated += 1
        conn.commit()

    print(f"Inserted: {inserted}")
    print(f"Updated: {updated}")
    print(f"Total processed: {inserted + updated}")


if __name__ == "__main__":
    main()
