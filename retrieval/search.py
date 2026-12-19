"""Vector-only search over gst_entries (milestone 2).

Embeds the query with the same model used at ingestion
(all-MiniLM-L6-v2, 384 dims) and runs a pgvector cosine-distance
query (embedding <=> query_vector). Returns the top-k rows with a
similarity score (1 - cosine distance).

Connection config is reused from the project .env via DATABASE_URL,
exactly as in ingestion/load.py. No credentials are duplicated here.

CLI:
    uv run python -m retrieval.search "what is the GST rate on butter"
"""

import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "all-MiniLM-L6-v2"

SEARCH_SQL = """
SELECT
    description,
    hsn,
    gst_rate,
    cgst,
    sgst,
    igst,
    notification,
    schedule,
    serial_no,
    1 - (embedding <=> %(query_vector)s) AS similarity
FROM gst_entries
ORDER BY embedding <=> %(query_vector)s
LIMIT %(k)s;
"""

_model: SentenceTransformer | None = None


class DatabaseConnectionError(RuntimeError):
    """Raised when Postgres cannot be reached."""


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _database_url() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise DatabaseConnectionError(
            "DATABASE_URL is not set. Copy .env.example to .env and try again."
        )
    return url


def _run_query(conn, query_vector, k: int) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(SEARCH_SQL, {"query_vector": query_vector, "k": int(k)})
        rows = cur.fetchall()
    for row in rows:
        row["similarity"] = float(row["similarity"])
    return rows


def _connect():
    try:
        conn = psycopg.connect(_database_url())
    except DatabaseConnectionError:
        raise
    except psycopg.Error as exc:
        raise DatabaseConnectionError(
            "Could not connect to the database. "
            "Check that Postgres is running (docker compose up -d) "
            "and that DATABASE_URL in .env is correct."
        ) from exc
    register_vector(conn)
    return conn


def search(query: str, k: int = 5) -> list[dict]:
    """Return the top-k gst_entries most similar to query.

    Each result is a dict with description, hsn, gst_rate, cgst, sgst,
    igst, notification, schedule, serial_no and similarity (higher is
    more similar), ordered by descending similarity.
    """
    if query is None or not str(query).strip():
        raise ValueError("Query must not be empty. Please provide a search query.")
    if k is None or int(k) < 1:
        raise ValueError("k must be a positive integer.")

    query_vector = _get_model().encode([str(query)], convert_to_numpy=True)[0]

    try:
        with _connect() as conn:
            return _run_query(conn, query_vector, int(k))
    except DatabaseConnectionError:
        raise
    except psycopg.Error as exc:
        raise DatabaseConnectionError(
            "Could not connect to the database. "
            "Check that Postgres is running (docker compose up -d) "
            "and that DATABASE_URL in .env is correct."
        ) from exc


def search_many(queries: list[str], k: int = 5) -> list[list[dict]]:
    """Search for many queries reusing one model and one connection.

    Uses the same SEARCH_SQL and ranking as search(); only the model
    loading, query encoding (batched) and DB connection are shared.
    """
    if k is None or int(k) < 1:
        raise ValueError("k must be a positive integer.")
    cleaned = [str(q) for q in queries]
    for q in cleaned:
        if not q.strip():
            raise ValueError("Query must not be empty. Please provide a search query.")
    if not cleaned:
        return []

    vectors = _get_model().encode(cleaned, batch_size=64, convert_to_numpy=True)
    try:
        with _connect() as conn:
            return [_run_query(conn, vector, int(k)) for vector in vectors]
    except DatabaseConnectionError:
        raise
    except psycopg.Error as exc:
        raise DatabaseConnectionError(
            "Could not connect to the database. "
            "Check that Postgres is running (docker compose up -d) "
            "and that DATABASE_URL in .env is correct."
        ) from exc


def _format_rate(value: object) -> str:
    if value is None:
        return "-"
    return f"{float(value):g}%"


def print_results(query: str, results: list[dict]) -> None:
    print(f'Query: "{query}"')
    print()
    header = f"{'#':<3} {'Score':<7} {'GST':<7} {'HSN':<22} {'Schedule':<9} {'Serial':<8} Description"
    print(header)
    print("-" * len(header))
    for rank, row in enumerate(results, start=1):
        description = (row.get("description") or "").replace("\n", " ").strip()
        if len(description) > 60:
            description = description[:57] + "..."
        print(
            f"{rank:<3} {row['similarity']:<7.4f} "
            f"{_format_rate(row.get('gst_rate')):<7} "
            f"{(row.get('hsn') or '-'):<22} "
            f"{(row.get('schedule') or '-'):<9} "
            f"{(row.get('serial_no') or '-'):<8} "
            f"{description}"
        )
    print()
    print("Details (CGST / SGST / IGST, notification):")
    for rank, row in enumerate(results, start=1):
        print(
            f"  {rank}. CGST {_format_rate(row.get('cgst'))} / "
            f"SGST {_format_rate(row.get('sgst'))} / "
            f"IGST {_format_rate(row.get('igst'))} | "
            f"{row.get('notification') or '-'}"
        )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    query = " ".join(args).strip()
    if not query:
        print(
            "Error: Query must not be empty.\n"
            'Usage: uv run python -m retrieval.search "what is the GST rate on butter"',
            file=sys.stderr,
        )
        return 2
    try:
        results = search(query, k=5)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except DatabaseConnectionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not results:
        print("No results found.")
        return 0
    print_results(query, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
