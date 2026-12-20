"""Search over gst_entries: vector-only (v1) and hybrid (v2).

Modes:
  vector  Original v1 behaviour: embed the raw query with
          all-MiniLM-L6-v2 and order by pgvector cosine distance.
          Ranking is unchanged so the M3 baseline stays reproducible.
  hybrid  Default for the CLI. Candidate generation combines:
            - vector candidates (top 20) embedded from the query's
              content words (question filler removed, which otherwise
              dilutes short queries such as "tax on a laptop computer"),
            - lexical candidates (top 20) from Postgres full-text
              search plus pg_trgm word similarity over
              description/search_text (helps spelling/Hinglish forms),
            - exact-HSN candidates when a code is detected.
          Candidates are merged with Reciprocal Rank Fusion, the
          merged top 20 is reranked with the local cross-encoder
          cross-encoder/ms-marco-MiniLM-L-6-v2, and exact HSN matches
          are pinned ahead of the reranked list. The reranker is
          loaded once per process and cached by sentence-transformers
          under the Hugging Face cache (~/.cache/huggingface by
          default, overridable with HF_HOME); the first hybrid call
          in a process pays that load/download cost.

Connection config is reused from the project .env via DATABASE_URL,
exactly as in ingestion/load.py. No credentials are duplicated here.

CLI:
    uv run python -m retrieval.search "GST rate on butter"          # hybrid
    uv run python -m retrieval.search --mode vector "GST rate on butter"
    uv run python -m retrieval.search --debug "0405"
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from sentence_transformers import CrossEncoder, SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_K = 20
RRF_K = 60

_FIELDS = (
    "id, description, hsn, gst_rate, cgst, sgst, igst, "
    "notification, schedule, serial_no, search_text"
)

VECTOR_SQL = f"""
SELECT {_FIELDS},
    1 - (embedding <=> %(query_vector)s) AS similarity
FROM gst_entries
ORDER BY embedding <=> %(query_vector)s
LIMIT %(k)s;
"""

_FTS_EXPR = (
    "to_tsvector('english', coalesce(search_text, '') || ' ' || coalesce(description, ''))"
)

LEXICAL_SQL = f"""
SELECT {_FIELDS},
    ts_rank_cd({_FTS_EXPR}, plainto_tsquery('english', %(content)s)) AS lexical_score,
    word_similarity(%(content)s, coalesce(search_text, '')) AS trgm_score
FROM gst_entries
WHERE {_FTS_EXPR} @@ plainto_tsquery('english', %(content)s)
   OR word_similarity(%(content)s, coalesce(search_text, '')) > 0.12
   OR word_similarity(%(content)s, coalesce(description, '')) > 0.12
ORDER BY (
    ts_rank_cd({_FTS_EXPR}, plainto_tsquery('english', %(content)s))
    + word_similarity(%(content)s, coalesce(search_text, ''))
) DESC
LIMIT %(k)s;
"""

EXACT_HSN_SQL = f"""
SELECT {_FIELDS} FROM gst_entries
WHERE hsn ILIKE %(pattern)s
LIMIT 25;
"""

INDEX_SQL = [
    "CREATE EXTENSION IF NOT EXISTS pg_trgm",
    f"CREATE INDEX IF NOT EXISTS gst_entries_fts_idx ON gst_entries USING GIN ({_FTS_EXPR})",
    "CREATE INDEX IF NOT EXISTS gst_entries_search_text_trgm_idx "
    "ON gst_entries USING GIN (search_text gin_trgm_ops)",
    "CREATE INDEX IF NOT EXISTS gst_entries_description_trgm_idx "
    "ON gst_entries USING GIN (description gin_trgm_ops)",
    "CREATE INDEX IF NOT EXISTS gst_entries_hsn_trgm_idx "
    "ON gst_entries USING GIN (hsn gin_trgm_ops)",
]

_model: SentenceTransformer | None = None
_reranker: CrossEncoder | None = None
_reranker_load_seconds: float | None = None
_indexes_ready = False

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "how", "much",
    "many", "does", "do", "did", "on", "for", "of", "in", "under", "to",
    "and", "or", "me", "tell", "please", "today", "attract", "applicable",
    "gst", "tax", "rate", "rates", "hsn", "kitna", "kya", "hai", "h",
    "bhai", "mere", "shop", "mein", "pe", "ka", "ki", "ke", "ab", "bill",
    "mein", "kya", "dal", "dalu", "lega", "lagega", "batao", "pls", "jaldi",
}


class DatabaseConnectionError(RuntimeError):
    """Raised when Postgres cannot be reached."""


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _get_reranker() -> CrossEncoder:
    global _reranker, _reranker_load_seconds
    if _reranker is None:
        start = time.perf_counter()
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
        _reranker_load_seconds = time.perf_counter() - start
    return _reranker


def reranker_load_seconds() -> float | None:
    return _reranker_load_seconds


def _database_url() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise DatabaseConnectionError(
            "DATABASE_URL is not set. Copy .env.example to .env and try again."
        )
    return url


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


def _db_error() -> DatabaseConnectionError:
    return DatabaseConnectionError(
        "Could not connect to the database. "
        "Check that Postgres is running (docker compose up -d) "
        "and that DATABASE_URL in .env is correct."
    )


def ensure_search_indexes(conn) -> None:
    """Create FTS/trigram indexes if missing (idempotent, data unchanged)."""
    global _indexes_ready
    if _indexes_ready:
        return
    with conn.cursor() as cur:
        for statement in INDEX_SQL:
            cur.execute(statement)
    conn.commit()
    _indexes_ready = True


def content_query(query: str) -> str:
    """Query with question filler removed; bare codes/digits are kept."""
    words = re.findall(r"[a-z0-9]+", str(query).lower())
    kept = [w for w in words if w.isdigit() or w not in _STOPWORDS]
    return " ".join(kept) if kept else str(query).strip()


def detect_hsn_codes(query: str) -> list[str]:
    """Detect a bare or clearly stated HSN code, preserving leading zeros.

    General rules only: an explicit "HSN ..." label, a query that is
    just a code, or a 4-8 digit token in a short query (<=5 words).
    Codes are returned as digit strings (spaces removed), never ints,
    so 0405 stays 0405.
    """
    text = str(query)
    codes: list[str] = []

    def _add(raw: str) -> None:
        code = re.sub(r"\s+", "", raw)
        if code.isdigit() and len(code) in (4, 6, 8) and code not in codes:
            codes.append(code)

    for match in re.finditer(
        r"(?i)\bhsn\s*(?:code)?\s*[:\-]?\s*(\d[\d\s]{3,12}\d|\d{4,8})", text
    ):
        _add(match.group(1))
    stripped = text.strip()
    if re.fullmatch(r"[\d\s]+", stripped):
        _add(stripped)
    if len(stripped.split()) <= 5:
        for token in re.findall(r"\b\d{4,8}\b", stripped):
            # Skip sub-tokens of a longer spaced code (e.g. 2201 in
            # "2201 90 10", already captured as 22019010).
            if any(len(c) > len(token) and c.startswith(token) for c in codes):
                continue
            _add(token)
    return codes


_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_SPLIT_RE = re.compile(r"[,;/]|\bor\b", re.IGNORECASE)


def _hsn_tokens(value: object) -> set[str]:
    if value is None:
        return set()
    text = _BRACKET_RE.sub(" ", str(value).strip().lower())
    tokens = set()
    for part in _SPLIT_RE.split(text):
        token = re.sub(r"\s+", "", part.strip())
        if token:
            tokens.add(token)
    return tokens


def reciprocal_rank_fusion(
    ranked_lists: list[list], rrf_k: int = RRF_K
) -> list[tuple]:
    """Fuse ranked key lists: score = sum of 1 / (rrf_k + rank)."""
    scores: dict = {}
    for ranked in ranked_lists:
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], str(item[0])))


def _vector_rows(conn, query_vector, k: int) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(VECTOR_SQL, {"query_vector": query_vector, "k": int(k)})
        rows = cur.fetchall()
    for row in rows:
        row["similarity"] = float(row["similarity"])
    return rows


def _vector_search(conn, query: str, k: int) -> list[dict]:
    vector = _get_model().encode([query], convert_to_numpy=True)[0]
    results = _vector_rows(conn, vector, k)
    for rank, row in enumerate(results, start=1):
        row.update(
            vector_rank=rank, lexical_rank=None, fusion_score=None,
            rerank_score=None, exact_hsn_match=False, search_mode="vector",
        )
    return results


def _hybrid_search(conn, query: str, k: int) -> list[dict]:
    ensure_search_indexes(conn)
    content = content_query(query)
    codes = detect_hsn_codes(query)
    code_set = set(codes)

    vector = _get_model().encode([content], convert_to_numpy=True)[0]
    vector_rows = _vector_rows(conn, vector, CANDIDATE_K)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(LEXICAL_SQL, {"content": content, "k": CANDIDATE_K})
        lexical_rows = cur.fetchall()

    exact_rows: list[dict] = []
    for code in codes:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(EXACT_HSN_SQL, {"pattern": f"%{code}%"})
            for row in cur.fetchall():
                if code_set & _hsn_tokens(row.get("hsn")):
                    exact_rows.append(row)

    fused = reciprocal_rank_fusion(
        [[r["id"] for r in vector_rows], [r["id"] for r in lexical_rows]]
    )
    fusion_scores = dict(fused)

    merged: dict[str, dict] = {}
    for rank, row in enumerate(vector_rows, start=1):
        entry = dict(row)
        entry["vector_rank"] = rank
        entry["lexical_rank"] = None
        merged[entry["id"]] = entry
    for rank, row in enumerate(lexical_rows, start=1):
        entry = merged.get(row["id"])
        if entry is None:
            entry = dict(row)
            entry["vector_rank"] = None
            entry["similarity"] = 0.0
            merged[entry["id"]] = entry
        entry["lexical_rank"] = rank
        entry["lexical_score"] = float(row.get("lexical_score") or 0)
        entry["trgm_score"] = float(row.get("trgm_score") or 0)
    for row in exact_rows:
        if row["id"] not in merged:
            entry = dict(row)
            entry.update(vector_rank=None, lexical_rank=None, similarity=0.0)
            merged[entry["id"]] = entry

    for entry in merged.values():
        entry["fusion_score"] = fusion_scores.get(entry["id"], 0.0)
        entry["exact_hsn_match"] = bool(code_set & _hsn_tokens(entry.get("hsn")))
        entry["search_mode"] = "hybrid"

    pool = sorted(
        merged.values(),
        key=lambda r: (not r["exact_hsn_match"], -r["fusion_score"], str(r["id"])),
    )[:CANDIDATE_K]
    # Exact matches outside the fusion top 20 still join the rerank pool.
    in_pool = {r["id"] for r in pool}
    pool.extend(r for r in merged.values() if r["exact_hsn_match"] and r["id"] not in in_pool)

    if pool:
        # Rerank against the content query: question filler ("tax on a",
        # "what is the GST rate") is noise to a passage ranker as well.
        pairs = [(content, r.get("search_text") or r.get("description") or "") for r in pool]
        scores = _get_reranker().predict(pairs)
        for row, score in zip(pool, scores):
            row["rerank_score"] = float(score)

    # Final score interpolates the cross-encoder with the fusion signal:
    # on out-of-domain legal text the cross-encoder logits are compressed,
    # so the retrieval ranks still carry useful ordering information.
    for row in pool:
        row["final_score"] = (row.get("rerank_score") or 0.0) + 10.0 * row["fusion_score"]

    pool.sort(
        key=lambda r: (not r["exact_hsn_match"], -r["final_score"])
    )
    return pool[: int(k)]


def search(query: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
    """Return the top-k gst_entries for query.

    mode="vector" reproduces v1 ranking; mode="hybrid" (CLI default)
    fuses vector + lexical candidates and reranks with a cross-encoder.
    Results carry debug fields: vector_rank, lexical_rank,
    fusion_score, rerank_score and exact_hsn_match.
    """
    if query is None or not str(query).strip():
        raise ValueError("Query must not be empty. Please provide a search query.")
    if k is None or int(k) < 1:
        raise ValueError("k must be a positive integer.")
    if mode not in ("vector", "hybrid"):
        raise ValueError("mode must be 'vector' or 'hybrid'.")

    try:
        with _connect() as conn:
            if mode == "vector":
                return _vector_search(conn, str(query), int(k))
            return _hybrid_search(conn, str(query), int(k))
    except DatabaseConnectionError:
        raise
    except psycopg.Error as exc:
        raise _db_error() from exc


def search_many(
    queries: list[str], k: int = 5, mode: str = "vector"
) -> list[list[dict]]:
    """Search many queries reusing one model (and reranker) instance."""
    if k is None or int(k) < 1:
        raise ValueError("k must be a positive integer.")
    if mode not in ("vector", "hybrid"):
        raise ValueError("mode must be 'vector' or 'hybrid'.")
    cleaned = [str(q) for q in queries]
    for q in cleaned:
        if not q.strip():
            raise ValueError("Query must not be empty. Please provide a search query.")
    if not cleaned:
        return []
    if mode == "hybrid":
        return [search(q, k=int(k), mode="hybrid") for q in cleaned]

    vectors = _get_model().encode(cleaned, batch_size=64, convert_to_numpy=True)
    try:
        with _connect() as conn:
            all_rows = []
            for vector in vectors:
                rows = _vector_rows(conn, vector, int(k))
                for rank, row in enumerate(rows, start=1):
                    row.update(
                        vector_rank=rank, lexical_rank=None, fusion_score=None,
                        rerank_score=None, exact_hsn_match=False,
                        search_mode="vector",
                    )
                all_rows.append(rows)
            return all_rows
    except DatabaseConnectionError:
        raise
    except psycopg.Error as exc:
        raise _db_error() from exc


# Backwards-compatible alias used by milestone-3 code.
_run_query = _vector_rows


def _format_rate(value: object) -> str:
    if value is None:
        return "-"
    return f"{float(value):g}%"


def print_results(query: str, results: list[dict], debug: bool = False) -> None:
    print(f'Query: "{query}"')
    print()
    header = f"{'#':<3} {'Score':<8} {'GST':<7} {'HSN':<22} {'Schedule':<9} {'Serial':<8} Description"
    print(header)
    print("-" * len(header))
    for rank, row in enumerate(results, start=1):
        description = (row.get("description") or "").replace("\n", " ").strip()
        if len(description) > 60:
            description = description[:57] + "..."
        score = row.get("final_score")
        if score is None:
            score = row.get("rerank_score")
        if score is None:
            score = row.get("similarity", 0.0)
        print(
            f"{rank:<3} {float(score):<8.4f} "
            f"{_format_rate(row.get('gst_rate')):<7} "
            f"{(row.get('hsn') or '-'):<22} "
            f"{(row.get('schedule') or '-'):<9} "
            f"{(row.get('serial_no') or '-'):<8} "
            f"{description}"
        )
        if debug:
            print(
                f"    debug: vector_rank={row.get('vector_rank')} "
                f"lexical_rank={row.get('lexical_rank')} "
                f"fusion={row.get('fusion_score')} "
                f"rerank={row.get('rerank_score')} "
                f"vector_similarity={row.get('similarity')} "
                f"exact_hsn={row.get('exact_hsn_match')}"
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
    parser = argparse.ArgumentParser(prog="retrieval.search")
    parser.add_argument("--mode", choices=["vector", "hybrid"], default="hybrid")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("query", nargs="*")
    args = parser.parse_args(argv)

    query = " ".join(args.query).strip()
    if not query:
        print(
            "Error: Query must not be empty.\n"
            'Usage: uv run python -m retrieval.search "what is the GST rate on butter"',
            file=sys.stderr,
        )
        return 2
    try:
        results = search(query, k=5, mode=args.mode)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except DatabaseConnectionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not results:
        print("No results found.")
        return 0
    print_results(query, results, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
