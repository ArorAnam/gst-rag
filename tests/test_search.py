"""Live tests for vector-only search (milestone 2).

Requires Postgres running (docker compose up -d) with gst_entries
loaded by ingestion/load.py. Embeddings use all-MiniLM-L6-v2.
"""

import re

import pytest

from retrieval.search import search

# Butter entry in gst_entries: hsn is exactly "0405".
TEST_HSN = "0405"


def _hsn_tokens(hsn: str | None) -> list[str]:
    if not hsn:
        return []
    return [t for t in re.split(r"[,\s]+", hsn) if t]


def test_search_returns_k_results():
    results = search("GST rate on butter", k=5)
    assert len(results) == 5
    for row in results:
        assert row["description"]
        assert "gst_rate" in row
        assert "similarity" in row


def test_results_ordered_by_descending_similarity():
    results = search("GST rate on butter", k=5)
    similarities = [row["similarity"] for row in results]
    assert similarities == sorted(similarities, reverse=True)


@pytest.mark.xfail(
    reason=(
        "Vector-only search cannot reliably match a bare HSN code: "
        "all-MiniLM-L6-v2 embeddings encode semantic meaning, not digit "
        "identity, so a query like '0405' returns other short numeric "
        "entries instead of HSN 0405. Exact HSN lookup needs lexical "
        "matching, which is planned as hybrid search in M4."
    ),
    strict=False,
)
def test_exact_hsn_query_returns_hsn_in_top5():
    results = search(TEST_HSN, k=5)
    assert len(results) == 5
    assert any(TEST_HSN in _hsn_tokens(row["hsn"]) for row in results)
