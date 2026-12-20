"""Live tests for search (milestones 2 and 4).

Requires Postgres running (docker compose up -d) with gst_entries
loaded by ingestion/load.py.
"""

import re

from retrieval.search import search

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


def test_vector_results_ordered_by_descending_similarity():
    results = search("GST rate on butter", k=5, mode="vector")
    similarities = [row["similarity"] for row in results]
    assert similarities == sorted(similarities, reverse=True)


def test_hybrid_returns_five_ordered_results():
    results = search("GST rate on butter", k=5, mode="hybrid")
    assert len(results) == 5
    scores = [row["final_score"] for row in results]
    assert scores == sorted(scores, reverse=True)
    for row in results:
        assert "vector_rank" in row
        assert "fusion_score" in row
        assert "rerank_score" in row


def test_exact_hsn_query_returns_hsn_in_top5():
    # Fixed in M4 by exact-HSN handling in hybrid search (was xfail in M2).
    results = search(TEST_HSN, k=5)
    assert len(results) == 5
    assert any(TEST_HSN in _hsn_tokens(row["hsn"]) for row in results)
    assert TEST_HSN in _hsn_tokens(results[0]["hsn"])
