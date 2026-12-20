"""DB-free unit tests for hybrid helpers: HSN detection and RRF."""

from retrieval.search import content_query, detect_hsn_codes, reciprocal_rank_fusion


def test_detect_bare_hsn_preserves_leading_zero():
    assert detect_hsn_codes("0405") == ["0405"]
    assert detect_hsn_codes("0405")[0] != "405"


def test_detect_labelled_hsn():
    assert detect_hsn_codes("GST rate for HSN 0405") == ["0405"]
    assert detect_hsn_codes("other articles of wood (HSN 4421)") == ["4421"]
    assert detect_hsn_codes("HSN: 8471 computers") == ["8471"]


def test_detect_spaced_and_short_queries():
    assert detect_hsn_codes("2201 90 10") == ["22019010"]
    assert detect_hsn_codes("0405 butter") == ["0405"]


def test_detect_no_hsn():
    assert detect_hsn_codes("GST rate on butter") == []
    assert detect_hsn_codes("tax on a laptop computer") == []


def test_rrf_prefers_items_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], rrf_k=60)
    keys = [key for key, _ in fused]
    assert keys[0] in ("a", "b")
    assert set(keys) == {"a", "b", "c", "d"}
    scores = dict(fused)
    # b: ranks 2 and 1; a: ranks 1 and 2 -> equal RRF scores.
    assert scores["a"] == scores["b"]
    assert scores["a"] > scores["c"]


def test_rrf_single_list_order_and_scores():
    fused = reciprocal_rank_fusion([["x", "y"]], rrf_k=60)
    assert fused[0][0] == "x"
    assert fused[0][1] == 1 / 61
    assert fused[1][1] == 1 / 62


def test_content_query_removes_filler_keeps_content():
    assert content_query("tax on a laptop computer") == "laptop computer"
    assert "butter" in content_query("what is the GST rate on butter")
    assert content_query("0405") == "0405"
