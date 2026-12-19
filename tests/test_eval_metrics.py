"""Unit tests for eval metrics and HSN normalization (no database).

Uses small synthetic examples with hand-computed expected values.
Imports only eval.run_eval's pure functions; the database and the
embedding model are never touched.
"""

from eval.run_eval import compute_metrics, hsn_rank, normalize_hsn, rate_matches


def _record(expected_hsn, expected_rate, results):
    return {
        "expected_hsn": expected_hsn,
        "expected_rate": expected_rate,
        "results": [{"hsn": h, "gst_rate": r} for h, r in results],
    }


# Four records with hand-computed outcomes:
#  1: HSN rank 1, top-1 rate hit, top-5 rate hit
#  2: HSN rank 2, top-1 rate hit, top-5 rate hit
#  3: HSN miss,    top-1 rate hit, top-5 rate hit
#  4: HSN rank 1, top-1 rate miss, top-5 rate miss
RECORDS = [
    _record("0405", "5.0", [("0405", 5.0), ("1804", 5.0)]),
    _record("8471", "18.0", [("8206", 18.0), ("8471", 18.0)]),
    _record("0903", "5.0", [("0405", 5.0), ("1804", 18.0), ("0905", 5.0)]),
    _record("4012", "18.0", [("4012", 5.0)]),
]


def test_recall_at_1():
    metrics = compute_metrics(RECORDS)
    assert metrics["recall_at_1"] == 2 / 4


def test_recall_at_5():
    metrics = compute_metrics(RECORDS)
    assert metrics["recall_at_5"] == 3 / 4


def test_mrr():
    metrics = compute_metrics(RECORDS)
    # (1/1 + 1/2 + 0 + 1/1) / 4
    assert metrics["mrr"] == 0.625


def test_top1_exact_rate_accuracy():
    metrics = compute_metrics(RECORDS)
    assert metrics["top1_exact_rate_accuracy"] == 3 / 4


def test_top5_exact_rate_match_rate():
    metrics = compute_metrics(RECORDS)
    assert metrics["top5_exact_rate_match_rate"] == 3 / 4


def test_rate_matches_is_exact():
    assert rate_matches("5.0", 5.0)
    assert rate_matches("0.25", 0.25)
    assert not rate_matches("5.0", 18.0)
    assert not rate_matches("5.0", None)
    assert not rate_matches("", 5.0)


def test_hsn_rank_positions():
    results = [{"hsn": "8206"}, {"hsn": "8471"}, {"hsn": "0405"}]
    assert hsn_rank("8471", results) == 2
    assert hsn_rank("0405", results) == 3
    assert hsn_rank("9999", results) is None


def test_normalize_preserves_leading_zeros():
    assert normalize_hsn("0405") == {"0405"}
    assert normalize_hsn(" 0405 ") == {"0405"}
    assert normalize_hsn("0505") == {"0505"}


def test_normalize_spacing_and_alternatives():
    assert normalize_hsn("2201 90 10") == {"22019010"}
    assert normalize_hsn("84, 85 or 94") == {"84", "85", "94"}
    assert normalize_hsn("84/85/94") == {"84", "85", "94"}
    assert normalize_hsn("28 or 38") == {"28", "38"}
    assert normalize_hsn("9603 [other than 9603 10 00]") == {"9603"}


def test_normalize_empty():
    assert normalize_hsn("") == set()
    assert normalize_hsn("   ") == set()
    assert normalize_hsn(None) == set()
    assert hsn_rank("", [{"hsn": "0405"}]) is None


def test_chapter_token_is_not_an_exact_hsn_match():
    # Returned chapter "84" must not count as a match for expected "8471".
    assert hsn_rank("8471", [{"hsn": "84, 85 or 94"}]) is None
    # But a label that itself uses the broad token does match exactly.
    assert hsn_rank("28 or 38", [{"hsn": "28 or 38"}]) == 1
    assert hsn_rank("84", [{"hsn": "84, 85 or 94"}]) == 1
