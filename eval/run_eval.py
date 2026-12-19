"""Evaluation harness for vector-only search (v1, milestone 3).

Loads all rows from data/raw/test.csv, runs the existing vector-only
search (retrieval.search.search_many, same SQL/ranking as search())
for every question with k=5, and reports:

  - Recall@1: expected HSN is the top result
  - Recall@5: expected HSN appears anywhere in the top 5
  - MRR: mean reciprocal rank of the expected HSN
  - Top-1 exact GST-rate accuracy
  - Top-5 exact GST-rate match rate (any of the top 5 has the exact rate)

Test file fields (inspected from data/raw/test.csv, not assumed):
  question = prompt, expected HSN = hsn, expected GST rate = gst_rate.

HSN handling (comparison only; stored values are never rewritten):
  HSNs are kept as strings throughout, so leading zeros such as 0405
  are preserved (no integer conversion). normalize_hsn() lowercases,
  drops bracketed notes (e.g. "9603 [other than ...]" -> "9603"),
  splits on commas/semicolons/slashes and the word "or", and removes
  internal spaces inside a code (e.g. "2201 90 10" -> "22019010").
  A match requires an identical normalized token in both the expected
  and returned HSN. Chapter/range values are NOT expanded: a returned
  chapter token such as "84" (from "84, 85 or 94") does not count as a
  match for expected "8471", and a range token such as "5305to5308"
  only matches the identical range token. A broad token counts only
  when the test label itself uses that exact token (e.g. expected
  "28 or 38" matching returned "28 or 38"). Rows whose expected HSN is
  empty (21 exempt rows) cannot match on HSN and count as HSN misses;
  they still count toward the rate metrics.

Outputs:
  eval/results/vector_v1.json
  eval/results/vector_v1_failures.csv (expected HSN not in top 5)

Run: uv run python -m eval.run_eval
"""

import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from retrieval.search import MODEL_NAME, search_many

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = PROJECT_ROOT / "data" / "raw" / "test.csv"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
JSON_PATH = RESULTS_DIR / "vector_v1.json"
FAILURES_PATH = RESULTS_DIR / "vector_v1_failures.csv"
K = 5

_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_SPLIT_RE = re.compile(r"[,;/]|\bor\b", re.IGNORECASE)


def normalize_hsn(value: object) -> set[str]:
    """Normalize an HSN value to a set of comparable tokens.

    Preserves leading zeros (string-only handling). Internal spaces
    inside a code are removed so "2201 90 10" and "22019010" compare
    equal. Ranges keep their endpoints joined (e.g. "5305to5308") and
    are never expanded. Returns an empty set for empty/None input.
    """
    if value is None:
        return set()
    text = str(value).strip().lower()
    if not text:
        return set()
    text = _BRACKET_RE.sub(" ", text)
    tokens: set[str] = set()
    for part in _SPLIT_RE.split(text):
        token = re.sub(r"\s+", "", part.strip())
        if token:
            tokens.add(token)
    return tokens


def hsn_rank(expected_hsn: object, results: list[dict]) -> int | None:
    """1-based rank of the first result exactly matching expected HSN, else None."""
    expected = normalize_hsn(expected_hsn)
    if not expected:
        return None
    for rank, row in enumerate(results, start=1):
        if expected & normalize_hsn(row.get("hsn")):
            return rank
    return None


def _rate(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def rate_matches(expected_rate: object, returned_rate: object) -> bool:
    expected = _rate(expected_rate)
    returned = _rate(returned_rate)
    if expected is None or returned is None:
        return False
    return abs(expected - returned) < 1e-9


def compute_metrics(records: list[dict]) -> dict:
    """Compute metrics over records.

    Each record: {expected_hsn, expected_rate, results: [{hsn, gst_rate, ...}]}.
    All denominators are the number of records, including rows with an
    empty expected HSN (counted as HSN misses; see module docstring).
    """
    n = len(records)
    if n == 0:
        return {
            "row_count": 0,
            "recall_at_1": 0.0,
            "recall_at_5": 0.0,
            "mrr": 0.0,
            "top1_exact_rate_accuracy": 0.0,
            "top5_exact_rate_match_rate": 0.0,
        }
    hits_at_1 = 0
    hits_at_5 = 0
    reciprocal_rank_sum = 0.0
    top1_rate_hits = 0
    top5_rate_hits = 0
    for record in records:
        results = record["results"]
        rank = hsn_rank(record["expected_hsn"], results)
        if rank == 1:
            hits_at_1 += 1
        if rank is not None:
            hits_at_5 += 1
            reciprocal_rank_sum += 1.0 / rank
        if results and rate_matches(record["expected_rate"], results[0].get("gst_rate")):
            top1_rate_hits += 1
        if any(rate_matches(record["expected_rate"], r.get("gst_rate")) for r in results):
            top5_rate_hits += 1
    return {
        "row_count": n,
        "recall_at_1": hits_at_1 / n,
        "recall_at_5": hits_at_5 / n,
        "mrr": reciprocal_rank_sum / n,
        "top1_exact_rate_accuracy": top1_rate_hits / n,
        "top5_exact_rate_match_rate": top5_rate_hits / n,
    }


def load_test_rows(path: Path = TEST_CSV) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [
            {
                "question": row["prompt"],
                "expected_hsn": row["hsn"],
                "expected_rate": row["gst_rate"],
                "entry_id": row.get("entry_id", ""),
            }
            for row in reader
        ]


def _join(values: list) -> str:
    return " | ".join("" if v is None else str(v) for v in values)


def main() -> int:
    rows = load_test_rows()
    print(f"Loaded {len(rows)} test questions from {TEST_CSV.name}")

    start = time.perf_counter()
    all_results = search_many([r["question"] for r in rows], k=K)
    runtime = time.perf_counter() - start

    records = []
    failures = []
    for row, results in zip(rows, all_results):
        record = {
            "expected_hsn": row["expected_hsn"],
            "expected_rate": row["expected_rate"],
            "results": results,
        }
        records.append(record)
        if hsn_rank(row["expected_hsn"], results) is None:
            failures.append((row, results))

    metrics = compute_metrics(records)
    timestamp = datetime.now(timezone.utc).isoformat()

    payload = {
        "search_type": "vector_only",
        "model_name": MODEL_NAME,
        "k": K,
        "row_count": metrics["row_count"],
        "hsn_evaluable_count": sum(1 for r in rows if normalize_hsn(r["expected_hsn"])),
        "metrics": {
            "recall_at_1": metrics["recall_at_1"],
            "recall_at_5": metrics["recall_at_5"],
            "mrr": metrics["mrr"],
            "top1_exact_rate_accuracy": metrics["top1_exact_rate_accuracy"],
            "top5_exact_rate_match_rate": metrics["top5_exact_rate_match_rate"],
        },
        "failures_count": len(failures),
        "timestamp": timestamp,
        "runtime_seconds": round(runtime, 3),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with FAILURES_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "question",
                "expected_hsn",
                "expected_gst_rate",
                "entry_id",
                "top1_hsn",
                "top1_gst_rate",
                "top1_similarity",
                "top5_hsns",
                "top5_gst_rates",
                "top5_similarities",
            ]
        )
        for row, results in failures:
            top1 = results[0] if results else {}
            writer.writerow(
                [
                    row["question"],
                    row["expected_hsn"],
                    row["expected_rate"],
                    row["entry_id"],
                    top1.get("hsn") or "",
                    top1.get("gst_rate") if top1.get("gst_rate") is not None else "",
                    f"{top1['similarity']:.4f}" if top1 else "",
                    _join([r.get("hsn") or "" for r in results]),
                    _join([r.get("gst_rate") for r in results]),
                    _join([f"{r['similarity']:.4f}" for r in results]),
                ]
            )

    m = payload["metrics"]
    print()
    print("Vector-only search v1 — evaluation summary")
    print("-" * 52)
    print(f"{'Questions evaluated':<32} {payload['row_count']}")
    print(f"{'Recall@1':<32} {m['recall_at_1']:.2%}")
    print(f"{'Recall@5':<32} {m['recall_at_5']:.2%}")
    print(f"{'MRR':<32} {m['mrr']:.4f}")
    print(f"{'Top-1 exact rate accuracy':<32} {m['top1_exact_rate_accuracy']:.2%}")
    print(f"{'Top-5 exact rate match rate':<32} {m['top5_exact_rate_match_rate']:.2%}")
    print(f"{'Failures (HSN not in top 5)':<32} {len(failures)}")
    print(f"{'Runtime (seconds)':<32} {runtime:.3f}")
    print("-" * 52)
    print(f"Wrote {JSON_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {FAILURES_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
