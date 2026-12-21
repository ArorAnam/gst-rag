"""API tests with stubbed search/DB (no live LLM, key, or database)."""

from fastapi.testclient import TestClient

import api.main as main

BUTTER = {
    "description": "Butter and other fats and oils derived from milk",
    "hsn": "0405", "gst_rate": 5.0, "cgst": 2.5, "sgst": 2.5, "igst": 5.0,
    "notification": "9/2025-Central Tax (Rate)", "schedule": "I",
    "serial_no": "7", "final_score": 6.5, "similarity": 0.7,
    "exact_hsn_match": False,
}


def _stub_search(query, k=5, mode="hybrid"):
    return [dict(BUTTER) for _ in range(k)]


def test_health_ok(monkeypatch):
    monkeypatch.setattr(main, "get_entry_count", lambda: 1541)
    with TestClient(main.app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "entries": 1541}


def test_search_shape(monkeypatch):
    monkeypatch.setattr(main, "hybrid_search", _stub_search)
    with TestClient(main.app) as client:
        resp = client.post("/search", json={"query": "GST rate on butter", "k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "GST rate on butter"
    assert len(body["results"]) == 5
    first = body["results"][0]
    for field in ("description", "hsn", "gst_rate", "cgst", "sgst",
                  "igst", "notification", "schedule", "serial_no", "score"):
        assert field in first
    assert first["hsn"] == "0405"


def test_ask_contains_citation(monkeypatch):
    monkeypatch.setattr(main, "hybrid_search", _stub_search)
    with TestClient(main.app) as client:
        resp = client.post("/ask", json={"query": "GST rate on butter"})
    assert resp.status_code == 200
    body = resp.json()
    assert "0405" in body["answer"]
    assert "9/2025-Central Tax (Rate)" in body["answer"]
    assert body["citations"]
    assert "0405" in body["citations"][0]
    assert "not tax advice" in body["scope_note"]


def test_empty_query_clean_4xx(monkeypatch):
    monkeypatch.setattr(main, "hybrid_search", _stub_search)
    with TestClient(main.app) as client:
        for path in ("/search", "/ask"):
            resp = client.post(path, json={"query": "   "})
            assert resp.status_code == 422
            assert "empty" in resp.json()["detail"].lower()
            assert "Traceback" not in resp.text
