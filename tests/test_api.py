"""API integration tests for the FastAPI workbench."""

from __future__ import annotations

from fastapi.testclient import TestClient

from mm_agent.api import app

client = TestClient(app)


def test_health_and_dashboard_html() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    home = client.get("/")
    assert home.status_code == 200
    assert "Adversarial Market-Making Workbench" in home.text


def test_tournament_endpoint_returns_valid_trace_and_invariants() -> None:
    resp = client.post(
        "/api/tournament",
        json={"regime": "multi_regime", "steps": 300, "seed": 42, "max_inventory": 40},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["invariants"]["passed"] is True
    assert len(data["leaderboard"]) == 4
    assert len(data["series"]["mid"]) == 300
    assert len(data["series"]["amma"]["inventory"]) == 300


def test_benchmark_endpoint() -> None:
    resp = client.post("/api/benchmark", json={"steps": 200, "seed": 10, "seeds": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["results"]) == 5
    assert all(r["invariants_passed"] == 2 for r in data["results"])
