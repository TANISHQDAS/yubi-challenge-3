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


def test_live_arena_and_adversarial_injection() -> None:
    start = client.post(
        "/api/live/start",
        json={"regime": "normal", "seed": 42, "max_inventory": 40, "warmup_steps": 15},
    )
    assert start.status_code == 200
    sdata = start.json()
    sid = sdata["session_id"]
    assert sdata["step"] == 15

    stepped = client.post(
        "/api/live/step",
        json={"session_id": sid, "count": 5, "inject_action": "toxic_sell"},
    )
    assert stepped.status_code == 200
    st = stepped.json()
    assert st["step"] == 20
    assert st["invariants"]["passed"] is True


def test_standalone_agent_quote_api() -> None:
    sess = client.post("/api/agent/session", json={"max_inventory": 30, "base_quote_size": 4})
    assert sess.status_code == 200
    sid = sess.json()["session_id"]

    q = client.post(
        "/api/agent/quote",
        json={
            "session_id": sid,
            "step": 1,
            "tick_size": 0.01,
            "best_bid": 99.98,
            "best_ask": 100.02,
            "best_bid_qty": 12,
            "best_ask_qty": 12,
            "inventory": 0,
            "cash": 0.0,
            "recent_trades": [{"side": "BUY", "price": 100.02, "qty": 6}],
            "cancelled_bid_qty": 0,
            "cancelled_ask_qty": 0,
        },
    )
    assert q.status_code == 200
    body = q.json()
    assert body["bid_tick"] < body["ask_tick"]
    assert body["bid_size"] > 0 and body["ask_size"] > 0
