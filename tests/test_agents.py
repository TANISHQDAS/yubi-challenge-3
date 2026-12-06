"""Unit, edge-case, and invariant tests for market-making agents and simulator."""

from __future__ import annotations

from mm_agent.agents import AdaptiveMMConfig, AdaptiveToxicityMM, RiskConfig, apply_risk_guardrails
from mm_agent.invariants import verify_simulation_invariants
from mm_agent.simulator import SimulationConfig, run_simulation
from mm_agent.types import AccountState, BookSnapshot, Fill, LevelSummary, QuoteIntent, Regime, Side


def _make_snapshot(
    step: int = 10,
    mid: float = 100.0,
    bid_qty: int = 10,
    ask_qty: int = 10,
    fills: list[Fill] | None = None,
    cancelled_bid_qty: int = 0,
    cancelled_ask_qty: int = 0,
) -> BookSnapshot:
    tick = 0.01
    bid_tick = int(round((mid - 0.02) / tick))
    ask_tick = int(round((mid + 0.02) / tick))
    return BookSnapshot(
        step=step,
        tick_size=tick,
        best_bid_tick=bid_tick,
        best_ask_tick=ask_tick,
        best_bid_qty=bid_qty,
        best_ask_qty=ask_qty,
        mid_price=mid,
        microprice=mid,
        spread_ticks=ask_tick - bid_tick,
        bids=[LevelSummary(bid_tick, bid_tick * tick, bid_qty)],
        asks=[LevelSummary(ask_tick, ask_tick * tick, ask_qty)],
        last_trade_price=mid,
        recent_fills=fills or [],
        cancelled_bid_qty=cancelled_bid_qty,
        cancelled_ask_qty=cancelled_ask_qty,
    )


def test_guardrails_prevent_crossed_quotes_and_inventory_breach() -> None:
    # Crossed raw intent at max long inventory
    raw = QuoteIntent(bid_tick=10005, ask_tick=10002, bid_size=10, ask_size=10)
    safe = apply_risk_guardrails(raw, inventory=40, max_inventory=40, min_spread_ticks=2)
    assert safe.bid_size == 0
    assert safe.bid_tick is None
    assert safe.ask_size == 10
    assert safe.ask_tick is not None

    # Crossed raw intent at neutral inventory
    safe2 = apply_risk_guardrails(raw, inventory=0, max_inventory=40, min_spread_ticks=2)
    assert safe2.bid_tick is not None and safe2.ask_tick is not None
    assert safe2.bid_tick < safe2.ask_tick


def test_guardrails_halted_state_zeros_passive_quotes() -> None:
    raw = QuoteIntent(bid_tick=9998, ask_tick=10002, bid_size=5, ask_size=5)
    safe = apply_risk_guardrails(raw, inventory=12, max_inventory=40, halted=True)
    assert safe.bid_size == 0
    assert safe.ask_size == 0
    assert safe.bid_tick is None
    assert safe.ask_tick is None
    assert safe.urgent_liquidation_side is Side.SELL
    assert safe.urgent_liquidation_qty > 0


def test_adaptive_mm_widens_spread_under_toxic_flow() -> None:
    agent = AdaptiveToxicityMM(risk=RiskConfig(max_inventory=40, base_quote_size=4))
    acct = AccountState(owner_id="amma")

    # Warm up on benign balanced flow
    low_spreads = []
    for step in range(25):
        side = Side.BUY if step % 2 == 0 else Side.SELL
        fill = Fill(step + 1, step, 10000, 100.0, 4, side, "bg", "noise", 1, 2, 0.0, 0.0)
        intent = agent.on_book(_make_snapshot(step=step, fills=[fill]), acct)
        if intent.bid_tick and intent.ask_tick:
            low_spreads.append(intent.ask_tick - intent.bid_tick)

    # Inject sustained one-sided toxic buy bursts + spoof cancellations
    high_spreads = []
    for step in range(25, 55):
        fills = [
            Fill(100 + step, step, 10005 + (step - 25), 100.05 + 0.01 * (step - 25), 10, Side.BUY, "bg", "informed", 1, 2, 0.0, 0.0)
        ]
        snap = _make_snapshot(
            step=step,
            mid=100.05 + 0.01 * (step - 25),
            fills=fills,
            cancelled_bid_qty=70,
        )
        intent = agent.on_book(snap, acct)
        if intent.bid_tick and intent.ask_tick:
            high_spreads.append(intent.ask_tick - intent.bid_tick)

    assert sum(high_spreads) / len(high_spreads) > sum(low_spreads) / len(low_spreads)


def test_determinism_identical_seed_produces_identical_results() -> None:
    cfg = SimulationConfig(regime=Regime.MULTI_REGIME, steps=300, seed=777)
    r1 = run_simulation(cfg)
    r2 = run_simulation(cfg)
    assert r1.mid_series == r2.mid_series
    assert [(m.agent_id, m.net_pnl, m.total_fills, m.final_inventory, m.markout_5_ticks) for m in r1.leaderboard] == [
        (m.agent_id, m.net_pnl, m.total_fills, m.final_inventory, m.markout_5_ticks) for m in r2.leaderboard
    ]


def test_all_invariants_hold_across_regimes() -> None:
    for regime in (Regime.NORMAL, Regime.TOXIC_INFORMED, Regime.SPOOFING_PREDATORY, Regime.FLASH_CRASH, Regime.MULTI_REGIME):
        res = run_simulation(SimulationConfig(regime=regime, steps=400, seed=42))
        rep = verify_simulation_invariants(res, "amma")
        assert rep.passed, f"Invariant failed in {regime}: {rep.details}"


def test_drawdown_circuit_breaker_halts_on_loss() -> None:
    cfg = SimulationConfig(regime=Regime.FLASH_CRASH, steps=300, seed=42, max_drawdown=5.0)
    agent = AdaptiveToxicityMM(
        agent_id="amma",
        risk=RiskConfig(max_inventory=40, base_quote_size=4, max_drawdown=5.0),
        config=AdaptiveMMConfig(toxicity_sensitivity=0.1),
    )
    res = run_simulation(cfg, agents=[agent])
    rep = verify_simulation_invariants(res, "amma")
    assert rep.checks["circuit_breaker_enforced"]
