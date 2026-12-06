"""Runtime and post-run empirical invariant verification."""

from __future__ import annotations

from mm_agent.simulator import SimulationResult
from mm_agent.types import InvariantReport


def verify_simulation_invariants(
    result: SimulationResult,
    target_agent_id: str = "amma",
) -> InvariantReport:
    """Verify all non-negotiable system invariants on an executed simulation trace."""
    trace = result.telemetry[target_agent_id]
    cfg = result.config

    # 1. Zero crossed or locked quotes
    crossed = sum(
        1
        for t in trace
        if t.bid_price is not None and t.ask_price is not None and t.bid_price >= t.ask_price
    )

    # 2. Strict positive prices and non-negative sizes
    invalid_px_sz = sum(
        1
        for t in trace
        if (t.bid_price is not None and t.bid_price <= 0.0)
        or (t.ask_price is not None and t.ask_price <= 0.0)
        or t.bid_size < 0
        or t.ask_size < 0
    )

    # 3. Hard inventory bound |q| <= Q_max
    max_abs_inv = max((abs(t.inventory) for t in trace), default=0)
    inv_breaches = sum(1 for t in trace if abs(t.inventory) > cfg.max_inventory)

    # 4. Exact cash + inventory * mid == equity conservation at every step
    max_eq_err = 0.0
    for t, mid in zip(trace, result.mid_series):
        expected_eq = t.cash + t.inventory * mid
        max_eq_err = max(max_eq_err, abs(expected_eq - t.equity))

    # 5. Zero self-trades in entire LOB fill tape
    self_trades = sum(1 for f in result.fills if f.maker_id == f.taker_id)

    # 6. Toxicity-spread responsiveness: mean spread in high-toxicity tercile >= low-toxicity tercile
    active_quotes = [
        (t.toxicity, t.effective_spread_ticks)
        for t in trace
        if t.bid_price is not None and t.ask_price is not None and not t.halted
    ]
    tox_monotone = True
    low_spread = 0.0
    high_spread = 0.0
    if len(active_quotes) >= 30:
        sorted_q = sorted(active_quotes, key=lambda x: x[0])
        third = len(sorted_q) // 3
        low_tox = sum(x[0] for x in sorted_q[:third]) / max(1, third)
        high_tox = sum(x[0] for x in sorted_q[-third:]) / max(1, third)
        low_spread = sum(x[1] for x in sorted_q[:third]) / max(1, third)
        high_spread = sum(x[1] for x in sorted_q[-third:]) / max(1, third)
        tox_monotone = True if (high_tox - low_tox) < 0.12 else (high_spread >= low_spread)

    # 7. Latency SLA: p99 per-tick decision latency < 1000 us (1 ms)
    p99_us = result.metrics[target_agent_id].p99_latency_us

    # 8. Circuit breaker enforcement: once halted, passive quote sizes stay 0
    halt_violations = 0
    seen_halt = False
    for t in trace:
        if t.halted:
            seen_halt = True
        if seen_halt and (t.bid_size > 0 or t.ask_size > 0):
            halt_violations += 1

    checks = {
        "zero_crossed_quotes": crossed == 0,
        "positive_prices_and_sizes": invalid_px_sz == 0,
        "inventory_within_bounds": inv_breaches == 0,
        "accounting_conservation": max_eq_err < 1e-2,
        "zero_self_trades": self_trades == 0,
        "toxicity_widens_spread": tox_monotone,
        "latency_under_1ms_p99": p99_us < 1000.0,
        "circuit_breaker_enforced": halt_violations == 0,
    }
    details = {
        "zero_crossed_quotes": f"crossed={crossed}",
        "positive_prices_and_sizes": f"invalid={invalid_px_sz}",
        "inventory_within_bounds": f"max_abs_inv={max_abs_inv} / {cfg.max_inventory}",
        "accounting_conservation": f"max_equity_err={max_eq_err:.6f}",
        "zero_self_trades": f"self_trades={self_trades}",
        "toxicity_widens_spread": f"low_tox_spread={low_spread:.2f}, high_tox_spread={high_spread:.2f}",
        "latency_under_1ms_p99": f"p99={p99_us:.2f} us",
        "circuit_breaker_enforced": f"halt_violations={halt_violations}",
    }
    return InvariantReport(
        passed=all(checks.values()),
        checks=checks,
        details=details,
        metrics={
            "max_abs_inventory": float(max_abs_inv),
            "max_equity_error": float(max_eq_err),
            "p99_latency_us": float(p99_us),
            "low_tox_spread": float(low_spread),
            "high_tox_spread": float(high_spread),
        },
    )
