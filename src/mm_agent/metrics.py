"""Quantitative performance, adverse-selection markout, and latency metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mm_agent.types import AccountState, AgentTelemetry, Fill


@dataclass(slots=True)
class AgentMetrics:
    agent_id: str
    net_pnl: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    total_fills: int
    maker_fills: int
    taker_fills: int
    volume_traded: int
    fees_paid: float
    final_inventory: int
    max_abs_inventory: int
    inventory_std: float
    avg_spread_ticks: float
    markout_1_ticks: float
    markout_5_ticks: float
    markout_20_ticks: float
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float
    halted: bool


def compute_markout_ticks(
    agent_id: str,
    fills: list[Fill],
    mid_series: list[float],
    tick_size: float,
    horizon: int,
) -> float:
    """Average signed post-fill mid-price drift in ticks (negative = adverse selection)."""
    total_signed = 0.0
    total_qty = 0
    n_steps = len(mid_series)
    for f in fills:
        if f.maker_id == agent_id:
            sign = -f.aggressor_side.sign
        elif f.taker_id == agent_id:
            sign = f.aggressor_side.sign
        else:
            continue
        idx = min(n_steps - 1, f.step + horizon)
        drift_ticks = sign * (mid_series[idx] - f.price) / tick_size
        total_signed += drift_ticks * f.qty
        total_qty += f.qty
    return (total_signed / total_qty) if total_qty > 0 else 0.0


def compute_agent_metrics(
    agent_id: str,
    account: AccountState,
    telemetry: list[AgentTelemetry],
    fills: list[Fill],
    mid_series: list[float],
    tick_size: float,
) -> AgentMetrics:
    equities = np.array([t.equity for t in telemetry], dtype=np.float64)
    inventories = np.array([t.inventory for t in telemetry], dtype=np.float64)
    spreads = [
        t.effective_spread_ticks
        for t in telemetry
        if t.bid_price is not None and t.ask_price is not None
    ]
    latencies_us = np.array([t.decision_ns / 1000.0 for t in telemetry], dtype=np.float64)

    net_pnl = float(equities[-1]) if len(equities) else 0.0
    if len(equities) > 1:
        step_pnl = np.diff(np.concatenate(([0.0], equities)))
        mean_r = float(np.mean(step_pnl))
        std_r = float(np.std(step_pnl, ddof=1)) if len(step_pnl) > 1 else 0.0
        downside = step_pnl[step_pnl < 0.0]
        down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
        ann_factor = math.sqrt(len(step_pnl))
        sharpe = (mean_r / std_r) * ann_factor if std_r > 1e-12 else 0.0
        sortino = (mean_r / down_std) * ann_factor if down_std > 1e-12 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    running_max = np.maximum.accumulate(np.maximum(0.0, equities)) if len(equities) else np.array([0.0])
    drawdowns = running_max - equities if len(equities) else np.array([0.0])
    max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0
    calmar = (net_pnl / max_dd) if max_dd > 1e-9 else (net_pnl if net_pnl > 0 else 0.0)

    return AgentMetrics(
        agent_id=agent_id,
        net_pnl=round(net_pnl, 4),
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        max_drawdown=round(max_dd, 4),
        calmar_ratio=round(calmar, 4),
        total_fills=account.maker_fills + account.taker_fills,
        maker_fills=account.maker_fills,
        taker_fills=account.taker_fills,
        volume_traded=account.volume_traded,
        fees_paid=round(account.fees_paid, 4),
        final_inventory=account.inventory,
        max_abs_inventory=int(np.max(np.abs(inventories))) if len(inventories) else 0,
        inventory_std=round(float(np.std(inventories)), 3) if len(inventories) else 0.0,
        avg_spread_ticks=round(float(np.mean(spreads)), 3) if spreads else 0.0,
        markout_1_ticks=round(compute_markout_ticks(agent_id, fills, mid_series, tick_size, 1), 4),
        markout_5_ticks=round(compute_markout_ticks(agent_id, fills, mid_series, tick_size, 5), 4),
        markout_20_ticks=round(compute_markout_ticks(agent_id, fills, mid_series, tick_size, 20), 4),
        p50_latency_us=round(float(np.percentile(latencies_us, 50)), 2) if len(latencies_us) else 0.0,
        p95_latency_us=round(float(np.percentile(latencies_us, 95)), 2) if len(latencies_us) else 0.0,
        p99_latency_us=round(float(np.percentile(latencies_us, 99)), 2) if len(latencies_us) else 0.0,
        halted=any(t.halted for t in telemetry),
    )
