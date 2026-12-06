"""Multi-regime adversarial market simulator and head-to-head tournament arena."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from mm_agent.agents import (
    AdaptiveMMConfig,
    AdaptiveToxicityMM,
    BaseMarketMaker,
    NaiveSymmetricMM,
    RiskConfig,
    SpreadUndercutterMM,
    VanillaAvellanedaStoikovMM,
)
from mm_agent.lob import LimitOrderBook
from mm_agent.metrics import AgentMetrics, compute_agent_metrics
from mm_agent.types import AgentTelemetry, BookSnapshot, Fill, Regime, Side


@dataclass(slots=True)
class SimulationConfig:
    regime: Regime = Regime.MULTI_REGIME
    steps: int = 1200
    seed: int = 42
    tick_size: float = 0.01
    initial_mid: float = 100.0
    max_inventory: int = 40
    base_quote_size: int = 4
    max_drawdown: float = 250.0
    maker_fee_bps: float = 0.0
    taker_fee_bps: float = 1.5
    toxicity_sensitivity: float = 1.0


@dataclass(slots=True)
class SimulationResult:
    config: SimulationConfig
    mid_series: list[float]
    fundamental_series: list[float]
    regime_series: list[str]
    telemetry: dict[str, list[AgentTelemetry]]
    metrics: dict[str, AgentMetrics]
    leaderboard: list[AgentMetrics]
    fills: list[Fill]
    final_snapshot: BookSnapshot


@dataclass(slots=True)
class _RegimeParams:
    name: str
    sigma_v: float
    jump_prob: float
    jump_scale: float
    noise_rate: float
    informed_prob: float
    spoof_prob: float
    crash_drift: float


def _params_for_step(regime: Regime, step: int, total_steps: int) -> _RegimeParams:
    if regime is Regime.MULTI_REGIME:
        frac = step / max(1, total_steps)
        if frac < 0.32:
            active = Regime.NORMAL
        elif frac < 0.52:
            active = Regime.TOXIC_INFORMED
        elif frac < 0.68:
            active = Regime.SPOOFING_PREDATORY
        elif frac < 0.80:
            active = Regime.FLASH_CRASH
        else:
            active = Regime.NORMAL
    else:
        active = regime

    if active is Regime.NORMAL:
        return _RegimeParams("normal", 0.011, 0.005, 0.025, 2.5, 0.03, 0.0, 0.0)
    if active is Regime.TOXIC_INFORMED:
        return _RegimeParams("toxic_informed", 0.017, 0.032, 0.09, 2.0, 0.30, 0.05, 0.0)
    if active is Regime.SPOOFING_PREDATORY:
        return _RegimeParams("spoofing_predatory", 0.015, 0.020, 0.06, 2.0, 0.16, 0.45, 0.0)
    return _RegimeParams("flash_crash", 0.036, 0.065, 0.14, 1.8, 0.34, 0.15, -0.014)


def _generate_fundamental_path(cfg: SimulationConfig, rng: np.random.Generator) -> tuple[list[float], list[str]]:
    horizon = cfg.steps + 10
    v = cfg.initial_mid
    path: list[float] = [v]
    regimes: list[str] = []
    for t in range(horizon):
        p = _params_for_step(cfg.regime, min(t, cfg.steps - 1), cfg.steps)
        regimes.append(p.name)
        dv = p.crash_drift + rng.normal(0.0, p.sigma_v)
        if rng.random() < p.jump_prob:
            # Flash crash biases jumps downward early, rebounds slightly later
            if p.name == "flash_crash":
                direction = -1.0 if rng.random() < 0.72 else 1.0
            else:
                direction = -1.0 if rng.random() < 0.5 else 1.0
            dv += direction * rng.exponential(p.jump_scale)
        v = max(5.0 * cfg.tick_size, v + dv)
        path.append(v)
    return path[:horizon], regimes[:cfg.steps]


def _refresh_background_liquidity(lob: LimitOrderBook, v_now: float, rng: np.random.Generator) -> None:
    lob.cancel_owner_orders("bg_lp", count_cancellation=False)
    v_tick = lob.price_to_tick(v_now)
    # Outer layers provide price discovery boundaries without choking inside spread
    offsets = (6, 9, 13, 18)
    for idx, off in enumerate(offsets):
        qty_b = int(rng.integers(10, 22)) + idx * 4
        qty_a = int(rng.integers(10, 22)) + idx * 4
        lob.submit_limit("bg_lp", Side.BUY, max(1, v_tick - off), qty_b, post_only=False)
        lob.submit_limit("bg_lp", Side.SELL, max(2, v_tick + off), qty_a, post_only=False)


def _simulate_order_flow(
    lob: LimitOrderBook,
    step: int,
    v_path: list[float],
    params: _RegimeParams,
    rng: np.random.Generator,
    active_spoof_ids: list[tuple[int, Side]],
) -> None:
    v_now = v_path[step]
    v_future = v_path[min(len(v_path) - 1, step + 3)]

    # 1. Cancel previous spoof walls (generates observable cancel spikes) and optionally place a new one
    if active_spoof_ids:
        for oid, _ in active_spoof_ids:
            lob.cancel_order(oid, count_cancellation=True)
        active_spoof_ids.clear()

    if rng.random() < params.spoof_prob:
        spoof_side = Side.BUY if rng.random() < 0.5 else Side.SELL
        snap = lob.snapshot(depth=1)
        if spoof_side is Side.BUY and snap.best_bid_tick:
            spoof_tick = max(1, snap.best_bid_tick)
            oid, _ = lob.submit_limit("spoofer", Side.BUY, spoof_tick, int(rng.integers(50, 95)), post_only=True)
            if oid is not None:
                active_spoof_ids.append((oid, Side.BUY))
            # Predatory hit on the opposite side (or wait 1 tick)
            if rng.random() < 0.65:
                lob.submit_market("spoofer_taker", Side.SELL, int(rng.integers(3, 8)))
        elif spoof_side is Side.SELL and snap.best_ask_tick:
            spoof_tick = snap.best_ask_tick
            oid, _ = lob.submit_limit("spoofer", Side.SELL, spoof_tick, int(rng.integers(50, 95)), post_only=True)
            if oid is not None:
                active_spoof_ids.append((oid, Side.SELL))
            if rng.random() < 0.65:
                lob.submit_market("spoofer_taker", Side.BUY, int(rng.integers(3, 8)))

    # 2. Uninformed noise flow (Poisson arrivals)
    n_noise = int(rng.poisson(params.noise_rate))
    for _ in range(n_noise):
        snap = lob.snapshot(depth=1)
        # Mild fundamental pull if market mid deviates far from v_now
        mid_diff = snap.mid_price - v_now
        p_buy = max(0.25, min(0.75, 0.5 - 1.2 * mid_diff))
        side = Side.BUY if rng.random() < p_buy else Side.SELL
        qty = int(rng.integers(2, 7))
        lob.submit_market("noise", side, qty)

    # 3. Informed / toxic snipers observing short-horizon future value v_future
    if rng.random() < params.informed_prob:
        signal = v_future + rng.normal(0.0, 0.015)
        snap = lob.snapshot(depth=1)
        taker_cost = 0.015
        if snap.best_ask_tick is not None:
            best_ask = lob.tick_to_price(snap.best_ask_tick)
            if signal > best_ask + taker_cost:
                snipe_qty = int(rng.integers(3, 10))
                lob.submit_market("informed", Side.BUY, snipe_qty)
        if snap.best_bid_tick is not None:
            best_bid = lob.tick_to_price(snap.best_bid_tick)
            if signal < best_bid - taker_cost:
                snipe_qty = int(rng.integers(3, 10))
                lob.submit_market("informed", Side.SELL, snipe_qty)

    # 4. Flash-crash directional liquidation bursts
    if params.name == "flash_crash" and rng.random() < 0.45:
        lob.submit_market("crash_flow", Side.SELL, int(rng.integers(3, 9)))


def build_default_agents(cfg: SimulationConfig) -> list[BaseMarketMaker]:
    risk = RiskConfig(
        max_inventory=cfg.max_inventory,
        base_quote_size=cfg.base_quote_size,
        max_drawdown=cfg.max_drawdown,
    )
    return [
        AdaptiveToxicityMM(
            agent_id="amma",
            risk=risk,
            config=AdaptiveMMConfig(toxicity_sensitivity=cfg.toxicity_sensitivity),
        ),
        VanillaAvellanedaStoikovMM(agent_id="vanilla_as", risk=risk),
        NaiveSymmetricMM(agent_id="naive_mm", risk=risk, half_spread_ticks=2),
        SpreadUndercutterMM(agent_id="undercutter", risk=risk),
    ]


def run_simulation(
    cfg: SimulationConfig,
    agents: Optional[list[BaseMarketMaker]] = None,
) -> SimulationResult:
    """Execute a full deterministic simulation (single agent or head-to-head tournament)."""
    rng = np.random.default_rng(cfg.seed)
    participants = agents if agents is not None else build_default_agents(cfg)

    lob = LimitOrderBook(
        tick_size=cfg.tick_size,
        initial_mid=cfg.initial_mid,
        maker_fee_bps=cfg.maker_fee_bps,
        taker_fee_bps=cfg.taker_fee_bps,
    )
    for agent in participants:
        lob.ensure_account(agent.agent_id, initial_cash=0.0)

    v_path, regime_series = _generate_fundamental_path(cfg, rng)
    mid_series: list[float] = []
    telemetry: dict[str, list[AgentTelemetry]] = {a.agent_id: [] for a in participants}
    active_spoofs: list[tuple[int, Side]] = []

    for step in range(cfg.steps):
        lob.begin_step(step)
        params = _params_for_step(cfg.regime, step, cfg.steps)
        _refresh_background_liquidity(lob, v_path[step], rng)

        # Observe current book before agents submit quotes
        pre_snap = lob.snapshot(depth=5)

        # Randomize agent submission order per step (seeded) to avoid FIFO tie bias
        order_idx = rng.permutation(len(participants))
        step_intents: dict[str, tuple[Optional[float], Optional[float], int, int, int]] = {}

        for idx in order_idx:
            agent = participants[int(idx)]
            acct = lob.accounts[agent.agent_id]
            t0 = time.perf_counter_ns()
            intent = agent.on_book(pre_snap, acct)
            dt_ns = time.perf_counter_ns() - t0

            if intent.cancel_existing:
                lob.cancel_owner_orders(agent.agent_id, count_cancellation=False)

            if intent.urgent_liquidation_side is not None and intent.urgent_liquidation_qty > 0:
                liq_fills = lob.submit_market(
                    agent.agent_id,
                    intent.urgent_liquidation_side,
                    intent.urgent_liquidation_qty,
                )
                for f in liq_fills:
                    agent.on_fill(f, lob.accounts[agent.agent_id])

            if intent.bid_tick is not None and intent.bid_size > 0:
                _, fills_b = lob.submit_limit(
                    agent.agent_id, Side.BUY, intent.bid_tick, intent.bid_size, post_only=intent.post_only
                )
                for f in fills_b:
                    agent.on_fill(f, lob.accounts[agent.agent_id])

            if intent.ask_tick is not None and intent.ask_size > 0:
                _, fills_a = lob.submit_limit(
                    agent.agent_id, Side.SELL, intent.ask_tick, intent.ask_size, post_only=intent.post_only
                )
                for f in fills_a:
                    agent.on_fill(f, lob.accounts[agent.agent_id])

            bid_px = lob.tick_to_price(intent.bid_tick) if intent.bid_tick is not None else None
            ask_px = lob.tick_to_price(intent.ask_tick) if intent.ask_tick is not None else None
            step_intents[agent.agent_id] = (bid_px, ask_px, intent.bid_size, intent.ask_size, dt_ns)

        prev_fill_count = len(lob.step_fills)
        _simulate_order_flow(lob, step, v_path, params, rng, active_spoofs)

        # Deliver fill callbacks to maker agents for trades caused by external flow
        agent_map = {a.agent_id: a for a in participants}
        for f in lob.step_fills[prev_fill_count:]:
            maker_agent = agent_map.get(f.maker_id)
            if maker_agent is not None:
                maker_agent.on_fill(f, lob.accounts[f.maker_id])
            taker_agent = agent_map.get(f.taker_id)
            if taker_agent is not None:
                taker_agent.on_fill(f, lob.accounts[f.taker_id])

        post_snap = lob.snapshot(depth=5)
        mid_series.append(post_snap.mid_price)

        for agent in participants:
            acct = lob.accounts[agent.agent_id]
            bid_px, ask_px, bid_sz, ask_sz, dt_ns = step_intents[agent.agent_id]
            spread_ticks = (
                round((ask_px - bid_px) / cfg.tick_size, 2)
                if (bid_px is not None and ask_px is not None)
                else 0.0
            )
            telemetry[agent.agent_id].append(
                AgentTelemetry(
                    step=step,
                    equity=round(acct.equity(post_snap.mid_price), 4),
                    cash=round(acct.cash, 4),
                    inventory=acct.inventory,
                    bid_price=bid_px,
                    ask_price=ask_px,
                    bid_size=bid_sz,
                    ask_size=ask_sz,
                    fair_value=round(agent.last_fair_value, 4),
                    toxicity=round(agent.last_toxicity, 4),
                    vpin=round(agent.last_vpin, 4),
                    effective_spread_ticks=spread_ticks,
                    halted=agent.halted,
                    decision_ns=dt_ns,
                )
            )

    metrics_map: dict[str, AgentMetrics] = {}
    for agent in participants:
        metrics_map[agent.agent_id] = compute_agent_metrics(
            agent_id=agent.agent_id,
            account=lob.accounts[agent.agent_id],
            telemetry=telemetry[agent.agent_id],
            fills=lob.all_fills,
            mid_series=mid_series,
            tick_size=cfg.tick_size,
        )

    leaderboard = sorted(
        metrics_map.values(),
        key=lambda m: (m.net_pnl, m.sharpe_ratio),
        reverse=True,
    )
    return SimulationResult(
        config=cfg,
        mid_series=mid_series,
        fundamental_series=v_path[: cfg.steps],
        regime_series=regime_series,
        telemetry=telemetry,
        metrics=metrics_map,
        leaderboard=leaderboard,
        fills=lob.all_fills,
        final_snapshot=lob.snapshot(depth=5),
    )
