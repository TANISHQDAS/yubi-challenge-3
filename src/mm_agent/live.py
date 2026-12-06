"""Live step-by-step interactive tournament session and standalone quoting agent wrapper."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict
from typing import Optional

import numpy as np

from mm_agent.agents import AdaptiveMMConfig, AdaptiveToxicityMM, BaseMarketMaker, RiskConfig
from mm_agent.invariants import verify_simulation_invariants
from mm_agent.lob import LimitOrderBook
from mm_agent.metrics import compute_agent_metrics
from mm_agent.simulator import (
    SimulationConfig,
    SimulationResult,
    _generate_fundamental_path,
    _params_for_step,
    _refresh_background_liquidity,
    _simulate_order_flow,
    build_default_agents,
)
from mm_agent.types import AccountState, AgentTelemetry, BookSnapshot, Fill, LevelSummary, Regime, Side


class LiveArenaSession:
    """Stateful step-by-step LOB tournament supporting live adversarial order injection."""

    def __init__(self, cfg: SimulationConfig) -> None:
        self.session_id = uuid.uuid4().hex[:12]
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.participants: list[BaseMarketMaker] = build_default_agents(cfg)
        self.agent_map = {a.agent_id: a for a in self.participants}

        self.lob = LimitOrderBook(
            tick_size=cfg.tick_size,
            initial_mid=cfg.initial_mid,
            maker_fee_bps=cfg.maker_fee_bps,
            taker_fee_bps=cfg.taker_fee_bps,
        )
        for agent in self.participants:
            self.lob.ensure_account(agent.agent_id, initial_cash=0.0)

        self.v_path, self.regime_series = _generate_fundamental_path(cfg, self.rng)
        self.mid_series: list[float] = []
        self.telemetry: dict[str, list[AgentTelemetry]] = {a.agent_id: [] for a in self.participants}
        self.active_spoofs: list[tuple[int, Side]] = []
        self.step = 0

    def step_many(self, count: int = 1, inject_action: Optional[str] = None) -> dict:
        for i in range(max(1, count)):
            if self.step >= self.cfg.steps:
                # Extend horizon dynamically if user keeps stepping in live mode
                last_v = self.v_path[-1]
                for _ in range(200):
                    last_v = max(5.0 * self.cfg.tick_size, last_v + float(self.rng.normal(0.0, 0.015)))
                    self.v_path.append(last_v)
                    self.regime_series.append(self.cfg.regime.value)
                self.cfg.steps += 200
            self._step_once(inject_action=inject_action if i == 0 else None)
        return self.state_payload()

    def _apply_injection(self, action: str) -> None:
        snap = self.lob.snapshot(depth=1)
        if action == "toxic_buy":
            for k in range(self.step, min(len(self.v_path), self.step + 5)):
                self.v_path[k] += 0.07
            self.lob.submit_market("manual_adversary", Side.BUY, 10)
        elif action == "toxic_sell":
            for k in range(self.step, min(len(self.v_path), self.step + 5)):
                self.v_path[k] = max(5 * self.cfg.tick_size, self.v_path[k] - 0.07)
            self.lob.submit_market("manual_adversary", Side.SELL, 10)
        elif action == "spoof_bid" and snap.best_bid_tick:
            oid, _ = self.lob.submit_limit("spoofer", Side.BUY, snap.best_bid_tick, 75, post_only=True)
            if oid is not None:
                self.active_spoofs.append((oid, Side.BUY))
            self.lob.submit_market("manual_adversary", Side.SELL, 5)
        elif action == "spoof_ask" and snap.best_ask_tick:
            oid, _ = self.lob.submit_limit("spoofer", Side.SELL, snap.best_ask_tick, 75, post_only=True)
            if oid is not None:
                self.active_spoofs.append((oid, Side.SELL))
            self.lob.submit_market("manual_adversary", Side.BUY, 5)
        elif action == "crash_sell":
            for k in range(self.step, min(len(self.v_path), self.step + 6)):
                self.v_path[k] = max(5 * self.cfg.tick_size, self.v_path[k] - 0.12)
            self.lob.submit_market("manual_adversary", Side.SELL, 16)
        elif action == "noise_burst":
            for side in (Side.BUY, Side.SELL, Side.BUY, Side.SELL):
                self.lob.submit_market("manual_noise", side, 4)

    def _step_once(self, inject_action: Optional[str] = None) -> None:
        t = self.step
        self.lob.begin_step(t)
        params = _params_for_step(self.cfg.regime, t, self.cfg.steps)
        _refresh_background_liquidity(self.lob, self.v_path[t], self.rng)

        pre_snap = self.lob.snapshot(depth=5)
        order_idx = self.rng.permutation(len(self.participants))
        step_intents: dict[str, tuple[Optional[float], Optional[float], int, int, int]] = {}

        for idx in order_idx:
            agent = self.participants[int(idx)]
            acct = self.lob.accounts[agent.agent_id]
            t0 = time.perf_counter_ns()
            intent = agent.on_book(pre_snap, acct)
            dt_ns = time.perf_counter_ns() - t0

            if intent.cancel_existing:
                self.lob.cancel_owner_orders(agent.agent_id, count_cancellation=False)

            if intent.urgent_liquidation_side is not None and intent.urgent_liquidation_qty > 0:
                for f in self.lob.submit_market(
                    agent.agent_id, intent.urgent_liquidation_side, intent.urgent_liquidation_qty
                ):
                    agent.on_fill(f, self.lob.accounts[agent.agent_id])

            if intent.bid_tick is not None and intent.bid_size > 0:
                _, fb = self.lob.submit_limit(
                    agent.agent_id, Side.BUY, intent.bid_tick, intent.bid_size, post_only=intent.post_only
                )
                for f in fb:
                    agent.on_fill(f, self.lob.accounts[agent.agent_id])

            if intent.ask_tick is not None and intent.ask_size > 0:
                _, fa = self.lob.submit_limit(
                    agent.agent_id, Side.SELL, intent.ask_tick, intent.ask_size, post_only=intent.post_only
                )
                for f in fa:
                    agent.on_fill(f, self.lob.accounts[agent.agent_id])

            bid_px = self.lob.tick_to_price(intent.bid_tick) if intent.bid_tick is not None else None
            ask_px = self.lob.tick_to_price(intent.ask_tick) if intent.ask_tick is not None else None
            step_intents[agent.agent_id] = (bid_px, ask_px, intent.bid_size, intent.ask_size, dt_ns)

        prev_fill_count = len(self.lob.step_fills)
        _simulate_order_flow(self.lob, t, self.v_path, params, self.rng, self.active_spoofs)
        if inject_action:
            self._apply_injection(inject_action)

        for f in self.lob.step_fills[prev_fill_count:]:
            maker_agent = self.agent_map.get(f.maker_id)
            if maker_agent is not None:
                maker_agent.on_fill(f, self.lob.accounts[f.maker_id])
            taker_agent = self.agent_map.get(f.taker_id)
            if taker_agent is not None:
                taker_agent.on_fill(f, self.lob.accounts[f.taker_id])

        post_snap = self.lob.snapshot(depth=5)
        self.mid_series.append(post_snap.mid_price)

        for agent in self.participants:
            acct = self.lob.accounts[agent.agent_id]
            bid_px, ask_px, bid_sz, ask_sz, dt_ns = step_intents[agent.agent_id]
            spread_ticks = (
                round((ask_px - bid_px) / self.cfg.tick_size, 2)
                if (bid_px is not None and ask_px is not None)
                else 0.0
            )
            self.telemetry[agent.agent_id].append(
                AgentTelemetry(
                    step=t,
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
        self.step += 1

    def state_payload(self) -> dict:
        metrics_map = {
            a.agent_id: compute_agent_metrics(
                agent_id=a.agent_id,
                account=self.lob.accounts[a.agent_id],
                telemetry=self.telemetry[a.agent_id],
                fills=self.lob.all_fills,
                mid_series=self.mid_series,
                tick_size=self.cfg.tick_size,
            )
            for a in self.participants
        }
        leaderboard = sorted(metrics_map.values(), key=lambda m: (m.net_pnl, m.sharpe_ratio), reverse=True)
        sim_res = SimulationResult(
            config=self.cfg,
            mid_series=self.mid_series,
            fundamental_series=self.v_path[: len(self.mid_series)],
            regime_series=self.regime_series[: len(self.mid_series)],
            telemetry=self.telemetry,
            metrics=metrics_map,
            leaderboard=leaderboard,
            fills=self.lob.all_fills,
            final_snapshot=self.lob.snapshot(depth=5),
        )
        inv = verify_simulation_invariants(sim_res, "amma")
        amma_trace = self.telemetry["amma"]
        return {
            "session_id": self.session_id,
            "step": self.step,
            "config": {
                "regime": self.cfg.regime.value,
                "steps": max(self.step, self.cfg.steps),
                "seed": self.cfg.seed,
                "max_inventory": self.cfg.max_inventory,
                "base_quote_size": self.cfg.base_quote_size,
                "toxicity_sensitivity": self.cfg.toxicity_sensitivity,
                "max_drawdown": self.cfg.max_drawdown,
                "tick_size": self.cfg.tick_size,
            },
            "leaderboard": [asdict(m) for m in leaderboard],
            "invariants": asdict(inv),
            "series": {
                "steps": list(range(len(self.mid_series))),
                "mid": [round(x, 4) for x in self.mid_series],
                "fundamental": [round(x, 4) for x in self.v_path[: len(self.mid_series)]],
                "regimes": self.regime_series[: len(self.mid_series)],
                "equities": {aid: [t.equity for t in tr] for aid, tr in self.telemetry.items()},
                "amma": {
                    "inventory": [t.inventory for t in amma_trace],
                    "bid": [t.bid_price for t in amma_trace],
                    "ask": [t.ask_price for t in amma_trace],
                    "fair_value": [t.fair_value for t in amma_trace],
                    "toxicity": [t.toxicity for t in amma_trace],
                    "vpin": [t.vpin for t in amma_trace],
                    "spread_ticks": [t.effective_spread_ticks for t in amma_trace],
                },
            },
            "final_book": {
                "mid_price": round(sim_res.final_snapshot.mid_price, 4),
                "microprice": round(sim_res.final_snapshot.microprice, 4),
                "spread_ticks": sim_res.final_snapshot.spread_ticks,
                "bids": [asdict(lvl) for lvl in sim_res.final_snapshot.bids],
                "asks": [asdict(lvl) for lvl in sim_res.final_snapshot.asks],
            },
            "recent_fills": [
                {
                    "trade_id": f.trade_id,
                    "step": f.step,
                    "price": f.price,
                    "qty": f.qty,
                    "side": f.aggressor_side.value,
                    "maker": f.maker_id,
                    "taker": f.taker_id,
                }
                for f in self.lob.all_fills[-25:][::-1]
            ],
        }


class StandaloneAgentSession:
    """Standalone stateful AdaptiveToxicityMM session for external tournament adapters."""

    def __init__(self, risk: RiskConfig, config: AdaptiveMMConfig) -> None:
        self.session_id = uuid.uuid4().hex[:12]
        self.agent = AdaptiveToxicityMM(agent_id="amma", risk=risk, config=config)

    def quote(
        self,
        step: int,
        tick_size: float,
        best_bid: float,
        best_ask: float,
        best_bid_qty: int,
        best_ask_qty: int,
        inventory: int,
        cash: float,
        recent_trades: list[tuple[str, float, int]],
        cancelled_bid_qty: int = 0,
        cancelled_ask_qty: int = 0,
    ) -> dict:
        bid_tick = max(1, int(round(best_bid / tick_size)))
        ask_tick = max(bid_tick + 1, int(round(best_ask / tick_size)))
        mid = 0.5 * (best_bid + best_ask)
        denom = max(1, best_bid_qty + best_ask_qty)
        micro = (best_bid * best_ask_qty + best_ask * best_bid_qty) / denom

        fills = [
            Fill(
                trade_id=idx + 1,
                step=step,
                price_tick=max(1, int(round(px / tick_size))),
                price=px,
                qty=qty,
                aggressor_side=Side(side_str.upper()),
                maker_id="ext_maker",
                taker_id="ext_taker",
                maker_order_id=0,
                taker_order_id=0,
                maker_fee=0.0,
                taker_fee=0.0,
            )
            for idx, (side_str, px, qty) in enumerate(recent_trades)
        ]

        snap = BookSnapshot(
            step=step,
            tick_size=tick_size,
            best_bid_tick=bid_tick,
            best_ask_tick=ask_tick,
            best_bid_qty=best_bid_qty,
            best_ask_qty=best_ask_qty,
            mid_price=mid,
            microprice=micro,
            spread_ticks=ask_tick - bid_tick,
            bids=[LevelSummary(bid_tick, best_bid, best_bid_qty)],
            asks=[LevelSummary(ask_tick, best_ask, best_ask_qty)],
            last_trade_price=recent_trades[-1][1] if recent_trades else mid,
            recent_fills=fills,
            cancelled_bid_qty=cancelled_bid_qty,
            cancelled_ask_qty=cancelled_ask_qty,
        )
        acct = AccountState(owner_id="amma", cash=cash, inventory=inventory)
        t0 = time.perf_counter_ns()
        intent = self.agent.on_book(snap, acct)
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        return {
            "bid_price": round(intent.bid_tick * tick_size, 8) if intent.bid_tick else None,
            "ask_price": round(intent.ask_tick * tick_size, 8) if intent.ask_tick else None,
            "bid_tick": intent.bid_tick,
            "ask_tick": intent.ask_tick,
            "bid_size": intent.bid_size,
            "ask_size": intent.ask_size,
            "fair_value": round(self.agent.last_fair_value, 6),
            "toxicity": round(self.agent.last_toxicity, 4),
            "vpin": round(self.agent.last_vpin, 4),
            "halted": self.agent.halted,
            "urgent_liquidation_side": intent.urgent_liquidation_side.value if intent.urgent_liquidation_side else None,
            "urgent_liquidation_qty": intent.urgent_liquidation_qty,
            "latency_us": round(dt_us, 2),
        }
