"""Adversarial Market-Making Agent with VPIN, OFI, Anti-Spoof Microprice, and AS Control."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

from mm_agent.agents.base import BaseMarketMaker, RiskConfig, apply_risk_guardrails
from mm_agent.types import AccountState, BookSnapshot, Fill, QuoteIntent, Side


@dataclass(slots=True)
class AdaptiveMMConfig:
    gamma: float = 1.0
    kappa: float = 72.0
    horizon_tau: float = 4.0
    toxicity_sensitivity: float = 1.0
    vpin_bucket_volume: int = 16
    vpin_window: int = 10
    markout_horizon: int = 3
    ofi_alpha: float = 0.25
    vol_alpha: float = 0.10
    spoof_cancel_threshold: int = 25


@dataclass(slots=True)
class _PendingMarkout:
    step: int
    price: float
    sign: int  # +1 if we bought, -1 if we sold


class AdaptiveToxicityMM(BaseMarketMaker):
    """Toxicity-aware Avellaneda-Stoikov market maker resilient to adverse selection."""

    def __init__(
        self,
        agent_id: str = "amma",
        risk: Optional[RiskConfig] = None,
        config: Optional[AdaptiveMMConfig] = None,
    ) -> None:
        super().__init__(agent_id=agent_id, risk=risk)
        self.cfg = config or AdaptiveMMConfig()

        self._prev_mid: Optional[float] = None
        self._sigma: float = 0.03
        self._avg_top_qty: float = 12.0
        self._ofi_ema: float = 0.0
        self._vol_ema: float = 10.0

        # VPIN rolling buckets
        self._cur_buy_vol: int = 0
        self._cur_sell_vol: int = 0
        self._vpin_buckets: deque[float] = deque(maxlen=self.cfg.vpin_window)

        # Online markout feedback (realized adverse selection)
        self._pending_markouts: deque[_PendingMarkout] = deque()
        self._markout_ema_ticks: float = 0.0

        # Cancel/spoof detector
        self._spoof_ema: float = 0.0
        self._spoof_dir: float = 0.0  # +1 bid spoof, -1 ask spoof

        # Equity tracking for drawdown circuit breaker
        self._peak_equity: float = 0.0

    def on_fill(self, fill: Fill, account: AccountState) -> None:
        # Determine our side: if we are maker, we took the opposite side of aggressor
        if fill.maker_id == self.agent_id:
            our_sign = -fill.aggressor_side.sign
        elif fill.taker_id == self.agent_id:
            our_sign = fill.aggressor_side.sign
        else:
            return
        self._pending_markouts.append(
            _PendingMarkout(step=fill.step, price=fill.price, sign=our_sign)
        )

    def _update_volatility(self, mid: float, tick_size: float) -> None:
        if self._prev_mid is not None and self._prev_mid > 0:
            dm = abs(mid - self._prev_mid)
            # Asymmetric fast-up, slower-down EWMA so spikes raise spread immediately
            alpha = 0.25 if dm > 2.0 * self._sigma else self.cfg.vol_alpha
            var = (1.0 - alpha) * (self._sigma ** 2) + alpha * (dm ** 2)
            self._sigma = max(0.6 * tick_size, math.sqrt(max(var, 1e-10)))
        self._prev_mid = mid

    def _update_flow_and_vpin(self, snapshot: BookSnapshot) -> None:
        signed_vol = 0.0
        total_vol = 0
        for fill in snapshot.recent_fills:
            s = fill.aggressor_side.sign
            signed_vol += s * fill.qty
            total_vol += fill.qty
            if fill.aggressor_side is Side.BUY:
                self._cur_buy_vol += fill.qty
            else:
                self._cur_sell_vol += fill.qty

            while (self._cur_buy_vol + self._cur_sell_vol) >= self.cfg.vpin_bucket_volume:
                b_total = self._cur_buy_vol + self._cur_sell_vol
                imbalance = abs(self._cur_buy_vol - self._cur_sell_vol) / max(1, b_total)
                self._vpin_buckets.append(imbalance)
                # Carry over excess proportionally
                excess = b_total - self.cfg.vpin_bucket_volume
                if excess > 0 and b_total > 0:
                    buy_frac = self._cur_buy_vol / b_total
                    self._cur_buy_vol = int(round(excess * buy_frac))
                    self._cur_sell_vol = excess - self._cur_buy_vol
                else:
                    self._cur_buy_vol = 0
                    self._cur_sell_vol = 0

        self._vol_ema = 0.90 * self._vol_ema + 0.10 * max(1.0, float(total_vol))
        norm_flow = max(-2.5, min(2.5, signed_vol / max(4.0, self._vol_ema)))
        a = self.cfg.ofi_alpha
        self._ofi_ema = (1.0 - a) * self._ofi_ema + a * norm_flow

    def _update_markouts(self, snapshot: BookSnapshot) -> None:
        while (
            self._pending_markouts
            and snapshot.step - self._pending_markouts[0].step >= self.cfg.markout_horizon
        ):
            item = self._pending_markouts.popleft()
            markout_ticks = item.sign * (snapshot.mid_price - item.price) / snapshot.tick_size
            self._markout_ema_ticks = 0.85 * self._markout_ema_ticks + 0.15 * markout_ticks

    def _update_spoof_signal(self, snapshot: BookSnapshot) -> None:
        cb = snapshot.cancelled_bid_qty
        ca = snapshot.cancelled_ask_qty
        cancel_total = cb + ca
        cancel_excess = max(0.0, (cancel_total - self.cfg.spoof_cancel_threshold) / 60.0)
        cancel_excess = min(1.0, cancel_excess)
        self._spoof_ema = 0.75 * self._spoof_ema + 0.25 * cancel_excess
        if cancel_total > self.cfg.spoof_cancel_threshold:
            self._spoof_dir = 0.6 * self._spoof_dir + 0.4 * ((cb - ca) / max(1, cancel_total))
        else:
            self._spoof_dir *= 0.8

    def _compute_fair_value(self, snapshot: BookSnapshot) -> float:
        mid = snapshot.mid_price
        bq = float(snapshot.best_bid_qty)
        aq = float(snapshot.best_ask_qty)
        if bq > 0 and aq > 0 and snapshot.best_bid_tick and snapshot.best_ask_tick:
            self._avg_top_qty = 0.92 * self._avg_top_qty + 0.08 * (0.5 * (bq + aq))
            cap = max(4.0, 2.2 * self._avg_top_qty)
            bq_c = min(bq, cap)
            aq_c = min(aq, cap)
            bp = snapshot.best_bid_tick * snapshot.tick_size
            ap = snapshot.best_ask_tick * snapshot.tick_size
            capped_micro = (bp * aq_c + ap * bq_c) / (bq_c + aq_c)
            # Dampen microprice weight when spoofing is active
            micro_weight = max(0.15, 0.75 * (1.0 - self._spoof_ema))
            fair = (1.0 - micro_weight) * mid + micro_weight * capped_micro
        else:
            fair = mid

        # Shift fair value ahead of persistent signed flow only when flow imbalance is nontrivial
        ofi_gate = min(1.0, max(0.0, (abs(self._ofi_ema) - 0.20) / 0.65))
        fair += 1.05 * ofi_gate * self._ofi_ema * self._sigma * self.cfg.toxicity_sensitivity
        # Counteract obvious spoof pressure
        fair -= 0.45 * self._spoof_dir * self._sigma * self._spoof_ema
        return fair

    def on_book(self, snapshot: BookSnapshot, account: AccountState) -> QuoteIntent:
        tick = snapshot.tick_size
        mid = snapshot.mid_price
        equity = account.equity(mid)
        if equity > self._peak_equity:
            self._peak_equity = equity
        if self._peak_equity - equity >= self.risk.max_drawdown:
            self.halted = True

        self._update_volatility(mid, tick)
        self._update_flow_and_vpin(snapshot)
        self._update_markouts(snapshot)
        self._update_spoof_signal(snapshot)

        vpin = (
            sum(self._vpin_buckets) / len(self._vpin_buckets)
            if self._vpin_buckets
            else 0.20
        )
        # Negative markouts imply we are being picked off by informed flow
        neg_markout_score = max(0.0, min(1.0, -self._markout_ema_ticks / 2.5))
        ofi_mag = min(1.0, abs(self._ofi_ema) / 1.2)

        raw_toxicity = (
            0.34 * vpin
            + 0.26 * ofi_mag
            + 0.28 * neg_markout_score
            + 0.12 * self._spoof_ema
        ) * self.cfg.toxicity_sensitivity
        toxicity = max(0.0, min(1.0, raw_toxicity))

        fair = self._compute_fair_value(snapshot)
        self.last_fair_value = fair
        self.last_toxicity = toxicity
        self.last_vpin = vpin

        if self.halted:
            return apply_risk_guardrails(
                QuoteIntent(None, None, 0, 0),
                inventory=account.inventory,
                max_inventory=self.risk.max_inventory,
                min_spread_ticks=self.risk.min_spread_ticks,
                halted=True,
            )

        q = account.inventory
        q_max = self.risk.max_inventory

        # Avellaneda-Stoikov with toxicity-amplified inventory aversion
        excess_tox = max(0.0, (toxicity - 0.18) / 0.82)
        gamma_eff = self.cfg.gamma * (1.0 + 3.8 * excess_tox)
        sigma2 = self._sigma ** 2
        tau = self.cfg.horizon_tau

        reservation = fair - q * gamma_eff * sigma2 * tau
        base_half_spread = (
            0.5 * gamma_eff * sigma2 * tau
            + (1.0 / max(1e-6, gamma_eff)) * math.log(1.0 + gamma_eff / self.cfg.kappa)
        )

        # Toxicity spread expansion + Glosten-Milgrom asymmetric side protection
        tox_mult = 1.0 + 2.6 * (excess_tox ** 1.2)
        ask_skew_mult = 1.0 + max(0.0, self._ofi_ema) * 2.1 * excess_tox
        bid_skew_mult = 1.0 + max(0.0, -self._ofi_ema) * 2.1 * excess_tox

        bid_delta = base_half_spread * tox_mult * bid_skew_mult
        ask_delta = base_half_spread * tox_mult * ask_skew_mult

        min_half = 0.5 * self.risk.min_spread_ticks * tick
        max_half = 0.5 * self.risk.max_spread_ticks * tick
        bid_delta = max(min_half, min(max_half, bid_delta))
        ask_delta = max(min_half, min(max_half, ask_delta))

        raw_bid = reservation - bid_delta
        raw_ask = reservation + ask_delta

        bid_tick = int(math.floor(raw_bid / tick))
        ask_tick = int(math.ceil(raw_ask / tick))

        # Never cross existing opposite side (post-only passive liquidity provision)
        if snapshot.best_ask_tick is not None and bid_tick >= snapshot.best_ask_tick:
            bid_tick = snapshot.best_ask_tick - 1
        if snapshot.best_bid_tick is not None and ask_tick <= snapshot.best_bid_tick:
            ask_tick = snapshot.best_bid_tick + 1

        # Inventory-aware smooth size tapering & toxicity size scaling
        tox_size_scale = max(0.25, 1.0 - 0.65 * toxicity)
        base_sz = self.risk.base_quote_size * tox_size_scale

        long_ratio = max(0.0, q / max(1, q_max))
        short_ratio = max(0.0, -q / max(1, q_max))
        bid_size = int(round(base_sz * max(0.0, 1.0 - long_ratio ** 1.6)))
        ask_size = int(round(base_sz * max(0.0, 1.0 - short_ratio ** 1.6)))

        # Ensure at least 1 unit when headroom exists and not at extreme toxicity freeze
        if q < q_max and bid_size == 0 and long_ratio < 0.90:
            bid_size = 1
        if q > -q_max and ask_size == 0 and short_ratio < 0.90:
            ask_size = 1

        # Active risk-shedding if heavily loaded during toxic directional storm
        urgent_side: Optional[Side] = None
        urgent_qty = 0
        if q >= int(0.75 * q_max) and (toxicity > 0.62 or self._ofi_ema < -0.75):
            urgent_side = Side.SELL
            urgent_qty = min(3, max(1, q - int(0.55 * q_max)))
        elif q <= -int(0.75 * q_max) and (toxicity > 0.62 or self._ofi_ema > 0.75):
            urgent_side = Side.BUY
            urgent_qty = min(3, max(1, abs(q) - int(0.55 * q_max)))

        intent = QuoteIntent(
            bid_tick=bid_tick,
            ask_tick=ask_tick,
            bid_size=bid_size,
            ask_size=ask_size,
            post_only=True,
            cancel_existing=True,
            urgent_liquidation_side=urgent_side,
            urgent_liquidation_qty=urgent_qty,
        )
        return apply_risk_guardrails(
            intent,
            inventory=q,
            max_inventory=q_max,
            min_spread_ticks=self.risk.min_spread_ticks,
            halted=self.halted,
        )
