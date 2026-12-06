"""Baseline market-making agents for head-to-head tournament benchmarking."""

from __future__ import annotations

import math
from typing import Optional

from mm_agent.agents.base import BaseMarketMaker, RiskConfig, apply_risk_guardrails
from mm_agent.types import AccountState, BookSnapshot, QuoteIntent


class NaiveSymmetricMM(BaseMarketMaker):
    """Fixed-spread symmetric quoter around mid-price with basic inventory cap."""

    def __init__(
        self,
        agent_id: str = "naive_mm",
        risk: Optional[RiskConfig] = None,
        half_spread_ticks: int = 2,
    ) -> None:
        super().__init__(agent_id=agent_id, risk=risk)
        self.half_spread_ticks = max(1, half_spread_ticks)

    def on_book(self, snapshot: BookSnapshot, account: AccountState) -> QuoteIntent:
        mid_tick = max(2, int(round(snapshot.mid_price / snapshot.tick_size)))
        self.last_fair_value = snapshot.mid_price
        self.last_toxicity = 0.0
        self.last_vpin = 0.0

        bid_tick = mid_tick - self.half_spread_ticks
        ask_tick = mid_tick + self.half_spread_ticks
        if snapshot.best_ask_tick is not None and bid_tick >= snapshot.best_ask_tick:
            bid_tick = snapshot.best_ask_tick - 1
        if snapshot.best_bid_tick is not None and ask_tick <= snapshot.best_bid_tick:
            ask_tick = snapshot.best_bid_tick + 1

        intent = QuoteIntent(
            bid_tick=bid_tick,
            ask_tick=ask_tick,
            bid_size=self.risk.base_quote_size,
            ask_size=self.risk.base_quote_size,
            post_only=True,
        )
        return apply_risk_guardrails(
            intent,
            inventory=account.inventory,
            max_inventory=self.risk.max_inventory,
            min_spread_ticks=self.risk.min_spread_ticks,
        )


class VanillaAvellanedaStoikovMM(BaseMarketMaker):
    """Classic Avellaneda-Stoikov MM without VPIN, OFI, or anti-spoof protection."""

    def __init__(
        self,
        agent_id: str = "vanilla_as",
        risk: Optional[RiskConfig] = None,
        gamma: float = 1.2,
        kappa: float = 35.0,
        horizon_tau: float = 4.0,
    ) -> None:
        super().__init__(agent_id=agent_id, risk=risk)
        self.gamma = gamma
        self.kappa = kappa
        self.horizon_tau = horizon_tau
        self._prev_mid: Optional[float] = None
        self._sigma: float = 0.03

    def on_book(self, snapshot: BookSnapshot, account: AccountState) -> QuoteIntent:
        tick = snapshot.tick_size
        mid = snapshot.mid_price
        if self._prev_mid is not None:
            dm = abs(mid - self._prev_mid)
            self._sigma = max(0.6 * tick, math.sqrt(0.9 * (self._sigma ** 2) + 0.1 * (dm ** 2)))
        self._prev_mid = mid

        self.last_fair_value = mid
        self.last_toxicity = 0.0
        self.last_vpin = 0.0

        q = account.inventory
        sigma2 = self._sigma ** 2
        reservation = mid - q * self.gamma * sigma2 * self.horizon_tau
        half_spread = 0.5 * self.gamma * sigma2 * self.horizon_tau + (1.0 / self.gamma) * math.log(
            1.0 + self.gamma / self.kappa
        )
        half_spread = max(0.5 * self.risk.min_spread_ticks * tick, half_spread)

        bid_tick = int(math.floor((reservation - half_spread) / tick))
        ask_tick = int(math.ceil((reservation + half_spread) / tick))
        if snapshot.best_ask_tick is not None and bid_tick >= snapshot.best_ask_tick:
            bid_tick = snapshot.best_ask_tick - 1
        if snapshot.best_bid_tick is not None and ask_tick <= snapshot.best_bid_tick:
            ask_tick = snapshot.best_bid_tick + 1

        intent = QuoteIntent(
            bid_tick=bid_tick,
            ask_tick=ask_tick,
            bid_size=self.risk.base_quote_size,
            ask_size=self.risk.base_quote_size,
            post_only=True,
        )
        return apply_risk_guardrails(
            intent,
            inventory=q,
            max_inventory=self.risk.max_inventory,
            min_spread_ticks=self.risk.min_spread_ticks,
        )


class SpreadUndercutterMM(BaseMarketMaker):
    """Aggressive penny-jumper that tightens 1 tick inside top-of-book microprice."""

    def __init__(
        self,
        agent_id: str = "undercutter",
        risk: Optional[RiskConfig] = None,
    ) -> None:
        super().__init__(agent_id=agent_id, risk=risk)

    def on_book(self, snapshot: BookSnapshot, account: AccountState) -> QuoteIntent:
        self.last_fair_value = snapshot.microprice
        self.last_toxicity = 0.0
        self.last_vpin = 0.0

        tick = snapshot.tick_size
        if snapshot.best_bid_tick and snapshot.best_ask_tick:
            spread = snapshot.best_ask_tick - snapshot.best_bid_tick
            if spread >= 3:
                bid_tick = snapshot.best_bid_tick + 1
                ask_tick = snapshot.best_ask_tick - 1
            else:
                bid_tick = snapshot.best_bid_tick
                ask_tick = snapshot.best_ask_tick
        else:
            mid_tick = max(2, int(round(snapshot.mid_price / tick)))
            bid_tick = mid_tick - 1
            ask_tick = mid_tick + 1

        # Slight linear skew only
        skew_ticks = int(round(account.inventory / max(4, self.risk.max_inventory // 3)))
        bid_tick = max(1, bid_tick - skew_ticks)
        ask_tick = max(bid_tick + 1, ask_tick - skew_ticks)

        intent = QuoteIntent(
            bid_tick=bid_tick,
            ask_tick=ask_tick,
            bid_size=self.risk.base_quote_size,
            ask_size=self.risk.base_quote_size,
            post_only=True,
        )
        return apply_risk_guardrails(
            intent,
            inventory=account.inventory,
            max_inventory=self.risk.max_inventory,
            min_spread_ticks=self.risk.min_spread_ticks,
        )
