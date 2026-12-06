"""Base market-maker interface and non-negotiable risk guardrail enforcement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from mm_agent.types import AccountState, BookSnapshot, Fill, QuoteIntent, Side


@dataclass(slots=True)
class RiskConfig:
    max_inventory: int = 40
    base_quote_size: int = 4
    min_spread_ticks: int = 2
    max_spread_ticks: int = 40
    max_drawdown: float = 250.0


def apply_risk_guardrails(
    intent: QuoteIntent,
    inventory: int,
    max_inventory: int,
    min_spread_ticks: int = 1,
    halted: bool = False,
) -> QuoteIntent:
    """Enforce hard invariants on any QuoteIntent before exchange submission.

    Guarantees:
    1. If halted, all passive quote sizes are zeroed (only risk-reducing liquidation allowed).
    2. Never quote on a side whose fill could push |inventory| > max_inventory.
    3. Strictly positive integer ticks and zero crossed quotes (bid_tick < ask_tick).
    """
    if halted:
        liq_side = None
        liq_qty = 0
        if inventory > 0:
            liq_side = Side.SELL
            liq_qty = min(inventory, 5)
        elif inventory < 0:
            liq_side = Side.BUY
            liq_qty = min(abs(inventory), 5)
        return QuoteIntent(
            bid_tick=None,
            ask_tick=None,
            bid_size=0,
            ask_size=0,
            post_only=True,
            cancel_existing=True,
            urgent_liquidation_side=liq_side,
            urgent_liquidation_qty=liq_qty,
        )

    bid_tick = intent.bid_tick
    ask_tick = intent.ask_tick
    bid_size = max(0, int(intent.bid_size))
    ask_size = max(0, int(intent.ask_size))

    # Strict inventory ceiling: remaining headroom on each side
    buy_headroom = max(0, max_inventory - inventory)
    sell_headroom = max(0, max_inventory + inventory)
    bid_size = min(bid_size, buy_headroom)
    ask_size = min(ask_size, sell_headroom)

    if bid_tick is not None:
        bid_tick = max(1, int(bid_tick))
    if ask_tick is not None:
        ask_tick = max(2, int(ask_tick))

    # Prevent crossed or locked quotes
    if bid_tick is not None and ask_tick is not None:
        if bid_tick >= ask_tick:
            mid_tick = max(2, (bid_tick + ask_tick) // 2)
            half = max(1, min_spread_ticks // 2)
            bid_tick = max(1, mid_tick - half)
            ask_tick = max(bid_tick + max(1, min_spread_ticks), mid_tick + half)

    if bid_size == 0:
        bid_tick = None
    if ask_size == 0:
        ask_tick = None

    return QuoteIntent(
        bid_tick=bid_tick,
        ask_tick=ask_tick,
        bid_size=bid_size,
        ask_size=ask_size,
        post_only=intent.post_only,
        cancel_existing=intent.cancel_existing,
        urgent_liquidation_side=intent.urgent_liquidation_side,
        urgent_liquidation_qty=intent.urgent_liquidation_qty,
    )


class BaseMarketMaker(ABC):
    """Abstract base class for all market-making agents."""

    def __init__(self, agent_id: str, risk: Optional[RiskConfig] = None) -> None:
        self.agent_id = agent_id
        self.risk = risk or RiskConfig()
        self.last_fair_value: float = 0.0
        self.last_toxicity: float = 0.0
        self.last_vpin: float = 0.0
        self.halted: bool = False

    @abstractmethod
    def on_book(self, snapshot: BookSnapshot, account: AccountState) -> QuoteIntent:
        """Observe current book & own account and emit quoting intent."""

    def on_fill(self, fill: Fill, account: AccountState) -> None:
        """Optional callback invoked immediately when this agent gets a fill."""
