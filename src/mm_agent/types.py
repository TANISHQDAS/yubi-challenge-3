"""Core domain types for the Limit Order Book, market simulator, and agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1


class Regime(str, Enum):
    NORMAL = "normal"
    TOXIC_INFORMED = "toxic_informed"
    SPOOFING_PREDATORY = "spoofing_predatory"
    FLASH_CRASH = "flash_crash"
    MULTI_REGIME = "multi_regime"


@dataclass(slots=True)
class LimitOrder:
    order_id: int
    owner_id: str
    side: Side
    price_tick: int
    qty: int
    seq: int
    step: int


@dataclass(slots=True)
class Fill:
    trade_id: int
    step: int
    price_tick: int
    price: float
    qty: int
    aggressor_side: Side
    maker_id: str
    taker_id: str
    maker_order_id: int
    taker_order_id: int
    maker_fee: float
    taker_fee: float


@dataclass(slots=True)
class QuoteIntent:
    bid_tick: Optional[int]
    ask_tick: Optional[int]
    bid_size: int
    ask_size: int
    post_only: bool = True
    cancel_existing: bool = True
    urgent_liquidation_side: Optional[Side] = None
    urgent_liquidation_qty: int = 0


@dataclass(slots=True)
class LevelSummary:
    price_tick: int
    price: float
    qty: int


@dataclass(slots=True)
class BookSnapshot:
    step: int
    tick_size: float
    best_bid_tick: Optional[int]
    best_ask_tick: Optional[int]
    best_bid_qty: int
    best_ask_qty: int
    mid_price: float
    microprice: float
    spread_ticks: int
    bids: list[LevelSummary]
    asks: list[LevelSummary]
    last_trade_price: float
    recent_fills: list[Fill]
    cancelled_bid_qty: int = 0
    cancelled_ask_qty: int = 0


@dataclass(slots=True)
class AccountState:
    owner_id: str
    cash: float = 0.0
    inventory: int = 0
    fees_paid: float = 0.0
    volume_traded: int = 0
    maker_fills: int = 0
    taker_fills: int = 0

    def equity(self, mark_price: float) -> float:
        return self.cash + self.inventory * mark_price


@dataclass(slots=True)
class AgentTelemetry:
    step: int
    equity: float
    cash: float
    inventory: int
    bid_price: Optional[float]
    ask_price: Optional[float]
    bid_size: int
    ask_size: int
    fair_value: float
    toxicity: float
    vpin: float
    effective_spread_ticks: float
    halted: bool = False
    decision_ns: int = 0


@dataclass(slots=True)
class InvariantReport:
    passed: bool
    checks: dict[str, bool]
    details: dict[str, str]
    metrics: dict[str, float] = field(default_factory=dict)
