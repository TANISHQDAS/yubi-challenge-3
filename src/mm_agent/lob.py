"""Deterministic price-time priority Limit Order Book (LOB) matching engine."""

from __future__ import annotations

from bisect import insort
from collections import deque
from typing import Optional

from mm_agent.types import (
    AccountState,
    BookSnapshot,
    Fill,
    LevelSummary,
    LimitOrder,
    Side,
)


class LimitOrderBook:
    """In-memory price-time priority LOB with integer ticks and exact account ledger."""

    def __init__(
        self,
        tick_size: float = 0.01,
        initial_mid: float = 100.0,
        maker_fee_bps: float = 0.0,
        taker_fee_bps: float = 1.5,
    ) -> None:
        if tick_size <= 0:
            raise ValueError("tick_size must be strictly positive")
        self.tick_size = tick_size
        self.maker_fee_rate = maker_fee_bps / 10_000.0
        self.taker_fee_rate = taker_fee_bps / 10_000.0

        self.bids: dict[int, deque[LimitOrder]] = {}
        self.asks: dict[int, deque[LimitOrder]] = {}
        self.bid_prices: list[int] = []  # ascending; best bid is [-1]
        self.ask_prices: list[int] = []  # ascending; best ask is [0]

        self.orders: dict[int, LimitOrder] = {}
        self.owner_orders: dict[str, set[int]] = {}
        self.accounts: dict[str, AccountState] = {}

        self._next_order_id = 1
        self._next_seq = 1
        self._next_trade_id = 1
        self.current_step = 0
        self.last_trade_price = initial_mid
        self.last_mid_price = initial_mid

        self.step_fills: list[Fill] = []
        self.all_fills: list[Fill] = []
        self.step_cancelled_bid_qty = 0
        self.step_cancelled_ask_qty = 0

    def price_to_tick(self, price: float) -> int:
        return max(1, int(round(price / self.tick_size)))

    def tick_to_price(self, tick: int) -> float:
        return round(tick * self.tick_size, 8)

    def ensure_account(self, owner_id: str, initial_cash: float = 0.0) -> AccountState:
        acct = self.accounts.get(owner_id)
        if acct is None:
            acct = AccountState(owner_id=owner_id, cash=initial_cash)
            self.accounts[owner_id] = acct
        return acct

    def begin_step(self, step: int) -> None:
        self.current_step = step
        self.step_fills = []
        self.step_cancelled_bid_qty = 0
        self.step_cancelled_ask_qty = 0

    @property
    def best_bid_tick(self) -> Optional[int]:
        return self.bid_prices[-1] if self.bid_prices else None

    @property
    def best_ask_tick(self) -> Optional[int]:
        return self.ask_prices[0] if self.ask_prices else None

    def _add_resting(self, order: LimitOrder) -> None:
        book = self.bids if order.side is Side.BUY else self.asks
        prices = self.bid_prices if order.side is Side.BUY else self.ask_prices
        level = book.get(order.price_tick)
        if level is None:
            level = deque()
            book[order.price_tick] = level
            insort(prices, order.price_tick)
        level.append(order)
        self.orders[order.order_id] = order
        self.owner_orders.setdefault(order.owner_id, set()).add(order.order_id)

    def _remove_empty_level(self, side: Side, price_tick: int) -> None:
        book = self.bids if side is Side.BUY else self.asks
        prices = self.bid_prices if side is Side.BUY else self.ask_prices
        level = book.get(price_tick)
        if level is not None and len(level) == 0:
            del book[price_tick]
            prices.remove(price_tick)

    def cancel_order(self, order_id: int, count_cancellation: bool = True) -> bool:
        order = self.orders.pop(order_id, None)
        if order is None:
            return False
        book = self.bids if order.side is Side.BUY else self.asks
        level = book.get(order.price_tick)
        if level is not None:
            try:
                level.remove(order)
            except ValueError:
                pass
            if len(level) == 0:
                self._remove_empty_level(order.side, order.price_tick)
        owner_set = self.owner_orders.get(order.owner_id)
        if owner_set is not None:
            owner_set.discard(order_id)
        if count_cancellation:
            if order.side is Side.BUY:
                self.step_cancelled_bid_qty += order.qty
            else:
                self.step_cancelled_ask_qty += order.qty
        return True

    def cancel_owner_orders(self, owner_id: str, count_cancellation: bool = False) -> int:
        ids = list(self.owner_orders.get(owner_id, ()))
        cancelled = 0
        for oid in ids:
            if self.cancel_order(oid, count_cancellation=count_cancellation):
                cancelled += 1
        return cancelled

    def _would_cross(self, side: Side, price_tick: int) -> bool:
        if side is Side.BUY:
            ask = self.best_ask_tick
            return ask is not None and price_tick >= ask
        bid = self.best_bid_tick
        return bid is not None and price_tick <= bid

    def submit_limit(
        self,
        owner_id: str,
        side: Side,
        price_tick: int,
        qty: int,
        post_only: bool = False,
    ) -> tuple[Optional[int], list[Fill]]:
        if qty <= 0 or price_tick <= 0:
            return None, []
        self.ensure_account(owner_id)
        if post_only and self._would_cross(side, price_tick):
            return None, []

        order_id = self._next_order_id
        self._next_order_id += 1
        seq = self._next_seq
        self._next_seq += 1

        fills, remaining = self._match(
            taker_id=owner_id,
            taker_order_id=order_id,
            side=side,
            limit_tick=price_tick,
            qty=qty,
        )
        if remaining > 0:
            resting = LimitOrder(
                order_id=order_id,
                owner_id=owner_id,
                side=side,
                price_tick=price_tick,
                qty=remaining,
                seq=seq,
                step=self.current_step,
            )
            self._add_resting(resting)
            return order_id, fills
        return None, fills

    def submit_market(self, owner_id: str, side: Side, qty: int) -> list[Fill]:
        if qty <= 0:
            return []
        self.ensure_account(owner_id)
        order_id = self._next_order_id
        self._next_order_id += 1
        fills, _ = self._match(
            taker_id=owner_id,
            taker_order_id=order_id,
            side=side,
            limit_tick=None,
            qty=qty,
        )
        return fills

    def _match(
        self,
        taker_id: str,
        taker_order_id: int,
        side: Side,
        limit_tick: Optional[int],
        qty: int,
    ) -> tuple[list[Fill], int]:
        fills: list[Fill] = []
        remaining = qty
        opp_book = self.asks if side is Side.BUY else self.bids
        opp_prices = self.ask_prices if side is Side.BUY else self.bid_prices

        while remaining > 0 and opp_prices:
            best_tick = opp_prices[0] if side is Side.BUY else opp_prices[-1]
            if limit_tick is not None:
                if side is Side.BUY and best_tick > limit_tick:
                    break
                if side is Side.SELL and best_tick < limit_tick:
                    break

            level = opp_book[best_tick]
            while remaining > 0 and level:
                resting = level[0]
                # Self-trade prevention: cancel resting order belonging to same owner
                if resting.owner_id == taker_id:
                    level.popleft()
                    self.orders.pop(resting.order_id, None)
                    owner_set = self.owner_orders.get(resting.owner_id)
                    if owner_set is not None:
                        owner_set.discard(resting.order_id)
                    continue

                trade_qty = min(remaining, resting.qty)
                trade_price = self.tick_to_price(resting.price_tick)
                notional = trade_qty * trade_price
                maker_fee = notional * self.maker_fee_rate
                taker_fee = notional * self.taker_fee_rate

                fill = Fill(
                    trade_id=self._next_trade_id,
                    step=self.current_step,
                    price_tick=resting.price_tick,
                    price=trade_price,
                    qty=trade_qty,
                    aggressor_side=side,
                    maker_id=resting.owner_id,
                    taker_id=taker_id,
                    maker_order_id=resting.order_id,
                    taker_order_id=taker_order_id,
                    maker_fee=maker_fee,
                    taker_fee=taker_fee,
                )
                self._next_trade_id += 1
                self._apply_fill(fill)
                fills.append(fill)
                self.step_fills.append(fill)
                self.all_fills.append(fill)
                self.last_trade_price = trade_price

                remaining -= trade_qty
                resting.qty -= trade_qty
                if resting.qty == 0:
                    level.popleft()
                    self.orders.pop(resting.order_id, None)
                    owner_set = self.owner_orders.get(resting.owner_id)
                    if owner_set is not None:
                        owner_set.discard(resting.order_id)

            if len(level) == 0:
                del opp_book[best_tick]
                opp_prices.pop(0 if side is Side.BUY else -1)

        return fills, remaining

    def _apply_fill(self, fill: Fill) -> None:
        maker = self.ensure_account(fill.maker_id)
        taker = self.ensure_account(fill.taker_id)
        notional = fill.qty * fill.price

        if fill.aggressor_side is Side.BUY:
            # Taker buys, maker sells
            taker.inventory += fill.qty
            taker.cash -= notional + fill.taker_fee
            maker.inventory -= fill.qty
            maker.cash += notional - fill.maker_fee
        else:
            # Taker sells, maker buys
            taker.inventory -= fill.qty
            taker.cash += notional - fill.taker_fee
            maker.inventory += fill.qty
            maker.cash -= notional + fill.maker_fee

        taker.fees_paid += fill.taker_fee
        maker.fees_paid += fill.maker_fee
        taker.volume_traded += fill.qty
        maker.volume_traded += fill.qty
        taker.taker_fills += 1
        maker.maker_fills += 1

    def snapshot(self, depth: int = 5) -> BookSnapshot:
        bid_levels: list[LevelSummary] = []
        for tick in reversed(self.bid_prices[-depth:]):
            qty = sum(o.qty for o in self.bids[tick])
            bid_levels.append(
                LevelSummary(price_tick=tick, price=self.tick_to_price(tick), qty=qty)
            )

        ask_levels: list[LevelSummary] = []
        for tick in self.ask_prices[:depth]:
            qty = sum(o.qty for o in self.asks[tick])
            ask_levels.append(
                LevelSummary(price_tick=tick, price=self.tick_to_price(tick), qty=qty)
            )

        best_bid = bid_levels[0] if bid_levels else None
        best_ask = ask_levels[0] if ask_levels else None

        if best_bid is not None and best_ask is not None:
            mid = 0.5 * (best_bid.price + best_ask.price)
            denom = best_bid.qty + best_ask.qty
            micro = (
                (best_bid.price * best_ask.qty + best_ask.price * best_bid.qty) / denom
                if denom > 0
                else mid
            )
            spread_ticks = best_ask.price_tick - best_bid.price_tick
            self.last_mid_price = mid
        elif best_bid is not None:
            mid = best_bid.price + self.tick_size
            micro = mid
            spread_ticks = 2
            self.last_mid_price = mid
        elif best_ask is not None:
            mid = max(self.tick_size, best_ask.price - self.tick_size)
            micro = mid
            spread_ticks = 2
            self.last_mid_price = mid
        else:
            mid = self.last_mid_price
            micro = mid
            spread_ticks = 2

        return BookSnapshot(
            step=self.current_step,
            tick_size=self.tick_size,
            best_bid_tick=best_bid.price_tick if best_bid else None,
            best_ask_tick=best_ask.price_tick if best_ask else None,
            best_bid_qty=best_bid.qty if best_bid else 0,
            best_ask_qty=best_ask.qty if best_ask else 0,
            mid_price=mid,
            microprice=micro,
            spread_ticks=spread_ticks,
            bids=bid_levels,
            asks=ask_levels,
            last_trade_price=self.last_trade_price,
            recent_fills=list(self.step_fills),
            cancelled_bid_qty=self.step_cancelled_bid_qty,
            cancelled_ask_qty=self.step_cancelled_ask_qty,
        )
