"""Unit and invariant tests for the Limit Order Book matching engine."""

from __future__ import annotations

import pytest

from mm_agent.lob import LimitOrderBook
from mm_agent.types import Side


def test_price_time_priority_and_partial_fills() -> None:
    lob = LimitOrderBook(tick_size=0.01, initial_mid=100.0, maker_fee_bps=0.0, taker_fee_bps=0.0)
    lob.begin_step(0)

    o1, _ = lob.submit_limit("m1", Side.SELL, 10005, 5)
    o2, _ = lob.submit_limit("m2", Side.SELL, 10005, 5)
    o3, _ = lob.submit_limit("m3", Side.SELL, 10002, 4)
    assert o1 is not None and o2 is not None and o3 is not None

    # Aggressive buy of 7 shares: fills m3 (4 @ 100.02), then m1 (3 @ 100.05) before m2
    fills = lob.submit_market("taker", Side.BUY, 7)
    assert [(f.maker_id, f.qty, f.price_tick) for f in fills] == [
        ("m3", 4, 10002),
        ("m1", 3, 10005),
    ]
    assert lob.accounts["m3"].inventory == -4
    assert lob.accounts["m1"].inventory == -3
    assert lob.accounts["m2"].inventory == 0
    assert lob.accounts["taker"].inventory == 7


def test_post_only_rejects_crossing_orders() -> None:
    lob = LimitOrderBook(tick_size=0.01, initial_mid=100.0)
    lob.begin_step(0)
    lob.submit_limit("ask_owner", Side.SELL, 10002, 10)

    oid, fills = lob.submit_limit("mm", Side.BUY, 10002, 5, post_only=True)
    assert oid is None
    assert fills == []
    assert lob.best_ask_tick == 10002

    # Non-crossing post_only succeeds
    oid2, fills2 = lob.submit_limit("mm", Side.BUY, 10001, 5, post_only=True)
    assert oid2 is not None
    assert fills2 == []
    assert lob.best_bid_tick == 10001


def test_self_trade_prevention_prevents_wash_trades() -> None:
    lob = LimitOrderBook(tick_size=0.01, initial_mid=100.0)
    lob.begin_step(0)
    lob.submit_limit("alice", Side.SELL, 10005, 5)
    lob.submit_limit("bob", Side.SELL, 10006, 5)

    # Alice submits market buy: her own resting ask at 100.05 must be cancelled, matching bob at 100.06
    fills = lob.submit_market("alice", Side.BUY, 4)
    assert len(fills) == 1
    assert fills[0].maker_id == "bob"
    assert fills[0].taker_id == "alice"
    assert fills[0].price_tick == 10006
    assert all(f.maker_id != f.taker_id for f in lob.all_fills)


def test_accounting_conservation_across_fills_and_fees() -> None:
    lob = LimitOrderBook(tick_size=0.01, initial_mid=100.0, maker_fee_bps=-0.5, taker_fee_bps=2.0)
    lob.begin_step(0)
    lob.submit_limit("mm1", Side.BUY, 9998, 10)
    lob.submit_limit("mm2", Side.SELL, 10002, 10)
    lob.submit_market("t1", Side.BUY, 6)
    lob.submit_market("t2", Side.SELL, 4)

    # Zero-sum inventory conservation across all participants
    assert sum(a.inventory for a in lob.accounts.values()) == 0
    # Cash + fees conservation: total cash across all accounts == -total_fees_paid
    total_cash = sum(a.cash for a in lob.accounts.values())
    total_fees = sum(a.fees_paid for a in lob.accounts.values())
    assert total_cash == pytest.approx(-total_fees, abs=1e-9)
