"""Signal policy and isolation of market diagnostics.

@author cylovelife
"""

import pandas as pd
import pytest

from quant_agent.application.investing.selection import (
    RatedPool,
    rank_pool,
    select_market,
    validation_bars,
)
from quant_agent.application.research.backtest import backtest_symbol


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2026-01-01", periods=100),
            "open": 10.0,
            "close": 10.0,
            "high": 10.0,
            "low": 10.0,
            "volume": 100.0,
            "amount": 1000.0,
        }
    )


def settings():
    return dict(
        weights=dict(boll=0, rsi=0, macd=0, volume=1, trend=0, drawdown=0),
        score_threshold=62.0,
        backtest=dict(hold_days=1),
    )


def test_original_trades_count_only_at_present_score(prices):
    p = settings()
    p["score_threshold"] = 50
    prices.loc[70, "volume"] = 50.0
    s = backtest_symbol(prices, p, at_score=95.0)
    assert s["signals"] > 1 and s["at_score"] == 1
    assert backtest_symbol(prices, p, at_score=101.0)["at_score"] == 0


def test_admit_before_limit_keep_observation_trace(prices):
    board = pd.DataFrame(
        {
            "code": ["a", "b", "c", "d", "e", "f"],
            "market": "cn",
            "name": "name",
            "price": 10.0,
            "amount": 2e8,
            "pct": -2.0,
            "score": [85.0, 81.0, 62.0, 61.9, 50.0, 49.0],
        }
    )
    pool = RatedPool("cn", board, board.code.tolist(), board.code.tolist()[:5], board.iloc[:5])
    bars = {("cn", c): prices for c in "abcdef"}
    bars["cn", "b"] = prices.iloc[1:]
    bars["etf", "510300"] = prices
    context = {
        "series": {
            f"cn:{c}": {"new_signal_allowed": c != "a", "data_usable": c != "a"} for c in "abcdef"
        }
    }
    approved = validation_bars({"cn": pool}, bars, context)
    assert set(approved) == {("cn", c) for c in "bcde"}
    picks, summary = select_market(pool, bars, context, settings(), bt_limit=1, limit=2)
    assert picks.code.tolist() == ["c"]
    assert summary["selected"] == summary["admitted"] == 1
    states = {row["code"]: row["decision"] for row in summary["trace"]}
    assert states == dict(
        a="data_blocked",
        b="short_history",
        c="selected",
        d="observation",
        e="observation",
        f="outside_budget",
    )
    assert picks.bt_at_score.iloc[0] == picks.bt_signals.iloc[0] > 0
    empty, diag = select_market(pool, bars, {}, settings(), bt_limit=2, limit=2)
    assert empty.empty and diag["admitted"] == 0


def test_selected_rules_do_not_change_score_or_fetch_unbudgeted(prices):
    spot = pd.DataFrame(
        {
            "code": ["a", "b", "c"],
            "price": 10.0,
            "name": "X",
            "pct": [-1.0, -3.0, -2.0],
            "amount": 2e8,
        }
    )
    prices.loc[99, "volume"] = 50.0
    seen = []

    def load(c, m, mid):
        seen.append((m, c))
        return prices

    pool = rank_pool(spot, "cn", {"filters": {"cn": {}}}, settings(), load, 2)
    assert pool.budgeted == ["b", "c"] and seen == [("cn", "b"), ("cn", "c")]
    assert pool.rated.score.tolist() == [100.0, 100.0]
    assert pool.rated.code.tolist() == ["b", "c"]
