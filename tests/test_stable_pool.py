"""Same-day membership continuity and fail-closed source handling.

@author cylovelife
"""

import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quant_agent.application.investing import selection, stable_pool
from quant_agent.infrastructure.market_data import fetcher

DAY = "2026-12-30"
CFG = {
    "filters": {
        m: {"min_amount": 1e8, "min_price": 2, "pct_range": [-7.5, 1.5], "top_by_amount": 3}
        for m in ("cn", "etf")
    }
}
PARAMS = dict(
    weights=dict(boll=0, rsi=0, macd=0, volume=1, trend=0, drawdown=0),
    score_threshold=62.0,
    backtest=dict(hold_days=1),
)


def daily(count=108):
    frame = pd.DataFrame(
        dict(
            date=pd.bdate_range(end=DAY, periods=count),
            open=10.0,
            high=11.0,
            low=9.0,
            close=10.0,
            volume=100.0,
            amount=0.0,
        )
    )
    frame.iloc[-1, frame.columns.get_loc("volume")] = 50.0
    frame.attrs.update(adjust="qfq", source="test", fetched_at=DAY + "T16:05:00+08:00")
    return frame


def board():
    return pd.DataFrame(
        dict(
            code=list("abcdefg"),
            name=["A", "B", "C", "D", "E", "ST X", "G"],
            price=10.0,
            pct=[-7.5, -7.4, -7.0, -7.6, -6.0, -7.8, -7.7],
            amount=[2e8] * 6 + [1],
        )
    )


def anchor(codes, source="tencent_rank_pct"):
    return dict(
        source=source,
        record_id="a" * 64,
        trace_digest="b" * 64,
        observed_at=DAY + "T14:35:00+08:00",
        members=[{"code": c, "name": c.upper()} for c in codes],
    )


def select(pool, bars, *, blocked=None):
    context = {
        "series": {
            f"{m}:{k}": dict(data_usable=k != blocked, new_signal_allowed=k != blocked)
            for m, k in bars
        }
    }
    return selection.select_market(pool, bars, context, PARAMS, bt_limit=10, limit=8)


def test_close_carries_budget_without_weakening_floor_or_liquidity():
    bars = {}

    def load(c, m, mid=None):
        assert (m, c) not in bars
        bars[m, c] = daily()
        return bars[m, c]

    spotted = board()
    pool = stable_pool.build_pool(
        spotted,
        "cn",
        CFG,
        PARAMS,
        load,
        2,
        asof=DAY,
        source="tencent_rank_pct",
        anchor=anchor("cd"),
    )
    assert pool.budgeted == list("abcd")
    assert pool.stability["extra_codes"] == ["c", "d"]
    picks, info = select(pool, bars)
    assert set(picks.code) == set("abc")
    r = {x["code"]: x for x in info["trace"]}
    assert r["d"]["decision"] == "below_floor" and r["d"]["score"] == 100
    assert r["a"]["decision"] == "selected"
    assert r["g"]["decision"] == "prefilter"
    assert spotted.equals(board())
    plain = stable_pool.build_pool(
        spotted,
        "cn",
        CFG,
        PARAMS,
        lambda *_: daily(),
        2,
        asof=DAY,
        source="tencent_rank_pct",
        anchor=anchor("fg"),
    )
    assert plain.budgeted == ["a", "b"]


def test_etf_uses_original_primary_members_current_qfq_and_no_fake_turnover():
    bars = {("etf", "x"): daily(), ("etf", "y"): daily()}

    def load(c, m, mid=None):
        return bars[m, c]

    pool = stable_pool.build_pool(
        board(),
        "etf",
        CFG,
        PARAMS,
        load,
        2,
        asof=DAY,
        source="tencent_quote_list",
        anchor=anchor("xy", "eastmoney_clist"),
    )
    assert pool.budgeted == ["x", "y"] and pool.stability["mode"] == "primary_fallback"
    assert pool.board.code.tolist() == ["x", "y"]
    picks, info = select(pool, bars)
    assert set(picks.code) == {"x", "y"} and all(picks.price == 10.0) and all(picks.pct == 0)
    assert picks.amount.isna().all()
    assert all(x["amount"] is None for x in info["trace"])
    picks, info = select(pool, bars, blocked="y")
    assert picks.empty and info["stability"]["mode"] == "paused" and info["admitted"] == 0


@pytest.mark.parametrize(
    "reason", ["no_anchor", "no_bars", "stale", "future", "raw", "zero", "missing_member"]
)
def test_unusable_fallback_cannot_feed_selection(reason):
    a = None if reason == "no_anchor" else anchor("xy", "eastmoney_clist")
    bars = {("etf", c): daily() for c in ["x", "y"]}
    f = bars["etf", "x"]
    if reason == "no_bars":
        bars["etf", "x"] = None
    elif reason == "stale":
        bars["etf", "x"] = f.iloc[:-1]
    elif reason == "future":
        f.loc[f.index[-1], "date"] = pd.Timestamp("2027-01-01")
    elif reason == "raw":
        f.attrs["adjust"] = "raw"
    elif reason == "zero":
        f.loc[f.index[-1], "close"] = 0
    elif reason == "missing_member":
        bars["etf", "y"] = None
    pool = stable_pool.build_pool(
        board(),
        "etf",
        CFG,
        PARAMS,
        lambda c, m, *_: bars[m, c],
        2,
        asof=DAY,
        source="tencent_quote_list",
        anchor=a,
    )
    picks, info = select(pool, bars)
    assert picks.empty and info["stability"]["mode"] == "paused"
    assert not any(
        item["decision"] in {"observation", "selected", "outside_limit"} for item in info["trace"]
    )


def test_regular_first_pass_stays_on_original_members():
    pool = stable_pool.build_pool(
        board(),
        "cn",
        CFG,
        PARAMS,
        lambda *_: daily(),
        2,
        asof="2026-12-29",
        source="tencent_rank_pct",
        anchor=None,
    )
    assert pool.budgeted == ["a", "b"] and pool.stability["mode"] == "regular"


def test_close_cannot_reuse_intraday_rank_even_inside_ttl(tmp_path, monkeypatch):
    tz = ZoneInfo("Asia/Shanghai")
    p = tmp_path / "rank.json"
    p.write_text("[1]")
    prior = datetime(2026, 12, 30, 15, 55, tzinfo=tz).timestamp()
    os.utime(p, (prior, prior))
    monkeypatch.setattr(fetcher, "_cache_path", lambda _: str(p))
    monkeypatch.setattr(fetcher.time, "time", lambda: prior + 120)
    assert fetcher._cached_json("spot_etf", lambda: [2], 30) == [1]
    monkeypatch.setattr(fetcher.time, "time", lambda: prior + 600)
    assert fetcher._cached_json("spot_etf", lambda: [2], 30) == [2]


@pytest.mark.parametrize(
    "price,allowed", [(9.60, True), (10.10, True), (9.5999, False), (10.1001, False)]
)
def test_fallback_price_range_is_inclusive(price, allowed):
    limits = {"filters": {"etf": {**CFG["filters"]["etf"], "pct_range": [-4.0, 1.0]}}}
    f = daily()
    f.loc[f.index[-1], "close"] = price
    pool = stable_pool.build_pool(
        board(),
        "etf",
        limits,
        PARAMS,
        lambda *_: f,
        1,
        asof=DAY,
        source="tencent_quote_list",
        anchor=anchor("x", "eastmoney_clist"),
    )
    assert ("x" not in pool.stability["excluded"]) is allowed


def test_diagnostic_rows_cannot_reorder_ties_or_feed_legacy_comparison(monkeypatch):
    from quant_agent.application.investing.history_replay import legacy_candidates

    def unstable(frame, *args, **kwargs):
        # Equal scores inverted by the scorer. Highest score is diagnostic only.
        return frame.assign(market="cn", score=[70.0, 70.0, 99.0]).iloc[::-1].reset_index(drop=True)

    monkeypatch.setattr(stable_pool, "score_candidates", unstable)
    pool = stable_pool.build_pool(
        board(),
        "cn",
        CFG,
        PARAMS,
        lambda *_: daily(),
        2,
        asof=DAY,
        source="tencent_rank_pct",
        anchor=anchor("ad"),
    )
    assert pool.rated.code.tolist() == ["d", "a", "b"]
    bars = {("cn", k): daily() for k in pool.budgeted}
    data = {
        "series": {
            f"cn:{k}": {"new_signal_allowed": True, "data_usable": True} for k in pool.budgeted
        }
    }
    _, info = selection.select_market(pool, bars, data, PARAMS, bt_limit=1, limit=1)
    assert info["selected_codes"] == ["a"]
    assert legacy_candidates(pool, bars, data, dict(backtest_top_n=1, top_picks_per_market=1)) == [
        ("a", 70.0)
    ]


@pytest.mark.parametrize("source", [None, "unverified", "sina_spot_list"])
def test_unknown_board_without_valid_primary_must_not_enter_etf_pool(source):
    pool = stable_pool.build_pool(
        board(),
        "etf",
        CFG,
        PARAMS,
        lambda *_: pytest.fail("unexpected call"),
        2,
        asof=DAY,
        source=source,
        anchor=None,
    )
    assert pool.stability["mode"] == "paused" and not pool.budgeted
