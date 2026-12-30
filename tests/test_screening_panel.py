"""Fixed-window screening, market separation and daily research persistence.

@author cylovelife
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_agent.application.research import daily
from quant_agent.domain.research.factors import build_panel, rolling_factor_ic
from quant_agent.domain.research.screening import evaluate_panel
from quant_agent.domain.trading.labels import LabelSpec, resolve_trade


@pytest.fixture
def params():
    return json.loads((Path(__file__).resolve().parents[1] / "params/params.json").read_text())


def _bars(seed=0, size=95):
    rng = np.random.default_rng(seed)
    opens = rng.uniform(96.0, 104.0, size)
    closes = rng.uniform(88.0, 112.0, size)
    bars = pd.DataFrame(
        {
            "date": pd.bdate_range(end="2026-11-10", periods=size),
            "open": opens,
            "close": closes,
            "high": 120.0,
            "low": 80.0,
            "volume": rng.uniform(50.0, 150.0, size),
            "amount": 1500.0,
            "src": "fixture",
        }
    )
    bars.attrs["fetched_at"] = "2026-11-10 18:00:00"
    return bars


def _one_date(volume, ret):
    bars = _bars()
    bars["open"] = bars["close"] = 100.0
    bars["volume"] = 100.0
    bars.loc[70:, "volume"] = volume * 2.0 ** np.arange(len(bars) - 70)
    bars.loc[75, "close"] = 100 * (1 + ret)
    return bars


def test_top_two_split_ties_and_compare_only_within_a_market(params):
    params["weights"] = {k: float(k == "volume") for k in params["weights"]}
    params["score_threshold"] = 50.2
    returns = [0.02, -0.01, 0.07, 0.01, 0.04]
    bars = {
        ("cn", str(i)): _one_date(v, ret)
        for i, (v, ret) in enumerate(zip([70, 100, 100, 110, 120], returns))
    }
    bars[("etf", "0")] = _one_date(70, -0.03)
    observed = evaluate_panel(bars, params)
    a, b = observed["cn"], observed["etf"]
    assert (a["n"], a["paired_days"], a["days"]) == (5, 1, 1)
    expected = (returns[0] + np.mean(returns[1:3])) / 2
    assert a["top2_avg"] == pytest.approx(expected)
    assert a["pool_avg"] == pytest.approx(np.mean(returns))
    assert a["top2_delta"] == pytest.approx(expected - np.mean(returns))
    assert a["top2_next_delta"] == pytest.approx(a["top2_delta"])
    assert b["n"] == 1 and b["avg"] == pytest.approx(-0.03)
    assert b["paired_days"] == 0 and b["top2_delta"] is None and b["rolling"] is None
    assert evaluate_panel(dict(reversed(list(bars.items()))), params)["cn"][
        "top2_avg"
    ] == pytest.approx(expected)


@pytest.mark.parametrize("stop,take", [(-0.05, 0.08), (None, None), (-0.04, None), (None, 0.04)])
def test_exit_counterfactual_matches_trade_labels_on_exact_common_dates(params, stop, take):
    params["score_threshold"] = 0.0
    params["backtest"] = {"hold_days": 3, "stop_loss": stop, "take_profit": take}
    bars = _bars(size=86)
    spec = LabelSpec.from_params(params)
    stats = evaluate_panel({("cn", "X"): bars}, params)["cn"]
    early, later, days = [], [], []
    for index in range(70, len(bars) - spec.hold_days - 1):
        result = resolve_trade(bars, str(bars.date.iloc[index])[:10], spec)
        assert result["status"] == "mature"
        early.append(result["ret"])
        days.append(result["days_held"])
        exit_open = bars.open.iloc[index + result["days_held"] + 1]
        later.append(
            result["ret"]
            if result["reason"] == "持有到期"
            else exit_open / result["entry_price"] - 1
        )
    assert stats["n"] == len(early)
    assert stats["avg"] == pytest.approx(np.mean(early))
    assert stats["next_avg"] == pytest.approx(np.mean(later))
    assert stats["cost_avg"] == pytest.approx(np.mean(later) - 0.0005)
    assert stats["day1"] == days.count(1)
    assert sum(b["n"] for b in stats["buckets"]) == len(early)


def test_last_holding_day_trigger_delays_to_next_open_while_expiry_does_not(params):
    params["weights"] = {k: float(k == "volume") for k in params["weights"]}
    params["score_threshold"] = 62.0
    bars = _one_date(75, 0.09)
    bars.loc[76, "open"] = 97.0
    stats = evaluate_panel({("cn", "X"): bars}, params)["cn"]
    assert stats["avg"] == pytest.approx(0.09)
    assert stats["next_avg"] == pytest.approx(-0.03)
    assert stats["day1"] == 0
    assert sum(row["n"] for row in stats["buckets"]) == 1


def test_insufficient_and_untriggered_do_not_invent_zero_returns(params):
    params["score_threshold"] = 101
    a = evaluate_panel({("cn", "a"): _bars(size=80), ("etf", "b"): _bars()}, params)
    assert a["cn"]["symbols"] == 0 and a["etf"]["symbols"] == 1
    for v in a.values():
        assert v["n"] == 0 and v["paired_days"] == 0
        assert v["avg"] is v["next_avg"] is v["cost_avg"] is v["top2_delta"] is None
        assert all(row["avg"] is None for row in v["buckets"])
    assert evaluate_panel({}, params) == {}
    json.dumps(a, allow_nan=False)


def test_non_scoring_prices_and_markets_rejected(params):
    raw = _bars()
    raw.attrs["adjust"] = "raw"
    with pytest.raises(ValueError, match="qfq"):
        evaluate_panel({("cn", "X"): raw}, params)
    with pytest.raises(ValueError, match="etf"):
        evaluate_panel({("hk", "X"): _bars()}, params)


@pytest.mark.parametrize("invalid", [70, 72, 76])
def test_require_volume_from_signal_through_last_possible_exit_open(params, invalid):
    params["weights"] = {k: float(k == "volume") for k in params["weights"]}
    params["score_threshold"] = 62.0
    bars = _one_date(75, 0.09)
    bars.loc[71, "close"] = 90.0  # exit on day one
    bars.loc[invalid, "volume"] = 0.0
    stats = evaluate_panel({("cn", "X"): bars}, params)["cn"]
    assert stats["n"] == 0
    assert stats["avg"] is stats["next_avg"] is None


def test_each_market_retains_legacy_fixed_horizon_ic_and_daily_equal_weights(params):
    params["score_threshold"] = 0
    bars = {
        (m, str(i)): _bars(i + offset, 88 + i)
        for m, offset in [("cn", 0), ("etf", 50)]
        for i in range(7)
    }
    params["backtest"] = {"hold_days": 2}
    result = evaluate_panel(bars, params)
    for m, stats in result.items():
        local = {k: v for k, v in bars.items() if k[0] == m}
        assert stats["rolling"] == rolling_factor_ic(local, params)
        panel = build_panel(local, params, 2)
        complete = panel[panel.groupby("code").date.transform("max") > panel.date]
        deltas = []
        for _, g in complete.groupby("date"):
            if len(g) < 5:
                continue
            top = g.score.nlargest(2).min()
            other = g[g.score > top]
            rem = 2 - len(other)
            top_average = (other.fwd_ret.sum() + rem * g.loc[g.score == top, "fwd_ret"].mean()) / 2
            deltas.append(top_average - g.fwd_ret.mean())
        assert stats["top2_delta"] == pytest.approx(np.mean(deltas))
        assert stats["paired_days"] == len(deltas)
    json.dumps(result, allow_nan=False)


def test_daily_adds_independent_reports_skips_invalid_and_reuses_immutable_record(
    tmp_path, monkeypatch, params
):
    frames = {"cn": {str(i): _bars(i) for i in range(6)}, "etf": {"a": _bars(42)}}
    frames["cn"]["bad"] = _bars(9).drop(index=15)
    monkeypatch.setattr(daily.LocalData, "get_data", lambda self, m, codes, **kwargs: frames[m])
    args = (tmp_path / "test.db", {m: list(d) for m, d in frames.items()}, params, tmp_path / "out")
    first = daily.research_daily(*args, asof="2026-11-10")
    assert first["metrics"] and first["promotion_allowed"] is False
    assert first["format"] == 8
    assert first["market_evaluation"]["cn"]["symbols"] == 6
    assert first["market_evaluation"]["etf"]["symbols"] == 1
    for k in ["report_path", "details_path"]:
        text = Path(first[k]).read_text()
        assert "固定观察池分市场验证" in text and "A股" in text and "ETF" in text
        assert "同日前二" in text and "未调权" in text

    def fail(*a, **kw):
        pytest.fail("repeat must not re-evaluate")

    monkeypatch.setattr(daily, "evaluate_panel", fail)
    repeated = daily.research_daily(*args, asof="2026-11-10")
    assert repeated["reused"] and repeated["evidence_days"] == 1
    assert repeated["market_evaluation"] == first["market_evaluation"]


def test_changed_admission_rechecks_same_snapshot_without_new_day(tmp_path, monkeypatch, params):
    frame = _bars()
    monkeypatch.setattr(daily.LocalData, "get_data", lambda *a, **kw: {"a": frame})
    args = (tmp_path / "test.db", {"cn": ["a"]}, params, tmp_path / "out")
    first = daily.research_daily(*args, asof="2026-11-10")
    stale = daily.research_daily(*args, asof="2026-11-11")
    assert stale["snapshot_id"] == first["snapshot_id"]
    assert stale["run_id"] != first["run_id"]
    assert stale["evidence_days"] == first["evidence_days"] == 1
    assert first["market_evaluation"]["cn"]["symbols"] == 1
    assert stale["market_evaluation"] == {}
    assert "当前没有可评估的合格面板" in Path(stale["report_path"]).read_text()
