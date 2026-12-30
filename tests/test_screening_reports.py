"""Per-market screening evidence and isolated historical report rendering.

@author cylovelife
"""

from pathlib import Path

import pandas as pd
import pytest

from quant_agent.infrastructure.reporting import investment as report


def _pick(code: str, score: float) -> dict:
    return dict(
        code=code,
        name="样本" + code,
        score=score,
        price=6.85,
        pct=-3,
        amount=1.5,
        rsi=37,
        boll_pb=0.19,
        vr=0.5,
        bt_signals=12,
        bt_win_rate=0.5,
        bt_at_score=0,
        bt_avg_ret=-0.0042,
        bt_max_dd=-0.221,
    )


def _rolling() -> dict:
    return dict(
        n_symbols=10,
        n_periods=20,
        date_range=["2025-01-01", "2025-02-03"],
        horizon=5,
        n_obs=200,
        factors={
            "score": {
                "ic": dict(mean=-0.0123, icir=-0.12, winrate=0.45, t=-4),
                "rank_ic": dict(mean=0.0345, icir=0.2),
            }
        },
    )


def _screening() -> dict:
    market = dict(
        observed=21,
        budgeted=14,
        rated=11,
        admitted=9,
        selected=8,
        corr60=0.812,
        historical_corr=dict(n=8, ic=-0.121, rank_ic=0.252),
    )
    cohort = dict(
        days=3,
        total=13,
        matched=12,
        n=10,
        avg=0.0121,
        win=0.6,
        eligible_n=9,
        eligible_avg=0.0134,
        eligible_win=2 / 3,
        paired_days=3,
        daily_delta=0.0015,
        top2_days=2,
        top2_delta=-0.0025,
    )
    panel = dict(
        rolling=_rolling(),
        symbols=10,
        n=45,
        days=22,
        avg=0.0025,
        win=0.51,
        next_avg=-0.0015,
        cost_bp=5,
        cost_avg=-0.002,
        day1=8,
        paired_days=12,
        top2_avg=0.001,
        pool_avg=0.002,
        top2_delta=-0.001,
        top2_next_delta=0.0003,
        threshold=65,
        horizon=5,
        buckets=[dict(lower=75, upper=None, n=10, days=6, avg=0.0111, next_avg=0.0014, win=0.4)],
    )
    return dict(
        asof="2025-02-12",
        observed="2025-02-13",
        intraday=True,
        threshold=65,
        version="demo-v2",
        markets={"cn": market, "etf": dict(market, corr60=None, historical_corr=None)},
        cohorts={
            "cn": {"legacy": cohort, "demo-v2": dict(cohort, avg=0.0065)},
            "etf": {"legacy": dict(cohort, avg=-0.0216)},
        },
        panel={"cn": panel, "etf": None},
    )


def _render(path: Path, screening: dict, **kwargs):
    options = dict(
        today_picks={"cn": pd.DataFrame([_pick("A", 69)]), "etf": pd.DataFrame([_pick("B", 84)])},
        summary={},
        ev={"count": 3, "avg_ret": 0.88, "win_rate": 1, "picks_date": "2025-01-05"},
        iter_info={"screening": screening, "updated": False, "reason": "暂时冻结调权"},
        params={"score_threshold": 65},
        mode="short",
        brief=True,
        output_dir=str(path),
        report_date="2025-02-13",
        param_scan={"n_signals": 98765},
        factor_ic={"n": 77777},
        model_selection={"verdict": "未隔离的旧结果"},
    )
    md, html = report.generate_report(**(options | kwargs))
    paths = [
        Path(md),
        Path(html),
        Path(md).with_suffix(".full.md"),
        Path(html).with_suffix(".full.html"),
    ]
    assert all(p.parent == path and p.name.startswith("report_2025-02-13.") for p in paths)
    return [p.read_text() for p in paths]


def test_market_sections_keep_full_cohort_and_panel_denominators_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "REPORT_DIR", str(tmp_path / "default"))
    brief, html, full, full_html = _render(tmp_path / "replay", _screening())
    assert not (tmp_path / "default").exists()
    for body in [brief, html, full, full_html]:
        assert "2025-02-13" in body and "2025-02-12" in body and "仅观察" in body
        assert "形态分" in body and "暂时冻结调权" in body
        assert "-0.42%" in body and "-22.10%" in body and "同分或更高" in body
        assert "98765" not in body and "未隔离的旧结果" not in body and "+88.00%" not in body
        assert "相对排序可信" not in body and "当日截面因子预测力" not in body
        assert "None" not in body and "nan" not in body.lower()
    assert "12 笔" in brief and "同分或更高 0 笔" in brief
    assert "### A股" in brief and brief.index("样本A") < brief.index("样本B")
    assert 'href="report_2025-02-13.full.html"' in html
    cn, etf = full.split("### A股", 1)[1].split("### 场内ETF", 1)
    assert "12/13" in cn and "legacy" in cn and "demo-v2" in cn
    assert "+1.21%" in cn and "+0.65%" in cn and "-2.16%" not in cn
    assert "0.812" in cn and "0.812" not in etf
    assert "+0.15 个百分点" in cn and "-0.25 个百分点" in cn
    assert "-0.0123" in cn and "+0.0345" in cn
    assert "次日开盘" in cn and "5 bp" in cn and "-0.200%" in cn
    assert "≥75" in cn and "+1.110%" in cn
    assert "-2.16%" in etf and "样本不足" in etf
    assert "历史面板" not in brief and "65 分" in brief and "62 分" not in brief


def test_holdings_and_sales_excluded_before_market_quota():
    picks = {
        "cn": pd.DataFrame([_pick("B", 75), _pick("A", 72), _pick("C", 84), _pick("D", 81)]),
        "etf": pd.DataFrame([_pick("C", 90), _pick("E", 89)]),
    }
    rows = report.brief_action_rows(
        picks,
        [{"code": "D", "market": "cn", "advice": "SELL"}],
        book={"positions": [{"code": "C", "market": "cn", "status": "open"}]},
    )
    assert [(r["market"], r["code"]) for r in rows] == [
        ("A股", "B"),
        ("A股", "A"),
        ("场内ETF", "C"),
        ("场内ETF", "E"),
    ]


def test_empty_evidence_and_legacy_markets(tmp_path):
    screen = _screening()
    screen.update(intraday=False, asof=screen["observed"], panel={}, cohorts={})
    brief, _, full, _ = _render(
        tmp_path,
        screen,
        mode="all",
        today_picks={
            "cn": pd.DataFrame(),
            "us": pd.DataFrame([_pick("X", 80)]),
            "hk": pd.DataFrame([_pick("Y", 72)]),
            "fund": pd.DataFrame([_pick("Z", 71)]),
        },
        longterm={"enabled": True},
    )
    for text in [brief, full]:
        assert "长期价值" in text and all(f"样本{c}" in text for c in "XYZ")
        assert "未收盘" not in text
    assert "未提供分市场参数扫描" in full and "未提供分市场选型" in full
    assert "暂无完整" in full and "样本不足" in brief


def test_legacy_correlation_describes_past_returns_only():
    body = report.factor_health_md(factor_ic={"ic": 0.51, "rank_ic": 0.4, "n": 8})
    assert "历史回测" in body and "预测力" not in body
    rolling = report.rolling_ic_md(_rolling())
    assert "相对排序可信" not in rolling and "建议降权" not in rolling


def test_replay_date_controls_closures_and_rejects_other_paths(tmp_path):
    book = {
        "positions": [
            dict(
                status="closed",
                exit_date="2025-02-13",
                exit_reason="测试到期",
                name="甲",
                code="A",
                exit_ret=0.01,
                days_held=2,
            )
        ]
    }
    brief, _, full, _ = _render(tmp_path, _screening(), book=book)
    assert "今日按规则平仓 1 只" in brief and "测试到期" in full
    with pytest.raises(ValueError):
        _render(tmp_path, _screening(), report_date="../outside")


def test_frozen_observation_and_separate_diagnostics(tmp_path):
    screen = _screening()
    stats = dict(avg=0.0213, med=0.015, win=0.57, p05=-0.12, worst=-0.14, sharpe=0.21)
    scan = dict(
        n_signals=1234,
        current=dict(stop=-0.05, take=0.08, horizon=5),
        by_stop=[dict(stats, stop=-0.05)],
        by_take=[dict(stats, take=0.08)],
        by_horizon=[dict(stats, horizon=5)],
        baseline=stats,
    )
    rule = dict(hold_days=4, stop_loss=-0.04, take_profit=0.09)
    compare = dict(stats, avg_days=3, avg_per_day=0.0071)
    selection = dict(
        n_signals=7890,
        current=rule,
        recommend=rule,
        current_stats=compare,
        recommend_stats=compare,
        verdict="仅供观察",
    )
    screen["markets"]["cn"]["scan"] = scan
    screen["markets"]["etf"]["selection"] = selection
    screen["observed"] = "2025-02-15"
    advice = [
        dict(
            code="C",
            name="旧仓",
            market="cn",
            advice="SELL",
            days_held=3,
            entry_score=79,
            ret=0.01,
            expect_ret=-0.001,
            expect_n=17,
            reason="持仓复核",
        )
    ]
    brief, _, full, _ = _render(tmp_path, screen, exit_advice_list=advice)
    assert "观察日与最近完整日线不同，仅观察" in brief
    assert "建议卖出" not in full and "可信度" not in full
    assert "旧仓" in full and "旧仓" in brief
    scans, selections = full.split("离场规则体检（止损", 1)[1].split("短线模型选型", 1)
    assert "1234" in scans and "+2.13%" in scans and "7890" not in scans
    assert "未提供分市场参数扫描" in scans.split("### 场内ETF", 1)[1]
    cn, etf = selections.split("### 场内ETF", 1)
    assert "未提供分市场选型" in cn and "7890" not in cn
    assert "7890" in etf and "+0.7100%" in etf


def test_observation_no_market_data_or_barely_settled(tmp_path):
    screen = _screening()
    screen["cohorts"] = {
        "cn": {
            "demo": dict(
                days=0,
                total=13,
                matched=8,
                n=0,
                avg=None,
                win=None,
                eligible_n=0,
                eligible_avg=None,
                eligible_win=None,
                top2_days=0,
                top2_delta=None,
                paired_days=0,
                daily_delta=None,
            )
        }
    }
    screen["panel"]["cn"].update(
        days=0, n=0, avg=None, win=None, next_avg=None, day1=0, rolling=None
    )
    picks = {
        "cn": pd.DataFrame(
            [dict(_pick("A", 70), bt_signals=0, bt_avg_ret=None, bt_win_rate=None, bt_max_dd=None)]
        )
    }
    brief, _, full, _ = _render(
        tmp_path, screen, today_picks=picks, ev={"count": 0, "pending": 12, "unavailable": 2}
    )
    assert "0 笔" in brief and "暂无回撤数据" in brief
    assert "8/13" in full and "暂无完整结算日" in full
    assert "待成熟 12 条" in full and "不可用 2 条" in full
    for text in [brief, full]:
        assert "样本不足" in text and "None" not in text and "+0.00%" not in text


def test_incomplete_selection_cannot_create_zero_gain(tmp_path):
    screen = _screening()
    rule = dict(hold_days=5, stop_loss=None, take_profit=0.09)
    screen["markets"]["cn"]["selection"] = {
        "n_signals": 888,
        "current": rule,
        "recommend": rule,
        "current_stats": {},
        "recommend_stats": {},
        "folds": [
            {
                "test_start": "2025-01-25",
                "picked": rule,
                "is_picked": {},
                "is_current": {},
                "oos_picked": {},
                "oos_current": {},
            }
        ],
    }
    _, _, full, _ = _render(tmp_path, screen)
    body = full.split("短线模型选型", 1)[1].split("\n## ", 1)[0]
    assert "+0.0000" not in body and "None" not in body and "未提供分市场选型" in body


def test_diagnostic_failure_is_not_evidence_of_sample_size(tmp_path):
    screen = _screening()
    error = "private_detail"
    screen.update(cohorts={}, cohorts_error=error, panel={})
    screen["markets"]["cn"].update(scan_error=error, panel_error=error, selection_error=error)
    brief, _, full, _ = _render(tmp_path, screen)
    for body in (brief, full):
        assert "名单核对失败" in body and error not in body
        assert "暂无完整结算日" not in body
    assert "历史面板计算失败" in full and "参数扫描失败" in full and "参数选型失败" in full
