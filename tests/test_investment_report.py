"""Daily investment report contracts for readers and offline diagnosis.

@author cylovelife
"""

import re
from pathlib import Path

import pandas as pd
import pytest

from quant_agent.infrastructure.reporting import investment as rpt


@pytest.fixture
def generate(tmp_path, monkeypatch):
    monkeypatch.setattr(rpt, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(rpt, "_ml_verdict_line", lambda: "")

    def run(**kwargs):
        args = dict(
            today_picks={}, summary={}, ev={}, iter_info={"updated": False}, params={}, brief=True
        )
        md, html = rpt.generate_report(**(args | kwargs))
        return Path(md).read_text(), Path(html).read_text()

    return run


def test_daily_report_separates_results_from_diagnostics(generate, tmp_path):
    health = {
        "_data_contract": {
            "asof": "2025-01-06",
            "universe_observation": {
                "markets": {"cn": {"observed_at": "2025-01-07T09:15:00+08:00"}}
            },
            "series": {"cn:123456": {"issues": ["not_loaded"]}},
            "record_id": "private-record-id",
            "snapshot_id": "private-snapshot-id",
        },
        "cn": {"tripped": True, "missing": 12, "spent": 31, "budget": 30},
        "_fallbacks": [
            {"market": "hk", "code": "01001", "reason": "前复权行情不可用，本次无数据: bad_api"}
        ],
    }
    picks = {
        "cn": pd.DataFrame(),
        "us": pd.DataFrame(
            [
                dict(
                    code="US.A",
                    name="Alpha",
                    price=51.2,
                    pct=-1.0,
                    score=65.0,
                    rsi=35.0,
                    bt_max_dd=-0.3,
                )
            ]
        ),
    }
    book = {
        "positions": [
            dict(status="open", verification_status="revised_history", ret=0.41, name="未核"),
            dict(status="open", verification_status="legacy_unverified", ret=0.51, name="旧仓"),
        ]
    }
    longterm = {
        "enabled": True,
        "macro": {"score": 50.0, "label": "中性", "items": []},
        "track": {
            "summary": {
                "20": {
                    "n": 25,
                    "avg_ret": 0.50,
                    "win_rate": 60.0,
                    "avg_excess": 0.30,
                    "excess_win": 64.0,
                }
            }
        },
    }
    md, html = generate(today_picks=picks, book=book, longterm=longterm, data_health=health)
    assert re.findall(r"^## (.+)$", md, re.M) == [
        "今日核心结论",
        "持仓跟踪",
        "短线机会",
        "长期价值",
        "策略表现",
        "数据说明",
    ]
    lead = md.split("## 持仓跟踪")[0]
    assert "中性" in lead and "盘前" in lead and "A股" in lead
    assert "2 条" in md and "待核验" in md and "+46.00%" not in md
    assert "Alpha" in md and "RSI 35.0" in md and "-30.00%" in md
    assert "60.0%" in md and "+0.30%" in md and "25 只" not in md
    assert "2025-01-06" in md and "买入" not in md
    assert md.index("免责声明") > md.index("数据说明")
    full_path = next(tmp_path.glob("*.full.md"))
    full = full_path.read_text()
    assert full.index("数据完整性") > full.index("操作说明")
    assert "12 只" in full and "前复权行情不可用" in full and "降级" in full
    for text in (md, html, full, full_path.with_suffix(".html").read_text()):
        for noise in (
            "private-record-id",
            "private-snapshot-id",
            "bad_api",
            "not_loaded",
            "fetch_budget_sec",
            "--no-cache",
        ):
            assert noise not in text
    assert f"]({full_path.name})" in md
    assert f'href="{full_path.with_suffix(".html").name}"' in html
    assert "<footer" in html


def test_renderer_groups_quotes_and_escapes_content():
    page = rpt.render_html(
        "A & B",
        "# x\n> **提示**\n>\n> - <script>alert(1)</script>\n> - 第二项\n\n正文\n>\n| 列 | 值 |\n|---|---|\n| A\\|B | 3 > 2 |",
    )
    assert page.count("<blockquote") == 1
    assert "<p>></p>" not in page and "<p>&gt;</p>" not in page
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "A|B" in page and "3 &gt; 2" in page
    assert page.index("</blockquote>") < page.index("正文")
    assert 'name="viewport"' in page


def test_freeze_failure_overrides_new_candidates(generate):
    health = {"_data_contract": {"error": "raw_exception", "series": {}}}
    md, _ = generate(mode="short", data_health=health)
    assert "暂停" in md.split("## 持仓跟踪")[0]
    assert "raw_exception" not in md and "## 长期价值" not in md
    assert "均已在持仓中" not in md


def test_long_only_and_research_source_gap(generate, tmp_path):
    health = {"_missing_sources": [{"source": "provider", "reason": "timeout"}]}
    md, _ = generate(mode="long", data_health=health, longterm={"enabled": True})
    assert "## 短线机会" not in md and "## 持仓跟踪" not in md
    assert "timeout" not in md and "行情缺失" not in md
    full, _ = generate(mode="long", brief=False, data_health=health)
    assert "不影响" in full and "timeout" not in full and "## 今日核心结论" not in full


def test_brief_keeps_sell_watch_and_excludes_open_from_candidates(generate):
    positions = [
        {
            "status": "open",
            "verification_status": "verified",
            "market": "cn",
            "code": "1",
            "ret": 0.02,
            "name": "甲",
        }
    ]
    picks = {
        "cn": pd.DataFrame(
            [
                dict(code="1", name="甲", score=70, price=1, pct=2),
                dict(code="2", name="乙", score=66, price=1, pct=2),
            ]
        )
    }
    advice = [
        dict(
            advice="SELL", code="1", name="甲", days_held=3, market="cn", ret=0.02, expect_ret=-0.01
        ),
        dict(
            advice="WATCH",
            code="3",
            name="丙",
            days_held=2,
            market="cn",
            ret=-0.02,
            expect_ret=0.01,
        ),
    ]
    for item in advice:
        item.update(entry_score=70, expect_n=35, reason="规则复核")
    md, _ = generate(
        mode="short", today_picks=picks, book={"positions": positions}, exit_advice_list=advice
    )
    held, opportunities = md.split("## 短线机会")
    assert "卖出" in held and "甲" in held and "观察" in held and "丙" in held
    assert "甲" not in opportunities and "乙" in opportunities
    assert "## 长期价值" not in md and "盘前" not in md


def test_report_uses_actual_exit_settings_and_does_not_warn_on_unscanned_universe(generate):
    health = {
        "_data_contract": {
            "series": {
                "cn:000001": {"new_signal_allowed": True},
                "cn:000002": {"issues": ["not_loaded"]},
            },
            "universe_observation": {
                "markets": {"cn": {"observed_at": "2025-01-07T08:15:00+00:00"}}
            },
        }
    }
    params = {"backtest": {"hold_days": 7, "stop_loss": -0.04, "take_profit": 0.09}}
    md, _ = generate(mode="short", brief=False, params=params, data_health=health)
    assert "盘前" not in md and "未通过数据检查" not in md
    assert "止损 -4%" in md and "止盈 +9%" in md and "7 个交易日" in md
    assert "--db-stats" not in md


def test_missing_sample_time_is_not_assumed_to_be_preopen(generate):
    health = {
        "_data_contract": {"universe_observation": {"markets": {"cn": {"observed_at": "unknown"}}}}
    }
    md, _ = generate(mode="short", data_health=health)
    assert "盘前" not in md
