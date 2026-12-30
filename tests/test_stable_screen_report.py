"""Stable short-screen reporting for anchored, paused and extended markets.

@author cylovelife
"""

from pathlib import Path

import pandas as pd

from quant_agent.infrastructure.reporting import investment


def _report(directory: Path, info: dict, *, market: str = "etf", summary: dict | None = None):
    day = "2026-12-30"
    picks = pd.DataFrame(
        [dict(code="159999", name="样例基金", score=71, price=1.017, pct=-2.31, amount=None)]
        if info.get("selected")
        else []
    )
    screen = dict(
        asof=day,
        observed=day,
        intraday=False,
        threshold=62,
        version="screen-v2",
        markets={market: dict(observed=3, budgeted=3, rated=2, admitted=1, selected=0) | info},
    )
    md, html = investment.generate_report(
        {market: picks},
        summary or {},
        {},
        {"screening": screen, "updated": False},
        {"score_threshold": 62},
        mode="short",
        brief=True,
        output_dir=str(directory),
        report_date=day,
    )
    return (
        Path(md).read_text(),
        Path(html).read_text(),
        Path(md).with_suffix(".full.md").read_text(),
        Path(html).with_suffix(".full.html").read_text(),
    )


def test_primary_fallback_uses_reference_labels_and_preserves_missing_amount(tmp_path):
    info = dict(
        selected=1,
        stability=dict(mode="primary_fallback", anchor_id="private_identifier"),
        trace=[dict(code="159999", amount=None, decision="selected")],
    )
    summary = {"etf": dict(count=3, up_ratio=0.0, median_pct=-1.25, total_amount=None)}
    brief, mobile, full, desktop = _report(tmp_path, info, summary=summary)
    for body in (brief, mobile, full, desktop):
        assert "盘中" in body and "前复权收盘参考价" in body and "复权涨跌" in body
        assert "1.017" in body and "-2.31%" in body
        assert "private_identifier" not in body and "None" not in body and "nan" not in body
    assert "| 现价 | 今日涨幅 |" not in full
    assert "| 价格 / 净值 | 日涨跌 |" not in brief
    assert "| 1.017 | -2.31% | - |" in full
    assert "| 场内ETF | 3 | +0.0% | -1.25% | - |" in full


def test_paused_is_reported_even_with_no_rows(tmp_path):
    info = {"stability": {"mode": "paused", "reason": "private_diagnostic"}, "admitted": 0}
    summary = {"etf": dict(count=3, up_ratio=None, median_pct=float("nan"), total_amount=None)}
    for body in _report(tmp_path, info, summary=summary):
        assert "场内ETF" in body and "暂停" in body and "登记" in body and "备用池" in body
        assert "private_diagnostic" not in body and "nan" not in body


def test_extended_floor_rows_have_scores_but_never_enter_brief(tmp_path):
    info = dict(
        stability=dict(mode="extended", base_budget=1, extra_codes=["000222", "000333"]),
        trace=[
            dict(code="000111", name="普通观察", score=55.1, pct=-2.1, decision="observation"),
            dict(code="000222", name="超限甲", score=71.0, pct=-7.64, decision="below_floor"),
            dict(code="000333", name="超限乙", score=None, pct=-7.76, decision="below_floor"),
        ],
    )
    brief, mobile, full, desktop = _report(tmp_path, info, market="cn")
    for body in (brief, mobile):
        assert "超限甲" not in body and "额外" not in body
    for body in (full, desktop):
        assert "额外" in body and "2 只" in body and "仅观察" in body
        assert "000222" in body and "超限甲" in body and "-7.64%" in body and "71.0" in body
        assert "超限乙" in body and "None" not in body and "普通观察" not in body


def test_regular_screen_has_same_output_as_legacy(tmp_path):
    regular = _report(tmp_path / "regular", dict(selected=1, stability=dict(mode="regular")))
    assert regular == _report(tmp_path / "legacy", dict(selected=1))
