"""Report the prospective short-term register separately from older signals.

@author cylovelife
"""

from pathlib import Path

import pytest

from quant_agent.infrastructure.reporting.investment import generate_report


def _group(**overrides):
    return (
        dict(
            policy_id="7a" * 32,
            threshold=63,
            first="2025-03-03",
            last="2025-03-12",
            days=8,
            n=49,
            mature=38,
            pending=9,
            blocked=2,
            complete_days=5,
            selected_n=18,
            reserve_n=10,
            watch_n=21,
            selected_avg=0.0123,
            reserve_avg=0.0045,
            watch_avg=-0.0054,
            gap_days=4,
            gap=0.0032,
            gate_days=3,
            gate_gap=-0.0046,
            top2_days=2,
            top2_gap=0.0015,
            rank_days=4,
            rank_ic=-0.0143,
            better_days=2,
            worse_days=1,
            tied_days=1,
            leave_one_out_min=-0.0007,
            leave_one_out_max=0.0053,
        )
        | overrides
    )


def _market(action, *groups, **overrides):
    return (
        dict(
            action=action,
            new_mature=0,
            excluded=0,
            groups=list(groups),
            skipped_eval=False,
            errors=0,
        )
        | overrides
    )


def _reports(tmp_path, markets, mode="short", screen=False):
    info = {"updated": False}
    if markets is not None:
        info["forward"] = dict(asof="2025-03-12", observed="2025-03-13", markets=markets)
    if screen:
        info["screening"] = dict(
            observed="2025-03-13",
            asof="2025-03-12",
            intraday=True,
            threshold=63,
            version="prior-strategy",
            markets={},
        )
    md, html = generate_report(
        {},
        {},
        {},
        info,
        {},
        mode=mode,
        brief=True,
        output_dir=str(tmp_path),
        report_date="2025-03-13",
    )
    return [
        p.read_text()
        for p in (
            Path(md),
            Path(html),
            Path(md).with_suffix(".full.md"),
            Path(html).with_suffix(".full.html"),
        )
    ]


@pytest.mark.parametrize(("mode", "screen"), [("short", False), ("all", True)])
def test_forward_is_separate_by_market_policy_and_paired_days(tmp_path, mode, screen):
    markets = {
        "cn": _market(
            "registered",
            _group(),
            _group(
                policy_id="c6" * 32,
                threshold=71,
                first="2024-07-12",
                last="2024-08-01",
                gap=-0.0217,
            ),
            new_mature=3,
            excluded=5,
        ),
        "etf": _market(
            "reused", _group(policy_id="8b" * 32, threshold=59, gap=0.0067, rank_ic=0.1429)
        ),
    }
    brief, page, full, full_page = _reports(tmp_path, markets, mode, screen)
    for text in [brief, page, full, full_page]:
        assert "短线前瞻验证" in text and "已登记" in text and "复用" in text
        assert all(g["policy_id"] not in text for m in markets.values() for g in m["groups"])
    for text in [brief, page]:
        assert "5/8" in text and "Rank IC" not in text and "+0.32 个百分点" not in text
        assert text.index("策略表现") < text.index("短线前瞻验证")
    section = full.split("短线前瞻验证", 1)[1].split("\n## ", 1)[0]
    cn, etf = section.split("### A股", 1)[1].split("### 场内ETF", 1)
    assert "prior-strategy" not in section and "2025-03-12" in section and "2025-03-13" in section
    assert "未扣费" in section and "实盘" in section and "晋级" in section
    assert cn.index("63 分") < cn.index("71 分") and "59 分" in etf
    assert "新增成熟 3 笔" in cn and "排除 5" in cn
    assert "未决 9 笔" in cn and "缺失或修订 2 笔" in cn
    assert "18" in cn and "+1.23%" in cn and "+0.45%" in cn and "-0.54%" in cn
    assert "4 日" in cn and "+0.32 个百分点" in cn and "-2.17 个百分点" in cn
    assert "-0.46 个百分点" in cn and "+0.15 个百分点" in cn and "-0.0143" in cn
    assert "剔除" in cn and "-0.07" in cn and "+0.53" in cn
    assert "+0.67 个百分点" in etf and "+0.1429" in etf and "-2.17" not in etf
    assert "Rank IC" in full_page and "剔除" in full_page


def test_pending_days_and_unavailable_metrics_do_not_imply_zero_return(tmp_path):
    group = _group(
        complete_days=0,
        selected_avg=None,
        reserve_avg=None,
        watch_avg=None,
        gap_days=0,
        gap=None,
        gate_days=0,
        gate_gap=None,
        top2_days=0,
        top2_gap=None,
        rank_days=0,
        rank_ic=None,
        leave_one_out_min=None,
        leave_one_out_max=None,
    )
    brief, _, full, _ = _reports(
        tmp_path,
        {"cn": _market("observation_only", group, skipped_eval=True), "etf": _market("quick")},
    )
    for text in (brief, full):
        assert "仅观察" in text and "快速模式" in text and "跳过核验" in text
        assert "None" not in text and "+0.00" not in text
    assert "暂无完整登记日" in full and "新增成熟 0 笔" not in full


def test_malformed_or_unavailable_input_is_not_exposed(tmp_path):
    brief, _, full, _ = _reports(
        tmp_path,
        {"cn": _market("error", errors=1, reason="internal-path"), "etf": _market("no_data")},
    )
    for text in (brief, full):
        assert "失败" in text and "数据不足" in text and "internal-path" not in text
        assert "+0.00%" not in text


def test_empty_forward_does_not_change_long_term_or_legacy_reports(tmp_path):
    for mode, markets in (("long", {"cn": _market("registered", _group())}), ("short", None)):
        assert all("短线前瞻验证" not in text for text in _reports(tmp_path, markets, mode))
    brief, _, full, _ = _reports(tmp_path, {})
    assert "暂无前瞻" in full and "暂无前瞻" in brief


def test_readonly_status_keeps_errors_and_tied_comparisons_visible():
    from quant_agent.infrastructure.reporting.investment import forward_md

    group = _group(
        gap=0.0,
        gap_days=1,
        tied_days=1,
        better_days=0,
        worse_days=0,
        leave_one_out_min=None,
        leave_one_out_max=None,
        rank_days=0,
        rank_ic=None,
    )
    data = dict(asof="2025-03-12", markets={"cn": _market("status", group, errors=3)})
    for brief in (True, False):
        text = forward_md(data, brief=brief)
        assert "只读" in text and "校验失败" in text and "未计入" in text
        assert "新增成熟" not in text and "None" not in text
    full = forward_md(data)
    assert "+0.00 个百分点" in full and "持平 1 日" in full and "不足两日" in full
    assert "0.0000" not in full


def test_reused_with_no_new_outcomes_differs_from_empty_register(tmp_path):
    brief, _, full, _ = _reports(
        tmp_path, {"cn": _market("reused", _group()), "etf": _market("status")}
    )
    section = full.split("短线前瞻验证", 1)[1]
    assert "新增成熟 0 笔" in section and "跳过核验" not in section
    assert "暂无前瞻登记" in section.split("### 场内ETF", 1)[1]
    assert "暂无前瞻登记" in brief
