# -*- coding: utf-8 -*-
"""每日报告生成：Markdown + HTML。"""

import os
from datetime import date, datetime, time
from math import isfinite
from zoneinfo import ZoneInfo

import pandas as pd

import quant_agent.domain.research.exit_model as exit_model
import quant_agent.infrastructure.persistence.store as store
from quant_agent.domain.research.factors import MIN_OBS, WARMUP
from quant_agent.domain.trading.labels import LABEL_VERSION, LabelSpec
from quant_agent.infrastructure.reporting.report_html import render_html as render_html
from quant_agent.runtime.paths import WORKSPACE_ROOT

ROOT = str(WORKSPACE_ROOT)
REPORT_DIR = os.path.join(ROOT, "reports")

MARKET_NAMES = {"cn": "A股", "etf": "场内ETF", "hk": "港股", "us": "美股", "fund": "场外基金"}

DISCLAIMER = "**免责声明** 本报告仅供研究，不构成投资建议。历史表现不代表未来收益。\n"

FACTOR_COLS = ["f_boll", "f_rsi", "f_volume", "f_trend", "f_macd", "f_drawdown"]

_CN = "零一二三四五六七八九十"


def _cn(n: int) -> str:
    """章节号中文化（1→一 … 11→十一）。"""
    if n <= 10:
        return _CN[n]
    return "十" + _CN[n - 10]


def _pct(x, digits=2):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    return f"{x * 100:+.{digits}f}%"


def _n(x, digits=2, suffix="", plus=False):
    """数值渲染：None/NaN → '-'，其余按位数格式化。"""
    if x is None:
        return "-"
    try:
        if isinstance(x, float) and x != x:
            return "-"
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    sign = "+" if plus else ""
    return f"{v:{sign}.{digits}f}{suffix}"


def picks_table(df, has_bt: bool, *, screened: bool = False, qfq: bool = False) -> str:
    if df is None or df.empty:
        return "（今日该类别无可入选标的）\n"
    cols = ["code", "name", "price", "pct", "amount", "score", "boll_pb", "rsi", "vr"]
    head = ["代码", "名称", "现价", "今日涨幅", "成交额(亿)", "评分", "布林%B", "RSI", "量比"]
    if qfq:
        head[2:4] = ["前复权收盘参考价", "复权涨跌"]
    if screened:
        head[5] = "形态分"
        cols += ["bt_signals", "bt_at_score", "bt_win_rate", "bt_avg_ret", "bt_max_dd"]
        head += ["回测笔数", "同分或更高", "回测胜率", "场均毛收益", "最大回撤"]
    elif has_bt and "bt_win_rate" in df.columns:
        cols += ["bt_win_rate", "bt_avg_ret", "bt_ir", "bt_calmar", "bt_max_dd"]
        head += ["回测胜率", "回测场均收益", "回测IR", "回测Calmar", "回测最大回撤"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r.get(c)
            if pd.isna(v):
                vals.append("-")
            elif c == "bt_win_rate":
                vals.append(_rate(v))
            elif c in ("bt_avg_ret", "bt_max_dd"):
                vals.append(_pct(v) if v is not None else "-")
            elif c in ("bt_ir", "bt_calmar"):
                vals.append(f"{v:.2f}" if v is not None else "-")
            elif c == "pct":
                vals.append(f"{v:+.2f}%")
            elif c == "price" and qfq:
                vals.append(_n(v, 3))
            elif isinstance(v, float):
                vals.append(f"{v:.3g}" if pd.notna(v) else "—")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def market_summary_md(summary: dict) -> str:
    lines = [
        "| 市场 | 样本数 | 上涨占比 | 中位涨幅 | 总成交额(亿) | 备注 |",
        "|---|---|---|---|---|---|",
    ]
    for mkt, s in summary.items():
        # 港/美股腾讯行情成交额口径与人民币不同，不直接可比
        amt = "-" if mkt in ("hk", "us") else _n(s.get("total_amount"), 0)
        lines.append(
            f"| {MARKET_NAMES.get(mkt, mkt)} | {s['count']} | "
            f"{_pct(s['up_ratio'], 1)} | {_n(s['median_pct'], 2, '%', plus=True)} | "
            f"{amt} | {s.get('note', '-')} |"
        )
    return "\n".join(lines) + "\n"


def eval_md(ev: dict) -> str:
    if "skipped" in ev:
        return f"（{ev['skipped']}）\n"
    if "avg_ret" not in ev:
        return "（暂无新增成熟信号收益）\n"
    lines = [
        f"- 本次结算成熟信号：共 {ev['count']} 条，最近信号日 **{ev['picks_date']}**",
        f"- 冻结规则下的未扣费模拟收益：平均 **{_pct(ev['avg_ret'])}**，胜率：**{ev['win_rate'] * 100:.1f}%**",
        f"- 最佳：{ev['best']['name']}({ev['best']['code']}) {_pct(ev['best']['ret'])}；"
        f"最差：{ev['worst']['name']}({ev['worst']['code']}) {_pct(ev['worst']['ret'])}",
    ]
    return "\n".join(lines) + "\n"


def weights_md(params: dict) -> str:
    w = params.get("weights") or {}
    if not w:
        return f"- 参数版本：`{params.get('version', 'base')}`，因子权重：缺失\n"
    items = "，".join(f"{k} {v:.2f}" for k, v in w.items())
    return f"- 参数版本：`{params.get('version', 'base')}`，因子权重：{items}\n"


FACTOR_LABELS = {
    "boll": "布林%B",
    "rsi": "RSI",
    "volume": "量能",
    "trend": "趋势",
    "macd": "MACD",
    "drawdown": "回撤",
    "f_boll": "布林%B",
    "f_rsi": "RSI",
    "f_volume": "量能",
    "f_trend": "趋势",
    "f_macd": "MACD",
    "f_drawdown": "回撤",
}


def factor_health_md(coll: "dict | None" = None, factor_ic: "dict | None" = None) -> str:
    """因子健康度区块（借鉴 R&D-Agent(Q) 验证单元“因子去重”思想）。"""
    lines = []
    if coll and coll.get("n", 0) >= 5 and coll.get("pairs"):
        max_abs = coll.get("max_abs", 0.0)
        flagged = coll.get("flagged", [])
        if not flagged:
            lines.append(
                f"- {coll['n']} 只入选标的中，可计算的因子对最大绝对相关系数为 {max_abs:.2f}。"
            )
        else:
            lines.append(
                f"- {coll['n']} 只入选标的中，{len(flagged)} 对因子的绝对相关系数达到 0.7。"
            )
            for a, b, r in flagged:
                lines.append(
                    f"  - {FACTOR_LABELS.get(a, a)} ↔ {FACTOR_LABELS.get(b, b)}：r={r:+.2f}"
                )
    else:
        lines.append("- 因子共线诊断的有效样本不足。")
    if factor_ic and factor_ic.get("n", 0) >= 5:
        lines.append(
            f"- 当前形态分与单标的历史回测场均收益的相关性（{factor_ic['n']} 只）"
            f"为 {factor_ic['ic']:+.3f}，秩相关为 {factor_ic['rank_ic']:+.3f}。"
            "此处仅比较过往表现，未检验未来收益。"
        )
    else:
        lines.append("- 有效样本或取值变化不足，无法估计形态分与历史回测的相关性。")
    return "\n".join(lines) + "\n"


ROLLING_ORDER = ["score", "f_boll", "f_rsi", "f_volume", "f_trend", "f_macd", "f_drawdown"]


def rolling_ic_md(rolling: dict | None) -> str:
    """逐日截面定期收益相关性。历史回看和重叠持有期不支持显著性判定。"""
    if not rolling or not rolling.get("factors"):
        return "- 滚动因子评估样本不足。\n"
    lines = [
        f"**逐日截面相关性**  {rolling['date_range'][0]} 至 {rolling['date_range'][1]}，"
        f"{rolling['n_symbols']} 只，{rolling['n_periods']} 个截面，共 {rolling['n_obs']} 条观测。"
        f"以次日开盘至第 {rolling['horizon']} 日收盘的固定期限收益计算，未应用止损止盈。",
        "观察池由本次筛选确定，历史成分会有偏差，持有期可能重叠。"
        "ICIR 为均值除以标准差，未年化。正 IC 占比统计截面，不代表交易胜率。\n",
        "| 因子 | 有效截面 | IC均值 | ICIR | 秩相关均值 | Rank ICIR | 正 IC 占比 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in ROLLING_ORDER:
        factor = rolling["factors"].get(key)
        if not factor:
            continue
        ic, rank = factor.get("ic") or {}, factor.get("rank_ic") or {}
        label = "形态分" if key == "score" else FACTOR_LABELS.get(key, key)
        lines.append(
            f"| {label} | {factor.get('n_periods', '-')} | {_n(ic.get('mean'), 4, plus=True)} | {_n(ic.get('icir'), 2, plus=True)} | "
            f"{_n(rank.get('mean'), 4, plus=True)} | {_n(rank.get('icir'), 2, plus=True)} | "
            f"{_rate(ic.get('winrate'))} |"
        )
    return "\n".join(lines) + "\n"


def _rate(value: float | None) -> str:
    return f"{value:.1%}" if pd.notna(value) else "-"


def _points(value: float | None) -> str:
    return f"{value * 100:+.2f} 个百分点" if pd.notna(value) else "-"


_FORWARD_ACTIONS = {
    "registered": "已登记",
    "reused": "复用当日登记",
    "observation_only": "未满足收盘登记条件，仅观察",
    "quick": "快速模式，暂停登记",
    "no_data": "数据不足，暂停登记",
    "error": "处理失败",
    "status": "只读查看",
}


def _forward_status(state: dict, brief: bool) -> str:
    action = state.get("action")
    parts = [_FORWARD_ACTIONS.get(action, "登记状态未知")]
    if state.get("errors"):
        parts.append(f"{state['errors']} 项数据校验失败，未计入，结果有缺失")
    if state.get("skipped_eval") and action != "status":
        parts.append("本次跳过核验")
    elif (
        not brief
        and action not in ("status", "error")
        and state.get("new_mature") is not None
        and (state["new_mature"] or state.get("groups"))
    ):
        parts.append(f"新增成熟 {state['new_mature']} 笔")
    if not brief and state.get("excluded"):
        parts.append(f"排除 {state['excluded']} 只")
    if brief and state.get("groups"):
        latest = state["groups"][0]
        parts.append(f"最近规则完整日 {latest['complete_days']}/{latest['days']}")
    elif action == "status" and not state.get("groups") and not state.get("errors"):
        parts.append("暂无前瞻登记")
    return "，".join(parts)


def _forward_group(group: dict, number: int) -> str:
    """一组冻结规则独立列示，登记计数与完整日回报分开。"""
    lines = [
        f"**规则 {number} · 门槛 {group['threshold']:g} 分**  {group['first']} 至 {group['last']}，"
        f"完整登记日 {group['complete_days']}/{group['days']}。"
        f"共 {group['n']} 笔，成熟 {group['mature']} 笔，未决 {group['pending']} 笔，"
        f"缺失或修订 {group['blocked']} 笔。\n",
        "| 组别 | 入选 | 达标未入选 | 未达标观察 |",
        "|---|---|---|---|",
        f"| 登记笔数 | {group['selected_n']} | {group['reserve_n']} | {group['watch_n']} |",
    ]
    if not group["complete_days"]:
        return "\n".join([*lines, "", "暂无完整登记日，暂不比较收益。"])
    lines.extend(
        [
            f"| 完整日平均收益 | {_pct(group['selected_avg'])} | {_pct(group['reserve_avg'])} | {_pct(group['watch_avg'])} |",
            "",
            "| 同日比较 | 配对日数 | 平均收益差 |",
            "|---|---|---|",
        ]
    )
    for name, days, metric in (
        ("入选减全部未入选", "gap_days", "gap"),
        ("全部达标减未达标观察", "gate_days", "gate_gap"),
        ("达标前二减全部达标", "top2_days", "top2_gap"),
    ):
        lines.append(f"| {name} | {group[days]} 日 | {_points(group[metric])} |")
    lines.append("")
    if group["gap_days"]:
        bounds = group["leave_one_out_min"], group["leave_one_out_max"]
        if group["gap_days"] < 2:
            span = "配对不足两日，无法逐日剔除"
        elif None in bounds:
            span = "逐日剔除范围不可用"
        else:
            span = f"每次剔除一日后的差值范围为 {_points(bounds[0])} 至 {_points(bounds[1])}"
        lines.append(
            f"入选相对全部未入选，较高 {group['better_days']} 日、较低 {group['worse_days']} 日、"
            f"持平 {group['tied_days']} 日。{span}。"
        )
    else:
        lines.append("入选与未入选暂无可配对的完整登记日。")
    lines.append(
        f"形态分与收益的平均 Rank IC 为 {_n(group['rank_ic'], 4, plus=True)}（{group['rank_days']} 日）。"
        if group["rank_days"]
        else "Rank IC 有效样本不足。"
    )
    return "\n".join(lines)


def forward_md(forward: dict, *, brief: bool = False) -> str:
    """仅展示前瞻登记及核验结果，不合并历史筛选样本或不同规则。"""
    markets = forward.get("markets") or {}
    states = [(MARKET_NAMES[m], markets[m]) for m in ("cn", "etf") if m in markets]
    if brief:
        text = "。".join(f"{name} {_forward_status(state, True)}" for name, state in states)
        return "**短线前瞻验证**  " + (text or "暂无前瞻登记结果") + "。"
    if not states:
        return "暂无前瞻登记结果。\n"
    observed = f"观察日 {forward['observed']}，" if forward.get("observed") else ""
    lines = [
        f"{observed}统计截至 {forward['asof']}。按市场和登记时的规则分别统计，最近的规则排在前面。"
        "收益仅计全部跟踪标的均已成熟的非空登记日，日内等权再按日等权，未扣费。"
        "持有期可能重叠，不能将每笔当作独立样本。结果仅供观察，不代表实盘收益，不作为策略晋级依据。",
    ]
    for name, state in states:
        lines.extend([f"### {name}", _forward_status(state, False) + "。"])
        for number, group in enumerate(state.get("groups") or [], 1):
            lines.append(_forward_group(group, number))
    if any(group["complete_days"] for _, state in states for group in state.get("groups") or []):
        lines.append(
            "差值仅比较同日都有记录的两组。达标组包含入选和达标未入选，"
            f"前二比较要求达标超过两只，同分平分剩余名额。Rank IC 取日内至少 {MIN_OBS} 只的有效截面均值。"
            "逐日剔除仅用于观察单日影响。"
        )
    return "\n\n".join(lines) + "\n"


def _etf_screen_mode(screen: dict | None) -> str:
    info = (screen or {}).get("markets", {}).get("etf", {})
    return (info.get("stability") or {}).get("mode", "regular")


def _screening_note(screen: dict) -> str:
    status = "观察日与最近完整日线不同，仅观察。" if screen["intraday"] else ""
    note = (
        f"A股与场内ETF观察日 **{screen['observed']}**，日线截至 **{screen['asof']}**。{status}"
        f"形态分衡量技术条件的匹配程度，门槛为 {screen['threshold']:g} 分，分数不代表预期收益。"
    )
    mode = _etf_screen_mode(screen)
    if mode == "primary_fallback":
        note += (
            "\n\n场内ETF 收盘主榜不可用，沿用当日盘中从东方财富榜单选出的取数名单。"
            "前复权收盘参考价和复权涨跌取自日线，不代表实时报价。"
        )
    elif mode == "paused":
        note += (
            "\n\n场内ETF 缺少可核验的当日盘中主榜名单或完整日线，本次暂停选股和新增前瞻登记。"
            "备用池不参与选股。"
        )
    return note


def _screening_limits(info: dict) -> list[str]:
    stability = info.get("stability") or {}
    extra = stability.get("extra_codes") or []
    lines = []
    if extra:
        lines.append(
            f"- 常规取数上限为 {stability['base_budget']} 只，额外核对 {len(extra)} 只盘中标的。"
        )
    excluded = [r for r in info.get("trace", []) if r.get("decision") == "below_floor"]
    if excluded:
        lines.append(f"- {len(excluded)} 只标的跌幅超过筛选上限，仅观察，不参与入选排名。")
        for row in excluded:
            score = row.get("score")
            value = (
                f"形态分 {score:.1f}" if score is not None and isfinite(score) else "暂无有效评分"
            )
            change = _n(row.get("pct"), 2, "%", plus=True)
            lines.append(f"- {row['name']}（{row['code']}）涨跌 {change}，{value}。")
    return lines


def _weight_note(iter_info: dict) -> str:
    reason = iter_info.get("reason") or ""
    return reason if "冻结" in reason else f"短线调权冻结。{reason}"


def _cohorts_md(groups: dict | None) -> str:
    if not groups:
        return "暂无完整结算日，缺少同口径的历史名单或反馈。\n"
    lines = [
        "**已登记名单**  收益和胜率只统计全名单均已结算的市场日，按笔计算。\n",
        "| 筛选版本 | 匹配数/总数 | 完整日 | 笔数 | 场均 | 胜率 | 达标笔数 | 达标场均 | 达标胜率 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for version, c in groups.items():
        lines.append(
            f"| {version} | {c['matched']}/{c['total']} | {c['days']} | {c['n']} | "
            f"{_pct(c['avg'])} | {_rate(c['win'])} | {c['eligible_n']} | "
            f"{_pct(c['eligible_avg'])} | {_rate(c['eligible_win'])} |"
        )
    lines.append("")
    for version, c in groups.items():
        if not c["days"]:
            lines.append(f"- {version} 暂无完整结算日。")
            continue
        lines.append(
            f"- {version} 达标子集减全名单（{c['paired_days']} 日）"
            f"{_points(c['daily_delta'])}，前二减全名单（{c['top2_days']} 日）"
            f"{_points(c['top2_delta'])}。"
        )
    lines.append(
        "\n仅在当时名单内重筛，无法补入当时未选中的标的。差值按日等权，"
        "达标比较含全员达标日，前二比较要求当天超过两只，临界同分平分名额。\n"
    )
    return "\n".join(lines)


def _panel_md(panel: dict | None) -> str:
    if not panel:
        return "历史面板样本不足或本次未生成。\n"
    lines = [
        f"**历史面板**  在本次预算内可用的日线中，{panel['symbols']} 只进入历史面板。"
        f"逐标的预热 {WARMUP} 根日线后回看，不复原历史每日榜单。"
        f"形态分达到 {panel['threshold']:g} 分的信号有 {panel['days']} 日、{panel['n']} 笔。"
        f"次日开盘模拟入场，止盈止损或到期按收盘结算，最多持有 {panel['horizon']} 日，"
        f"首日离场 {panel['day1']} 笔。信号允许重叠。",
    ]
    if panel["n"]:
        lines.append(
            f"- 场均毛收益 {_pct(panel['avg'], 3)}，胜率 {_rate(panel['win'])}。"
            f"止损止盈触发后延至次日开盘离场、到期照旧，场均 {_pct(panel['next_avg'], 3)}。"
            f"再假设每笔扣费 {panel['cost_bp']:g} bp，场均 {_pct(panel['cost_avg'], 3)}。"
        )
        if panel["paired_days"]:
            lines.append(
                f"- 每日至少 {MIN_OBS} 只达标的 {panel['paired_days']} 日，按日等权，临界同分平分名额。"
                f"前二 {_pct(panel['top2_avg'], 3)}，达标全组 {_pct(panel['pool_avg'], 3)}，"
                f"差值 {_points(panel['top2_delta'])}，延至次日开盘后差值 {_points(panel['top2_next_delta'])}。"
            )
        else:
            lines.append(f"- 单日达标数不足 {MIN_OBS} 只，无法比较前二与达标全组。")
        if panel.get("buckets"):
            lines.extend(
                [
                    "",
                    "| 形态分 | 信号日 | 笔数 | 收盘离场场均 | 延迟离场场均 | 收盘离场胜率 |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for b in panel["buckets"]:
                label = (
                    f"≥{b['lower']:g}"
                    if b["upper"] is None
                    else f"[{b['lower']:g}, {b['upper']:g})"
                )
                lines.append(
                    f"| {label} | {b['days']} | {b['n']} | {_pct(b['avg'], 3)} | "
                    f"{_pct(b['next_avg'], 3)} | {_rate(b['win'])} |"
                )
    else:
        lines.append("历史达标样本不足，无法估计收益。")
    lines.extend(["", rolling_ic_md(panel.get("rolling"))])
    return "\n".join(lines)


def _screening_md(screen: dict) -> str:
    lines = [
        f"本次筛选版本 {screen['version']}。达标需通过数据检查、至少 {screen.get('min_history', 100)} 条日线且达到形态分门槛。"
        "除注明模拟费用外均为未扣费收益，不代表组合回报或样本外表现。\n"
    ]
    for market, info in screen["markets"].items():
        lines.extend(
            [
                f"### {MARKET_NAMES[market]}\n",
                f"观察 {info['observed']} 只，"
                + (f"粗筛 {info['prefiltered']} 只，" if "prefiltered" in info else "")
                + f"预算内 {info['budgeted']} 只，"
                f"评分 {info['rated']} 只，达标 {info['admitted']} 只，入选 {info['selected']} 只。",
                *_screening_limits(info),
            ]
        )
        if info.get("corr60") is not None:
            lines.append(
                f"- 入选标的近 60 个共同交易日的日收益平均两两相关系数为 {info['corr60']:.3f}。"
            )
        else:
            lines.append("- 入选标的近 60 个共同交易日相关性样本不足。")
        lines.append(factor_health_md(info.get("collinearity"), info.get("historical_corr")))
        if "cohorts_error" in screen:
            lines.append("历史名单核对失败，未计算结算表现。\n")
        else:
            lines.append(_cohorts_md((screen.get("cohorts") or {}).get(market)))
        if "panel_error" in info:
            lines.append("历史面板计算失败，未取得相关性与收益分组结果。\n")
        else:
            lines.append(_panel_md((screen.get("panel") or {}).get(market)))
    return "\n".join(lines)


ADVICE_TAG = {"SELL": "🔴 建议卖出", "WATCH": "🟡 观察/减仓", "HOLD": "🟢 继续持有"}


def exit_advice_md(
    advice: "list | None",
    book: "dict | None" = None,
    model: "dict | None" = None,
    report_date: str | None = None,
    *,
    observational: bool = False,
) -> str:
    """离场建议区块：先给今日硬规则平仓流水，再给明日需行动的清单。"""
    lines = []
    # 今日已由硬规则（止损/止盈/到期）平仓的标的：这些是「已经卖掉」的
    today = report_date or datetime.now().strftime("%Y-%m-%d")
    done = [
        p
        for p in ((book or {}).get("positions") or [])
        if p.get("status") == "closed" and p.get("exit_date") == today
    ]
    if done:
        brief = "、".join(
            f"{p.get('name')}({p.get('exit_reason')} {_pct(p.get('exit_ret'))}，"
            f"持{p.get('days_held')}日)"
            for p in done[:10]
        )
        more = f" 等 {len(done)} 只" if len(done) > 10 else ""
        lines.append(f"- 🔴 **今日已按硬规则平仓 {len(done)} 只**：{brief}{more}。")
    if not advice:
        lines.append("（当前无持仓或离场模型未就绪）\n")
        return "\n".join(lines) + "\n"
    if observational:
        tags = {"SELL": "离场复核", "WATCH": "观察", "HOLD": "跟踪"}
        lines.extend(
            [
                "持仓模型单独记录状态，不计入分市场选股评估。\n",
                "| 标的 | 市场 | 持有 | 累计收益 | 继续持有期望 | 样本数 | 模型状态 |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for a in advice:
            lines.append(
                f"| {a['name']}（{a['code']}） | {MARKET_NAMES.get(a['market'], a['market'])} | "
                f"{a.get('days_held', '-')} 日 | {_pct(a.get('ret'))} | {_pct(a.get('expect_ret'))} | "
                f"{_n(a.get('expect_n'), 0)} | {tags.get(a.get('advice'), '-')} |"
            )
        return "\n".join(lines) + "\n"
    act = [a for a in advice if a["advice"] in ("SELL", "WATCH")]
    hold = [a for a in advice if a["advice"] == "HOLD"]
    tau = (model or {}).get("tau", 0.0) or 0.0
    t_min = (model or {}).get("t_min")
    gate = f"t≤{t_min:+.1f}" if t_min is not None else f"t≤{exit_model.NEG_T_WEAK:+.1f}"
    if not act:
        lines.append(
            f"- ✅ 明日无卖出信号：{len(hold)} 只持仓的继续持有期望均为正"
            f"（E≥τ={tau * 100:+.1f}%）。"
        )
    else:
        lines.append(
            f"- 明日需行动 **{len(act)}** 只 / 共 {len(advice)} 只持仓"
            f"（建议卖出 {sum(1 for a in act if a['advice'] == 'SELL')}、"
            f"观察盯盘 {sum(1 for a in act if a['advice'] == 'WATCH')}）。"
            f"判定：**幅度**（E<τ={tau * 100:+.1f}%）决定是否要动，"
            f"**可信度**（{gate}）决定动到什么程度；"
            f"门槛由样本内扫描选定、样本外验证（见第七章）。"
        )
        rows = [
            "| 代码 | 名称 | 市场 | 持有 | 累计收益 | 买入评分 | 收益区间 | "
            "继续持有期望E | 样本n | t值 | 建议 | 理由 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for a in act:
            e = a.get("expect_ret")
            t = a.get("expect_t")
            rows.append(
                f"| {a['code']} | {a['name']} | {MARKET_NAMES.get(a['market'], a['market'])} "
                f"| {a['days_held']}日 | {_pct(a['ret'])} "
                f"| {a['entry_score'] if a['entry_score'] is not None else '-'} "
                f"| {a.get('r_bucket', '-')} "
                f"| {_pct(e) if e is not None else '-'} "
                f"| {a['expect_n'] if a['expect_n'] is not None else '-'} "
                f"| {f'{t:+.2f}' if t is not None else '-'} "
                f"| {ADVICE_TAG.get(a['advice'], a['advice'])} | {a['reason']} |"
            )
        lines.append("\n".join(rows))
    if hold:
        brief = "、".join(
            f"{a['name']}({_pct(a['ret'])}, E={_pct(a['expect_ret']) if a.get('expect_ret') is not None else '-'})"
            for a in hold[:12]
        )
        more = f" 等 {len(hold)} 只" if len(hold) > 12 else ""
        lines.append(f"- 继续持有：{brief}{more}")
    return "\n".join(lines) + "\n"


def _fmt_stop(v):
    return "不止损" if v is None else f"{v * 100:.0f}%"


def _fmt_take(v):
    return "不止盈" if v is None else f"+{v * 100:.0f}%"


def parameter_scan_md(scan: "dict | None", *, observational: bool = False) -> str:
    """离场规则体检：止损 / 止盈 / 持有期的历史表现对比。"""
    if not scan:
        return "- 离场规则体检：样本不足，本轮跳过。\n"
    cur = scan["current"]
    lines = [
        f"- 信号样本 **{scan['n_signals']}** 笔（信号可能重叠，用于横向比较，"
        f"不等同实盘组合收益）；当前配置：止损 {_fmt_stop(cur['stop'])}、"
        f"止盈 {_fmt_take(cur['take'])}、持有 {cur['horizon']} 日。",
        "- 读法：**平均收益**看赚钱效率，**5%分位/最差**看尾部风险，**Sharpe** 是两者权衡。",
    ]
    head = [
        "| 设置 | 平均收益 | 中位 | 胜率 | 5%分位 | 最差 | Sharpe |",
        "|---|---|---|---|---|---|---|",
    ]

    if observational:
        window = max([cur["horizon"]] + [item["horizon"] for item in scan["by_horizon"]])
        lines.append(
            f"- 对比各持有期时统一保留未来 {window} 根日线。前面的退出敏感性使用持有期加一天的完整窗口，样本数可能不同。"
        )

    def blocks(title, items, key, cur_val):
        rows = list(head)
        for it in items:
            mark = " ⬅当前" if it[key] == cur_val else ""
            sh = it.get("sharpe")
            label = (
                _fmt_stop(it[key])
                if key == "stop"
                else ("不止盈" if it[key] is None else f"+{it[key] * 100:.0f}%")
            )
            rows.append(
                f"| {label}{mark} | {_pct(it['avg'])} | {_pct(it['med'])} "
                f"| {it['win'] * 100:.1f}% | {_pct(it['p05'])} | {_pct(it['worst'])} "
                f"| {f'{sh:.3f}' if sh is not None else '-'} |"
            )
        return f"\n**{title}**\n\n" + "\n".join(rows)

    lines.append(
        blocks(
            f"止损线对比（持有 {cur['horizon']} 日 / 止盈 {_fmt_take(cur['take'])}）",
            scan["by_stop"],
            "stop",
            cur["stop"],
        )
    )
    lines.append(
        blocks(
            f"止盈线对比（持有 {cur['horizon']} 日 / 止损 {_fmt_stop(cur['stop'])}）",
            scan["by_take"],
            "take",
            cur["take"],
        )
    )
    h_rows = list(head)
    for it in scan["by_horizon"]:
        mark = " ⬅当前" if it["horizon"] == cur["horizon"] else ""
        sh = it.get("sharpe")
        h_rows.append(
            f"| {it['horizon']} 日{mark} | {_pct(it['avg'])} | {_pct(it['med'])} "
            f"| {it['win'] * 100:.1f}% | {_pct(it['p05'])} | {_pct(it['worst'])} "
            f"| {f'{sh:.3f}' if sh is not None else '-'} |"
        )
    lines.append(
        "\n**持有期对比（止损 "
        f"{_fmt_stop(cur['stop'])} / 止盈 {_fmt_take(cur['take'])}）**\n\n" + "\n".join(h_rows)
    )

    if not observational:
        lines.extend(_scan_verdict_lines(scan))
    return "\n".join(lines) + "\n"


def _scan_verdict_lines(scan: dict) -> list:
    """离场规则体检的结论行：按 Sharpe 比较当前档位与更优档位。

    完整版与精简版共用同一份判定——两处各写一遍迟早分叉，
    而「离场规则要不要改」正是最不该出现两套说法的结论。
    """
    cur = scan["current"]
    out = []
    cands = [x for x in scan["by_stop"] if x.get("sharpe") is not None]
    if cands:
        best = max(cands, key=lambda x: x["sharpe"])
        cur_s = next((x for x in scan["by_stop"] if x["stop"] == cur["stop"]), None)
        if (
            best["stop"] != cur["stop"]
            and cur_s
            and cur_s.get("sharpe") is not None
            and best["sharpe"] > cur_s["sharpe"]
        ):
            out.append(
                f"- ⚠️ **止损线体检**：`{_fmt_stop(best['stop'])}` 的 Sharpe "
                f"（{best['sharpe']:.3f}）优于当前 `{_fmt_stop(cur['stop'])}`"
                f"（{cur_s['sharpe']:.3f}），平均收益由 {_pct(cur_s['avg'])} "
                f"变为 {_pct(best['avg'])}。低吸策略依赖均值回归，"
                f"**过紧的止损会把标的割在反弹前**——建议评估放宽止损。"
            )
        else:
            out.append(f"- 止损线：当前 `{_fmt_stop(cur['stop'])}` 在对比档位中表现不劣。")
    cands_t = [x for x in scan["by_take"] if x.get("sharpe") is not None]
    if cands_t:
        bt = max(cands_t, key=lambda x: x["sharpe"])
        cur_t = next((x for x in scan["by_take"] if x["take"] == cur["take"]), None)
        if (
            bt["take"] != cur["take"]
            and cur_t
            and cur_t.get("sharpe") is not None
            and bt["sharpe"] > cur_t["sharpe"]
        ):
            out.append(
                f"- ⚠️ **止盈线体检**：`{_fmt_take(bt['take'])}` 的 Sharpe "
                f"（{bt['sharpe']:.3f}）优于当前 `{_fmt_take(cur['take'])}`"
                f"（{cur_t['sharpe']:.3f}）。过早止盈会截断右尾。"
            )
        else:
            out.append(f"- 止盈线：当前 `{_fmt_take(cur['take'])}` 在对比档位中表现不劣。")
    return out


def exit_model_md(model: "dict | None", *, observational: bool = False) -> str:
    """离场模型说明与样本外验证结论。"""
    if not model:
        return "- 离场模型：样本不足，本次未标定。\n"
    val = model.get("validation")
    lines = [
        f"- 状态空间：`(持有天数 d, 累计收益桶 r, 买入评分桶 s)`，"
        f"d∈1~{model['horizon'] - 1}、r 六桶（≤-5%/+5% 边界）、"
        f"s 三分位（边界 {model['score_edges']}）。",
        f"- 标定样本：{model['n_symbols']} 只标的、{model['n_trades']} 笔信号路径、"
        f"{model['n_obs']} 条决策观测，区间 {model['date_range'][0]} ~ {model['date_range'][1]}；"
        f"有效状态桶 {len(model['states'])} 个。",
        "- 值函数 `E = E[从当前价继续持有到期的收益 | 状态]`（立即卖出记 0），"
        "桶内样本稀疏处向 `(d,r)` 与全局均值做两层贝叶斯收缩（k="
        f"{model.get('shrink_k', '-')}）。",
    ]
    if observational:
        lines.append("- 该模型用于持仓复核，不能据此判断 A股或场内ETF 的选股效果。")
        return "\n".join(lines) + "\n"
    if not val:
        lines.append("- ⚠️ 样本不足以做样本外切分，仅输出状态表，**不作为卖出依据**。")
        return "\n".join(lines) + "\n"
    t_min = val.get("t_min")
    gate = f"t ≤ {t_min:+.1f}" if t_min is not None else "不设门槛（样本内最优）"
    lines.append(
        f"- 决策规则：`E < τ*`（**幅度**）且 `t ≤ t_min*`（**可信度**）才建议离场；"
        f"两者由**样本内扫描联合选出**——`τ* = {val['tau'] * 100:+.1f}%`、"
        f"`t_min*`：{gate}；样本内/外切分日 {val['cut_date']}。"
    )
    lines.append(
        "  加 t 门槛是必须的：`E` 在 ±0.05% 量级的偏差全是噪声，只按 `E<τ` 判卖会把浮盈标的也清掉。"
    )
    b, m = val["oos"]["baseline"], val["oos"]["model"]
    loose = val["oos"].get("model_loose")
    rows = [
        "| 口径（样本外） | 交易数 | 平均收益 | 中位收益 | 胜率 | 5%分位 | 最差 "
        "| 平均持有 | 提前离场 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    pairs = [
        ("基线：固定持有到期", b),
        (f"模型：E<τ 且 t≤{t_min:+.1f}" if t_min is not None else "模型：仅按 E<τ", m),
    ]
    if loose and loose.get("n"):
        pairs.append(("对照：仅按 E<τ 离场（无 t 门槛）", loose))
    for tag, d in pairs:
        if not d.get("n"):
            continue
        rows.append(
            f"| {tag} | {d['n']} | {_pct(d['avg_ret'])} | {_pct(d['median_ret'])} "
            f"| {d['win_rate'] * 100:.1f}% | {_pct(d['p05'])} | {_pct(d['worst'])} "
            f"| {d['avg_days']:.2f}日 | {d.get('early_exit_ratio', 0) * 100:.0f}% |"
        )
    lines.append("\n".join(rows))
    lift = val.get("lift", {})
    if lift:
        la, lw, lp = lift.get("avg_ret", 0.0), lift.get("win_rate", 0.0), lift.get("p05", 0.0)
        verdict = [
            f"平均收益 {la * 100:+.2f}pct",
            f"胜率 {lw * 100:+.1f}pct",
            f"5%分位 {lp * 100:+.2f}pct",
        ]
        fired = (m.get("early_exit_ratio") or 0.0) > 0
        if not fired:
            lines.append(
                f"- ⚠️ **模型在样本外一次都没触发**（提前离场 0%），"
                f"与基线完全等价。说明 `t_min*={t_min}` 这组门槛在本期数据上"
                f"不可达（状态桶 t 值整体偏小）。结论：本期模型无增量信息，"
                f"卖出清单以硬规则（止损/止盈/到期）为主。"
            )
        elif la > 0 and lw >= 0:
            lines.append(
                f"- ✅ 样本外验证通过：{'，'.join(verdict)}。"
                "模型具备提前离场的增量价值：收益与下行风险同时改善。"
            )
        elif lp > 0 and la > -0.002:
            # 不再复述一遍三个数字——上面的 ⚠️ 括号里已经写过了。这里只讲判断。
            head = "收益与风险未同时改善" if la >= 0 else "收益未跑赢基线"
            lines.append(
                f"- ⚠️ **样本外{head}**（{'，'.join(verdict)}）。"
                "这个口径的定位是「**风控**」而非「增收」：提前离场换来更浅的"
                "尾部（5% 分位 +），代价是胜率下降、平均收益基本持平。"
                "结论：🔴 卖出以**硬规则**（止损/止盈/到期）与达门槛的负期望"
                "状态为准；模型信号只作风险控制辅助，不作为独立增收依据。"
            )
        else:
            weak = []
            if la <= 0:
                weak.append(f"平均收益 {la * 100:+.2f}pct")
            if lp <= 0:
                weak.append(f"5%分位 {lp * 100:+.2f}pct")
            lines.append(
                f"- ⚠️ **样本外未能取得一致改善**（{'，'.join(verdict)}）："
                f"{'、'.join(weak) or '收益与风险'}均未优于基线。"
                "结论：该状态表暂无独立卖出价值，卖出清单以硬规则为主。"
            )
    return "\n".join(lines) + "\n"


def _evidence_line(iter_info: dict) -> str:
    """证据口径一行：交易日数 / 名义笔数 / 有效样本量 / ICC / DEFF。

    同日推荐同涨同跌，名义笔数不等于独立观测数。只报名义 N 会让人误以为几百笔
    样本足够支撑调权，实际有效样本往往只有十几笔，任何相关性都是噪声。
    """
    deff = float(iter_info.get("deff") or 1.0)
    return (
        f"\n> **证据口径**：{iter_info['n_days']} 个有效交易日 / 名义 "
        f"{iter_info.get('nominal_samples') or iter_info.get('samples')} 笔 → "
        f"有效样本量 **{iter_info.get('n_eff')}**"
        f"（同日标的收益相关 ICC={iter_info.get('icc')}，设计效应 DEFF={deff}）。"
        f"t 值按有效样本量计算；若只用名义笔数会把 t 值放大约 "
        f"{round(deff**0.5, 2)} 倍。"
    )


def iter_detail_md(iter_info: dict, params: dict) -> str:
    """模型自迭代状态：相关性与显著性（让调权可解释）。

    必须同时给出**证据口径**（交易日数 / 有效样本量 / DEFF）。同日推荐同涨同跌，
    名义笔数不等于独立观测数；只报名义 N 会让人误以为几百笔样本足够支撑调权，
    而实际情况往往是有效样本只有十几笔、任何相关性都是噪声。
    """
    lines = [weights_md(params)]
    if iter_info.get("screening") and not iter_info.get("updated"):
        lines.append(f"- {_weight_note(iter_info)}")
        if iter_info.get("n_days"):
            lines.append(
                f"- 旧调权窗口覆盖 {iter_info['n_days']} 个交易日，"
                f"名义样本 {_n(iter_info.get('nominal_samples'), 0)} 笔。"
                "仅核对样本覆盖，未据此调整因子权重。"
            )
        return "\n".join(lines) + "\n"
    if not iter_info.get("updated"):
        lines.append(f"- 未更新：{iter_info.get('reason', '无')}")
        if iter_info.get("degenerate_days"):
            lines.append(
                f"- 已剔除退化日（全天收益恒为 0，属缺失而非观测）："
                f"{'、'.join(iter_info['degenerate_days'])}"
            )
        if iter_info.get("n_days"):
            lines.append(_evidence_line(iter_info))
        return "\n".join(lines) + "\n"
    corrs = iter_info.get("correlations", {})
    tvals = iter_info.get("tvals", {})
    sig = iter_info.get("significant", {})
    lines.append(
        f"- 已基于最近 {iter_info['samples']} 笔样本更新权重；"
        f"各因子收益相关性与统计显著性（t 值，|t|≥2 为显著）："
    )
    rows = ["| 因子 | 相关性 | t值 | 显著性 |", "|---|---|---|---|"]
    for key in corrs:
        t = tvals.get(key, 0.0)
        mark = "✅ 显著" if sig.get(key) else "⚠️ 不显著"
        rows.append(f"| {key} | {corrs[key]:+.3f} | {t:+.2f} | {mark} |")
    lines.append("\n".join(rows))
    if iter_info.get("n_days"):
        lines.append(_evidence_line(iter_info))
    if iter_info.get("degenerate_days"):
        lines.append(
            f"> 已剔除退化日（全天收益恒为 0，属缺失而非观测）："
            f"{'、'.join(iter_info['degenerate_days'])}。"
        )
    return "\n".join(lines) + "\n"


def book_overview_md(book: "dict | None", advice: "list | None") -> str:
    """持仓概览：未平仓数量、浮盈亏分布、已平仓历史统计。"""
    if book is None:
        return "（持仓账本未启用）\n"
    legacy = [p for p in book.get("positions", []) if p.get("label_version") != LABEL_VERSION]
    opens = [
        p
        for p in book.get("positions", [])
        if p.get("status") == "open" and p.get("verification_status") == "verified"
    ]
    closed = [
        p
        for p in book.get("positions", [])
        if p.get("status") == "closed" and p.get("label_version") == LABEL_VERSION
    ]
    pending = sum(p.get("status") == "pending" for p in book.get("positions", []))
    unverified = sum(
        p.get("verification_status") in ("legacy_unverified", "unavailable", "revised_history")
        for p in book.get("positions", [])
    )
    if not opens and not closed and not pending and not legacy and not unverified:
        return "- 账本为空（首次运行将从最近一次推荐回填）。\n"
    per = {}
    for p in opens:
        per.setdefault(p.get("market"), []).append(p)
    lines = []
    if legacy:
        lines.append(f"- 旧口径记录 **{len(legacy)}** 条，保留原状态与历史数值，不混入v2收益统计。")
        for pos in legacy:
            review = pos.get("legacy_risk_review") or {}
            if review.get("trigger"):
                lines.append(
                    f"- {pos.get('name') or pos.get('code')}：旧口径{review['trigger']}，"
                    f"报价相对原参考价 {_pct(review['reference_ret'])}，需复核；未记为新成交。"
                )
    if pending:
        lines.append(f"- 待入场信号 **{pending}** 条，尚无确认的次日开盘成交，不计作持仓。")
    if unverified:
        lines.append(
            f"- **{unverified}** 条持仓记录口径未核验或行情不可用，保留原值，不据此生成新平仓。"
        )
    if opens:
        rets = [float(p.get("ret") or 0.0) for p in opens]
        pos = sum(1 for r in rets if r > 0)
        rows = ["| 市场 | 持仓数 | 平均浮动 | 浮盈数 | 明细 |", "|---|---|---|---|---|"]
        for mkt, lst in per.items():
            rr = [float(p.get("ret") or 0.0) for p in lst]
            det = "、".join(f"{p['name']} {_pct(float(p.get('ret') or 0.0))}" for p in lst[:6])
            rows.append(
                f"| {MARKET_NAMES.get(mkt, mkt)} | {len(lst)} | {_pct(sum(rr) / len(rr))} "
                f"| {sum(1 for x in rr if x > 0)}/{len(rr)} | {det} |"
            )
        lines.append(
            f"- 未平仓 **{len(opens)}** 只，平均浮动 **{_pct(sum(rets) / len(rets))}**，"
            f"浮盈 {pos}/{len(rets)}。"
        )
        lines.append("\n".join(rows))
    if closed:
        rr = [float(p.get("exit_ret") or 0.0) for p in closed]
        reasons = {}
        for p in closed:
            reasons[p.get("exit_reason", "?")] = reasons.get(p.get("exit_reason", "?"), 0) + 1
        rs = "、".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1]))
        lines.append(
            f"- 已平仓 **{len(closed)}** 笔，平均收益 **{_pct(sum(rr) / len(rr))}**，"
            f"胜率 {sum(1 for x in rr if x > 0) / len(rr) * 100:.1f}%（{rs}）。"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 长期价值轨渲染
# ---------------------------------------------------------------------------
def macro_env_md(ms: "dict | None") -> str:
    """第八章：宏观环境。给出每一维的数据、得分与依据，缺失项明确标注。"""
    if not ms:
        return "（本次未运行长期轨，或宏观数据获取失败）\n"
    lines = []
    stance = ms.get("equity_stance")
    lines.append(
        f"- 宏观环境评分 **{ms.get('score')}** / 100 → 环境「**{ms.get('label')}**」"
        + (
            f"，对应建议权益仓位区间 **{stance[0] * 100:.0f}%~{stance[1] * 100:.0f}%**"
            if stance
            else ""
        )
        + f"；风格倾向：**{'、'.join(ms.get('style_bias') or ['—'])}**。"
        f"（数据截至 {ms.get('date')}）"
    )
    rows = ["| 维度 | 权重 | 得分 | 依据（数据与判断） |", "|---|---|---|---|"]
    for it in ms.get("items") or []:
        rows.append(
            f"| {it['name']} | {it['weight'] * 100:.0f}% | "
            f"{it['score'] if it['score'] is not None else '—'} | {it['note']} |"
        )
    lines.append("\n".join(rows))
    if ms.get("missing"):
        lines.append(f"- ⚠️ 缺失维度（**不参与总分**，只标注不猜）：{'、'.join(ms['missing'])}。")
    else:
        lines.append("- 五维数据齐全，按完整权重计分。")
    # 原先在这里还列一遍「一手数据：PMI/CPI/M2…」——与上表「依据」列逐字重复，
    # 删掉。口径说明压到一句：说清「这个分数回答什么问题」就够了。
    lines.append(
        "- 口径：宏观分不预测涨跌，只回答「当前环境对长期持有权益资产友好"
        "到什么程度」；利率维度用 10 年国债 ETF 价格动量（比公布值及时），"
        "并按该资产自身波动率归一。"
    )
    return "\n".join(lines) + "\n"


def longterm_picks_md(lt: "dict | None", cfg: "dict | None" = None) -> str:
    """第九章：长期价值推荐（股票 + 场外基金 + ETF 配置载体）。"""
    if not lt or not lt.get("enabled"):
        note = (lt or {}).get("note") or (lt or {}).get("error") or "本次未运行长期轨"
        return f"（{note}）\n"
    lines = []
    stats = (lt.get("picks") or {}).get("stats") or {}
    lines.append(
        f"- 标的池 **{stats.get('universe')}** 只 → 完成深度分析 "
        f"**{stats.get('analyzed')}** 只（数据不全 {stats.get('failed')} 只），"
        f"其中达到推荐线 **{stats.get('passed')}** 只。"
    )
    lines.append(
        "- 打分口径：质量 26% / 成长 14% / 现金流 16% / 财务安全 8% / "
        "估值 24% / 宏观契合 12%（可迭代）。分数为分段线性映射，可逐条回溯。"
    )

    stocks = (lt.get("picks") or {}).get("stocks")
    top_n = int(((cfg or {}).get("longterm", {}) or {}).get("top_stocks", 10))
    if isinstance(stocks, pd.DataFrame) and not stocks.empty:
        d = stocks.head(top_n)
        lines.append("\n**长期价值候选（股票）**\n")
        head = [
            "代码",
            "名称",
            "评分",
            "现价",
            "PE(TTM)",
            "PB分位",
            "股息率",
            "ROE(3年)",
            "营收增速",
            "入选桶",
        ]
        rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for _, r in d.iterrows():
            rows.append(
                "| "
                + " | ".join(
                    [
                        str(r.get("code")),
                        str(r.get("name")),
                        _n(r.get("score"), 1),
                        _n(r.get("price"), 2),
                        _n(r.get("pe_ttm"), 1),
                        (_pct(r.get("pb_pct"), 0) if r.get("pb_pct") is not None else "-"),
                        (_n(r.get("div_yield"), 2, "%") if r.get("div_yield") is not None else "-"),
                        (_n(r.get("roe_avg3"), 1, "%") if r.get("roe_avg3") is not None else "-"),
                        (
                            _n(r.get("rev_yoy"), 1, "%", plus=True)
                            if r.get("rev_yoy") is not None
                            else "-"
                        ),
                        str(r.get("bucket") or "-"),
                    ]
                )
                + " |"
            )
        lines.append("\n".join(rows))

        lines.append("\n**同一批标的的六维拆解**（分数由什么构成）\n")
        h2 = ["名称", "质量", "成长", "现金流", "财务安全", "估值", "宏观契合", "风格"]
        c2 = ["v_quality", "v_growth", "v_cashflow", "v_balance", "v_valuation", "v_macro", "style"]
        r2 = ["| " + " | ".join(h2) + " |", "|" + "---|" * len(h2)]
        for _, r in d.iterrows():
            r2.append(
                "| "
                + " | ".join(
                    [str(r.get("name"))]
                    + [_n(r.get(c), 1) for c in c2[:-1]]
                    + [str(r.get("style") or "-")]
                )
                + " |"
            )
        lines.append("\n".join(r2))
        from quant_agent.infrastructure.reporting.forecasting import value_evidence_md

        lines.append(value_evidence_md(d.to_dict("records")))
        # 逐只列一行「契合当前宏观偏向…」曾占满 10 行、且每行前缀完全相同。
        # 真正有信息量的只有「命中了哪几个标签」，压成一行。
        fits = [
            (str(r.get("name")), str(r.get("macro_fit") or ""))
            for _, r in d.iterrows()
            if r.get("macro_fit")
        ]
        if fits:
            bias = "、".join((lt.get("macro") or {}).get("style_bias") or []) or "—"
            hit = "、".join(f"{nm}={fit.split('：')[-1].rstrip('。')}" for nm, fit in fits[:top_n])
            lines.append(f"\n- 宏观偏向 **{bias}**；命中：{hit}。")
        notes = []
        for _, r in d.iterrows():
            nv = r.get("balance_note")
            if nv is None or (isinstance(nv, float) and pd.isna(nv)):
                nv = r.get("cashflow_note")
            if nv is None or (isinstance(nv, float) and pd.isna(nv)):
                continue
            notes.append(f"{r.get('name')}（{nv}）")
        if notes:
            lines.append(f"\n- 口径修正：{'；'.join(notes[:6])}{' 等' if len(notes) > 6 else ''}。")

        # 行业相对位置（中信建投）：回答「是行业整体便宜，还是它自己便宜」。
        # 同一批标的里，PE 低可能是行业普遍低（周期股下行），也可能是公司自身
        # 被错杀——不看行业均值分不清这两件事。
        ir = lt.get("industry_rank") or {}
        if ir:
            lines.append(
                "\n**行业相对位置**（中信建投 · PE 口径；区分「行业整体便宜」与「个股自身便宜」）\n"
            )
            # 不再单列「同业家数」——`12/44` 里的分母已经是它。
            h3 = ["名称", "所属行业", "行业排名", "行业均值PE"]
            r3 = ["| " + " | ".join(h3) + " |", "|" + "---|" * len(h3)]
            for _, row in d.iterrows():
                v = ir.get(str(row.get("code")))
                if not v:
                    continue
                r3.append(
                    f"| {row.get('name')} | {v.get('industry') or '-'} | "
                    f"{v.get('rank') or '-'} | "
                    f"{_n(v.get('industry_avg'), 1)} |"
                )
            if len(r3) > 2:
                lines.append("\n".join(r3))
                lines.append(
                    "\n- 「行业排名」形如 `12/44` = 该股 PE 在所属行业的升序"
                    "位次（越小越便宜），分母为同业家数。行业分类来自券商"
                    "接口，与申万口径可能不同。"
                )
    else:
        lines.append("\n（本次没有股票达到推荐线）\n")

    funds = (lt.get("picks") or {}).get("funds")
    top_f = int(((cfg or {}).get("longterm", {}) or {}).get("top_funds", 5))
    if isinstance(funds, pd.DataFrame) and not funds.empty:
        lines.append("\n**长期基金候选（场外）**\n")
        # 「近1年」与「年化」讲的是同一件事，去掉前者；年化/波动/回撤/Sharpe 才是选基依据。
        head = [
            "代码",
            "名称",
            "评分",
            "年化",
            "年化波动",
            "最大回撤",
            "Sharpe",
            "规模(亿)",
            "规模变化",
            "经理",
        ]
        rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for _, r in funds.head(top_f).iterrows():
            rows.append(
                "| "
                + " | ".join(
                    [
                        str(r.get("code")),
                        str(r.get("name")),
                        _n(r.get("score"), 1),
                        _n(r.get("ann_ret"), 1, "%"),
                        _n(r.get("ann_vol"), 1, "%"),
                        _n(r.get("max_dd"), 1, "%"),
                        _n(r.get("sharpe"), 2),
                        _n(r.get("scale"), 1),
                        (_pct(r.get("scale_chg"), 0) if r.get("scale_chg") is not None else "-"),
                        str(r.get("manager") or "-"),
                    ]
                )
                + " |"
            )
        lines.append("\n".join(rows))
        lines.append(
            "- 选基口径：主看「年化收益 ÷ 年化波动」（不看单年度排名，"
            "高收益常来自押注单一赛道），并对规模大幅缩水扣分。"
        )

    etfs = lt.get("etfs") or []
    if etfs:
        lines.append("\n**ETF 配置载体**（无财报数据，**不参与价值评分**，仅按主题列出）\n")
        # 去掉「20日」：与 60 日同向时无新增信息，背离时又不足以单独下结论，留着只是加宽表。
        head = ["分组", "代码", "名称", "60日"]
        rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for e in etfs:
            rows.append(
                f"| {e.get('group')} | {e.get('code')} | {e.get('name')} | "
                f"{_n(e.get('mom_60'), 2, '%', plus=True)} |"
            )
        lines.append("\n".join(rows))

    # 跟踪指数估值（中信建投）：ETF 本身没有 PE/PB（腾讯行情接口对 ETF 该字段为空），
    # 这里给的是**其跟踪指数**的估值与历史分位，用于判断「现在贵不贵」。
    iv = lt.get("index_valuation") or []
    if iv:

        def _fv(x, default=1e9):
            try:
                f = float(str(x).replace("%", "").strip())
            except (TypeError, ValueError):
                return default
            return default if f != f else f

        lines.append(
            "\n**跟踪指数估值**（中信建投 · ETF 无财报与估值字段，此处给其跟踪指数的口径）\n"
        )
        low = sorted(iv, key=lambda x: _fv(x.get("pePercentile")))[:12]
        # 分位是窗口统计量：成立才两年的指数，「PE 分位 4%」是在 20 个月样本上算的，
        # 与 20 年窗口的 4% 不是一回事。把年限摆到表里，别让读者自己猜。
        _min_y = float(((cfg or {}).get("datasource") or {}).get("csc_index_min_years", 5))
        # 全收益版与价格版（同一套成分股）估值完全一致，报告里是**同一个敞口**。
        # 一个便宜被数两遍会直接改变排序观感，所以合并成一行、把同源代码并排列出。
        # 注意只合并展示：库里两个代码都在，跟踪产品不同，不能丢。
        _twins = {}

        def _code_txt(x):
            c = str(x.get("securityCode") or x.get("indexCode") or "-")
            sib = [str(s) for s in (x.get("_same_exposure") or [])]
            if sib:
                _twins.setdefault(c, sib)
            return " / ".join([c] + sib)

        def _age_txt(x):
            a = x.get("_age_years")
            if a is None:
                return "-"
            return f"{a:.1f}y" + ("⚠" if a < _min_y else "")

        head = ["指数", "代码", "成立", "PE", "PE分位", "PB", "PB分位", "ROE", "股息率"]
        rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for x in low:
            if x.get("_exposure_primary") is False:
                continue  # 同源对只出代表行，同源代码列在代码格内
            rows.append(
                "| "
                + " | ".join(
                    [
                        str(x.get("securityName") or x.get("indexName") or "-"),
                        _code_txt(x),
                        _age_txt(x),
                        _n(x.get("pe"), 1),
                        _n(x.get("pePercentile"), 1, "%"),
                        _n(x.get("pb"), 2),
                        _n(x.get("pbPercentile"), 1, "%"),
                        _n(x.get("roe"), 2, "%"),
                        _n(x.get("dividendRatio"), 2, "%"),
                    ]
                )
                + " |"
            )
        lines.append("\n".join(rows))
        lines.append(
            f"\n- 共 {len(iv)} 个指数，按 **PE 历史分位升序**列最低的 12 个"
            "（越低=相对自身历史越便宜）。分位区间取决于接口口径，"
            "不代表绝对低估；**指数低估 ≠ ETF 当下适合买入**。"
        )
        young = [
            f"{x.get('securityName') or x.get('indexName')}（{x['_age_years']:.1f}y）"
            for x in low
            if isinstance(x.get("_age_years"), (int, float)) and x["_age_years"] < _min_y
        ]
        diverge = []
        for x in low:
            pe_p, pb_p = _fv(x.get("pePercentile"), None), _fv(x.get("pbPercentile"), None)
            if pe_p is not None and pb_p is not None and abs(pe_p - pb_p) >= 40:
                diverge.append(
                    f"{x.get('securityName') or x.get('indexName')}"
                    f"（PE {_n(pe_p, 1, '%')}/PB {_n(pb_p, 1, '%')}）"
                )
        # 两个风险合并到一行：都是「这个分位不能单独看」的同一件事。
        warn = []
        if young:
            warn.append(
                f"带 ⚠ 者成立不足 {_min_y:.0f} 年（{'、'.join(young[:3])}"
                f"{' 等' if len(young) > 3 else ''}），分位样本短、与老指数不可比，"
                f"排序时会系统性靠前"
            )
        if diverge:
            warn.append(
                f"PE/PB 分位背离 ≥40pct（{'、'.join(diverge[:3])}"
                f"{' 等' if len(diverge) > 3 else ''}）：PE 分位低常因盈利在周期"
                f"高位、资产端并未变便宜，须两个分位一起看"
            )
        if warn:
            lines.append("\n- ⚠️ " + "；".join(warn) + "。")
        if _twins:
            pair = "、".join(f"{k}≡{'/'.join(v)}" for k, v in _twins.items())
            lines.append(
                f"- 代码以 `/` 并列者为**估值同源**（全收益版/价格版，同成分股"
                f"同成立日，估值必然相同）：{pair}。跟踪产品不同，两个代码"
                f"都保留。"
            )
        # 已落库的历史序列及其窗口：窗口是被动降级的结果，必须显式说明，
        # 否则「这条序列覆盖几年」无从判断。
        hist = [(x, x.get("_hist_window")) for x in iv if x.get("_hist_window")]
        if hist:
            lst = "、".join(
                f"{x.get('securityCode')}({w}/{x.get('_hist_points')}点)" for x, w in hist
            )
            lines.append(
                f"- 已落库历史序列：{lst}（窗口=该指数成立年限允许的最长"
                f"窗口，上游对超长请求返回 rc=102）。"
            )
    return "\n".join(lines) + "\n"


def longterm_track_md(lt: "dict | None") -> str:
    """第十章：长期跟踪与前向验证。"""
    if not lt or not lt.get("enabled"):
        return "（本次未运行长期轨）\n"
    lines = []
    track = lt.get("track") or {}
    summ = track.get("summary") or {}
    if summ:
        lines.append("**已到期里程碑的价格变化**（含基准价格差；未核对分红和费用，非账户总回报）\n")
        rows = [
            "| 里程碑 | 样本 | 平均价格变化 | 胜率 | 平均超额价格差(vs 沪深300ETF) | 超额胜率 |",
            "|---|---|---|---|---|---|",
        ]
        for n, d in sorted(summ.items(), key=lambda kv: int(kv[0])):
            rows.append(
                f"| {n} 个交易日 | {d['n']} | {_n(d['avg_ret'], 2, '%', plus=True)} | "
                f"{_n(d['win_rate'], 1, '%')} | "
                f"{_n(d['avg_excess'], 2, '%', plus=True)} | "
                f"{_n(d['excess_win'], 1, '%')} |"
            )
        lines.append("\n".join(rows))
        lines.append(
            "- 为什么看超额：长期收益里混着市场 beta，不减基准就分不清「选股能力」和「大盘上涨」。"
        )
    else:
        lines.append(f"- 尚无到期的里程碑。{track.get('note', '')}")
        if track.get("batches"):
            lines.append(
                f"- 已登记 **{track['batches']}** 批长期推荐，从下一交易日起自动结算 5 日里程碑。"
            )

    rep = lt.get("replay")
    if rep and rep.get("milestones"):
        lines.append(
            f"\n**历史回放检验**（未复权价格变化，非总回报；{rep.get('n_symbols')} 只 × "
            f"{rep.get('n_periods')} 个截面 = {rep.get('n_obs')} 条观测，"
            f"{rep.get('date_range', ['', ''])[0]} ~ "
            f"{rep.get('date_range', ['', ''])[1]}）\n"
        )
        rows = [
            "| 里程碑 | 综合评分 IC | ICIR | t 值 | IC>0 比例 | 解读 |",
            "|---|---|---|---|---|---|",
        ]
        for n, h in sorted(rep["milestones"].items(), key=lambda kv: int(kv[0])):
            d = (h.get("factors") or {}).get("score")
            if not d:
                continue
            t = d.get("t")
            if t is None:
                verdict = "样本不足"
            elif abs(t) >= 2:
                verdict = "✅ 统计显著" + ("（方向为正）" if d["ic_mean"] > 0 else "（方向为负）")
            elif abs(t) >= 1.5:
                verdict = "⚠️ 边缘显著"
            else:
                verdict = "不显著"
            rows.append(
                f"| {n} 个交易日 | {d['ic_mean']:+.4f} | {d.get('icir')} | "
                f"{t:+.2f} | {d['positive_rate']:.0%} | {verdict} |"
            )
        lines.append("\n".join(rows))
        lines.append(
            "- 日期筛选：财务只用**公告日早于信号日**的报告期；公告时刻未知时从次日可用，"
            "缺公告日或仅有法定截止日代理的记录不参与回放；这不构成完整历史版本无前视保证。"
            "估值分位只用时点之前的**不复权**价；"
            "IC 先按交易日分组再算秩相关（不分组会把当日 beta 误当预测力）。"
            "回放不含宏观维度，权重按比例分给其余五维。"
        )
        best = max(
            (
                (int(n), (h.get("factors") or {}).get("score") or {})
                for n, h in rep["milestones"].items()
            ),
            key=lambda x: abs(x[1].get("t") or 0),
            default=None,
        )
        if best and abs(best[1].get("t") or 0) >= 2:
            lines.append(
                f"- 结论：在 **{best[0]} 个交易日**口径上，长期评分与未来收益"
                f"的相关性统计显著（IC={best[1]['ic_mean']:+.4f}，"
                f"t={best[1]['t']:+.2f}）。"
            )
    else:
        lines.append("- 历史回放未产出足够样本（需要更多标的或更长 K 线）。")

    sel = (lt.get("selection") or {}).get("long")
    if sel:
        lines.append("\n**长期权重方案选型**\n")
        rows = ["| 方案 | 平均 IC | 平均 ICIR |", "|---|---|---|"]
        for c in sel.get("candidates") or []:
            mark = " ⬅最优" if c["scheme"] == sel.get("best") else ""
            rows.append(f"| {c['scheme']}{mark} | {c['ic_avg']:+.4f} | {c['icir_avg']:+.3f} |")
        lines.append("\n".join(rows))
        # 极差已在 verdict 句子里出现，不再单列一行。
        lines.append(f"- 结论：{sel.get('verdict')}")
    ml = _ml_verdict_line()
    if ml:
        lines.append(ml)
    return "\n".join(lines) + "\n"


def _ml_verdict_line() -> str:
    """走前 ML 验证的一句话结论（数据来自 `ml_eval` 表，由 `--ml-eval` 写入）。

    这里**不**现场跑验证：置换检验一轮要几十秒，而且日线报告每次重跑同一个结论
    没有意义。没跑过就如实说没跑，不假装「已评估」。
    """
    try:
        rows = store.ml_eval_history(20)
    except Exception:
        return ""
    if not rows:
        return "\n- 走前 ML 验证：暂无验证记录。ML 层只做样本外验证，不参与生产评分。"
    latest = rows[0]["run_date"]
    day = [r for r in rows if r["run_date"] == latest and r["model"] != "rule"]
    if not day:
        return ""
    passed = any(r.get("gate_passed") for r in day)
    best = max(day, key=lambda r: r.get("ic_mean") or -9)
    verdict = "**通过门禁，可进入接入验证**" if passed else "**未过门禁 → 维持现状**"
    return (
        f"\n- 走前 ML 验证（{latest}，purge 后的样本外）：最佳候选 "
        f"`{best['model']}` IC={_n(best.get('ic_mean'), 4, plus=True)}"
        f" vs 规则分 {_n(best.get('rule_ic_mean'), 4, plus=True)}，"
        f"样本外 {best.get('n_periods')} 个截面 → {verdict}。"
        f"ML 层只验证不接入，评分口径未变。"
    )


def model_selection_md(sl: dict | None) -> str:
    """比较当前与候选离场参数，保留日期边界和空值。"""
    if not sl:
        return "（未配置固定日期边界、标签结束日缺失或历史样本不足）\n"

    def rule_text(rule):
        if not rule:
            return "-"
        return (
            f"持有 {rule['hold_days']} 日 / {_fmt_stop(rule['stop_loss'])} / "
            f"{_fmt_take(rule['take_profit'])}"
        )

    def difference(a, b):
        if pd.isna(a) or pd.isna(b):
            return "-"
        return f"{(a - b) * 100:+.4f} 个百分点"

    lines = [
        f"共 {sl['n_signals']} 笔信号，持有期可重叠。按验证段的日均收益选型，仅供观察。\n",
        "| 验证段 | 持有期 / 止损 / 止盈 | 平均收益 | 日均 | 平均持有 | 胜率 | 5%分位 | Sharpe |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("current", "当前配置"), ("recommend", "验证集候选")):
        stats = sl.get(f"{key}_stats") or {}
        lines.append(
            f"| {label} | {rule_text(sl.get(key))} | {_pct(stats.get('avg'), 3)} | "
            f"{_pct(stats.get('avg_per_day'), 4)} | {_n(stats.get('avg_days'), 1, '日')} | "
            f"{_rate(stats.get('win'))} | {_pct(stats.get('p05'))} | {_n(stats.get('sharpe'), 3)} |"
        )
    folds = sl.get("folds") or []
    if folds:
        lines.extend(
            [
                "\n**按日期分组**  分别列出训练段与测试段的日均收益差，均为候选减当前配置。\n",
                "| 测试开始 | 验证段选出 | 训练段差值 | 测试段差值 | 测试段日均（候选 / 当前） |",
                "|---|---|---|---|---|",
            ]
        )
        for fold in folds:
            train, base, test, current = (
                (fold.get(key) or {}).get("avg_per_day")
                for key in ("is_picked", "is_current", "oos_picked", "oos_current")
            )
            lines.append(
                f"| {fold.get('test_start') or fold.get('split', '-')} | {rule_text(fold.get('picked'))} | "
                f"{difference(train, base)} | {difference(test, current)} | "
                f"{_pct(test, 4)} / {_pct(current, 4)} |"
            )
    if sl.get("verdict"):
        lines.append(f"\n{sl['verdict']}")
    return "\n".join(lines) + "\n"


def _gaps(health: dict) -> dict:
    return {
        market: state
        for market, state in health.items()
        if market in MARKET_NAMES
        and isinstance(state, dict)
        and (state.get("tripped") or state.get("missing"))
    }


def data_health_md(health: dict | None) -> str:
    """日志中的技术诊断。完整逐标的原始记录仍由 run_manifest 保留。"""
    if not health:
        return ""
    lines = []
    contract = health.get("_data_contract") or {}
    if contract:
        lines.append(
            f"记录 {contract.get('record_id', '未生成')}，快照 {contract.get('snapshot_id', '未生成')}，"
            "完整历史时点覆盖未知。"
        )
        issues = [
            f"{key}（{', '.join(check['issues'])}）"
            for key, check in contract.get("series", {}).items()
            if check.get("issues")
        ]
        if issues:
            lines.append(f"数据检查异常 {len(issues)} 条，示例 " + "、".join(issues[:5]))
    for market, state in _gaps(health).items():
        lines.append(
            f"- **{MARKET_NAMES[market]}** 抓取 {state.get('spent')}s/{state.get('budget')}s"
            f"{'（超预算）' if state.get('tripped') else ''}，未取到 {state.get('missing', 0)} 只"
        )
    fallback = health.get("_fallbacks") or []
    if fallback:
        codes = "、".join(f"{r.get('market')}/{r.get('code')}" for r in fallback[:10])
        lines.append(f"- **降级取数 {len(fallback)} 笔**，涉及 {codes}，原因见运行快照。")
    missing = health.get("_missing_sources") or []
    if missing:
        sources = "、".join(sorted({r.get("source") or "未知" for r in missing}))
        lines.append(f"- **新数据源缺失** {sources}，不影响今日操作。")
    return "\n".join(lines)


def _coverage_md(health: dict) -> str:
    """完整版末尾披露市场缺口及来源变化的实际影响，不粘贴异常文本。"""
    lines = []
    contract = health.get("_data_contract") or {}
    if contract.get("error"):
        lines.append("- 数据冻结失败，暂停新增信号和持仓价格结算。")
    elif contract:
        checks = contract.get("series", {})
        admitted = sum(bool(c.get("new_signal_allowed")) for c in checks.values())
        lines.append(
            f"- 本次检查的 {len(checks)} 只标的中，{admitted} 只具备生成新信号的数据条件。"
            "未加载行情的标的也计入检查总数。历史成分、停牌状态和发布时间尚未完整核验。"
        )
    for market, state in _gaps(health).items():
        missing = state.get("missing") or 0
        reason = "采集超时，" if state.get("tripped") else ""
        impact = f"{missing} 只未取得行情" if missing else "采集提前结束"
        lines.append(f"- **{MARKET_NAMES[market]}** {reason}{impact}。")
    fallbacks = health.get("_fallbacks") or []
    if fallbacks:
        groups = {}
        for entry in fallbacks:
            reason = entry.get("reason") or ""
            if reason.startswith("前复权行情不可用"):
                label = "前复权行情不可用，已排除"
            elif reason.startswith("财务改由中信建投"):
                label = "财务改用中信建投，公告日按法定披露截止日估计"
            elif reason.startswith("财务源均不可用"):
                label = "使用历史财务记录，可能过期"
            elif reason.startswith("不复权K线"):
                label = "估值使用历史不复权行情，可能过期"
            else:
                label = "来源有变化，需复核数据口径"
            groups.setdefault(label, []).append(str(entry.get("code") or "未知"))
        for label, codes in groups.items():
            examples = "、".join(codes[:5]) + (" 等" if len(codes) > 5 else "")
            lines.append(f"- 数据源降级 {len(codes)} 笔，{label}（{examples}）。")
    if health.get("_missing_sources"):
        lines.append("- 部分研究数据未采集，只影响后续因子检验，不影响本次筛选。")
    return "\n".join(lines)


def _data_note(health: dict) -> str:
    """按观察时间说明取样时段，不能用重渲染时间或日线截止日推断盘前。"""
    contract = health.get("_data_contract") or {}
    if contract.get("error"):
        return "数据冻结失败，暂停新增信号和持仓价格结算。"
    notes = []
    observations = (contract.get("universe_observation") or {}).get("markets", {})
    times = []
    for market in ("cn", "etf"):
        stamp = observations.get(market, {}).get("observed_at")
        if not isinstance(stamp, str):
            continue
        try:
            observed = datetime.fromisoformat(stamp)
        except ValueError:
            continue
        if observed.tzinfo:
            times.append(observed.astimezone(ZoneInfo("Asia/Shanghai")).time())
    if times and max(times) < time(9, 30):
        notes.append("盘前采集，成交额尚未反映全天交易")
    gaps = _gaps(health)
    if gaps:
        notes.append("、".join(MARKET_NAMES[m] for m in gaps) + "行情不全")
    elif health.get("_fallbacks"):
        notes.append("部分数据源发生变化")
    checks = contract.get("series") or {}
    if checks and not any(c.get("new_signal_allowed") for c in checks.values()):
        notes.append("没有标的满足新信号的数据条件")
    elif (
        checks
        and not notes
        and any(set(c.get("issues") or []) - {"not_loaded"} for c in checks.values())
    ):
        notes.append("部分标的未通过数据检查")
    return "。".join(notes) + "。" if notes else ""


BRIEF_BUY_N = 5  # 精简版买入候选条数（分散 3~5 只的纪律上限）
BRIEF_BUY_PER_MARKET = 2  # 同一市场最多几只：全给港股/ETF 就不是分散了
BRIEF_SELL_N = 5
BRIEF_WATCH_N = 3
BRIEF_LT_STOCKS = 3
BRIEF_LT_FUNDS = 2


def _brief_buy_rows(
    today_picks: dict,
    per_market: int = BRIEF_BUY_PER_MARKET,
    top_n: int = BRIEF_BUY_N,
    skip: set[tuple[str, str]] | None = None,
) -> list:
    """先排除持仓及待卖标的，再按各市场内排名轮流分配展示名额。"""
    pool = []
    for market in MARKET_NAMES:
        df = today_picks.get(market)
        if df is None or df.empty:
            continue
        if skip:
            df = df.loc[~df.code.astype(str).isin(c for m, c in skip if m == market)]
        if "score" in df:
            df = df.sort_values("score", ascending=False, kind="stable")
        for rank, (_, row) in enumerate(df.head(per_market).iterrows()):
            pool.append((rank, market, row))
    chosen = sorted(pool, key=lambda row: row[0])[:top_n]
    return [(market, row) for name in MARKET_NAMES for _, market, row in chosen if name == market]


def brief_action_rows(
    today_picks: dict,
    advice: "list | None",
    per_market: int = BRIEF_BUY_PER_MARKET,
    top_n: int = BRIEF_BUY_N,
    sell_n: int = BRIEF_SELL_N,
    watch_n: int = BRIEF_WATCH_N,
    book: dict | None = None,
    *,
    qfq_etf: bool = False,
) -> list:
    """生成精简版的短线候选与持仓复核行。

    排序：短线候选按市场内形态分降序；卖出按继续持有期望 E 升序（最该先走的排最前）；
    观察按 t 值升序（证据相对最硬的排前）。
    """
    # 已持仓和待卖标的仍在完整研究名单中，不再占用简版的新候选名额。
    skip = {
        (str(a.get("market")), str(a.get("code")))
        for a in (advice or [])
        if (a.get("days_held") or 0) > 0 or a.get("advice") == "SELL"
    }
    skip.update(
        (str(p.get("market")), str(p.get("code")))
        for p in (book or {}).get("positions", [])
        if p.get("status") == "open"
    )
    rows = []
    for mkt, r in _brief_buy_rows(today_picks, per_market, top_n, skip):
        pct = r.get("pct")
        basis = []
        if pd.notna(r.get("rsi")):
            basis.append(f"RSI {r['rsi']:.1f}")
        if pd.notna(r.get("boll_pb")):
            basis.append(f"布林 %B {r['boll_pb']:.2f}")
        drawdown = r.get("bt_max_dd")
        rows.append(
            {
                "act": "买入",
                "code": str(r.get("code")),
                "name": str(r.get("name")),
                "market": MARKET_NAMES.get(mkt, mkt),
                "score": _n(r.get("score"), 1),
                "price": _n(r.get("price"), 3 if mkt == "etf" and qfq_etf else 2),
                "chg": f"{pct:+.2f}%" if isinstance(pct, (int, float)) else "-",
                "basis": " · ".join(basis) or "—",
                "bt": (
                    f"{_n(r.get('bt_signals'), 0)} 笔 · 同分或更高 {_n(r.get('bt_at_score'), 0)} 笔"
                    f" · 场均 {_pct(r.get('bt_avg_ret'))}"
                    if pd.notna(r.get("bt_signals"))
                    else "暂无回测"
                ),
                "risk": f"回测最大回撤 {_pct(drawdown)}" if pd.notna(drawdown) else "暂无回撤数据",
            }
        )
    # 卖出/观察只针对「已持有 ≥1 日」的仓位：今天刚买的不该当天就谈离场，
    # 硬规则（止损/止盈/到期）自然会管住它们。
    held = [a for a in (advice or []) if (a.get("days_held") or 0) > 0]
    sells = sorted(
        [a for a in held if a.get("advice") == "SELL"],
        key=lambda a: a.get("expect_ret") if a.get("expect_ret") is not None else 0,
    )
    for a in sells[:sell_n]:
        rows.append(
            {
                "act": "卖出",
                "code": str(a.get("code")),
                "name": str(a.get("name")),
                "market": MARKET_NAMES.get(a.get("market"), a.get("market")),
                "score": _n(a.get("entry_score"), 1),
                "price": _pct(a.get("ret")),
                "chg": f"持{a.get('days_held')}日",
                "note": f"E={_pct(a.get('expect_ret'))}"
                + (f"（t={a['expect_t']:+.2f}）" if a.get("expect_t") is not None else ""),
            }
        )
    watches = sorted(
        [a for a in held if a.get("advice") == "WATCH"],
        key=lambda a: a.get("expect_t") if a.get("expect_t") is not None else 0,
    )
    for a in watches[:watch_n]:
        rows.append(
            {
                "act": "观察",
                "code": str(a.get("code")),
                "name": str(a.get("name")),
                "market": MARKET_NAMES.get(a.get("market"), a.get("market")),
                "score": _n(a.get("entry_score"), 1),
                "price": _pct(a.get("ret")),
                "chg": f"持{a.get('days_held')}日",
                "note": "盯盘/收紧止损，不构成独立卖出依据",
            }
        )
    return rows


def brief_longterm_md(
    lt: "dict | None", n_stocks: int = BRIEF_LT_STOCKS, n_funds: int = BRIEF_LT_FUNDS
) -> str:
    """长期候选和可用估值证据。"""
    if not lt or not lt.get("enabled"):
        return "本次未取得长期分析结果。"
    rows = ["| 标的 | 类别 | 评分 | 依据 |", "|---|---|---:|---|"]
    stocks = (lt.get("picks") or {}).get("stocks")
    if isinstance(stocks, pd.DataFrame) and not stocks.empty:
        for _, r in stocks.head(n_stocks).iterrows():
            bits = []
            if pd.notna(r.get("pe_ttm")):
                bits.append(f"PE {_n(r.get('pe_ttm'), 1)}")
            if pd.notna(r.get("pb_pct")):
                bits.append(f"PB 分位 {r['pb_pct']:.0%}")
            if pd.notna(r.get("div_yield")):
                bits.append(f"股息率 {_n(r.get('div_yield'), 2, '%')}")
            if pd.notna(r.get("bucket")) and r.get("bucket"):
                bits.append(str(r.get("bucket")))
            rows.append(
                f"| {r.get('name')}（{r.get('code')}） | 股票 | {_n(r.get('score'), 1)} | "
                f"{' · '.join(bits) or '—'} |"
            )
    funds = (lt.get("picks") or {}).get("funds")
    if isinstance(funds, pd.DataFrame) and not funds.empty:
        for _, r in funds.head(n_funds).iterrows():
            bits = []
            if pd.notna(r.get("ann_ret")):
                bits.append(f"年化 {_n(r.get('ann_ret'), 1, '%')}")
            if pd.notna(r.get("ann_vol")):
                bits.append(f"波动 {_n(r.get('ann_vol'), 1, '%')}")
            if pd.notna(r.get("sharpe")):
                bits.append(f"Sharpe {_n(r.get('sharpe'), 2)}")
            rows.append(
                f"| {r.get('name')}（{r.get('code')}） | 基金 | {_n(r.get('score'), 1)} | "
                f"{' · '.join(bits) or '—'} |"
            )
    return "\n".join(rows) if len(rows) > 2 else "暂无长期候选。"


def _brief_holdings(book: dict | None, rows: list, report_date: str | None = None) -> str:
    positions = (book or {}).get("positions") or []
    active = [p for p in positions if p.get("status") in ("open", "pending")]
    verified = [
        p for p in active if p["status"] == "open" and p.get("verification_status") == "verified"
    ]
    pending = [p for p in active if p["status"] == "pending"]
    unknown = [
        p for p in active if p["status"] == "open" and p.get("verification_status") != "verified"
    ]
    lines = []
    if verified:
        returns = [p["ret"] for p in verified if pd.notna(p.get("ret"))]
        summary = f"已核验持仓 **{len(verified)} 只**"
        if returns:
            summary += f"，平均浮动 **{_pct(sum(returns) / len(returns))}**"
            if len(returns) != len(verified):
                summary += f"（仅统计有收益记录的 {len(returns)} 只）"
        lines.append(summary + "。")
    if unknown:
        revised = sum(p.get("verification_status") == "revised_history" for p in unknown)
        legacy = sum(p.get("verification_status") == "legacy_unverified" for p in unknown)
        reasons = [
            f"{count} 条{reason}"
            for count, reason in [
                (revised, "历史行情有修订"),
                (legacy, "沿用旧口径"),
                (len(unknown) - revised - legacy, "缺少核验数据"),
            ]
            if count
        ]
        lines.append(
            f"**{len(unknown)} 条**持仓待核验（{'，'.join(reasons)}）。核验前不统计浮盈，不生成离场建议。"
        )
    if pending:
        lines.append(f"另有 {len(pending)} 条信号等待确认入场。")
    today = report_date or datetime.now().date().isoformat()
    closed = [p for p in positions if p.get("status") == "closed" and p.get("exit_date") == today]
    if closed:
        lines.append(f"今日按规则平仓 {len(closed)} 只。")
    if rows:
        lines.extend(
            ["", "| 动作 | 标的 | 市场 | 累计收益 | 持有期 | 依据 |", "|---|---|---|---|---|---|"]
        )
        for r in rows:
            lines.append(
                f"| {r['act']} | {r['name']}（{r['code']}） | {r['market']} | {r['price']} | {r['chg']} | {r['note']} |"
            )
    if not lines:
        return "持仓账本未启用。" if book is None else "暂无待跟踪持仓。"
    return "\n".join(lines)


def _brief_candidates(rows: list, *, screened: bool = False, qfq_etf: bool = False) -> str:
    if not rows:
        return "本次未列出新的短线候选。"
    lines = []
    for market in dict.fromkeys(r["market"] for r in rows):
        evaluated = screened and market in (MARKET_NAMES["cn"], MARKET_NAMES["etf"])
        score, basis = ("形态分", "单标的历史回测") if evaluated else ("评分", "观察依据")
        prices = (
            "前复权收盘参考价 | 复权涨跌"
            if qfq_etf and market == MARKET_NAMES["etf"]
            else "价格 / 净值 | 日涨跌"
        )
        lines.extend(
            [
                f"### {market}\n",
                f"| 标的 | {score} | {prices} | {basis} | 风险参考 |",
                "|---|---:|---:|---:|---|---|",
            ]
        )
        for r in rows:
            if r["market"] != market:
                continue
            lines.append(
                f"| {r['name']}（{r['code']}） | {r['score']} | {r['price']} | "
                f"{r['chg']} | {r['bt'] if evaluated else r['basis']} | {r['risk']} |"
            )
        lines.append("")
    if any(
        r["market"] in (MARKET_NAMES["us"], MARKET_NAMES["hk"], MARKET_NAMES["fund"]) for r in rows
    ):
        lines.append("\n海外标的和场外基金仅供观察，不计入短线模拟成交。")
    return "\n".join(lines)


def _brief_performance(
    ev: dict, scan: dict | None, lt: dict | None, run_short: bool, screen: dict | None = None
) -> str:
    rows, notes = [], []
    if screen and "cohorts_error" in screen:
        notes.append("短线历史名单核对失败，未计算结算表现。")
    elif screen:
        for market in screen["markets"]:
            for version, c in (screen.get("cohorts") or {}).get(market, {}).items():
                if c["n"]:
                    rows.append(
                        f"| {MARKET_NAMES[market]} · {version}（{c['days']} 日） | {c['n']} | "
                        f"{_pct(c['avg'])} | {_rate(c['win'])} | — |"
                    )
        notes.append("短线仅统计历史名单完整结算日。" if rows else "短线完整结算日样本不足。")
    legacy = run_short and not screen
    if legacy and ev.get("avg_ret") is not None:
        rows.append(
            f"| 短线 · 本次结算 | {ev['count']} | {_pct(ev['avg_ret'])} | {ev['win_rate']:.1%} | — |"
        )
    base = (scan or {}).get("baseline") or {}
    if legacy and base:
        rows.append(
            f"| 短线 · 历史扫描 | {scan['n_signals']:,} | {_pct(base['avg'])} | {base['win']:.1%} | — |"
        )
    summary = ((lt or {}).get("track") or {}).get("summary") or {}
    for n, d in sorted(summary.items(), key=lambda kv: int(kv[0])):
        rows.append(
            f"| 长期 · {n} 日 | {d['n']} | {_n(d.get('avg_ret'), 2, '%', True)} | "
            f"{_n(d.get('win_rate'), 1, '%')} | {_n(d.get('avg_excess'), 2, '%', True)} |"
        )
    if not rows:
        return "".join(notes) or "本次暂无可汇总的策略表现。"
    if legacy and ev.get("avg_ret") is not None:
        notes.append(f"本次结算的最新信号来自 {ev['picks_date']}。")
    if legacy and base:
        notes.append("历史扫描允许信号重叠。")
    if summary:
        notes.append("长期超额以沪深300ETF为基准，未核对分红。")
    return "\n".join(
        [
            "| 样本 | 记录数 | 平均涨跌 | 胜率 | 超额 |",
            "|---|---:|---:|---:|---:|",
            *rows,
            "",
            "".join(notes) + "均未扣费，不代表账户回报。",
        ]
    )


def brief_md(
    today_picks: dict,
    ev: dict,
    iter_info: dict,
    exit_advice_list: list | None,
    book: dict | None,
    param_scan: dict | None,
    longterm: dict | None,
    run_short: bool,
    run_long: bool,
    full_name: str,
    health: dict,
    note: str,
    report_date: str | None = None,
) -> list[str]:
    """按读者的决策顺序组织内容，单轨运行只展示对应章节。"""
    from quant_agent.infrastructure.reporting.forecasting import VALUE_WARNINGS

    screen = iter_info.get("screening") if run_short else None
    qfq_etf = _etf_screen_mode(screen) == "primary_fallback"
    rows = (
        brief_action_rows(today_picks, exit_advice_list, book=book, qfq_etf=qfq_etf)
        if run_short
        else []
    )
    candidates = [r for r in rows if r["act"] == "买入"]
    actions = [r for r in rows if r["act"] != "买入"]
    lt = (longterm or {}) if run_long else {}
    picks = lt.get("picks") or {}
    ms = lt.get("macro") or {}
    if screen:
        for row in actions:
            if row["act"] == "卖出":
                row["act"] = "离场复核"
            elif row["act"] == "观察":
                row["note"] = "持仓模型观察状态"
    lead = []
    if ms.get("score") is not None:
        lead.append(f"宏观环境 **{ms.get('label') or '未评级'}**（{ms['score']} 分）。")
    if run_short:
        empty = [
            MARKET_NAMES[m]
            for m in ("cn", "etf")
            if m in today_picks and (today_picks[m] is None or today_picks[m].empty)
        ]
        if empty:
            lead.append(f"{'、'.join(empty)}暂无短线候选。")
        if candidates:
            lead.append(f"短线观察 **{len(candidates)} 只**。")
        elif not empty:
            lead.append("暂无新增短线候选。")
    stats = picks.get("stats") or {}
    if stats.get("passed") is not None and stats.get("analyzed") is not None:
        lead.append(f"长期筛选 {stats['analyzed']} 只，**{stats['passed']} 只**达标。")
    md = ["## 今日核心结论", "".join(lead) or "本次暂无可用的市场判断。"]
    if note:
        md.append(f"> {note}")
    if run_short:
        md.extend(
            [
                "## 持仓跟踪",
                _brief_holdings(book, actions, report_date),
                "## 短线机会",
                *([_screening_note(screen)] if screen else []),
                _brief_candidates(candidates, screened=bool(screen), qfq_etf=qfq_etf),
            ]
        )
        if any(
            isinstance(f, dict)
            for frame in today_picks.values()
            if frame is not None
            for f in frame.get("forecast", [])
        ):
            md.append("短期收益与波动研究见完整版。误差范围未经独立校准，仅供观察。")
    if run_long:
        md.extend(["## 长期价值", brief_longterm_md(lt)])
        stocks = picks.get("stocks")
        if isinstance(stocks, pd.DataFrame):
            warnings = []
            for row in stocks.head(BRIEF_LT_STOCKS).to_dict("records"):
                evidence = row.get("value_evidence")
                if not isinstance(evidence, dict) or evidence.get("status") == "reviewable":
                    continue
                reason = "、".join(
                    VALUE_WARNINGS.get(w, "需复核") for w in evidence.get("warnings", [])
                )
                status = "数据不足" if evidence.get("status") == "insufficient_data" else "需复核"
                warnings.append(
                    f"{row.get('name') or row['code']}{status}"
                    + (f"（{reason}）" if reason else "")
                )
            if warnings:
                md.append("**长期价值证据与待复核项** " + "，".join(warnings) + "。")
    md.extend(["## 策略表现", _brief_performance(ev, param_scan, lt, run_short, screen)])
    if screen:
        md.append(_weight_note(iter_info))
    elif run_short and iter_info.get("updated"):
        md.append("本次已更新因子权重，调整依据见完整版。")
    elif run_short and iter_info.get("n_days"):
        md.append(f"历史信号覆盖 {iter_info['n_days']} 个有效交易日，本次维持原权重。")
    if run_short and iter_info.get("forward") is not None:
        md.append(forward_md(iter_info["forward"], brief=True))
    md.append("## 数据说明")
    asof = (health.get("_data_contract") or {}).get("asof")
    if run_short and asof and not screen:
        md.append(f"A股与场内ETF的日线信号和结算截至 **{asof}**。")
    md.append(f"[查看完整版报告]({full_name})")
    return md


def generate_report(
    today_picks: dict,
    summary: dict,
    ev: dict,
    iter_info: dict,
    params: dict,
    collinearity: "dict | None" = None,
    factor_ic: "dict | None" = None,
    rolling: "dict | None" = None,
    exit_advice_list: "list | None" = None,
    exit_model: "dict | None" = None,
    book: "dict | None" = None,
    param_scan: "dict | None" = None,
    longterm: "dict | None" = None,
    model_selection: "dict | None" = None,
    cfg: "dict | None" = None,
    data_health: "dict | None" = None,
    mode: str = "all",
    brief: bool = False,
    output_dir: str | None = None,
    report_date: str | None = None,
) -> tuple[str, str]:
    """today_picks: {market: DataFrame}; 返回 (md_path, html_path)

    章节号动态生成：短线轨与长期轨的章节随 mode 增减，不出现空章节。

    brief=True 时由同一份输入生成阅读摘要和 .full 完整报告。
    """
    directory = output_dir if output_dir is not None else REPORT_DIR
    date_str = (
        date.fromisoformat(report_date).isoformat()
        if report_date is not None
        else datetime.now().date().isoformat()
    )
    run_short = mode in ("short", "all")
    run_long = mode in ("long", "all")
    if run_short and run_long:
        title = f"投资助手每日报告 · 短线低吸 + 长期价值 · {date_str}"
    elif run_long:
        title = f"长期价值投资报告 · {date_str}"
    else:
        title = f"波段低买每日报告 · {date_str}"

    ch = [0]

    def h2(name: str) -> str:
        ch[0] += 1
        return f"\n## {_cn(ch[0])}、{name}\n"

    health = data_health or {}
    md = [f"# {title}\n"]
    note = _data_note(health)
    if note:
        md.append(f"> {note}\n")
    if run_short:
        md.append(h2("市场概览"))
        md.append(market_summary_md(summary))
        md.append(h2("历史信号复盘与模型迭代"))
        screen = iter_info.get("screening")
        if screen:
            md.append(_screening_note(screen))
            if ev.get("count") is not None:
                settlement = [f"本次结算 {ev['count']} 条信号"]
                if ev.get("pending") is not None:
                    settlement.append(f"待成熟 {ev['pending']} 条")
                if ev.get("unavailable") is not None:
                    settlement.append(f"不可用 {ev['unavailable']} 条")
                md.append("\n" + "，".join(settlement) + "。\n")
            elif ev.get("skipped"):
                md.append(f"\n{ev['skipped']}\n")
            md.append(iter_detail_md(iter_info, params))
            md.append(h2("分市场选股评估"))
            md.append(_screening_md(screen))
            md.append(h2("短线观察名单（市场内按形态分排序）"))
            md.append(
                "A股与场内ETF按单标的历史达标信号逐笔回测，持有期不重叠。场均涵盖全部已平仓交易，"
                "最大回撤按初始净值及历次平仓净值计算，未反映持有期间的波动。"
                "同分或更高为其中达到本次形态分的笔数，零笔表示回测中未观察到同等或更高分的交易。\n"
            )
        else:
            md.append(eval_md(ev))
            md.append("\n**模型自迭代状态**\n\n")
            md.append(iter_detail_md(iter_info, params))
            md.append(h2("因子健康度（共线、历史回测相关性与逐日截面）"))
            md.append(factor_health_md(collinearity, factor_ic))
            md.append(rolling_ic_md(rolling))
            md.append(h2("短线观察名单（按评分排序）"))
        for mkt in ("cn", "etf", "hk", "us", "fund"):
            df = today_picks.get(mkt)
            if df is None:
                continue
            md.append(f"\n### {MARKET_NAMES.get(mkt, mkt)}\n\n")
            md.append(
                picks_table(
                    df,
                    has_bt=True,
                    screened=bool(screen and mkt in screen["markets"]),
                    qfq=mkt == "etf" and _etf_screen_mode(screen) == "primary_fallback",
                )
            )
        from quant_agent.infrastructure.reporting.forecasting import forecast_table_md

        observations = [
            row
            for frame in today_picks.values()
            if frame is not None
            for row in frame.to_dict("records")
        ]
        forecast = forecast_table_md(observations)
        if forecast:
            md.append(h2("短期收益与波动研究"))
            md.append(forecast)
        md.append(h2("持仓复核与模拟平仓" if screen else "卖出建议（硬规则平仓 + 模型离场信号）"))
        md.append(
            exit_advice_md(exit_advice_list, book, exit_model, date_str, observational=bool(screen))
        )
        md.append(h2("持仓账本与离场规则体检"))
        md.append(book_overview_md(book, exit_advice_list))
        md.append("\n**离场规则体检（止损 / 止盈 / 持有期）**\n")
        if screen:
            for market, info in screen["markets"].items():
                md.append(f"\n### {MARKET_NAMES[market]}\n")
                scan = info.get("scan")
                if "scan_error" in info:
                    md.append("参数扫描失败，未取得对照结果。\n")
                    continue
                md.append(
                    parameter_scan_md(scan, observational=True)
                    if scan
                    else "未提供分市场参数扫描。\n"
                )
        else:
            md.append(parameter_scan_md(param_scan))
        md.append(h2("离场模型（马尔可夫状态 + 期望值函数）"))
        md.append(exit_model_md(exit_model, observational=bool(screen)))
        md.append(
            h2(
                "短线模型选型（日期分组验证）"
                if screen
                else "短线模型选型（walk-forward 参数选择）"
            )
        )
        if screen:
            for market, info in screen["markets"].items():
                md.append(f"\n### {MARKET_NAMES[market]}\n")
                if info.get("selection_status") == "observation_only":
                    md.append("日常观察池仅作描述性评估，未运行封存测试或选择新参数。\n")
                    continue
                selection = info.get("selection")
                if "selection_error" in info:
                    md.append("参数选型失败，未取得对照结果。\n")
                    continue
                md.append(model_selection_md(selection) if selection else "未提供分市场选型。\n")
        else:
            md.append(model_selection_md(model_selection))
        if iter_info.get("forward") is not None:
            md.extend([h2("短线前瞻验证"), forward_md(iter_info["forward"])])
    if run_long:
        md.append(h2("宏观环境"))
        md.append(macro_env_md((longterm or {}).get("macro")))
        md.append(h2("长期价值推荐（股票 / 基金 / ETF 载体）"))
        md.append(longterm_picks_md(longterm, cfg))
        md.append(h2("长期跟踪与前向验证"))
        md.append(longterm_track_md(longterm))
    md.append(h2("操作说明"))
    if run_short:
        spec = LabelSpec.from_params(params)
        md.append(
            "**短线低吸轨**\n\n"
            "- A股和场内ETF按信号日之后的首个交易日开盘价模拟入场，"
            f"最多持有 {spec.hold_days} 个交易日，按收盘价判断是否离场。\n"
            f"- 当前规则为止损 {_fmt_stop(spec.stop_loss)}、止盈 {_fmt_take(spec.take_profit)}。"
            "历史信号沿用登记时的规则，海外标的和场外基金仅供观察。\n"
        )
    if run_long:
        md.append(
            "\n**长期价值轨**\n\n"
            "- 只给「候选与依据」，不设虚拟持仓——长期仓位属你的资产配置决策。"
            "看**超额价格变化**（减沪深300ETF，非总回报），里程碑 5/20/60/120/250 个交易日\n"
            "- 口径：宏观 → 标的池 → 六维评分（质量/成长/现金流/财务安全/估值/宏观契合）"
            "→ 跟踪；估值分位只用 PB；金融类负债率与现金流两维取中性分\n"
        )
    md.append(
        "\n**通用**\n\n"
        "- 参数调整一律要求**样本外支持**，不支持的写「维持现配置」；"
        "ML 层只做走前验证，默认**不接入**评分。\n"
    )

    if coverage := _coverage_md(health):
        md.extend([h2("数据完整性"), coverage])
    md.extend(["", DISCLAIMER])
    body_full = "\n".join(md)
    md_path = os.path.join(directory, f"report_{date_str}.md")
    html_path = os.path.join(directory, f"report_{date_str}.html")

    if brief:
        # 完整版不丢：同名 + `.full` 后缀，需要查证据/因子检验时有地方翻。
        full_md = os.path.join(directory, f"report_{date_str}.full.md")
        full_html = os.path.join(directory, f"report_{date_str}.full.html")
        os.makedirs(os.path.dirname(full_md) or ".", exist_ok=True)
        with open(full_md, "w", encoding="utf-8") as f:
            f.write(body_full)
        os.makedirs(os.path.dirname(full_html) or ".", exist_ok=True)
        with open(full_html, "w", encoding="utf-8") as f:
            f.write(render_html(f"{title} · 完整版", body_full))
        body = "\n\n".join(
            [f"# {title} · 精简版"]
            + brief_md(
                today_picks,
                ev,
                iter_info,
                exit_advice_list,
                book,
                param_scan,
                longterm,
                run_short,
                run_long,
                full_name=os.path.basename(full_md),
                health=health,
                note=note,
                report_date=date_str,
            )
            + [DISCLAIMER]
        )
        os.makedirs(os.path.dirname(md_path) or ".", exist_ok=True)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(body)
        os.makedirs(os.path.dirname(html_path) or ".", exist_ok=True)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(render_html(f"{title} · 精简版", body, brief=True))
        return md_path, html_path

    os.makedirs(os.path.dirname(md_path) or ".", exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(body_full)
    os.makedirs(os.path.dirname(html_path) or ".", exist_ok=True)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(render_html(title, body_full))
    return md_path, html_path
