"""Show changes in eligibility separately from historical evidence and sensitivity.

@author cylovelife
"""

_NAMES = {"cn": "A 股", "etf": "场内 ETF"}


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:+.3%}"


def _points(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:+.3f}"


def comparison_md(result: dict) -> str:
    screen = result["screening"]
    markets = screen["markets"]
    lines = [
        f"# 选股评估对比 · {screen['observed']} · 日线截至 {screen['asof']}",
        "本次只调整准入顺序、评价方法与展示。两套规则使用同一份榜单、前复权日线、六因子权重和交易标签。",
        "归档复跑只生成观察报告，不产生新信号，不修改历史推荐或账户。",
        "## 一、当前名单变化",
        f"原流程在 {screen['threshold'] / 2:g} 分进入观察范围，先截名额再剔除数据不合格者。新流程先检查数据、日线长度和 {screen['threshold']:g} 分门槛，再截名额。",
        "",
        "| 市场 | 榜单 | 粗筛 | 预算内 | 评分观察 | 达标 | 原名单 | 新名单 | 新增 | 移出 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    if any(s.get("stability") for s in markets.values()):
        lines[1] = (
            "按归档时的候选范围比较准入和名额规则，旧规则不含额外复核或越界标的。ETF 使用盘中保留名单时，两列均以该名单为基础，不能据此还原未取日线的备用榜。"
        )
    for m, s in markets.items():
        old = dict(result["legacy"][m])
        new = {r["code"]: r["score"] for r in result["current"][m]}
        added = "、".join(c for c in new if c not in old) or "无"
        removed = "、".join(c for c in old if c not in new) or "无"
        lines.append(
            f"| {_NAMES[m]} | {s['observed']} | {s['prefiltered']} | {s['budgeted']} | {s['rated']} | {s['admitted']} | {len(old)} | {len(new)} | {added} | {removed} |"
        )
    lines.append("")
    for m in markets:
        rows = result["current"][m]
        if rows:
            sparse = sum(r["bt_at_score"] <= 1 for r in rows)
            negative = sum((r["bt_avg_ret"] or 0) < 0 for r in rows)
            lines.append(
                f"- {_NAMES[m]} 的 {len(rows)} 只中，有 {negative} 只历史达标交易场均为负，{sparse} 只的同分或更高分交易不足两笔。"
            )
    lines.extend(
        [
            "",
            "精简版先排除已持仓等不适用的标的，再按市场取前两只。名单分数只描述技术形态。",
            "## 二、已登记信号的同日对比",
            "先复核旧名单的代码、顺序和分数，再按新规则重建。同日取入选标的平均收益，之后各日等权。补位标的缺少已登记收益时整日排除。收益覆盖一次完整持有期，未扣费，各日等权的含义是按信号日分组，不折算为单日涨幅。差额按百分点计。",
            "",
            "| 市场 | 原榜复现 | 总笔数（原 → 新） | 可比日 | 配对笔数（原 → 新） | 旧规则收益 | 新规则收益 | 差额 | 改善 / 下降 / 不变 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for m in markets:
        h = result["history"][m]
        paired = [d for d in h["details"] if d["status"] == "paired"]
        before = sum(len(d["before"]) for d in paired)
        after = sum(len(d["after"]) for d in paired)
        lines.append(
            f"| {_NAMES[m]} | {h['verified_days']}/{h['days']} | {h['before_n']} → {h['after_n']} | {h['paired_days']} | {before} → {after} | {_pct(h['before_avg'])} | {_pct(h['after_avg'])} | {_points(h['delta'])} | {h['better_days']} / {h['worse_days']} / {h['tied_days']} |"
        )
    lines.append("")
    for m in markets:
        h = result["history"][m]
        if h["unknown"]:
            lines.append(f"- {_NAMES[m]} 缺少补位收益 {'、'.join(h['unknown'])}。")
        if h["paired_days"] > 1:
            best = max(
                (d for d in h["details"] if d["status"] == "paired"), key=lambda d: d["delta"]
            )
            lines.append(
                f"- {_NAMES[m]} 逐日剔除后差额范围为 {_points(h['leave_one_out_min'])} 至 {_points(h['leave_one_out_max'])} 个百分点。剔除贡献最大的 {best['date']} 后剩余 {_points(h['leave_one_out_min'])} 个百分点。"
            )
    lines.extend(
        [
            "",
            "旧榜单缓存可能在日内刷新。原名单复现只核对已入选记录，历史时点的完整成员和交易状态仍待验证。完整报告另列原名单内达标子集的逐笔均值，未计补位，两种统计分母不同。",
            "## 三、当前候选池的历史回看",
            "每个市场仅使用预算内并通过数据准入的日线，按历史日期重新打分。事件可以重叠。Rank IC 比较当日形态分与次日开盘至固定到期收盘的收益，未套用止损止盈。",
            "",
            "| 市场 | 标的数 | 达标事件 | Rank IC | 触发日收盘 | 触发后次开 | 次开再扣 5 bp | 可比日 | 前二减达标池（百分点） |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for m, p in screen["panel"].items():
        rank = (
            ((p.get("rolling") or {}).get("factors", {}).get("score") or {}).get("rank_ic") or {}
        ).get("mean")
        lines.append(
            f"| {_NAMES[m]} | {p['symbols']} | {p['n']} | {rank if rank is not None else '—'} | {_pct(p['avg'])} | {_pct(p['next_avg'])} | {_pct(p['cost_avg'])} | {p['paired_days']} | {_points(p['top2_delta'])} |"
        )
    lines.extend(
        [
            "",
            "两种退出口径使用同一批完整窗口。仅将触发止盈止损后的退出延至下一交易日开盘，正常到期仍用收盘。5 bp 是每笔假设总成本。前二差额按触发日收盘口径逐日配对，遇到同分按比例分摊。",
            "这些统计会受事后选池、重叠持有期与共同市场波动影响。不能用事件笔数替代独立交易日，也不能把差额当作账户收益或样本外增益。",
            "",
            f"[查看完整版报告](report_{screen['observed']}.full.md)",
        ]
    )
    return "\n".join(lines) + "\n"
