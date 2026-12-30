"""Offline comparison of a short report and its frozen settlement evidence.

@author cylovelife
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd

from quant_agent.application.investing.cohorts import evaluate_cohorts
from quant_agent.application.investing.history_replay import legacy_candidates, replay_history
from quant_agent.application.investing.replay import load_inputs, read_trace
from quant_agent.application.investing.selection import run_screen, validation_bars
from quant_agent.application.investing.stable_pool import fallback_summary
from quant_agent.application.investing.workflow import market_summary
from quant_agent.application.research.forecasting import attach_forecasts
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.research.exit_model import parameter_scan
from quant_agent.domain.research.screening import evaluate_panel
from quant_agent.infrastructure.persistence.snapshots import atomic_json
from quant_agent.infrastructure.reporting.comparison import comparison_md
from quant_agent.infrastructure.reporting.investment import generate_report
from quant_agent.infrastructure.reporting.report_html import render_html


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _report_rows(frame: pd.DataFrame) -> list[dict]:
    if frame.empty:
        return []
    rows = frame[
        [
            "code",
            "name",
            "score",
            "bt_signals",
            "bt_at_score",
            "bt_avg_ret",
            "bt_win_rate",
            "bt_max_dd",
        ]
    ]
    return rows.astype(object).where(rows.notna(), None).to_dict("records")


def compare(source: Path, settled: Path, observed: str, output: Path) -> Path:
    """Read an inactive preview tree. Never invoke live collection, settlement or learning."""
    if output.exists():
        raise FileExistsError("输出目录已存在，请指定新目录")
    if any(output.resolve().is_relative_to(root.resolve()) for root in (source, settled)):
        raise ValueError("报告应与输入存档分开")
    if date.fromisoformat(observed).isoformat() != observed:
        raise ValueError("观察日期必须为 YYYY-MM-DD")
    cfg = _read(source / "config.json")
    params = _read(source / "params" / "params.json")
    contract = _read(source / "state" / "data_contract" / "latest.json")
    asof = contract["asof"]
    stamps = contract.get("universe_observation", {}).get("markets", {})
    if asof > observed or any(
        (obs.get("observed_at") or "")[:10] != observed
        for m, obs in stamps.items()
        if m in ("cn", "etf")
    ):
        raise ValueError("观察日与归档不符")
    if not (settled / "outcomes_v2.csv").is_file():
        raise ValueError("缺少历史结算文件")
    pools, bars = load_inputs(source, contract, observed, cfg, params)
    if not pools:
        raise ValueError("归档中没有 A 股或 ETF 榜单")
    trace = read_trace(source, contract, observed, cfg, params)
    limits = {**cfg, "backtest_top_n": trace["bt_limit"]} if trace else cfg
    baseline = {m: legacy_candidates(pool, bars, contract, limits) for m, pool in pools.items()}
    picks, screen = run_screen(
        pools, bars, contract, params, cfg, observed, bt_limit=limits["backtest_top_n"]
    )
    if trace and any(
        screen["markets"][m]["selected_codes"] != t["selected_codes"]
        for m, t in trace["markets"].items()
    ):
        raise ValueError("screening replay changed frozen list")
    sample = validation_bars(pools, bars, contract)
    screen["panel"] = evaluate_panel(sample, params)
    screen["cohorts"] = evaluate_cohorts(settled, params, asof)
    history = replay_history(source, settled, cfg, params, asof)
    current = {}
    for market, frame in picks.items():
        subset = {k: t for k, t in sample.items() if k[0] == market}
        if subset and (cfg.get("exit_model") or {}).get("enabled", True):
            screen["markets"][market]["scan"] = parameter_scan(subset, params)
        current[market] = _report_rows(frame)
        if not frame.empty:
            forecasts = attach_forecasts(frame.to_dict("records"), bars, asof=asof)
            frame["forecast"] = [r.get("forecast") for r in forecasts]
    result = dict(
        screening=screen,
        legacy=baseline,
        current=current,
        history=history,
        params_digest=digest(canonical_json(params)),
        config_digest=digest(canonical_json(cfg)),
        weights_frozen=True,
        settlement_enabled=False,
    )
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "comparison.json", result)
    portfolio = source / "state" / "positions.json"
    generate_report(
        picks,
        {
            m: fallback_summary(p)
            if (p.stability or {}).get("mode") in ("paused", "primary_fallback")
            else market_summary(p.board, m)
            for m, p in pools.items()
        },
        {},
        {
            "updated": False,
            "weights_frozen": True,
            "reason": "归档复跑，沿用原结算记录，未调权",
            "screening": screen,
        },
        params,
        cfg=cfg,
        book=_read(portfolio) if portfolio.exists() else None,
        data_health={"_data_contract": contract},
        mode="short",
        brief=True,
        output_dir=str(output),
        report_date=observed,
    )

    md = comparison_md(result)
    (output / "comparison.md").write_text(md, encoding="utf-8")
    (output / "comparison.html").write_text(render_html("选股评估对比", md), encoding="utf-8")
    return output / "comparison.html"
