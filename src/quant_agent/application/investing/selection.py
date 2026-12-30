"""One admission policy for current screens and frozen-market replays.

@author cylovelife
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from quant_agent.application.research.backtest import backtest_candidates, factor_ic
from quant_agent.domain.market.indicators import factor_collinearity
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.strategies.short_term import prefilter, score_candidates
from quant_agent.domain.trading.labels import LabelSpec

LEGACY_VERSION = "screen-v1"
VERSION = "screen-v2"
MIN_HISTORY = 100
Bars = dict[tuple[str, str], pd.DataFrame | None]


@dataclass
class RatedPool:
    market: str
    board: pd.DataFrame
    filtered: list[str]
    budgeted: list[str]
    rated: pd.DataFrame
    stability: dict | None = None


def rank_pool(
    spot: pd.DataFrame,
    market: str,
    cfg: dict,
    params: dict,
    kline: Callable,
    budget: int,
    progress: Callable | None = None,
) -> RatedPool:
    board = spot.drop_duplicates("code", keep="first").copy()
    board["code"] = board.code.astype(str)
    candidates = prefilter(board, market, cfg)
    rated = score_candidates(candidates, market, params, kline, max_n=budget, progress=progress)
    return RatedPool(
        market, board, candidates.code.tolist(), candidates.head(budget).code.tolist(), rated
    )


def stability_for(pool: RatedPool, contract: dict) -> dict:
    mode = pool.stability or {}
    if mode.get("mode") == "primary_fallback":
        for code in pool.budgeted:
            check = contract.get("series", {}).get(f"{pool.market}:{code}", {})
            if not check.get("new_signal_allowed") or not check.get("data_usable"):
                return {**mode, "mode": "paused", "reason": "incomplete_coverage"}
    return mode


def validation_bars(
    pools: dict[str, RatedPool], bars: Bars, contract: dict
) -> dict[tuple[str, str], pd.DataFrame]:
    """Freeze the denominator before score filtering. Holdings and reference-only rows stay out."""
    output = {}
    for market, pool in pools.items():
        status = stability_for(pool, contract)
        if status.get("mode") == "paused":
            continue
        for code in pool.budgeted:
            if code in status.get("excluded", {}):
                continue
            frame = bars.get((market, code))
            check = contract.get("series", {}).get(f"{market}:{code}", {})
            if frame is not None and check.get("data_usable") and check.get("new_signal_allowed"):
                output[market, code] = frame
    return output


def _correlation(market: str, codes: list[str], bars: Bars) -> float | None:
    if len(codes) < 2:
        return None
    prices = pd.concat([bars[market, c].set_index("date").close.rename(c) for c in codes], axis=1)
    returns = prices.sort_index().pct_change(fill_method=None).dropna().tail(60)
    if len(returns) != 60:
        return None
    pairwise = returns.corr().to_numpy()[np.triu_indices(len(codes), 1)]
    return float(pairwise.mean()) if np.isfinite(pairwise).all() else None


def _decision(check: dict, bars: pd.DataFrame | None, score: float | None, threshold: float) -> str:
    if not check.get("new_signal_allowed") or not check.get("data_usable") or bars is None:
        return "data_blocked"
    if len(bars) < MIN_HISTORY:
        return "short_history"
    if score is None or not isfinite(score):
        return "not_rated"
    return "observation" if score < threshold else "eligible"


def admission(
    pool: RatedPool, bars: Bars, contract: dict, params: dict
) -> tuple[dict[str, str], list[str]]:
    market = pool.market
    rated = pool.rated
    scores = {str(r.code): float(r.score) for r in rated.itertuples()}
    budgeted = set(pool.budgeted)
    pre = set(pool.filtered)
    threshold = float(params["score_threshold"])
    if not isfinite(threshold):
        raise ValueError("score threshold must be finite")
    stability = stability_for(pool, contract)
    if stability.get("mode") == "paused":
        return dict.fromkeys(pool.board.code, "source_paused"), []
    decisions = {}
    for c in pool.board.code:
        if c in stability.get("excluded", {}):
            decisions[c] = stability["excluded"][c]
            continue
        if c not in budgeted:
            decisions[c] = "outside_budget" if c in pre else "prefilter"
            continue
        check = contract.get("series", {}).get(f"{market}:{c}", {})
        decisions[c] = _decision(check, bars.get((market, c)), scores.get(c), threshold)
    eligible = [c for c in scores if decisions.get(c) == "eligible"]
    return decisions, eligible


def select_market(
    pool: RatedPool, bars: Bars, contract: dict, params: dict, *, bt_limit: int, limit: int
) -> tuple[pd.DataFrame, dict]:
    """Apply data and score gates before the backtest and display limits."""
    market, rated = pool.market, pool.rated
    decisions, eligible = admission(pool, bars, contract, params)
    scores = {str(r.code): float(r.score) for r in rated.itertuples()}
    finalists = rated[rated.code.isin(eligible)].head(bt_limit) if eligible else pd.DataFrame()
    tested = backtest_candidates(
        finalists, lambda c, m, mid=None: bars.get((m, c)), params, top_n=bt_limit
    )
    picked = tested.head(limit).copy()
    chosen = picked.code.tolist() if not picked.empty else []
    for c in eligible:
        decisions[c] = "outside_backtest"
    for c in finalists.get("code", []):
        decisions[c] = "backtest_unavailable"
    for c in tested.get("code", []):
        decisions[c] = "selected" if c in chosen else "outside_limit"
    # Store only public market fields required to audit and replay the selection, in board order.
    board = pool.board.reindex(columns=["code", "name", "price", "pct", "amount"])
    trace = board.astype(object).where(pd.notna(board), None).to_dict("records")
    for row in trace:
        c = row["code"]
        row.update(score=scores.get(c), decision=decisions[c])
    return picked, dict(
        **({"stability": stability_for(pool, contract)} if pool.stability else {}),
        observed=len(pool.board),
        prefiltered=len(pool.filtered),
        budgeted=len(pool.budgeted),
        rated=len(scores),
        admitted=len(eligible),
        selected=len(chosen),
        filtered_codes=pool.filtered,
        budget_codes=pool.budgeted,
        selected_codes=chosen,
        trace=trace,
        corr60=_correlation(market, chosen, bars),
        historical_corr=factor_ic(picked),
        collinearity=factor_collinearity(picked) if not picked.empty else None,
    )


def run_screen(
    pools: dict[str, RatedPool],
    bars: Bars,
    contract: dict,
    params: dict,
    cfg: dict,
    observed: str,
    *,
    bt_limit: int,
) -> tuple[dict[str, pd.DataFrame], dict]:
    picks = {}
    asof = contract["asof"]
    result = {
        "version": VERSION if any(p.stability for p in pools.values()) else LEGACY_VERSION,
        "min_history": MIN_HISTORY,
        "asof": asof,
        "observed": observed,
        "intraday": observed != asof,
        "threshold": params["score_threshold"],
        "snapshot_id": contract.get("snapshot_id"),
        "record_id": contract.get("record_id"),
        "params_version": params.get("version"),
        "weights": dict(params["weights"]),
        "indicators": params.get("indicators", {}),
        "label_id": LabelSpec.from_params(params).label_id,
        "bt_limit": bt_limit,
        "limit": cfg["top_picks_per_market"],
        "markets": {},
    }
    for market, pool in pools.items():
        picks[market], info = select_market(
            pool, bars, contract, params, bt_limit=bt_limit, limit=cfg["top_picks_per_market"]
        )
        info["selection_status"] = "observation_only"
        info["filter"] = cfg["filters"].get(market, {})
        result["markets"][market] = info
    result["trace_digest"] = digest(canonical_json(result))
    return picks, result
