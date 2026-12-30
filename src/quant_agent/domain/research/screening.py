"""Market-specific descriptive diagnostics on an already admitted qfq universe.

@author cylovelife
"""

from __future__ import annotations

from math import isfinite

import numpy as np
import pandas as pd

from quant_agent.domain.research.factors import MIN_OBS, build_panel, summarize_panel
from quant_agent.domain.trading.labels import SUPPORTED_MARKETS, LabelSpec

COST_BP = 5
_SCORE_CUTS = (70.0, 75.0)


def _common_entries(frame: pd.DataFrame, scores: pd.DataFrame, spec: LabelSpec) -> pd.DataFrame:
    """Pair each eligible signal with both exit prices on the same full horizon.

    The extra open is required even when the rule exited earlier. This keeps the
    sample end independent of the subsequent return. An exit triggered on day H
    also moves to the following open, but scheduled expiry stays at the close.
    """
    horizon = spec.hold_days
    dates = pd.Index(pd.to_datetime(frame.date).dt.strftime("%Y-%m-%d"))
    indices = dates.get_indexer(scores.date)
    usable = (indices >= 0) & (indices + horizon + 1 < len(frame))
    opening = frame.open.to_numpy(dtype=float)
    closing = frame.close.to_numpy(dtype=float)
    # Daily admission tests the most recent volume. Exclude unknown trading
    # status uniformly from the signal date to the last possible exit open.
    volume = frame.volume.to_numpy(dtype=float)
    complete = np.isfinite(volume) & (volume > 0)
    complete &= np.isfinite(opening) & (opening > 0) & np.isfinite(closing) & (closing > 0)
    windows = indices[usable, None] + np.arange(horizon + 2)
    usable[usable] = complete[windows].all(axis=1)
    signals = scores.loc[usable, ["date", "score"]].copy()
    start = indices[usable] + 1
    entry = opening[start]
    offsets = start[:, None] + np.arange(horizon)
    path = closing[offsets] / entry[:, None] - 1.0
    triggered = np.zeros_like(path, dtype=bool)
    if spec.stop_loss is not None:
        triggered |= path <= spec.stop_loss
    if spec.take_profit is not None:
        triggered |= path >= spec.take_profit
    has_trigger = triggered.any(axis=1)
    exit_offset = np.where(has_trigger, triggered.argmax(axis=1), horizon - 1)
    original = path[np.arange(len(start)), exit_offset]
    following = opening[start + exit_offset + 1] / entry - 1.0
    signals["ret"] = original
    signals["next_ret"] = np.where(has_trigger, following, original)
    signals["day1"] = exit_offset == 0
    return signals


def _returns(signals: pd.DataFrame) -> dict:
    return {
        "n": len(signals),
        "days": int(signals.date.nunique()) if len(signals) else 0,
        "avg": float(signals.ret.mean()) if len(signals) else None,
        "next_avg": float(signals.next_ret.mean()) if len(signals) else None,
        "win": float((signals.ret > 0).mean()) if len(signals) else None,
    }


def _compare_ranks(signals: pd.DataFrame) -> dict:
    """Each comparable date gets equal weight. Split two places across ties."""
    result = dict(
        paired_days=0, top2_avg=None, pool_avg=None, top2_delta=None, top2_next_delta=None
    )
    if signals.empty:
        return result
    sample = signals[signals.groupby("date").score.transform("size") >= MIN_OBS]
    if sample.empty:
        return result
    rank = sample.groupby("date").score.rank(ascending=False, method="min")
    tied = sample.groupby(["date", "score"]).score.transform("size")
    allocation = ((3 - rank) / tied).clip(lower=0, upper=1)
    returns = sample[["ret", "next_ret"]]
    pool = returns.groupby(sample.date).mean()
    top = returns.mul(allocation, axis=0).groupby(sample.date).sum() / 2.0
    return {
        "paired_days": len(pool),
        "top2_avg": float(top.ret.mean()),
        "pool_avg": float(pool.ret.mean()),
        "top2_delta": float((top.ret - pool.ret).mean()),
        "top2_next_delta": float((top.next_ret - pool.next_ret).mean()),
    }


def _market(
    bars: dict[tuple[str, str], pd.DataFrame],
    params: dict,
    spec: LabelSpec,
    threshold: float,
) -> dict:
    panel = build_panel(bars, params, spec.hold_days)
    eligible = []
    if not panel.empty:
        for key, rows in panel[panel.score >= threshold].groupby(["market", "code"]):
            eligible.append(_common_entries(bars[key], rows, spec))
    signals = (
        pd.concat(eligible, ignore_index=True) if eligible else pd.DataFrame(columns=["score"])
    )
    summary = _returns(signals)
    cuts = [threshold, *(c for c in _SCORE_CUTS if c > threshold)]
    buckets = []
    for lower, upper in zip(cuts, cuts[1:] + [None]):
        selected = signals.score >= lower
        if upper is not None:
            selected &= signals.score < upper
        buckets.append({"lower": lower, "upper": upper, **_returns(signals[selected])})
    return {
        "rolling": summarize_panel(panel, spec.hold_days),
        "symbols": int(panel.code.nunique()) if not panel.empty else 0,
        "horizon": spec.hold_days,
        "threshold": threshold,
        "label_id": spec.label_id,
        "date_range": [signals.date.min(), signals.date.max()] if len(signals) else None,
        **summary,
        "day1": int(signals.day1.sum()) if len(signals) else 0,
        "cost_bp": COST_BP,
        "close_cost_avg": summary["avg"] - COST_BP / 10_000 if len(signals) else None,
        "cost_avg": summary["next_avg"] - COST_BP / 10_000 if len(signals) else None,
        "buckets": buckets,
        **_compare_ranks(signals),
    }


def evaluate_panel(bars: dict[tuple[str, str], pd.DataFrame], params: dict) -> dict[str, dict]:
    """Describe overlapping events using only the caller's eligible CN/ETF series.

    Return values are fractions. A zero count is observable, a missing estimate
    is None. The IC includes every fixed-horizon score. Exit and rank diagnostics
    require both the score threshold and an additional open for comparability.
    """
    if not bars:
        return {}
    threshold = float(params["score_threshold"])
    if not isfinite(threshold):
        raise ValueError("score threshold must be finite")
    spec = LabelSpec.from_params(params)
    grouped = {}
    for (market, code), frame in bars.items():
        if market not in SUPPORTED_MARKETS:
            raise ValueError("screening requires cn or etf")
        if frame is not None:
            provenance = frame.attrs.get("data_provenance", {})
            if (
                frame.attrs.get("adjust", "qfq") != "qfq"
                or provenance.get("adjust", "qfq") != "qfq"
            ):
                raise ValueError("screening requires qfq")
        grouped.setdefault(market, {})[(market, code)] = frame
    return {m: _market(grouped[m], params, spec, threshold) for m in sorted(grouped)}
