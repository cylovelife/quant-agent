"""Select a bounded watch universe without silently changing ETF vendors at the close.

@author cylovelife
"""

from collections.abc import Callable
from decimal import Decimal
from math import isfinite

import pandas as pd

from quant_agent.application.investing.selection import RatedPool
from quant_agent.domain.strategies.short_term import prefilter, score_candidates


def _daily_row(bars: pd.DataFrame | None, day: str) -> dict | None:
    """Only the close and change are qfq references. Never reconstruct turnover."""
    if bars is None or len(bars) < 2 or not {"date", "close"}.issubset(bars):
        return None
    meta = bars.attrs.get("data_provenance", {})
    adjustments = {o["adjust"] for o in (bars.attrs, meta) if "adjust" in o}
    if adjustments != {"qfq"} or str(bars.date.iloc[-1])[:10] != day:
        return None
    try:
        prior, price = map(float, bars.close.iloc[-2:])
        amount = bars.iloc[-1].get("amount")
        turnover = float(amount) if pd.notna(amount) else 0.0
    except (ValueError, TypeError):
        return None
    if not all(isfinite(x) and x > 0 for x in (price, prior)):
        return None
    return dict(
        price=price,
        pct=float(100 * (Decimal(str(price)) / Decimal(str(prior)) - 1)),
        amount=turnover if isfinite(turnover) and turnover > 0 else float("nan"),
    )


def _stable_order(rated: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """Same-score names retain acquisition priority, even if a diagnostic row is added."""
    if rated.empty:
        return rated
    order = {code: i for i, code in enumerate(codes)}
    return (
        rated.assign(_order=rated.code.map(order))
        .sort_values(["score", "_order"], ascending=[False, True])
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def _fallback(
    spot: pd.DataFrame,
    meta: dict,
    anchor: dict | None,
    cfg: dict,
    params: dict,
    kline: Callable,
    day: str,
    progress: Callable | None,
) -> RatedPool:
    # The verified first full screen already passed the same-day amount filter.
    # Its rank and closing quotes are never inferred from the replacement list.
    if not anchor or anchor["source"] != "eastmoney_clist":
        meta.update(mode="paused", reason="no_primary_anchor")
        return RatedPool("etf", spot, [], [], pd.DataFrame(), meta)
    meta.update(mode="primary_fallback")
    members = anchor["members"]
    limits = cfg["filters"]["etf"]
    lo, hi = limits.get("pct_range", [-100, 100])
    frames, rows = {}, []
    for i, item in enumerate(members, 1):
        code = item["code"]
        frame = kline(code, "etf", None)
        frames[code] = frame
        quote = _daily_row(frame, day)
        if progress:
            progress(i, len(members))
        if not quote:
            meta.update(mode="paused", reason="missing_close")
            quote = dict(price=float("nan"), pct=float("nan"), amount=float("nan"))
        elif quote["pct"] < lo:
            meta["excluded"][code] = "below_floor"
        elif (
            quote["pct"] > hi
            or quote["price"] < limits.get("min_price", 2.0)
            or quote["amount"] < limits.get("min_amount", 1e8)
        ):
            meta["excluded"][code] = "prefilter"
        rows.append({"code": code, "name": item["name"], **quote})
    board = pd.DataFrame(rows)
    rated = pd.DataFrame()
    if meta["mode"] != "paused":
        rated = score_candidates(
            board, "etf", params, lambda c, m, mid: frames[c], max_n=len(board)
        )
    return RatedPool(
        "etf", board, list(frames), list(frames), _stable_order(rated, list(frames)), meta
    )


def build_pool(
    spot: pd.DataFrame,
    market: str,
    cfg: dict,
    params: dict,
    kline: Callable,
    budget: int,
    *,
    asof: str,
    source: str | None,
    anchor: dict | None,
    progress: Callable | None = None,
) -> RatedPool:
    """Start from the ordinary budget. Recheck at most one earlier budget, never its scores."""
    board = (
        spot.drop_duplicates("code", keep="first").copy()
        if not spot.empty
        else pd.DataFrame(columns=["code", "name", "price", "pct", "amount"])
    )
    board["code"] = board.code.astype(str)
    if anchor and len(anchor["members"]) != budget:
        raise ValueError("anchor budget mismatch")
    meta = dict(mode="regular", base_budget=budget, source=source, extra_codes=[], excluded={})
    if anchor:
        meta["anchor"] = {
            k: anchor[k] for k in ("source", "observed_at", "record_id", "trace_digest")
        }
    if market == "etf" and (source != "eastmoney_clist" or board.empty):
        return _fallback(board, meta, anchor, cfg, params, kline, asof, progress)
    if anchor and source != anchor["source"]:
        raise ValueError("anchor board source mismatch")
    candidates = prefilter(board, market, cfg)
    active = candidates.head(budget)
    filtered = candidates.code.tolist()
    if anchor:
        # Lift only the ranking cap for members already checked today. A breach
        # of the loss floor gets a score for diagnostics but can never qualify.
        limits = cfg["filters"][market]
        lo, hi = limits.get("pct_range", [-100, 100])
        prior = {r["code"] for r in anchor["members"]} - set(active.code)
        relaxed = {**limits, "pct_range": [float("-inf"), hi], "top_by_amount": budget}
        subset = board[board.code.isin(prior) & board.pct.map(isfinite)]
        extra = prefilter(subset, market, {"filters": {market: relaxed}})
        # Spend the remaining time on eligible names before diagnostic rows.
        extra = pd.concat([extra.loc[extra.pct >= lo], extra.loc[extra.pct < lo]])
        meta.update(mode="extended", extra_codes=extra.code.tolist())
        meta["excluded"] = {c: "below_floor" for c in extra.loc[extra.pct < lo, "code"]}
        filtered = list(dict.fromkeys(filtered + extra.code.tolist()))
        if not extra.empty:
            active = pd.concat([active, extra], ignore_index=True)
    rated = score_candidates(active, market, params, kline, max_n=len(active), progress=progress)
    codes = active.code.tolist()
    return RatedPool(market, board, filtered, codes, _stable_order(rated, codes), meta)


def board_observation(
    pool: RatedPool, observed_at: str, original: pd.DataFrame, *, quick: bool
) -> dict:
    """Bind the actual selection universe and original acquisition separately."""
    plan = pool.stability
    recovered = (
        plan.get("anchor")
        and pool.market == "etf"
        and plan["mode"] in {"primary_fallback", "paused"}
    )
    info = dict(
        source="intraday_primary_qfq" if recovered else plan["source"],
        observed_at=observed_at,
        upstream_fetched_at=None,
        published_at=None,
        cache_possible=True,
        quick=quick,
        screen_plan=plan,
    )
    if recovered:
        info["fallback_board_codes"] = (
            original.code.astype(str).tolist() if not original.empty else []
        )
    return info


def fallback_summary(pool: RatedPool) -> dict:
    if pool.stability["mode"] == "paused":
        return dict(count=len(pool.board), up_ratio=None, median_pct=None, total_amount=None)
    return dict(
        count=len(pool.board),
        up_ratio=float((pool.board.pct > 0).mean()),
        median_pct=float(pool.board.pct.median()),
        total_amount=None,
    )
