"""Track the original qfq price path while resolving a registered forward label.

@author cylovelife
"""

from copy import deepcopy
from datetime import date

import numpy as np
import pandas as pd

from quant_agent.domain.market.quality import assess_bars, completed_bars
from quant_agent.domain.trading.labels import LABEL_VERSION, LabelSpec, resolve_trade

_OHLC = ["open", "high", "low", "close"]
Prices = dict[str, list[float]]


def _qfq(frame: pd.DataFrame) -> bool:
    provenance = frame.attrs.get("data_provenance", {})
    sources = [meta["adjust"] for meta in (frame.attrs, provenance) if "adjust" in meta]
    return bool(sources) and all(value == "qfq" for value in sources)


def _prices(frame: pd.DataFrame) -> Prices:
    dates = pd.to_datetime(frame.date).dt.strftime("%Y-%m-%d")
    return dict(zip(dates, frame[_OHLC].to_numpy(dtype=float).tolist(), strict=True))


def freeze_prices(frame: pd.DataFrame) -> Prices:
    """Copy completed bars in chronological order, with each day stored as O/H/L/C."""
    if not _qfq(frame):
        raise ValueError("forward validation requires qfq prices")
    if frame.empty or "date" not in frame:
        raise ValueError("missing daily prices")
    asof = str(frame.date.iloc[-1])[:10]
    if assess_bars(frame, asof)["issues"]:
        raise ValueError("invalid daily prices")
    return _prices(frame)


def _changed(original: Prices, current: Prices) -> bool:
    # A rolling source can drop pre-signal history. Audit the entire intersection
    # without treating changed acquisition timestamps or rounded volume as price edits.
    common = original.keys() & current.keys()
    return not np.allclose(
        [original[day] for day in common],
        [current[day] for day in common],
        rtol=1e-10,
        atol=1e-10,
    )


def resolve_forward(
    frame: pd.DataFrame | None,
    signal_date: str,
    spec: LabelSpec,
    asof: str,
    calendar: list[str],
    frozen_prices: Prices,
    previous: dict | None = None,
) -> dict:
    """Resolve a real observation without changing previously observed qfq prices.

    Callers first verify provenance and reference quality. The calendar covers
    observed reference sessions only. Missing sessions may recover on a later run.
    """
    if not frozen_prices or max(frozen_prices) != signal_date:
        raise ValueError("frozen history must end on the signal date")
    if date.fromisoformat(asof).isoformat() != asof or asof < signal_date:
        raise ValueError("invalid forward label cutoff")
    prior = previous or {}
    if prior:
        if prior["signal_date"] != signal_date or prior["label_id"] != spec.label_id:
            raise ValueError("forward label identity changed")
        if max(prior["seen_prices"]) > asof:
            raise ValueError("prior observation is later than the forward label cutoff")
        if prior["status"] in ("mature", "revised"):
            return deepcopy(prior)
    seen = deepcopy(prior.get("seen_prices", {signal_date: frozen_prices[signal_date]}))
    blocked = {
        "signal_date": signal_date,
        "label_version": LABEL_VERSION,
        "label_id": spec.label_id,
        "label_end_date": None,
        "ret": None,
        "seen_prices": seen,
        "status": "unavailable",
    }
    if frame is None or frame.empty or "date" not in frame or not _qfq(frame):
        return dict(blocked, reason="missing_qfq")
    sessions = [day for day in calendar if signal_date <= day <= asof]
    if (
        not sessions
        or sessions[0] != signal_date
        or sessions[-1] != asof
        or sessions != sorted(set(sessions))
    ):
        return dict(blocked, reason="invalid_reference_calendar")
    current = completed_bars(frame, asof)
    if assess_bars(current, asof, sessions=sessions)["issues"]:
        return dict(blocked, reason="invalid_or_missing_bars")
    prices = _prices(current)
    if not seen.keys() <= prices.keys() or signal_date not in prices:
        return dict(blocked, reason="missing_observed_history")
    # After the signal even a tiny change can move a recorded fill or close
    # across a stop/take boundary. Keep those prices exact as in settle_book.
    path_changed = any(prices[day] != row for day, row in seen.items() if day > signal_date)
    if _changed(frozen_prices, prices) or path_changed:
        return dict(blocked, status="revised", reason="revised_qfq_prices")
    label = resolve_trade(current, signal_date, spec, asof=asof, calendar=sessions)
    if label["status"] == "unavailable":
        return dict(blocked, reason="incomplete_trade_path")
    end = label["last_date"] or signal_date
    observed = {day: row for day, row in prices.items() if signal_date <= day <= end}
    if list(observed)[: len(seen)] != sorted(seen):
        return dict(blocked, reason="changed_session_prefix")
    observed.update(seen)
    return {**label, "seen_prices": observed}
