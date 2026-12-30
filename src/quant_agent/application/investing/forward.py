"""Prospective evidence for the manual screen. No historical seeding or parameter writes.

@author cylovelife
"""

import logging
from collections.abc import Callable, Iterable
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from quant_agent.application.investing.selection import Bars
from quant_agent.domain.market.quality import build_data_contract, completed_bars
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.research.forward_labels import freeze_prices, resolve_forward
from quant_agent.domain.research.forward_metrics import summarize_forward
from quant_agent.domain.trading.labels import LABEL_VERSION, SUPPORTED_MARKETS, LabelSpec
from quant_agent.infrastructure.persistence.forward import (
    ForwardJournal,
    read_journal,
    register_once,
    registered_dates,
)
from quant_agent.infrastructure.persistence.snapshots import read_snapshot
from quant_agent.runtime.code_identity import code_fingerprints

_LOG = logging.getLogger(__name__)
_REF = ("etf", "510300", "qfq")
_GROUPS = {
    "selected": "selected",
    "observation": "watch",
    "outside_limit": "reserve",
    "outside_backtest": "reserve",
    "backtest_unavailable": "reserve",
}
_FINAL = {"mature", "revised"}
_RECORD_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError)
Fetch = Callable[[str, str], pd.DataFrame | None]


def _base(markets: Iterable[str], asof: str, observed: str | None, action: str) -> dict:
    if date.fromisoformat(asof).isoformat() != asof:
        raise ValueError("invalid forward cutoff")
    return dict(
        asof=asof,
        observed=observed,
        markets={
            m: dict(action=action, groups=[], errors=0, new_mature=0, excluded=0, skipped_eval=True)
            for m in sorted(SUPPORTED_MARKETS.intersection(markets))
        },
    )


def _reference_ok(contract: dict, day: str) -> bool:
    calendar = contract.get("calendar", {})
    return bool(
        contract.get("asof") == day == contract.get("freshness_asof")
        and calendar.get("usable_at_cutoff")
        and calendar.get("reference") == list(_REF)
        and calendar.get("sessions")
        and calendar["sessions"][-1] == day
        and contract.get("series", {}).get("etf:510300", {}).get("data_usable")
    )


_SHANGHAI = ZoneInfo("Asia/Shanghai")


def _now() -> datetime:
    return datetime.now(_SHANGHAI)


def _in_session(observed: dict, captured: str, day: str, now: datetime) -> bool:
    start = datetime.fromisoformat(day + "T16:00:00").replace(tzinfo=_SHANGHAI)
    board = datetime.fromisoformat(observed["observed_at"])
    frozen = datetime.fromisoformat(captured)
    return bool(
        board.tzinfo
        and frozen.tzinfo
        and start <= board <= frozen <= now
        and now.astimezone(_SHANGHAI).date().isoformat() == day
    )


def _registration(
    market: str, screen: dict, contract: dict, params: dict, cfg: dict
) -> dict | None:
    info = screen["markets"][market]
    spec = LabelSpec.from_params(params)
    if (
        screen["record_id"] != contract["record_id"]
        or screen["snapshot_id"] != contract["snapshot_id"]
        or screen["label_id"] != spec.label_id
        or screen["weights"] != params["weights"]
        or screen["threshold"] != params["score_threshold"]
        or screen["indicators"] != params.get("indicators", {})
        or screen["trace_digest"]
        != digest(canonical_json({k: v for k, v in screen.items() if k != "trace_digest"}))
        or contract["record_id"]
        != digest(canonical_json({k: v for k, v in contract.items() if k != "record_id"}))
    ):
        raise ValueError("screen does not match frozen inputs")
    policy = {
        k: screen[k]
        for k in (
            "version",
            "threshold",
            "min_history",
            "weights",
            "indicators",
            "bt_limit",
            "limit",
            "label_id",
        )
    }
    policy.update(
        protocol=1,
        label_version=LABEL_VERSION,
        label_spec=spec.to_dict(),
        market=market,
        filters=info["filter"],
        budget=cfg["kline_budget"].get(market, 20),
    )
    observation = contract["universe_observation"]["markets"][market]
    source = observation.get("source")
    policy["board_source"] = source
    stability = info.get("stability")
    if stability:
        if stability["mode"] == "paused":
            return None
        policy["pool_mode"] = stability["mode"]
        policy["anchor_source"] = stability.get("anchor", {}).get("source")
    if source == "tencent_quote_list":
        policy["static_pool"] = digest(canonical_json(contract["universe"][market]))
    fingerprints = code_fingerprints()
    # Split series if selection or label implementations drift. Reporting changes
    # alone must not start a new series. Keep the full build identity for audit.
    methods = (
        "domain/market/indicators.py",
        "domain/strategies/short_term.py",
        "domain/trading/labels.py",
        "domain/research/forward_labels.py",
        "application/investing/selection.py",
        "application/investing/stable_pool.py",
        "application/investing/screen_anchor.py",
        "application/research/backtest.py",
    )
    policy["methods"] = digest(
        canonical_json({k: fingerprints["src/quant_agent/" + k] for k in methods})
    )
    members = set(info["budget_codes"])
    rows = []
    for item in info["trace"]:
        code = item["code"]
        group = _GROUPS.get(item["decision"])
        if group is None:
            continue
        meta = contract["series"][f"{market}:{code}"]
        if code not in members or not meta["data_usable"] or not meta["new_signal_allowed"]:
            raise ValueError("invalid forward member")
        rows.append(
            dict(
                code=code,
                name=item["name"],
                group=group,
                score=item["score"],
                decision=item["decision"],
            )
        )
    if not rows:
        return None
    if set(info["selected_codes"]) != {r["code"] for r in rows if r["group"] == "selected"}:
        raise ValueError("selected list mismatch")
    entry = dict(
        signal_date=contract["asof"],
        market=market,
        policy=policy,
        policy_id=digest(canonical_json(policy)),
        threshold=policy["threshold"],
        rows=rows,
        captured_at=contract["captured_at"],
        snapshot_id=contract["snapshot_id"],
        record_id=contract["record_id"],
        trace_digest=screen["trace_digest"],
        code_id=digest(canonical_json(fingerprints)),
        board=observation,
        excluded=len(members) - len(rows),
    )
    # Use the exact same invariants as subsequent readers before publishing.
    summarize_forward([_metrics_record(entry, {})])
    return entry


def register_screens(
    state: Path,
    markets: Iterable[str],
    screen: dict,
    contract: dict,
    params: dict,
    cfg: dict,
    *,
    observed: str,
    after_close: bool,
    quick: bool,
) -> dict:
    """Save only the first usable, full-budget observation per market on its actual day."""
    day = contract["asof"]
    result = _base(markets, day, observed, "no_data")
    for market, status in result["markets"].items():
        now = _now()
        if (
            quick
            or not after_close
            or observed != day
            or now.hour < 16
            or now.date().isoformat() != day
        ):
            status["action"] = "quick" if quick else "observation_only"
            continue
        if not _reference_ok(contract, day):
            continue
        status["skipped_eval"] = False
        try:
            if day in registered_dates(state, market, day):
                status["action"] = "reused"
                continue
            if (
                market not in screen.get("markets", {})
                or screen["intraday"]
                or screen["asof"] != day
                or screen["observed"] != observed
            ):
                continue
            entry = _registration(market, screen, contract, params, cfg)
            if entry:
                stamp = _now()
                if not _in_session(entry["board"], entry["captured_at"], day, stamp):
                    status["action"] = "observation_only"
                    continue
                entry["registered_at"] = stamp.isoformat()
                created = register_once(state, entry)
                status["action"] = "registered" if created else "reused"
                status["excluded"] = entry["excluded"]
        except _RECORD_ERRORS as exc:
            _LOG.warning("前瞻登记失败 %s %s (%s)", market, day, type(exc).__name__)
            status["action"] = "error"
            status["errors"] += 1
    return result


def _metrics_record(entry: dict, labels: dict) -> dict:
    return dict(
        signal_date=entry["signal_date"],
        policy_id=entry["policy_id"],
        threshold=entry["threshold"],
        rows=[
            {
                **row,
                "status": labels.get(row["code"], {}).get("status", "pending"),
                "ret": labels.get(row["code"], {}).get("ret"),
            }
            for row in entry["rows"]
        ],
    )


def _pending(journal: ForwardJournal) -> list[str]:
    return [
        r["code"]
        for r in journal.registration["rows"]
        if journal.labels.get(r["code"], {}).get("status") not in _FINAL
    ]


def _available(
    market: str, codes: Iterable[str], day: str, cache: Bars, fetch: Fetch
) -> tuple[Bars, dict]:
    """Fetch historical controls once, outside the selection cache and the trading path."""
    raw = {_REF: cache.get(_REF[:2])}
    for code in codes:
        key = (market, code)
        try:
            frame = cache[key] if key in cache else fetch(code, market)
            if frame is not None and not frame.empty:
                raw[market, code, "qfq"] = completed_bars(frame, day)
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            _LOG.warning("前瞻行情暂不可用 %s %s (%s)", market, code, type(exc).__name__)
    checks = build_data_contract(raw, {}, day, reference_key=_REF, freshness_asof=day)
    approved = {
        (m, c): frame
        for (m, c, _), frame in raw.items()
        if checks["series"][f"{m}:{c}"]["data_usable"]
    }
    return approved, checks


def _advance(
    state: Path, j: ForwardJournal, contract: dict, available: Bars, checks: dict
) -> tuple[ForwardJournal, int]:
    entry = j.registration
    day = entry["signal_date"]
    market = entry["market"]
    asof = contract["asof"]
    sid = entry["snapshot_id"]
    if len(sid) != 64 or any(ch not in "0123456789abcdef" for ch in sid):
        raise ValueError("invalid snapshot identity")
    frozen = read_snapshot(state / "data_contract" / "snapshots" / sid, expected_id=sid)
    labels = dict(j.labels)
    spec = LabelSpec.from_dict(entry["policy"]["label_spec"])
    versions = {}
    new = 0
    for code in _pending(j):
        prices = freeze_prices(frozen[market, code, "qfq"])
        labels[code] = resolve_forward(
            available.get((market, code)),
            day,
            spec,
            asof,
            contract["calendar"]["sessions"],
            prices,
            j.labels.get(code),
        )
        versions[code] = checks["series"].get(f"{market}:{code}", {}).get("price_version")
        new += int(labels[code]["status"] == "mature")
    if labels == j.labels:
        return j, 0
    evidence = dict(
        record_id=contract["record_id"],
        price_versions=versions,
        reference_version=contract["series"]["etf:510300"]["price_version"],
    )
    won = j.append(asof, labels, evidence)
    return read_journal(state, market, day, asof), new if won else 0


def _journals(state: Path, market: str, asof: str, status: dict) -> list[ForwardJournal]:
    history = []
    for day in registered_dates(state, market, asof):
        try:
            j = read_journal(state, market, day, asof)
            policy = j.registration["policy"]
            if (
                policy["protocol"] != 1
                or policy["label_version"] != LABEL_VERSION
                or policy["label_id"] != LabelSpec.from_dict(policy["label_spec"]).label_id
                or j.registration["policy_id"] != digest(canonical_json(policy))
            ):
                raise ValueError("unknown policy")
            history.append(j)
        except _RECORD_ERRORS as exc:
            _LOG.warning("前瞻记录核验失败 %s %s (%s)", market, day, type(exc).__name__)
            status["errors"] += 1
    return history


def review_screens(
    state: Path,
    result: dict,
    contract: dict,
    cache: Bars,
    *,
    fetch: Fetch | None = None,
    skip_eval: bool = False,
) -> dict:
    """Resolve earlier registrations only. Reads without a fetcher never publish checks."""
    asof = result["asof"]
    for market, status in result["markets"].items():
        history = _journals(state, market, asof, status)
        if (
            status["action"] == "reused"
            and history
            and history[-1].registration["signal_date"] == asof
        ):
            status["excluded"] = history[-1].registration["excluded"]
        status["skipped_eval"] |= skip_eval or fetch is None or not _reference_ok(contract, asof)
        if not status["skipped_eval"]:
            work = {
                i: _pending(j)
                for i, j in enumerate(history)
                if j.registration["signal_date"] < asof
            }
            sessions = set(contract["calendar"]["sessions"])
            codes = list(
                dict.fromkeys(
                    c
                    for i, members in work.items()
                    if history[i].registration["signal_date"] in sessions
                    for c in members
                )
            )
            if any(work.values()):
                available, checks = _available(market, codes, asof, cache, fetch)
                for i, members in work.items():
                    if not members:
                        continue
                    try:
                        history[i], new = _advance(state, history[i], contract, available, checks)
                        status["new_mature"] += new
                    except _RECORD_ERRORS as exc:
                        _LOG.warning(
                            "前瞻结算未完成 %s %s (%s)",
                            market,
                            history[i].registration["signal_date"],
                            type(exc).__name__,
                        )
                        status["errors"] += 1
        status["groups"] = summarize_forward(
            [_metrics_record(j.registration, j.labels) for j in history]
        )
    return result


def forward_status(state: Path, asof: str) -> dict:
    """Read prior observations without requiring config, market data or a writable workspace."""
    return review_screens(
        state, _base(SUPPORTED_MARKETS, asof, None, "status"), {}, {}, skip_eval=True
    )
