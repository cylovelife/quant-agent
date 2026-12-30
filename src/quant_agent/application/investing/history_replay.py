"""Read-only reconstruction of legacy short lists and matched daily returns.

@author cylovelife
"""

import json
import sqlite3
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean

from pandas.errors import DatabaseError

from quant_agent.application.investing import replay
from quant_agent.application.investing.cohorts import Key, _day, _mean, _Outcome, _read_feedback
from quant_agent.application.investing.selection import (
    MIN_HISTORY,
    Bars,
    RatedPool,
    admission,
    stability_for,
)
from quant_agent.domain.trading.labels import LABEL_VERSION, SUPPORTED_MARKETS, LabelSpec


def legacy_candidates(
    pool: RatedPool, bars: Bars, contract: dict, cfg: dict
) -> list[tuple[str, float]]:
    """Former order: cap the backtest, require enough bars, cap slots, then veto data."""
    ranked = []
    plan = stability_for(pool, contract)
    if plan.get("mode") == "paused":
        return []
    rated = pool.rated
    if plan and not rated.empty:
        omitted = set(plan["extra_codes"]) | set(plan["excluded"])
        rated = rated[~rated.code.isin(omitted)]
    for row in rated.head(cfg["backtest_top_n"]).itertuples():
        frame = bars.get((pool.market, row.code))
        if frame is not None and len(frame) >= MIN_HISTORY:
            ranked.append((row.code, row.score))
    return [
        (code, score)
        for code, score in ranked[: cfg["top_picks_per_market"]]
        if contract["series"].get(f"{pool.market}:{code}", {}).get("new_signal_allowed")
    ]


def _legacy_archive(path: Path, settled: Path, day: str, label: dict) -> dict | None:
    archive = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(archive, dict):
        raise ValueError("invalid archive")
    if "screening" in archive:
        return None
    copy = settled / path.name
    if copy != path and copy.exists() and json.loads(copy.read_text(encoding="utf-8")) != archive:
        raise ValueError("conflicting archives")
    if not isinstance(archive.get("picks"), list) or not all(
        isinstance(p, dict) and p.get("market") for p in archive["picks"]
    ):
        raise ValueError("missing legacy picks")
    if (
        archive["date"] != day
        or archive["data_contract"]["asof"] != day
        or not label.items() <= archive.items()
    ):
        raise ValueError("wrong date or label policy")
    return archive


def _pair(
    frozen: list[tuple[str, float]],
    after: list[str],
    identity: tuple[str, str, str],
    feedback: dict[Key, _Outcome],
    conflicts: set[Key],
) -> dict:
    day, market, label_id = identity
    returns = {}
    for code, score in frozen:
        key = (day, market, code, label_id)
        row = feedback.get(key)
        if not row or row.score != score or key in conflicts:
            return {"status": "incomplete"}
        returns[code] = row.ret
    base = fmean(returns.values())
    new = fmean(returns[c] for c in after)
    return {"status": "paired", "before_avg": base, "after_avg": new, "delta": new - base}


def _summary(details: list[dict]) -> dict:
    checked = [d for d in details if d["verified"]]
    paired = [d for d in checked if d["status"] == "paired"]
    deltas = [d["delta"] for d in paired]
    total = fsum(deltas)
    remaining = [(total - d) / (len(deltas) - 1) for d in deltas] if len(deltas) > 1 else []
    return {
        "days": len(details),
        "verified_days": len(checked),
        "before_n": sum(len(d["before"]) for d in checked),
        "after_n": sum(len(d["after"]) for d in checked),
        "unknown": [f"{d['date']}:{code}" for d in checked for code in d["unknown"]],
        "paired_days": len(paired),
        "before_avg": _mean([d["before_avg"] for d in paired]),
        "after_avg": _mean([d["after_avg"] for d in paired]),
        "delta": _mean(deltas),
        "better_days": sum(d > 0 for d in deltas),
        "worse_days": sum(d < 0 for d in deltas),
        "tied_days": sum(d == 0 for d in deltas),
        "leave_one_out_min": min(remaining, default=None),
        "leave_one_out_max": max(remaining, default=None),
        "details": details,
    }


def replay_history(source: Path, settled: Path, cfg: dict, params: dict, asof: str) -> dict:
    """Match the archived order and scores before comparing any outcomes.

    Legacy rank_snapshot rows may have been refreshed later the same day. Agreement
    verifies the published list, not full point-in-time coverage outside that list.
    Replacement returns are never inferred from later quotes or unregistered CSV rows.
    """
    if not _day(asof):
        raise ValueError("asof must be an ISO date")
    spec = LabelSpec.from_params(params)
    feedback, conflicts = _read_feedback(settled / "outcomes_v2.csv", spec.label_id, asof)
    label = {
        "label_id": spec.label_id,
        "label_version": LABEL_VERSION,
        "label_spec": spec.to_dict(),
    }
    limit = min(cfg["backtest_top_n"], cfg["top_picks_per_market"])
    state = source / "state"
    files = sorted({p.name for root in (state, settled) for p in root.glob("picks_v2_*.json")})
    details = {m: [] for m in sorted(SUPPORTED_MARKETS)}
    for name in files:
        day = name.removeprefix("picks_v2_").removesuffix(".json")
        if not _day(day) or day > asof:
            continue
        try:
            archive = _legacy_archive(state / name, settled, day, label)
            if archive is None:
                continue
            contract = archive["data_contract"]
            pools, bars = replay.load_inputs(source, contract, day, cfg, params)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, DatabaseError) as error:
            for market in details:
                details[market].append(
                    {
                        "date": day,
                        "verified": False,
                        "status": "unavailable",
                        "reason": type(error).__name__,
                    }
                )
            continue
        for market in details:
            picks = [p for p in archive["picks"] if p["market"] == market]
            pool = pools.get(market)
            before = [p.get("code") for p in picks]
            detail = {"date": day, "verified": False, "status": "unverified", "before": before}
            details[market].append(detail)
            if not picks or pool is None or pool.market != market:
                detail["status"] = "missing_list"
                continue
            if any(
                not isinstance(p.get("code"), str)
                or not isinstance(p.get("score"), (float, int))
                or not isfinite(p["score"])
                for p in picks
            ):
                detail["status"] = "invalid_pick"
                continue
            if any(p.get("signal_date") != day or not label.items() <= p.items() for p in picks):
                detail["status"] = "invalid_label"
                continue
            frozen = [(p["code"], p["score"]) for p in picks]
            if (
                len(set(before)) != len(before)
                or legacy_candidates(pool, bars, contract, cfg) != frozen
            ):
                detail["status"] = "ranking_mismatch"
                continue
            _, eligible = admission(pool, bars, contract, params)
            after = eligible[:limit]
            unknown = [code for code in after if code not in before]
            detail.update(verified=True, after=after, unknown=unknown)
            if unknown or not after:
                detail["status"] = "unregistered" if unknown else "empty"
                continue
            detail.update(_pair(frozen, after, (day, market, spec.label_id), feedback, conflicts))
    return {m: _summary(days) for m, days in details.items()}
