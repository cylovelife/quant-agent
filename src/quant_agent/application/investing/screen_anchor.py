"""Pin the first verified primary intraday budget for the same Shanghai observation day.

@author cylovelife
"""

import json
import logging
import os
import re
import tempfile
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from quant_agent.application.investing.selection import MIN_HISTORY, VERSION
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.strategies.short_term import prefilter
from quant_agent.domain.trading.labels import LabelSpec

_LOG = logging.getLogger(__name__)
_SHANGHAI = ZoneInfo("Asia/Shanghai")
_PRIMARY = {"cn": "tencent_rank_pct", "etf": "eastmoney_clist"}
_INVALID = (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError, OverflowError)


def _index(state: Path, market: str, day: str) -> Path:
    if market not in _PRIMARY or date.fromisoformat(day).isoformat() != day:
        raise ValueError("invalid anchor market or day")
    return state / "screening" / "anchors" / day / f"{market}.json"


def _verify(data: dict, key: str) -> None:
    if data[key] != digest(canonical_json({k: v for k, v in data.items() if k != key})):
        raise ValueError("anchor evidence integrity mismatch")


def _read(path: Path, key: str) -> dict:
    data = json.loads(path.read_bytes())
    _verify(data, key)
    return data


def _local(stamp: str) -> datetime:
    at = datetime.fromisoformat(stamp)
    if not at.tzinfo:
        raise ValueError("anchor timestamp requires a time zone")
    return at.astimezone(_SHANGHAI)


def _check_day(day: str, market: str, contract: dict) -> dict:
    observed = contract["universe_observation"]["markets"][market]
    board = _local(observed["observed_at"])
    frozen = _local(contract["captured_at"])
    calendar = contract["calendar"]
    if not (
        observed["source"] == _PRIMARY[market]
        and not observed.get("quick")
        and board.date().isoformat() == frozen.date().isoformat() == day
        and board.weekday() < 5
        and time(9, 30) <= board.time() <= frozen.time() < time(16)
        and date.fromisoformat(contract["asof"]) < board.date()
        and contract["freshness_asof"] == contract["asof"]
        and calendar["usable_at_cutoff"]
        and calendar["reference"] == ["etf", "510300", "qfq"]
        and calendar["sessions"][-1] == contract["asof"]
        and contract["series"]["etf:510300"]["data_usable"]
    ):
        raise ValueError("not a primary intraday observation")
    return observed


def _members(info: dict, market: str, contract: dict, cfg: dict) -> list[dict[str, str]]:
    budget = cfg["kline_budget"].get(market, 20)
    plan = info["stability"]
    codes = info["budget_codes"]
    board = pd.DataFrame(info["trace"])
    if not (
        plan["mode"] == "regular"
        and plan.get("source", _PRIMARY[market]) == _PRIMARY[market]
        and not plan.get("anchor")
        and not plan.get("extra_codes")
        and not plan.get("excluded")
        and info["filter"] == cfg["filters"].get(market, {})
        and plan["base_budget"] == budget == info["budgeted"] == len(codes) > 0
        and info["observed"] == len(board)
        and board.code.is_unique
        and sorted(board.code) == contract["universe"][market]
    ):
        raise ValueError("incomplete or incompatible anchor pool")
    filtered = prefilter(board, market, cfg).code.tolist()
    if info["filtered_codes"] != filtered or codes != filtered[:budget]:
        raise ValueError("anchor budget mismatch")
    names = dict(zip(board.code, board.name, strict=True))
    members = []
    for code in codes:
        check = contract["series"][f"{market}:{code}"]
        if not (check["data_usable"] and check["new_signal_allowed"]):
            raise ValueError("incomplete intraday data")
        name = names[code]
        if (
            not isinstance(code, str)
            or not code.strip()
            or not isinstance(name, str)
            or not name.strip()
        ):
            raise ValueError("missing anchor identity")
        members.append({"code": code, "name": name})
    return members


def read_anchor(
    state: Path, market: str, day: str, cfg: dict, params: dict, record_id: str
) -> dict:
    """Verify a specific archived anchor without consulting mutable latest pointers or wall time."""
    try:
        if market not in _PRIMARY or not re.fullmatch("[0-9a-f]{64}", record_id):
            raise ValueError("invalid anchor key")
        contract = _read(state / "data_contract" / f"check_{record_id}.json", "record_id")
        screen = _read(state / "screening" / f"{record_id}.json", "trace_digest")
        if not re.fullmatch("[0-9a-f]{64}", contract["snapshot_id"]):
            raise ValueError("invalid anchor snapshot identity")
        observation = _check_day(day, market, contract)
        expected = dict(
            version=VERSION,
            intraday=True,
            observed=day,
            asof=contract["asof"],
            record_id=record_id,
            snapshot_id=contract["snapshot_id"],
            min_history=MIN_HISTORY,
            threshold=params["score_threshold"],
            params_version=params.get("version"),
            weights=params["weights"],
            indicators=params.get("indicators", {}),
            label_id=LabelSpec.from_params(params).label_id,
            limit=cfg["top_picks_per_market"],
            bt_limit=cfg["backtest_top_n"],
        )
        if contract["record_id"] != record_id or any(screen[k] != v for k, v in expected.items()):
            raise ValueError("anchor identity or configuration changed")
        return dict(
            record_id=record_id,
            trace_digest=screen["trace_digest"],
            source=observation["source"],
            observed_at=observation["observed_at"],
            members=_members(screen["markets"][market], market, contract, cfg),
        )
    except _INVALID as exc:
        raise ValueError("unverified intraday anchor") from exc


def _pin(path: Path, item: dict) -> None:
    """Publish a complete index atomically. A concurrent winner is final for this day."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as candidate:
        candidate.write(canonical_json({**item, "digest": digest(canonical_json(item))}))
        candidate.flush()
        os.fsync(candidate.fileno())
        try:
            os.link(candidate.name, path)
        except FileExistsError:
            return


def publish_anchors(
    state: Path, screen: dict, contract: dict, cfg: dict, params: dict, *, quick: bool
) -> None:
    """Only a regular, full-budget primary observation can claim a market's slot."""
    if quick or not screen or screen.get("intraday") is not True:
        return
    try:
        _verify(contract, "record_id")
        _verify(screen, "trace_digest")
    except _INVALID as exc:
        _LOG.warning("跳过盘中名单留档，数据版本校验失败 (%s)", type(exc).__name__)
        return
    for market in _PRIMARY:
        try:
            if market not in screen["markets"]:
                continue
            day = screen["observed"]
            path = _index(state, market, day)
            if path.exists():
                continue
            record_id = contract["record_id"]
            anchor = read_anchor(state, market, day, cfg, params, record_id)
            if anchor["trace_digest"] != screen["trace_digest"] or record_id != screen["record_id"]:
                raise ValueError("unmatched intraday evidence")
            _pin(
                path,
                dict(
                    day=day, market=market, record_id=record_id, trace_digest=anchor["trace_digest"]
                ),
            )
        except _INVALID as exc:
            _LOG.warning("跳过盘中名单留档 %s (%s)", market, type(exc).__name__)


def load_anchor(state: Path, market: str, day: str, cfg: dict, params: dict) -> dict | None:
    """Fail closed on a missing, damaged or incompatible index. Never backfill from another day."""
    try:
        path = _index(state, market, day)
        if not path.exists():
            return None
        index = _read(path, "digest")
        anchor = read_anchor(state, market, day, cfg, params, index["record_id"])
        if (
            index["day"] != day
            or index["market"] != market
            or index["trace_digest"] != anchor["trace_digest"]
        ):
            raise ValueError("anchor index mismatch")
        return anchor
    except _INVALID as exc:
        _LOG.warning("盘中名单校验失败 %s (%s)", market, type(exc).__name__)
        return None
