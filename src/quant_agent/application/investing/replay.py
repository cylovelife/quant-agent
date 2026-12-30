"""Reproduce screening using local archived ranks and verified qfq snapshots only.

@author cylovelife
"""

import json
import re
from pathlib import Path

import pandas as pd

from quant_agent.application.investing.selection import (
    MIN_HISTORY,
    VERSION,
    Bars,
    RatedPool,
    rank_pool,
)
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.trading.labels import LabelSpec
from quant_agent.infrastructure.persistence.screening import archived_rank
from quant_agent.infrastructure.persistence.snapshots import read_snapshot


def load_inputs(
    source: Path, contract: dict, board_date: str, cfg: dict, params: dict
) -> tuple[dict[str, RatedPool], Bars]:
    record = contract["record_id"]
    if digest(canonical_json({k: v for k, v in contract.items() if k != "record_id"})) != record:
        raise ValueError("invalid data contract record")
    sid = contract["snapshot_id"]
    if not re.fullmatch("[a-f0-9]{64}", sid):
        raise ValueError("invalid snapshot id")
    state = source / "state"
    frames = read_snapshot(state / "data_contract" / "snapshots" / sid, expected_id=sid)
    bars = {(m, c): frame for (m, c, adj), frame in frames.items() if adj == "qfq"}
    if any(
        not frame.empty and str(frame.date.max())[:10] > contract["asof"] for frame in bars.values()
    ):
        raise ValueError("snapshot contains future dates")
    trace = read_trace(source, contract, board_date, cfg, params)
    pools = {}
    for m in ("cn", "etf"):
        codes = contract["universe"].get(m, [])
        if not codes:
            continue
        if trace is not None:
            info = trace["markets"][m]
            spot = pd.DataFrame(info["trace"])[["code", "name", "price", "pct", "amount"]]
            if set(spot.code) != set(codes):
                raise ValueError("ranking coverage mismatch")
            budget = info["budgeted"]
        else:
            spot = archived_rank(state / "quant.db", board_date, m, codes)
            budget = cfg["kline_budget"][m]
        pools[m] = rank_pool(
            spot, m, cfg, params, lambda c, market, mid=None: bars.get((market, c)), budget
        )
        if trace is not None and pools[m].budgeted != info["budget_codes"]:
            raise ValueError("screening replay changed budget membership")
    return pools, bars


def read_trace(
    source: Path, contract: dict, board_date: str, cfg: dict, params: dict
) -> dict | None:
    """Legacy archives rely on rank snapshots. A new trace must match its full identity."""
    record = contract["record_id"]
    if not re.fullmatch("[a-f0-9]{64}", record):
        raise ValueError("invalid data contract record")
    path = source / "state" / "screening" / f"{record}.json"
    if not path.exists():
        return None
    trace = json.loads(path.read_text(encoding="utf-8"))
    checksum = trace.pop("trace_digest", None)
    if digest(canonical_json(trace)) != checksum:
        raise ValueError("screening trace integrity mismatch")
    expected = dict(
        version=VERSION,
        observed=board_date,
        asof=contract["asof"],
        record_id=record,
        snapshot_id=contract["snapshot_id"],
        min_history=MIN_HISTORY,
        weights=params["weights"],
        indicators=params.get("indicators", {}),
        threshold=params["score_threshold"],
        label_id=LabelSpec.from_params(params).label_id,
        limit=cfg["top_picks_per_market"],
    )
    if any(trace.get(k) != v for k, v in expected.items()) or any(
        info["filter"] != cfg["filters"].get(m, {}) for m, info in trace["markets"].items()
    ):
        raise ValueError("wrong screening trace or configuration")
    return trace
