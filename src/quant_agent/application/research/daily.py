"""Frozen-data daily research and an idempotent evidence ledger, observation only.

@author caiyanliangbj
"""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant_agent.application.research.forecasting import attach_forecasts
from quant_agent.application.research.tracking import ensure_tracking_schema, track_research
from quant_agent.domain.market.quality import assess_bars, build_data_contract
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.research.factors import rolling_factor_ic
from quant_agent.domain.research.screening import evaluate_panel
from quant_agent.infrastructure.persistence.local import LocalData, iso_date
from quant_agent.infrastructure.persistence.snapshots import (
    Frames,
    price_dataset_id,
    publish_snapshot,
    read_snapshot,
)
from quant_agent.infrastructure.persistence.snapshots import (
    atomic_json as _atomic_json,
)
from quant_agent.infrastructure.reporting.research import (
    build_observations,
    build_research_summary,
    render_details,
    render_report,
)
from quant_agent.runtime.code_identity import code_signature as code_signature
from quant_agent.runtime.paths import WORKSPACE_ROOT

ROOT = WORKSPACE_ROOT
SHANGHAI = ZoneInfo("Asia/Shanghai")


def completed_date(now: datetime | None = None) -> str:
    """CN/ETF research waits until 16:00 Shanghai before using today's daily bar."""
    local = (now or datetime.now(SHANGHAI)).astimezone(SHANGHAI)
    return (local.date() - timedelta(days=int(local.hour < 16))).isoformat()


def _quality(frames: Frames, asof: str, max_age_days: int) -> tuple[dict, dict]:
    quality = {
        "missing": [],
        "invalid": [],
        "stale": [],
        "lagging": [],
        "regressed": [],
        "last_dates": {},
    }
    valid = {}
    for (market, code, _adjust), bars in frames.items():
        key = f"{market}:{code}"
        if bars.empty:
            quality["missing"].append(key)
            continue
        checked = assess_bars(bars, asof, max_age_days, require_current=False)
        bad = any(issue != "stale" for issue in checked["issues"])
        last = bars["date"].max().date()
        quality["last_dates"][key] = last.isoformat()
        if bad:
            quality["invalid"].append(key)
        elif (datetime.fromisoformat(asof).date() - last).days > max_age_days:
            quality["stale"].append(key)
        else:
            valid[(market, code)] = bars
    # Relative lag is observable without inventing an exchange holiday calendar.
    # Treat it as a warning: suspensions also cause unequal series end dates.
    for market in {m for m, _ in valid}:
        latest = max(quality["last_dates"][f"{m}:{c}"] for m, c in valid if m == market)
        quality["lagging"].extend(
            f"{m}:{c}"
            for m, c in valid
            if m == market and quality["last_dates"][f"{m}:{c}"] < latest
        )
    return quality, valid


def research_daily(
    db_path: str | Path,
    universe: dict[str, list[str]],
    params: dict,
    output: str | Path,
    *,
    asof: str | None = None,
    bars: int = 300,
    max_age_days: int = 7,
    instrument_metadata: dict | None = None,
) -> dict:
    """Read a cutoff-bounded dataset, freeze it, evaluate the freeze, record evidence.

    Deliberately has no fetcher and no parameter writer. The daily CLI composes
    synchronization separately. Database and snapshot failures propagate.
    """
    asof = iso_date(asof or completed_date())
    instrument_metadata = instrument_metadata or {}
    if not universe or any(m not in {"cn", "etf"} or not codes for m, codes in universe.items()):
        raise ValueError("daily research requires a nonempty CN/ETF universe")
    if bars < 1 or max_age_days < 0:
        raise ValueError("invalid bars or max_age_days")
    output = Path(output).resolve()
    reader = LocalData(db_path)
    frames = {}
    for market, codes in sorted(universe.items()):
        for code, data in reader.get_data(market, codes, end=asof, limit=bars).items():
            frames[(market, code, "qfq")] = data
    snapshot = publish_snapshot(frames, output / "snapshots")
    frozen = read_snapshot(snapshot)
    quality, valid = _quality(frozen, asof, max_age_days)
    dataset_id = price_dataset_id(frozen)
    data_contract = build_data_contract(frozen, universe, asof, max_age_days)
    data_contract.update(
        snapshot_id=snapshot.name, snapshot_path=str(snapshot), price_dataset_id=dataset_id
    )
    data_contract["universe_observation"] = {"kind": "caller_configured"}
    # Historical observations retain the existing quality policy. The new
    # market comparison also requires complete sessions and source evidence.
    admitted = {
        (m, c): frame
        for (m, c), frame in valid.items()
        if data_contract["series"][f"{m}:{c}"]["data_usable"]
    }
    params_id = digest(canonical_json(params))
    code_id = code_signature()
    universe_id = digest(canonical_json({m: sorted(set(c)) for m, c in universe.items()}))
    runtime = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    try:
        runtime["scikit_learn"] = version("scikit-learn")
    except PackageNotFoundError:
        runtime["scikit_learn"] = "unavailable"
    # Include evaluator settings and quality exclusions: never reuse a different evaluation.
    run_id = digest(
        canonical_json(
            [
                snapshot.name,
                params_id,
                code_id,
                max_age_days,
                runtime,
                instrument_metadata,
                sorted(f"{m}:{c}" for m, c in valid),
                sorted(f"{m}:{c}" for m, c in admitted),
            ]
        )
    )
    data_date = max((str(k["date"].max())[:10] for k in valid.values()), default=None)
    created = datetime.now(SHANGHAI).isoformat()
    report_path = output / f"research_{run_id}.md"
    details_path = output / f"research_{run_id}.details.md"
    with closing(sqlite3.connect(output / "ledger.db", timeout=30)) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS research_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT UNIQUE NOT NULL,
            universe_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
            params_id TEXT NOT NULL, code_id TEXT NOT NULL, data_date TEXT,
            created_at TEXT NOT NULL, payload TEXT NOT NULL)""")
        ensure_tracking_schema(conn)
        conn.commit()
        lookup = "SELECT payload FROM research_runs WHERE run_id=?"
        existing = conn.execute(lookup, (run_id,)).fetchone()
        if not existing:
            # Keep scoring and forecasts outside the ledger write transaction.
            # A concurrent run can finish meanwhile, so recheck the unique key.
            market_evaluation = evaluate_panel(admitted, params)
            if len(market_evaluation) == 1 and admitted.keys() == valid.keys():
                metrics = next(iter(market_evaluation.values()))["rolling"]
            else:
                # Retain the original aggregate field for existing readers.
                metrics = rolling_factor_ic(valid, params) if valid else None
            observations = attach_forecasts(
                build_observations(valid, params, instrument_metadata), valid, asof=asof
            )
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(lookup, (run_id,)).fetchone()
        if existing:
            record = json.loads(existing[0])
            record["reused"] = True
            quality["regressed"] = record["quality"].get("regressed", [])
            status = record["status"]
        else:
            status = (
                ("observed" if metrics else "insufficient_evidence") if valid else "data_blocked"
            )
            previous = conn.execute(
                "SELECT dataset_id,params_id,code_id,data_date,payload FROM research_runs "
                "WHERE universe_id=? ORDER BY id DESC LIMIT 1",
                (universe_id,),
            ).fetchone()
            dates = {
                row[0]
                for row in conn.execute(
                    "SELECT data_date,payload FROM research_runs WHERE universe_id=? AND data_date IS NOT NULL",
                    (universe_id,),
                )
                if json.loads(row[1]).get("change") != "data_regression"
            }
            high_water = max(dates, default=None)
            if data_date and (high_water is None or data_date > high_water):
                dates.add(data_date)
            change = "initial_observation"
            if previous:
                if data_date and (high_water is None or data_date > high_water):
                    change = "new_trading_data"
                elif data_date and high_water and data_date < high_water:
                    change = "data_regression"
                    quality["regressed"] = [data_date]
                    status = "data_blocked"
                elif dataset_id != previous[0]:
                    change = (
                        "historical_revision"
                        if json.loads(previous[4]).get("snapshot_id")
                        else "data_contract_upgrade"
                    )
                elif snapshot.name != json.loads(previous[4]).get("snapshot_id"):
                    change = "provenance_update"
                else:
                    change = "evaluation_change"
            record = {
                "format": 8,
                "run_id": run_id,
                "dataset_id": dataset_id,
                "snapshot_id": snapshot.name,
                "data_contract": data_contract,
                "params_id": params_id,
                "parameters": params,
                "instrument_metadata": instrument_metadata,
                "universe": {m: sorted(set(c)) for m, c in universe.items()},
                "settings": {"bars": bars, "max_age_days": max_age_days},
                "runtime": runtime,
                "code_id": code_id,
                "created_at": created,
                "asof": asof,
                "data_date": data_date,
                "status": status,
                "change": change,
                "evidence_days": len(dates),
                "evaluation_kind": "historical_descriptive",
                "promotion_allowed": False,
                "reused": False,
                "quality": quality,
                "metrics": metrics,
                "market_evaluation": market_evaluation,
                "observations": observations,
                "snapshot_path": str(snapshot),
                "report_path": str(report_path),
                "details_path": str(details_path),
            }
            record["research_summary"] = build_research_summary(record)
            record["tracking"] = track_research(conn, record, valid, universe_id)
            conn.execute(
                "INSERT INTO research_runs "
                "(run_id,universe_id,dataset_id,params_id,code_id,data_date,created_at,payload) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    universe_id,
                    dataset_id,
                    params_id,
                    code_id,
                    data_date,
                    created,
                    canonical_json(record).decode("utf-8"),
                ),
            )
        conn.commit()
    # Regenerate missing reports on retry after an interrupted file write.
    report_path.write_text(render_report(record), encoding="utf-8")
    details_path.write_text(render_details(record), encoding="utf-8")
    day_report = output / f"research_{created[:10]}.md"
    day_details = output / f"research_{created[:10]}.details.md"
    latest = dict(
        record,
        checked_at=created,
        checked_asof=asof,
        quality=quality,
        data_contract=data_contract,
        status=status,
        daily_report_path=str(day_report),
        daily_details_path=str(day_details),
    )
    day_report.write_text(render_report(latest), encoding="utf-8")
    (output / "latest.md").write_text(render_report(latest), encoding="utf-8")
    day_details.write_text(render_details(latest), encoding="utf-8")
    (output / "latest.details.md").write_text(render_details(latest), encoding="utf-8")
    _atomic_json(output / "latest.json", latest)
    return latest
