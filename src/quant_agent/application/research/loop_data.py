"""Strict synthetic phase contract for the first controlled research entry.

@author cylovelife
"""

from __future__ import annotations

import json
import math
from dataclasses import fields
from datetime import date
from decimal import Context, Decimal, InvalidOperation, localcontext
from pathlib import Path

import pandas as pd

from quant_agent.application.research.model_selection import FACTORS_CORE
from quant_agent.domain.market.serialization import digest
from quant_agent.domain.trading.execution import (
    CENT,
    Instrument,
    SessionFacts,
    instrument_matches_exchange,
)


class InsufficientDataError(ValueError):
    """Required synthetic inputs were missing or unavailable at the decision cutoff."""


def _require_fields(value: dict, expected: set[str], message: str) -> None:
    if value is None or (isinstance(value, dict) and value.keys() < expected):
        raise InsufficientDataError(message)
    if not isinstance(value, dict) or value.keys() != expected:
        raise ValueError(message)


def require_factors(row: dict) -> dict:
    """Return the complete close-time panel row without imputing absent factors."""
    if not isinstance(row.get("date"), str) or row.get("known_at") != row["date"] + "@close":
        raise InsufficientDataError("raw prices and close-time factors required")
    factors = row.get("factors")
    message = "complete finite synthetic factor scores required"
    _require_fields(factors, set(FACTORS_CORE), message)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 100
        or not math.isfinite(value)
        for value in factors.values()
    ):
        raise InsufficientDataError(message)
    return factors


def positive_cents(value: object, message: str) -> Decimal:
    """Use the ledger's exact-cent check with the synthetic protocol's upper bound."""
    if not isinstance(value, str):
        raise ValueError(message)
    try:
        with localcontext(Context(prec=28)):
            number = Decimal(value)
            if (
                not number.is_finite()
                or not 0 < number <= Decimal("1e12")
                or number != number.quantize(CENT)
            ):
                raise ValueError(message)
    except InvalidOperation as exc:
        raise ValueError(message) from exc
    return number


def raw_price(value: object) -> Decimal:
    """Accept whole cents only, including numeric prices supplied directly to the simulator."""
    message = "positive cent-aligned raw prices required"
    if value is None:
        raise InsufficientDataError(message)
    if type(value) not in (str, int, float):
        raise ValueError(message)
    return positive_cents(str(value), message)


def _phase_object(record: dict) -> dict:
    # Preserve price literals until the cent check. Parsing to float first can
    # silently round a fractional cent into an admissible price.
    for key, value in record.items():
        if isinstance(value, Decimal):
            record[key] = str(value) if key in ("open", "close") else float(value)
    return record


def read_artifact(artifact: dict) -> dict:
    """Hash the same bytes subsequently parsed; never reopen between checks."""
    raw = Path(artifact["path"]).read_bytes()
    if digest(raw) != artifact["sha256"]:
        raise ValueError("phase artifact digest differs")
    return json.loads(raw, parse_float=Decimal, object_hook=_phase_object)


def check_phase(data: dict, phase: str, split: dict) -> None:
    _require_fields(
        data,
        {"kind", "no_corporate_actions", "sessions", "instruments", "rows"},
        "unknown or missing synthetic data fields",
    )
    if data["kind"] != "synthetic" or data["no_corporate_actions"] is not True:
        raise ValueError("only synthetic data without corporate actions is supported")
    dates = data["sessions"]
    if dates is None or (isinstance(dates, list) and len(dates) < 2):
        raise InsufficientDataError("at least two ordered unique sessions required")
    if not isinstance(dates, list) or dates != sorted(set(dates)):
        raise ValueError("at least two ordered unique sessions required")
    for day in dates:
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError("canonical session dates required")
        if phase == "validation":
            valid = split["validation_start"] <= day < split["test_start"]
        else:
            valid = split["test_start"] <= day <= split["test_end"]
        if not valid:
            raise ValueError("phase date crosses frozen boundary")
    if data["instruments"] is None or data["instruments"] == []:
        raise InsufficientDataError("unique explicit instruments required")
    instrument_fields = {field.name for field in fields(Instrument)}
    instruments = []
    for item in data["instruments"]:
        _require_fields(item, instrument_fields, "unknown or missing instrument fields")
        if any(value is None or value == "" for value in item.values()):
            raise InsufficientDataError("missing instrument fields")
        instrument = Instrument(**item)
        if (
            instrument.market != "cn"
            or instrument.profile != "cn_mainboard"
            or not isinstance(instrument.exchange, str)
            or not instrument_matches_exchange(instrument)
            or not instrument.code.isascii()
        ):
            raise ValueError("first research entry supports mainland equities only")
        instruments.append(instrument)
    codes = {item.code for item in instruments}
    if not codes or len(codes) != len(instruments):
        raise ValueError("unique explicit instruments required")
    if data["rows"] is None:
        raise InsufficientDataError("complete declared universe required for every session")
    row_fields = {"date", "code", "adjust", "open", "close", "known_at", "factors", "facts"}
    fact_fields = {field.name for field in fields(SessionFacts)}
    seen = set()
    for row in data["rows"]:
        _require_fields(row, row_fields, "unknown or missing phase row fields")
        key = row["date"], row["code"]
        if key in seen or key[0] not in dates or key[1] not in codes:
            raise ValueError("duplicate or undeclared row")
        seen.add(key)
        if row["adjust"] != "raw":
            raise ValueError("raw prices and close-time factors required")
        require_factors(row)
        raw_price(row["open"])
        raw_price(row["close"])
        _require_fields(row["facts"], fact_fields, "unknown or missing session facts fields")
        facts = SessionFacts(**row["facts"])
        if not isinstance(facts.source, str) or not facts.source.strip():
            raise InsufficientDataError("session_source_missing")
        if facts.date != row["date"] or facts.code != row["code"] or facts.market != "cn":
            raise ValueError("session facts identity mismatch")
        if facts.known_at not in (facts.date + "@preopen", facts.date + "@open"):
            raise InsufficientDataError("future_session_facts")
        index = dates.index(row["date"])
        if index and facts.previous_session != dates[index - 1]:
            raise ValueError("next session mismatch")
    if len(seen) != len(dates) * len(codes):
        raise InsufficientDataError("complete declared universe required for every session")


def snapshot_frames(data: dict) -> dict[tuple[str, str, str], pd.DataFrame]:
    frames = {}
    for instrument in data["instruments"]:
        rows = [row for row in data["rows"] if row["code"] == instrument["code"]]
        frames[(instrument["market"], instrument["code"], "raw")] = pd.DataFrame(
            [
                {
                    "date": row["date"],
                    "open": float(row["open"]),
                    "close": float(row["close"]),
                    "high": max(float(row["open"]), float(row["close"])),
                    "low": min(float(row["open"]), float(row["close"])),
                    "volume": 10000.0,
                    "amount": 100000.0,
                    "src": "synthetic",
                }
                for row in sorted(rows, key=lambda item: item["date"])
            ]
        )
    return frames
