"""Strict synthetic phase contract for the first controlled research entry.

@author cylovelife
"""

from __future__ import annotations

import json
import math
from dataclasses import fields
from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd

from quant_agent.application.research.model_selection import FACTORS_CORE
from quant_agent.domain.market.serialization import digest
from quant_agent.domain.trading.execution import Instrument, SessionFacts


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


def read_artifact(artifact: dict) -> dict:
    """Hash the same bytes subsequently parsed; never reopen between checks."""
    raw = Path(artifact["path"]).read_bytes()
    if digest(raw) != artifact["sha256"]:
        raise ValueError("phase artifact digest differs")
    return json.loads(raw)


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
        instruments.append(Instrument(**item))
    codes = {item.code for item in instruments}
    if not codes or len(codes) != len(instruments):
        raise ValueError("unique explicit instruments required")
    if any(item.market != "cn" or item.profile != "cn_mainboard" for item in instruments):
        raise ValueError("first research entry supports mainland equities only")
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
        for field in ("open", "close"):
            if row[field] is None:
                raise InsufficientDataError("positive cent-aligned raw prices required")
            if type(row[field]) not in (str, int, float):
                raise ValueError("positive cent-aligned raw prices required")
            number = Decimal(row[field])
            if (
                not number.is_finite()
                or not 0 < number <= Decimal("1e12")
                or number % Decimal("0.01")
            ):
                raise ValueError("positive cent-aligned raw prices required")
        _require_fields(row["facts"], fact_fields, "unknown or missing session facts fields")
        facts = SessionFacts(**row["facts"])
        if facts.date != row["date"] or facts.code != row["code"] or facts.market != "cn":
            raise ValueError("session facts identity mismatch")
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
