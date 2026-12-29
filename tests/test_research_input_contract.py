"""Synthetic input admission before any attempt, and exact-cent sizing through the worker.

@author cylovelife
"""

import hashlib
import json
from decimal import Decimal, localcontext
from pathlib import Path

import pytest
from research_loop_fixture import make_fixture

from quant_agent.application.research.controlled_loop import ResearchLoop, register
from quant_agent.application.research.loop_data import (
    InsufficientDataError,
    check_phase,
    raw_price,
    read_artifact,
)


@pytest.fixture
def inputs(tmp_path):
    path = make_fixture(tmp_path / "fixture")
    manifest = json.loads(path.read_text())
    Path(manifest["test"]["path"]).unlink()
    manifest["candidates"] = ["default"]
    manifest["budget"].update(max_candidates=1, max_attempts=2)
    manifest["sizing_comparison"] = {"version": "entry_notional_v1", "target_notional": "1005.00"}
    artifact = Path(manifest["validation"]["path"])
    data = json.loads(artifact.read_text())
    registry = tmp_path / "registry.db"

    def start() -> str:
        artifact.write_text(json.dumps(data, sort_keys=True))
        manifest["validation"]["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        path.write_text(json.dumps(manifest))
        return register(registry, path)["experiment_id"]

    return data, registry, start


@pytest.mark.parametrize(
    "code,exchange",
    [("600001", "XXX"), ("600001", "SZSE"), ("NOT_A_STOCK", "SSE"), ("600００１", "SSE")],
)
def test_ineligible_unselected_security_cannot_enter_the_ranking(inputs, code, exchange):
    data, registry, start = inputs
    # Default chooses 600002. Invalid metadata for the other stock must still be rejected.
    data["instruments"][0].update(code=code, exchange=exchange)
    for row in data["rows"]:
        if row["code"] == "600001":
            row["code"] = row["facts"]["code"] = code
    with pytest.raises(ValueError, match="mainland equities"):
        start()
    assert not registry.exists()


@pytest.mark.parametrize("source", [True, "   ", None, 1])
def test_opening_source_must_be_nonblank_text(inputs, source):
    data, registry, start = inputs
    for row in data["rows"]:
        row["facts"]["source"] = source
    with pytest.raises(InsufficientDataError, match="session_source_missing"):
        start()
    assert not registry.exists()


@pytest.mark.parametrize("field", ["open", "close"])
@pytest.mark.parametrize("price", [10.051, "10.051", "invalid"])
def test_invalid_raw_prices_cannot_be_rounded_into_cents(inputs, field, price):
    data, registry, start = inputs
    data["rows"][0][field] = price
    with pytest.raises(ValueError, match="cent-aligned raw prices"):
        start()
    assert not registry.exists()


def test_raw_price_is_independent_of_caller_precision():
    with localcontext(prec=3):
        assert raw_price(10.05) == Decimal("10.05")
        with pytest.raises(ValueError, match="cent-aligned"):
            raw_price("1e-9999999")


def test_untraded_opening_facts_still_require_a_valid_cutoff(inputs):
    data, registry, _ = inputs
    row = data["rows"][0]
    row["facts"]["known_at"] = row["date"] + "@close"
    with pytest.raises(InsufficientDataError, match="future_session_facts"):
        check_phase(
            data, "validation", {"validation_start": "2026-08-03", "test_start": "2026-08-10"}
        )
    assert not registry.exists()


def test_fractional_cent_cannot_disappear_while_parsing_json(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text('{"close": 10.05000000000000001}')
    row = read_artifact(
        {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    )
    with pytest.raises(ValueError, match="cent-aligned raw prices"):
        raw_price(row["close"])


def test_json_number_at_exact_lot_boundary_matches_registered_raw_prices(inputs):
    data, registry, start = inputs
    for row in data["rows"]:
        for field in ("open", "close"):
            row[field] = float(row[field])
    eid = start()
    receipt = ResearchLoop(registry).validate(eid)
    summary = receipt["sizing_summary"]
    assert summary["status"] == "comparable"
    first = summary["candidates"][0]["signals"][0]
    assert first["reference_close"] == "10.05"
    budget = first["entry_budget"]
    assert budget["target_quantity"] == budget["actual_quantity"] == 100
    assert budget["target_value"] == "1005.00"
    assert budget["net_assets"] == "9998.99"
