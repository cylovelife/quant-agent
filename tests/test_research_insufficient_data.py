"""Missing synthetic evidence must fail without manufacturing a trading decision.

@author cylovelife
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from research_loop_fixture import make_fixture

from quant_agent.application.research.controlled_loop import ResearchLoop, register
from quant_agent.application.research.loop_data import InsufficientDataError, check_phase


def _fixture(tmp_path: Path, phase: str, change: Callable[[list[dict]], object]) -> Path:
    path = make_fixture(tmp_path / "fixture")
    manifest = json.loads(path.read_text())
    if phase == "validation":
        Path(manifest["test"]["path"]).unlink()
    artifact = Path(manifest[phase]["path"])
    data = json.loads(artifact.read_text())
    change(data["rows"])
    artifact.write_text(json.dumps(data))
    manifest[phase]["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    return path


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda rows: rows.pop(), "complete declared universe"),
        (lambda rows: rows[0].pop("factors"), "missing phase row fields"),
        (lambda rows: rows[0]["factors"].pop("v_quality"), "complete finite synthetic factor"),
        (
            lambda rows: rows[0]["factors"].update(v_quality=None),
            "complete finite synthetic factor",
        ),
        (lambda rows: rows[0].update(known_at="2026-08-04@close"), "close-time factors"),
        (lambda rows: rows[0]["facts"].pop("opening_capacity"), "missing session facts fields"),
        (lambda rows: rows[0].update(open=None), "positive cent-aligned raw prices"),
    ],
)
def test_missing_validation_evidence_fails_before_registration(tmp_path, change, reason):
    path = _fixture(tmp_path, "validation", change)
    registry = tmp_path / "registry.db"
    with pytest.raises(InsufficientDataError, match=reason):
        register(registry, path)
    assert not registry.exists()


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows[0].update(adjust="qfq"),
        lambda rows: rows[0]["factors"].update(unknown=10),
        lambda rows: rows.append(rows[0]),
    ],
)
def test_invalid_contract_is_distinct_from_missing_data(tmp_path, change):
    path = _fixture(tmp_path, "validation", change)
    with pytest.raises(ValueError) as caught:
        register(tmp_path / "registry.db", path)
    assert not isinstance(caught.value, InsufficientDataError)


def test_incomplete_instrument_is_missing_evidence(tmp_path):
    manifest = json.loads(make_fixture(tmp_path / "fixture").read_text())
    data = json.loads(Path(manifest["validation"]["path"]).read_text())
    data["instruments"][0].pop("exchange")
    with pytest.raises(InsufficientDataError, match="missing instrument fields"):
        check_phase(data, "validation", manifest["split"])


def _unknown_capacity(rows: list[dict]) -> None:
    for row in rows:
        row["facts"]["opening_capacity"] = None


def test_missing_execution_data_fails_validation_once(tmp_path, monkeypatch):
    path = _fixture(tmp_path, "validation", _unknown_capacity)
    registry = tmp_path / "registry.db"
    eid = register(registry, path)["experiment_id"]
    loop = ResearchLoop(registry)
    with pytest.raises(InsufficientDataError, match="opening_liquidity_unknown"):
        loop.validate(eid)
    state = loop.status(eid)
    assert state["locked_candidate"] is None and state["scientific_decision"] is None
    (attempt,) = state["attempts"]
    assert attempt["phase"] == "validation" and attempt["outcome"] == "failed"
    details = json.loads(attempt["result_json"])
    assert details["error_type"] == "InsufficientDataError"
    assert "opening_liquidity_unknown" in details["error"]
    monkeypatch.setattr(ResearchLoop, "_evaluate", lambda *args: pytest.fail("worker rerun"))
    with pytest.raises(InsufficientDataError, match="opening_liquidity_unknown"):
        ResearchLoop(registry).validate(eid)
    assert loop.registry.inspect(eid)["attempts"] == [attempt]


def test_missing_execution_data_consumes_the_only_test(tmp_path, monkeypatch):
    path = _fixture(tmp_path, "test", _unknown_capacity)
    registry = tmp_path / "registry.db"
    eid = register(registry, path)["experiment_id"]
    loop = ResearchLoop(registry)
    loop.validate(eid)
    assert loop.lock(eid)["scheme"] == "quality_first"
    with pytest.raises(InsufficientDataError, match="opening_liquidity_unknown"):
        loop.test(eid)
    monkeypatch.setattr(ResearchLoop, "_evaluate", lambda *args: pytest.fail("worker rerun"))
    replay = ResearchLoop(registry).test(eid)
    assert replay["outcome"] == "failed" and replay["replayed"] is True
    assert replay["details"]["error_type"] == "InsufficientDataError"
    assert "opening_liquidity_unknown" in replay["details"]["error"]
    attempts = loop.registry.inspect(eid)["attempts"]
    assert [item["phase"] for item in attempts] == ["validation"] * 3 + ["test"]
    assert attempts[-1]["outcome"] == "failed"
    assert json.loads(attempts[-1]["result_json"]) == replay["details"]
