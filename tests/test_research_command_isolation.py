"""Generic ledger commands and later registrations must not open a controlled test.

@author cylovelife
"""

import json
from pathlib import Path

import pytest
from research_loop_fixture import make_fixture

from quant_agent.application.research import controlled_loop
from quant_agent.application.research.experiments import (
    _CONTROLLED_REGISTRATION,
    ExperimentRegistry,
)
from quant_agent.entrypoints.cli import main


def _generic_denied(tmp_path, capsys, operation, **fields):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"operation": operation, "registry_path": "db", **fields}))
    code = main(["--research-experiment", str(request)])
    output = capsys.readouterr()
    assert code == 2 and not output.out
    assert "controlled" in json.loads(output.err)["error"]


def test_generic_commands_cannot_freeze_loser_or_consume_test(tmp_path, capsys):
    db = tmp_path / "db"
    eid = controlled_loop.register(db, make_fixture(tmp_path / "artifacts"))["experiment_id"]
    loop = controlled_loop.ResearchLoop(db)
    receipt = loop.validate(eid)
    default = receipt["scientific_decision"]["candidates"][0]
    assert default["verdict"] == "rejected"
    state = loop.registry.inspect(eid)
    _generic_denied(
        tmp_path, capsys, "lock", experiment_id=eid, candidate_id=default["candidate_id"]
    )
    _generic_denied(
        tmp_path,
        capsys,
        "candidate",
        experiment_id=eid,
        definition=state["identity"]["parameters"]["definitions"][0],
    )
    assert loop.registry.inspect(eid) == state
    winner = loop.lock(eid)["candidate_id"]
    _generic_denied(
        tmp_path,
        capsys,
        "begin",
        experiment_id=eid,
        candidate_id=winner,
        attempt_id="foreign",
        phase="test",
    )
    assert len(loop.registry.inspect(eid)["attempts"]) == 3
    result = loop.test(eid)
    assert result["outcome"] == "succeeded"
    loop.registry.require_managed_attempt(result["attempt_id"])
    assert loop.test(eid)["replayed"]


def test_generic_finish_cannot_claim_pending_controlled_attempt(tmp_path, capsys):
    db = tmp_path / "db"
    eid = controlled_loop.register(db, make_fixture(tmp_path / "artifacts"))["experiment_id"]
    registry = ExperimentRegistry(db)
    cid = registry.inspect(eid)["candidates"][0]["candidate_id"]
    registry.begin(eid, cid, "pending", "validation")
    _generic_denied(
        tmp_path,
        capsys,
        "finish",
        attempt_id="pending",
        outcome="succeeded",
        details={"net_assets": "999999.00"},
    )
    assert registry.inspect(eid)["attempts"][0]["outcome"] is None
    registry.finish("pending", "failed", {"error": "manual"})
    with pytest.raises(ValueError, match="managed"):
        registry.require_managed_attempt("pending")


def _later_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_text())
    protocol["validation"] = protocol["test"]
    protocol["test"] = {"path": str(path.parent / "next-test.json"), "sha256": "a" * 64}
    protocol["split"] = {
        "validation_start": "2026-08-10",
        "test_start": "2026-08-17",
        "test_end": "2026-08-20",
    }
    return protocol


@pytest.mark.parametrize("conflict", ["path", "digest", "dates", "reverse"])
def test_cross_phase_conflict_stops_before_validation_read(tmp_path, monkeypatch, conflict):
    db = tmp_path / "db"
    path = make_fixture(tmp_path / "artifacts")
    first = controlled_loop.register(db, path)
    assert controlled_loop.register(db, path)["experiment_id"] == first["experiment_id"]
    later = _later_protocol(path)
    if conflict != "path":
        later["validation"]["path"] += ".copy"
    if conflict != "digest":
        later["validation"]["sha256"] = "b" * 64
    if conflict != "dates":
        later["split"]["validation_start"] = "2026-08-14"
    if conflict == "reverse":
        later["test"] = json.loads(path.read_text())["validation"]
    path.write_text(json.dumps(later))
    monkeypatch.setattr(controlled_loop, "read_artifact", lambda *_: pytest.fail("opened artifact"))
    with pytest.raises(ValueError, match="validation.*test"):
        controlled_loop.register(db, path)
    assert not ExperimentRegistry(db).inspect(first["experiment_id"])["attempts"]


def test_write_transaction_rechecks_newly_reserved_test(tmp_path):
    db = tmp_path / "db"
    path = make_fixture(tmp_path / "artifacts")
    later = _later_protocol(path)
    other_path = tmp_path / "other.json"
    other_path.write_text(json.dumps(later))
    # The other registration is valid on its own. The destination gains a
    # conflicting reservation after preflight but before the registration write.
    other = controlled_loop.register(tmp_path / "other.db", other_path)["identity"]
    controlled_loop.register(db, path)
    spec = {
        key: other[key]
        for key in (
            "universe",
            "parameters",
            "features",
            "label",
            "cost",
            "split",
            "seed",
            "budget",
        )
    }
    with pytest.raises(ValueError, match="validation.*test"):
        ExperimentRegistry(db).register(
            other["snapshot_path"], spec, _registration_token=_CONTROLLED_REGISTRATION
        )


def test_consumed_controlled_test_can_become_a_later_validation(tmp_path):
    db = tmp_path / "db"
    path = make_fixture(tmp_path / "artifacts")
    eid = controlled_loop.register(db, path)["experiment_id"]
    loop = controlled_loop.ResearchLoop(db)
    loop.validate(eid)
    loop.lock(eid)
    loop.test(eid)
    original = path.read_text()
    path.write_text(json.dumps(_later_protocol(path)))
    next_eid = controlled_loop.register(db, path)["experiment_id"]
    assert next_eid != eid and loop.test(eid)["replayed"]
    path.write_text(original)
    assert controlled_loop.register(db, path)["experiment_id"] == eid
