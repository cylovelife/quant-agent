"""Reserved test inputs and future managed attempt IDs survive unrelated CLI operations.

@author cylovelife
"""

import hashlib
import json
from pathlib import Path

import pytest
from research_loop_fixture import make_fixture

from quant_agent.application.research import controlled_loop
from quant_agent.entrypoints.cli import main


@pytest.mark.parametrize("collision", ["test_path", "test_digest", "test_link", "validation_link"])
def test_alias_of_unconsumed_test_rejected_before_read(tmp_path, monkeypatch, collision):
    db = tmp_path / "registry.db"
    path = make_fixture(tmp_path / "fixture")
    first = controlled_loop.register(db, path)
    manifest = json.loads(path.read_text())
    sealed = manifest["test"]
    # Neither declared window overlaps the first experiment. Use distinct
    # digests for aliases to exercise file identity independently of content.
    manifest["split"] = {
        "validation_start": "2026-08-14",
        "test_start": "2026-08-17",
        "test_end": "2026-08-20",
    }
    manifest["validation"] = {"path": str(tmp_path / "other.json"), "sha256": "a" * 64}
    manifest["test"] = {"path": str(tmp_path / "later.json"), "sha256": "b" * 64}
    if collision == "test_path":
        manifest["test"]["path"] = sealed["path"]
    elif collision == "test_digest":
        manifest["test"]["sha256"] = sealed["sha256"]
    else:
        phase = "validation" if collision == "validation_link" else "test"
        Path(manifest[phase]["path"]).hardlink_to(sealed["path"])
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(controlled_loop, "read_artifact", lambda *_: pytest.fail("artifact opened"))
    with pytest.raises(ValueError, match="controlled"):
        controlled_loop.register(db, path)
    assert not controlled_loop.ResearchLoop(db).status(first["experiment_id"])["attempts"]


@pytest.mark.parametrize("phase", ["validation", "test"])
def test_generic_cli_preserves_future_controlled_attempt_ids(tmp_path, capsys, phase):
    db = tmp_path / "registry.db"
    first = controlled_loop.register(db, make_fixture(tmp_path / "fixture"))
    loop = controlled_loop.ResearchLoop(db)
    eid = first["experiment_id"]
    cid = loop.status(eid)["candidates"][0]["candidate_id"]
    reserved = loop.attempt_id(eid, cid, phase)

    def generic(operation: str, *, denied: bool = False, **fields) -> dict:
        request = tmp_path / "request.json"
        request.write_text(json.dumps({"operation": operation, "registry_path": str(db), **fields}))
        code = main(["--research-experiment", str(request)])
        output = capsys.readouterr()
        assert code == (2 if denied else 0), output
        return json.loads(output.err if denied else output.out)

    identity = first["identity"]
    spec = {k: identity[k] for k in ("universe", "features", "cost", "label", "budget", "seed")}
    spec["parameters"] = {"model": "ridge"}
    spec["split"] = {
        "validation_start": "2026-07-01",
        "test_start": "2026-07-20",
        "test_end": "2026-07-31",
    }
    other = generic("register", snapshot_path=identity["snapshot_path"], spec=spec)["experiment_id"]
    candidate = generic("candidate", experiment_id=other, definition={"model": "ridge"})
    intent = {
        "experiment_id": other,
        "candidate_id": candidate["candidate_id"],
        "phase": "validation",
    }
    assert "controlled" in generic("begin", denied=True, attempt_id=reserved, **intent)["error"]
    assert not loop.status(eid)["attempts"]
    assert not generic("status", experiment_id=other)["attempts"]
    ordinary = hashlib.sha256(b"ordinary generic attempt").hexdigest()
    assert generic("begin", attempt_id=ordinary, **intent)["attempt_id"] == ordinary
