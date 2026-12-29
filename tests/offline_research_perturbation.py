#!/usr/bin/env python3
"""Reproduce a single synthetic sell-capacity shock through the public validation CLI.

@author cylovelife
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from research_loop_fixture import PERTURBATION_SCENARIOS, make_perturbation_fixture

ROOT = Path(__file__).resolve().parents[1]


def _run(output: Path, label: str, request: dict) -> dict:
    path = output / f"{label}-request.json"
    path.write_text(json.dumps(request, sort_keys=True))
    result = subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "--research-loop", str(path)],
        env=dict(
            os.environ, PYTHONPATH=str(ROOT / "src"), QUANT_AGENT_HOME=str(output / "workspace")
        ),
        cwd=output,
        text=True,
        capture_output=True,
        timeout=120,
    )
    if result.returncode:
        error = result.stderr.strip() or result.stdout.strip()
        raise SystemExit(f"{label} exited {result.returncode}: {error}")
    receipt = json.loads(result.stdout)
    (output / f"{label}-receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False))
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path, help="new output directory only")
    parser.add_argument("--target-notional", help="perturb the entry-budget arm (e.g. 5000.00)")
    parser.add_argument("--scenario", choices=PERTURBATION_SCENARIOS, default="reversal")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = make_perturbation_fixture(output / "fixture", args.scenario, args.target_notional)
    registry = str(output / "registry.db")
    registration = _run(
        output,
        "register",
        {"operation": "register", "registry": registry, "manifest": str(manifest)},
    )
    request = {"registry": registry, "experiment_id": registration["experiment_id"]}
    validation = _run(output, "validate", {**request, "operation": "validate"})
    replay = _run(output, "validate-replay", {**request, "operation": "validate"})
    state = _run(output, "status", {**request, "operation": "status"})
    summary = validation["perturbation_summary"]
    assert summary["status"] == "comparable"
    assert summary["recovery_status"] in {"recovered", "not_recovered"}
    assert replay["perturbation_summary"] == summary
    assert replay["scientific_decision"] == validation["scientific_decision"]
    for receipt, replayed in ((validation, False), (replay, True)):
        assert len(receipt["validation"]) == 3
        assert all(item["replayed"] is replayed for item in receipt["validation"])
    assert state["locked_candidate"] is None and len(state["attempts"]) == 3
    assert all(
        a["phase"] == "validation" and a["outcome"] == "succeeded" for a in state["attempts"]
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
