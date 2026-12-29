"""One finite synthetic research entry: validate, lock, then single-use test.

@author cylovelife
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from quant_agent.application.research.experiments import (
    _CONTROLLED_REGISTRATION,
    CONTROLLED_FORMAT,
    ExperimentRegistry,
    controlled_attempt_id,
)
from quant_agent.application.research.loop_data import (
    InsufficientDataError,
    check_phase,
    positive_cents,
    read_artifact,
    snapshot_frames,
)
from quant_agent.application.research.model_selection import FACTORS_CORE, LONG_SCHEMES
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.research.behavior import summarize_behavior
from quant_agent.domain.research.decision import (
    CandidateEvidence,
    ScientificPolicy,
    judge_candidate,
)
from quant_agent.domain.research.decision_trace import (
    RESULT_VERSION,
    TARGET_QUANTITY,
    summarize_decisions,
)
from quant_agent.domain.research.perturbation import SellCapacity, summarize_perturbation
from quant_agent.domain.research.sizing import BUDGET_RESULT_VERSION, EntryBudget, RawPrices
from quant_agent.domain.research.sizing_comparison import summarize_sizing
from quant_agent.domain.research.validation import configured_boundaries
from quant_agent.domain.trading.execution import policy_from_definition
from quant_agent.infrastructure.persistence.snapshots import Frames, publish_snapshot
from quant_agent.runtime.paths import SOURCE_ROOT

FORMAT = CONTROLLED_FORMAT


def _check_protocol(manifest: dict) -> None:
    """Validate the frozen contract without opening either phase artifact."""
    if set(manifest) - {"sizing_comparison", "execution_perturbation"} != {
        "format",
        "validation",
        "test",
        "split",
        "candidates",
        "policy",
        "initial_cash",
        "budget",
        "scientific_policy",
    }:
        raise ValueError("unknown or missing research manifest fields")
    ScientificPolicy.parse(manifest["scientific_policy"])
    if (
        manifest["format"] != FORMAT
        or configured_boundaries({"temporal_validation": manifest["split"]}) is None
    ):
        raise ValueError("synthetic protocol with completed frozen dates required")
    names = manifest["candidates"]
    if (
        not isinstance(names, list)
        or not names
        or len(set(names)) != len(names)
        or "default" not in names
    ):
        raise ValueError("unique finite candidates including default required")
    if any(name not in LONG_SCHEMES for name in names):
        raise ValueError("only built-in long weight schemes supported")
    cash = positive_cents(
        manifest["initial_cash"], "positive cent-aligned initial cash string required"
    )
    policy = policy_from_definition(manifest["policy"])
    profile = policy.profile("cn_mainboard")
    if (
        profile is None
        or type(profile.buy_lot) is not int
        or type(profile.settlement_days) is not int
    ):
        raise ValueError("mainboard execution policy required")
    if "sizing_comparison" in manifest:
        EntryBudget.parse(manifest["sizing_comparison"], cash, policy)
    if "execution_perturbation" in manifest:
        point = SellCapacity.parse(manifest["execution_perturbation"])
        if (
            point.scheme not in names
            or (point.arm == "entry_budget" and "sizing_comparison" not in manifest)
            or not manifest["split"]["validation_start"]
            < point.execution_date
            < manifest["split"]["test_start"]
        ):
            raise ValueError("perturbation must target a declared arm and validation session")
    if policy.effective_from > manifest["split"]["validation_start"]:
        raise ValueError("policy must be effective before validation")
    for phase in ("validation", "test"):
        artifact = manifest[phase]
        if set(artifact) != {"path", "sha256"} or not re.fullmatch(
            r"[0-9a-f]{64}", artifact["sha256"]
        ):
            raise ValueError("explicit artifact path and SHA-256 required")
        if not isinstance(artifact["path"], str) or not artifact["path"]:
            raise ValueError("explicit phase path required")
    if any(manifest["validation"][key] == manifest["test"][key] for key in ("path", "sha256")):
        raise ValueError("protocol validation and test artifacts must be separate")
    budget = manifest["budget"]
    if set(budget) != {"max_candidates", "max_attempts", "max_attempt_seconds"} or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in budget.values()
    ):
        raise ValueError("positive integer budget required")
    if budget["max_candidates"] != len(names) or budget["max_attempts"] != len(names) + 1:
        raise ValueError("budget must cover exactly the declared candidates and one test")


def _spec(manifest: dict, instruments: list[dict]) -> dict:
    policy = policy_from_definition(manifest["policy"])
    return {
        "universe": sorted([[item["market"], item["code"], "raw"] for item in instruments]),
        "parameters": {
            "protocol": manifest,
            "definitions": [
                {"scheme": name, "weights": LONG_SCHEMES[name]} for name in manifest["candidates"]
            ],
            "instruments": instruments,
            "selection": "eligible_then_max_validation_net_assets_then_declared_order",
            "top_k": 1,
            "quantity": TARGET_QUANTITY,
        },
        "features": FACTORS_CORE,
        "label": {
            "name": "synthetic_net_assets",
            "decision": "previous_close_to_next_open",
            "fitted_model": False,
        },
        "cost": {"policy_id": policy.policy_id, "policy": manifest["policy"]},
        "split": manifest["split"],
        "seed": 0,
        "budget": manifest["budget"],
    }


def _check_capacity(point: SellCapacity, data: dict) -> None:
    if point.execution_date not in data["sessions"][2:]:
        raise ValueError("perturbation requires an opening after the first possible purchase")
    row = next(
        (r for r in data["rows"] if (r["date"], r["code"]) == (point.execution_date, point.code)),
        None,
    )
    if row is None:
        raise ValueError("perturbation must target a registered instrument")
    facts = row["facts"]
    original = facts["opening_capacity"]
    if (
        type(original) is not int
        or original < 0
        or facts["capacity_kind"] not in ("assumed", "observed")
    ):
        raise InsufficientDataError("perturbation requires known opening capacity")
    if point.opening_capacity >= original:
        raise ValueError("perturbation must reduce opening capacity")


def _check_paths(registry: Path, manifest: dict) -> None:
    """Check path aliases by metadata only, including SQLite companion files."""
    paths = [registry, *(Path(str(registry) + suffix) for suffix in ("-journal", "-wal", "-shm"))]
    for phase in ("validation", "test"):
        path = Path(manifest[phase]["path"])
        for other in paths:
            if path == other or (other.exists() and path.exists() and other.samefile(path)):
                raise ValueError("registry and phase artifacts must be separate")
        paths.append(path)


def register(registry_path: Path, manifest_path: Path) -> dict:
    """Freeze finite candidates and an opaque test digest without reading the test."""
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    _check_protocol(manifest)
    for phase in ("validation", "test"):
        artifact = manifest[phase]
        artifact["path"] = str((manifest_path.parent / artifact["path"]).resolve())
    _check_protocol(manifest)
    registry_path = Path(registry_path).resolve()
    _check_paths(registry_path, manifest)
    ExperimentRegistry.check_controlled_artifacts(registry_path, manifest)
    data = read_artifact(manifest["validation"])
    check_phase(data, "validation", manifest["split"])
    if "execution_perturbation" in manifest:
        _check_capacity(SellCapacity.parse(manifest["execution_perturbation"]), data)
    frames = snapshot_frames(data)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = publish_snapshot(frames, registry_path.parent / "research-loop-snapshots")
    spec = _spec(manifest, data["instruments"])
    definitions = spec["parameters"]["definitions"]
    # Publish a complete new registry atomically; retries reuse the immutable one.
    if not registry_path.exists():
        with TemporaryDirectory(
            prefix=".loop-registration-", dir=registry_path.parent
        ) as directory:
            staged = ExperimentRegistry.create(Path(directory) / "registry.db")
            result = staged.register(snapshot, spec, _registration_token=_CONTROLLED_REGISTRATION)
            for definition in definitions:
                staged.add_candidate(result["experiment_id"], definition)
            try:
                os.link(staged.path, registry_path)
            except FileExistsError:
                pass
    registry = ExperimentRegistry(registry_path)
    result = registry.register(snapshot, spec, _registration_token=_CONTROLLED_REGISTRATION)
    for definition in definitions:
        registry.add_candidate(result["experiment_id"], definition)
    return result


def _managed_account(result: dict, key: str, scheme: str) -> dict:
    reported = result.get(key)
    if (
        not isinstance(reported, list)
        or len(reported) != 1
        or not isinstance(reported[0], dict)
        or reported[0].get("scheme") != scheme
    ):
        raise ValueError("managed validation account differs from frozen candidate")
    return reported[0]


def _managed_perturbation(result: dict, protocol: dict, scheme: str, policy_id: str) -> dict | None:
    point = protocol.get("execution_perturbation")
    if not point or point["scheme"] != scheme:
        if "perturbed_account" in result:
            raise ValueError("unexpected perturbed account")
        return None
    account = result.get("perturbed_account")
    sized = point["arm"] == "entry_budget"
    if (
        not isinstance(account, dict)
        or account.get("scheme") != scheme
        or canonical_json(account.get("execution_perturbation")) != canonical_json(point)
        or account.get("policy_id") != policy_id
        or account.get("promotion_allowed") is not False
        or type(account.get("independent_new_samples")) is not int
        or account["independent_new_samples"] != 0
        or "total_return" not in account
        or account["total_return"] is not None
        or account.get("corporate_action_coverage") != "unverified"
        or type(account.get("result_version")) is not int
        or account["result_version"] != (BUDGET_RESULT_VERSION if sized else RESULT_VERSION)
        or ("sizing_comparison" in account) != sized
        or (sized and account["sizing_comparison"] != protocol["sizing_comparison"])
    ):
        raise ValueError("managed perturbed account differs from frozen intent")
    return account


def _evidence(cid: str, account: dict) -> CandidateEvidence:
    score = Decimal(account["net_assets"])
    if not score.is_finite():
        raise ValueError("nonfinite validation score")
    return CandidateEvidence(
        cid,
        account["scheme"],
        len(account["curve"]),
        sum(order["status"] == "filled" for order in account["orders"]),
        score,
    )


class ResearchLoop:
    """Only built-in, frozen candidate execution; no code, account or data adapter hooks."""

    def __init__(self, registry_path: Path):
        self.registry = ExperimentRegistry(registry_path)

    @staticmethod
    def attempt_id(eid: str, cid: str, phase: str) -> str:
        return controlled_attempt_id(eid, cid, phase)

    def _context(self, eid: str) -> tuple[dict, dict, list[dict]]:
        self.registry.require_controlled_registration(eid)
        state = self.registry.inspect(eid)
        parameters = state["identity"]["parameters"]
        protocol = parameters.get("protocol", {})
        if protocol.get("format") != FORMAT:
            raise ValueError("not a synthetic controlled research registration")
        _check_protocol(protocol)
        expected_spec = _spec(protocol, parameters["instruments"])
        if any(state["identity"][key] != value for key, value in expected_spec.items()):
            raise ValueError("frozen identity differs from controlled protocol")
        if any(not Path(protocol[phase]["path"]).is_absolute() for phase in ("validation", "test")):
            raise ValueError("frozen phase paths must be absolute")
        definitions = parameters["definitions"]
        expected = {digest(canonical_json(item)): item for item in definitions}
        actual = {
            item["candidate_id"]: json.loads(item["definition_json"])
            for item in state["candidates"]
        }
        if actual != expected:
            raise ValueError("candidate universe differs from frozen protocol")
        return state, protocol, definitions

    def _evaluate(self, eid: str, phase: str, definitions: list[dict]) -> dict:
        _, protocol, _ = self._context(eid)
        started = time.monotonic()
        parameters = self.registry.inspect(eid)["identity"]["parameters"]
        payload = {
            "artifact": protocol[phase],
            "phase": phase,
            "split": protocol["split"],
            "instruments": parameters["instruments"],
            "candidates": definitions,
            "policy": protocol["policy"],
            "initial_cash": protocol["initial_cash"],
        }
        if phase == "validation" and "sizing_comparison" in protocol:
            payload["sizing_comparison"] = protocol["sizing_comparison"]
        point = protocol.get("execution_perturbation")
        if phase == "validation" and point and definitions[0]["scheme"] == point["scheme"]:
            payload["execution_perturbation"] = point
        timeout = protocol["budget"]["max_attempt_seconds"] - (time.monotonic() - started)
        if timeout <= 0:
            raise TimeoutError("phase preparation exceeded budget")
        # Explicit source path and empty workspace: no existing runtime state/config.
        with TemporaryDirectory(prefix="synthetic-research-worker-") as directory:
            env = {
                key: value
                for key, value in os.environ.items()
                if key in {"PATH", "SYSTEMROOT", "LANG"}
            }
            env.update(
                PYTHONPATH=str(SOURCE_ROOT / "src"),
                QUANT_AGENT_HOME=directory,
                TMPDIR=directory,
                TMP=directory,
                TEMP=directory,
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
            )
            completed = subprocess.run(
                [sys.executable, "-m", "quant_agent.entrypoints.research_loop", "--worker"],
                input=canonical_json(payload).decode(),
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
                cwd=directory,
                env=env,
            )
        result = json.loads(completed.stdout)
        if completed.returncode:
            message = "phase worker failed: " + result.get("error", "unknown error")
            if result.get("error_type") == InsufficientDataError.__name__:
                raise InsufficientDataError(message)
            raise ValueError(message)
        return {
            **result,
            "protocol": FORMAT,
            "artifact_sha256": protocol[phase]["sha256"],
            "phase": phase,
            "promotion_allowed": False,
            "independent_new_samples": 0,
        }

    def validate(self, eid: str) -> dict:
        state, _, definitions = self._context(eid)
        if state["locked_candidate"] is not None:
            raise ValueError("validation search is closed after lock")
        results = []
        for definition in definitions:
            cid = digest(canonical_json(definition))
            result = self.registry.run_attempt(
                eid,
                cid,
                self.attempt_id(eid, cid, "validation"),
                "validation",
                lambda definition=definition: self._evaluate(eid, "validation", [definition]),
            )
            results.append(result)
            if result["outcome"] != "succeeded":
                if result["details"].get("error_type") == InsufficientDataError.__name__:
                    raise InsufficientDataError(
                        "previous validation failed; no automatic retry: "
                        + result["details"]["error"]
                    )
                raise ValueError("previous validation failed; no automatic retry")
            _, frames = self.registry.managed_result_with_snapshot(
                eid, cid, self.attempt_id(eid, cid, "validation"), "validation"
            )
        review, _ = self._validation_review(eid, frames=frames)
        return {"validation": results, **review}

    def _validation_review(
        self, eid: str, *, frames: Frames | None = None
    ) -> tuple[dict, tuple[str, dict] | None]:
        """Derive a decision from immutable managed validation evidence only."""
        state, protocol, definitions = self._context(eid)
        evidence = []
        accounts = []
        paired = []
        perturbed = None
        policy_id = state["identity"]["cost"]["policy_id"]
        for definition in definitions:
            cid = digest(canonical_json(definition))
            result = self.registry.managed_result(
                eid, cid, self.attempt_id(eid, cid, "validation"), "validation"
            )
            if (result.get("protocol"), result.get("phase"), result.get("artifact_sha256")) != (
                FORMAT,
                "validation",
                protocol["validation"]["sha256"],
            ) or result.get("candidates") != [definition]:
                raise ValueError("managed validation differs from frozen intent")
            account = _managed_account(result, "accounts", definition["scheme"])
            if (
                "execution_perturbation" in account
                or "sizing_comparison" in account
                or account.get("result_version") == BUDGET_RESULT_VERSION
            ):
                raise ValueError("alternate account cannot replace fixed account")
            if "sizing_comparison" in protocol:
                other = _managed_account(result, "budget_accounts", definition["scheme"])
                if (
                    "execution_perturbation" in other
                    or other.get("sizing_comparison") != protocol["sizing_comparison"]
                    or type(other.get("result_version")) is not int
                    or other.get("result_version") != BUDGET_RESULT_VERSION
                    or other.get("policy_id") != policy_id
                ):
                    raise ValueError("managed budget account differs from frozen sizing or cost")
                paired.append(other)
            elif "budget_accounts" in result:
                raise ValueError("unexpected budget accounts")
            alternate = _managed_perturbation(result, protocol, definition["scheme"], policy_id)
            if alternate is not None:
                perturbed = alternate
            accounts.append(account)
            evidence.append(_evidence(cid, account))
        baseline = next(item.net_assets for item in evidence if item.scheme == "default")
        policy = ScientificPolicy.parse(protocol["scientific_policy"])
        decisions = [
            judge_candidate(
                item,
                initial_cash=Decimal(protocol["initial_cash"]),
                default_net_assets=baseline,
                policy=policy,
            )
            for item in evidence
        ]
        eligible = [
            (item.net_assets, item.candidate_id, definition)
            for item, definition, decision in zip(evidence, definitions, decisions)
            if decision["verdict"] == "eligible_for_locked_test"
        ]
        verdict = (
            "eligible_for_locked_test"
            if eligible
            else (
                "insufficient_evidence"
                if any(item["verdict"] == "insufficient_evidence" for item in decisions)
                else "rejected"
            )
        )
        review = {
            "research_state": "validation_complete"
            if eligible
            else "stopped_no_eligible_candidate",
            "scientific_decision": {
                "verdict": verdict,
                "policy": policy.definition(),
                "candidates": decisions,
                "evidence_kind": "synthetic",
                "statistical_significance": "not_assessed",
            },
            "promotion_allowed": False,
            "independent_new_samples": 0,
        }
        winner = max(eligible, key=lambda item: item[0])[1:] if eligible else None
        if state["locked_candidate"] is not None and (
            winner is None or state["locked_candidate"] != winner[0]
        ):
            raise ValueError("lock does not match managed validation winner")
        if frames is not None:
            # Anchor even jointly truncated curves to the checked registration snapshot.
            sessions = tuple(next(iter(frames.values()))["date"].dt.strftime("%Y-%m-%d"))
            cash = Decimal(protocol["initial_cash"])
            shared = {
                "sessions": sessions,
                "initial_cash": cash,
                "policy_id": policy_id,
                "policy_version": protocol["policy"]["version"],
            }
            review["behavior_summary"] = summarize_behavior(evidence, accounts, **shared)
            review["decision_summary"] = summarize_decisions(
                definitions,
                accounts,
                sessions=sessions,
                universe={(market, code) for market, code, _ in state["identity"]["universe"]},
                factors=set(state["identity"]["features"]),
                behavior=review["behavior_summary"],
            )
            if paired or perturbed is not None:
                prices = {
                    (day.strftime("%Y-%m-%d"), code): RawPrices(
                        Decimal(str(opening)), Decimal(str(close))
                    )
                    for (_, code, _), frame in frames.items()
                    for day, opening, close in frame[["date", "open", "close"]].itertuples(
                        index=False, name=None
                    )
                }
            budget = None
            if paired:
                budget = EntryBudget.parse(
                    protocol["sizing_comparison"], cash, policy_from_definition(protocol["policy"])
                )
                review["sizing_summary"] = summarize_sizing(
                    accounts,
                    paired,
                    budget=budget,
                    initial_cash=cash,
                    prices=prices,
                    decisions=review["decision_summary"],
                    behavior=review["behavior_summary"],
                    budget_behavior=summarize_behavior(evidence, paired, **shared),
                )
            if perturbed is not None:
                point = SellCapacity.parse(protocol["execution_perturbation"])
                index = protocol["candidates"].index(point.scheme)
                sized = point.arm == "entry_budget"
                review["perturbation_summary"] = summarize_perturbation(
                    point,
                    (paired if sized else accounts)[index],
                    perturbed,
                    candidate_id=evidence[index].candidate_id,
                    reference_summary=review["sizing_summary" if sized else "decision_summary"],
                    budget=budget if sized else None,
                    prices=prices,
                    **shared,
                )
        return review, winner

    def status(self, eid: str) -> dict:
        state, _, _ = self._context(eid)
        for item in state["attempts"]:
            if item["attempt_id"] != self.attempt_id(eid, item["candidate_id"], item["phase"]):
                raise ValueError("attempt differs from managed intent")
        completed = {
            item["candidate_id"]
            for item in state["attempts"]
            if item["phase"] == "validation" and item["outcome"] == "succeeded"
        }
        if completed != {item["candidate_id"] for item in state["candidates"]}:
            if state["locked_candidate"] is not None:
                raise ValueError("lock requires complete managed validation")
            return {**state, "research_state": "validation_incomplete", "scientific_decision": None}
        review, winner = self._validation_review(eid)
        test = next((item for item in state["attempts"] if item["phase"] == "test"), None)
        if test is not None:
            if (
                winner is None
                or state["locked_candidate"] != winner[0]
                or test["candidate_id"] != winner[0]
            ):
                raise ValueError("test does not match managed validation winner")
            if test["outcome"] == "succeeded":
                self.registry.managed_result(eid, winner[0], test["attempt_id"], "test")
            elif test["outcome"] is not None:
                self.registry.require_managed_attempt(test["attempt_id"])
            review["research_state"] = "test_consumed"
        elif state["locked_candidate"] is not None:
            review["research_state"] = "candidate_locked"
        return {**state, **review}

    def lock(self, eid: str) -> dict:
        review, winner = self._validation_review(eid)
        if winner is None:
            return review
        cid, definition = winner
        return {
            **self.registry.lock_candidate(eid, cid),
            **review,
            "research_state": "candidate_locked",
            "scheme": definition["scheme"],
            "promotion_allowed": False,
        }

    def test(self, eid: str) -> dict:
        state, protocol, definitions = self._context(eid)
        if state["locked_candidate"] is None:
            status = self.status(eid)
            if status["research_state"] == "stopped_no_eligible_candidate":
                return {
                    key: status[key]
                    for key in (
                        "research_state",
                        "scientific_decision",
                        "promotion_allowed",
                        "independent_new_samples",
                    )
                }
            raise ValueError("test requires candidate lock")
        review, winner = self._validation_review(eid)
        if winner is None:
            return review
        cid, definition = winner
        if cid != state["locked_candidate"]:
            raise ValueError("lock does not match managed validation winner")
        baseline = next(item for item in definitions if item["scheme"] == "default")

        def operation() -> dict:
            candidates = [definition] if definition == baseline else [definition, baseline]
            result = self._evaluate(eid, "test", candidates)
            accounts = result.pop("accounts")
            return {
                **result,
                "selected": accounts[0],
                "default_baseline": accounts[-1],
                "cash_baseline": {
                    "net_assets": protocol["initial_cash"],
                    "simulated_account_return": "0",
                },
            }

        attempt_id = self.attempt_id(eid, cid, "test")
        result = self.registry.run_attempt(eid, cid, attempt_id, "test", operation)
        if result["outcome"] == "succeeded":
            # Admission/runtime checks also consume wall time. A worker that
            # finished before its timeout must still pass the full attempt gate,
            # including when an over-budget result is replayed later.
            self.registry.managed_result(eid, cid, attempt_id, "test")
        return result
