"""Synthetic validation paths are observations, never an extra selection step.

@author cylovelife
"""

import hashlib
import json
from copy import deepcopy
from decimal import ROUND_DOWN, Decimal, localcontext
from pathlib import Path

import pytest
from research_loop_fixture import make_fixture

from quant_agent.application.research.controlled_loop import ResearchLoop, register
from quant_agent.application.research.loop_account import evaluate_account
from quant_agent.application.research.model_selection import LONG_SCHEMES
from quant_agent.domain.research.behavior import summarize_behavior
from quant_agent.domain.research.decision import CandidateEvidence
from quant_agent.domain.trading.execution import policy_from_definition

DAYS = ("2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06")
SCHEMES = ["default", "quality_first", "valuation_first"]
LAYERS = ("submitted_orders", "execution_results", "positions", "net_assets")


def test_validation_paths_and_replay_without_test_artifact(tmp_path, monkeypatch):
    path = make_fixture(tmp_path / "input")
    manifest = json.loads(path.read_text())
    Path(manifest["test"]["path"]).unlink()
    registry = tmp_path / "registry.db"
    eid = register(registry, path)["experiment_id"]
    loop = ResearchLoop(registry)
    receipt = loop.validate(eid)
    summary = receipt["behavior_summary"]
    decision = receipt["scientific_decision"]["candidates"]
    assert receipt["research_state"] == "validation_complete"
    assert receipt["promotion_allowed"] is False and receipt["independent_new_samples"] == 0
    assert [item["verdict"] for item in decision] == [
        "rejected",
        "eligible_for_locked_test",
        "rejected",
    ]
    assert summary["status"] == "comparable"
    assert summary["version"] == 1 and summary["phase"] == "validation"
    assert summary["evidence_kind"] == "synthetic" and summary["candidate_count"] == 3
    assert summary["baseline"] == {"scheme": "default", "candidate_id": decision[0]["candidate_id"]}
    assert set(summary["layers"]) == set(LAYERS)
    for key, layer in summary["layers"].items():
        assert layer["distinct_paths"] == 2
        assert layer["groups"] == [["default", "valuation_first"], ["quality_first"]]
        assert layer["first_difference_vs_default"] == {
            "default": None,
            "quality_first": DAYS[2] if key == "net_assets" else DAYS[1],
            "valuation_first": None,
        }
    metrics = summary["candidates"]
    assert [item["scheme"] for item in metrics] == SCHEMES
    assert [item["candidate_id"] for item in metrics] == [d["candidate_id"] for d in decision]
    for i, (row, attempt) in enumerate(zip(metrics, receipt["validation"], strict=True)):
        account = attempt["details"]["accounts"][0]
        assert "behavior_summary" not in attempt["details"]
        assert account["total_return"] is None and account["curve"][1]["net_assets"] == "9998.99"
        assert account["orders"][0]["order"]["code"] == ("600001" if i == 1 else "600002")
        assert account["orders"][0]["filled_quantity"] == 100
        assert row["end_net_assets"] == ("10018.99" if i == 1 else "9978.99")
        assert row["excess_net_assets_vs_default"] == ("40.00" if i == 1 else "0.00")
        assert row["mean_close_exposure"] == ("0.07680550" if i == 1 else "0.07395597")
        assert row["peak_close_exposure"] == ("0.10330383" if i == 1 else "0.09951005")
        assert row["flat_days"] == 1
        assert row["order_counts"] == {"filled": 1, "unfilled": 0, "rejected": 0}
        assert row["fees"] == "5.01" and row["slippage_cost"] == "1.00"
        assert Decimal(row["turnover_over_initial_cash"]) == Decimal(
            "0.1011" if i == 1 else "0.0991"
        )

    # Rebuild from managed results, even with neither phase artifact present.
    Path(manifest["validation"]["path"]).unlink()
    monkeypatch.setattr(ResearchLoop, "_evaluate", lambda *args: pytest.fail("worker rerun"))
    restarted = ResearchLoop(registry)
    replay = restarted.validate(eid)
    assert all(a["replayed"] for a in replay["validation"])
    assert replay["behavior_summary"] == summary
    assert replay["scientific_decision"] == receipt["scientific_decision"]
    state = restarted.status(eid)
    assert "behavior_summary" not in state
    assert state["locked_candidate"] is None and len(state["attempts"]) == 3
    assert all(
        a["phase"] == "validation" and "behavior_summary" not in a["result_json"]
        for a in state["attempts"]
    )
    with monkeypatch.context() as context:
        context.setattr(
            "quant_agent.application.research.experiments.code_signature", lambda: "drift"
        )
        with pytest.raises(ValueError, match="code or environment"):
            restarted.validate(eid)
    (Path(state["identity"]["snapshot_path"]) / "bars.json").write_text("corrupt")
    with pytest.raises(ValueError, match="integrity"):
        restarted.validate(eid)


def test_replay_uses_worker_decimal_precision_for_nonterminating_turnover(tmp_path):
    path = make_fixture(tmp_path / "input")
    manifest = json.loads(path.read_text())
    manifest.update(initial_cash="10001.00", candidates=["default"])
    manifest["budget"].update(max_candidates=1, max_attempts=2)
    Path(manifest["test"]["path"]).unlink()
    path.write_text(json.dumps(manifest))
    registry = tmp_path / "registry.db"
    eid = register(registry, path)["experiment_id"]
    loop = ResearchLoop(registry)
    first = loop.validate(eid)
    assert first["behavior_summary"]["status"] == "comparable"
    with localcontext(prec=32, rounding=ROUND_DOWN):
        replay = loop.validate(eid)
    assert replay["validation"][0]["replayed"]
    assert replay["behavior_summary"] == first["behavior_summary"]
    assert len(loop.registry.inspect(eid)["attempts"]) == 1


@pytest.fixture(scope="module")
def accounts(tmp_path_factory):
    manifest = json.loads(make_fixture(tmp_path_factory.mktemp("accounts")).read_text())
    data = json.loads(Path(manifest["validation"]["path"]).read_text())
    candidate = {"scheme": "default", "weights": LONG_SCHEMES["default"]}
    policy = manifest["policy"]
    # Force one rotation with a sale followed by a purchase on the same open.
    for row in data["rows"]:
        if row["date"] >= DAYS[1]:
            row["factors"] = {k: 100 - v for k, v in row["factors"].items()}
    traded = evaluate_account(data, candidate, policy, "10000.00")
    rejected = evaluate_account(data, candidate, policy, "100.00")
    return traded, rejected, policy_from_definition(policy)


def compare(accounts, change, *, flat=False, cash=None):
    """Perturb a copy of genuine synthetic receipts at the pure domain boundary."""
    base, rejected, policy = accounts
    pair = [deepcopy(rejected if flat else base) for _ in range(2)]
    pair[1]["scheme"] = "quality_first"
    change(*pair)
    candidates = [
        CandidateEvidence(
            f"id-{i}",
            scheme,
            len(a["curve"]),
            sum(o["status"] == "filled" for o in a["orders"]),
            Decimal(a["net_assets"]),
        )
        for i, (scheme, a) in enumerate(zip(SCHEMES, pair))
    ]
    before = deepcopy(pair)
    summary = summarize_behavior(
        candidates,
        pair,
        sessions=DAYS,
        initial_cash=Decimal(cash if cash is not None else 100 if flat else 10000),
        policy_id=policy.policy_id,
        policy_version=policy.version,
    )
    assert pair == before
    return summary


def test_ids_lots_and_decimal_spelling_do_not_change_economic_paths(accounts):
    def change(_, other):
        result = other["orders"][0]
        result.update(order_id="new", replayed=True, elapsed_seconds=999)
        result["order"]["order_id"] = "new"
        result["fill_price"] += "0"
        other["curve"][1]["positions"][0]["lots"][0]["source_order_id"] = "new"
        other["curve"][1]["net_assets"] += "0"

    summary = compare(accounts, change)
    for layer in summary["layers"].values():
        assert layer["groups"] == [SCHEMES[:2]]
        assert layer["first_difference_vs_default"] == dict.fromkeys(SCHEMES[:2])


def test_same_day_submission_order_preserved_and_both_sides_counted(accounts):
    def change(_, other):
        buy, sell, rebuy = other["orders"]
        assert sell["execution_date"] == rebuy["execution_date"] == DAYS[2]
        other["orders"] = [buy, rebuy, sell]

    summary = compare(accounts, change)
    layers = summary["layers"]
    for key in ("submitted_orders", "execution_results"):
        assert layers[key]["first_difference_vs_default"]["quality_first"] == DAYS[2]
    assert layers["positions"]["distinct_paths"] == layers["net_assets"]["distinct_paths"] == 1
    assert (
        Decimal(summary["candidates"][1]["turnover_over_initial_cash"])
        == sum(Decimal(o["notional"]) for o in accounts[0]["orders"]) / 10000
    )


def test_first_difference_is_not_a_terminal_comparison(accounts):
    def change(_, other):
        other["curve"][2].update(
            market_value="1000.00", net_assets=str(Decimal(other["curve"][2]["cash"]) + 1000)
        )

    summary = compare(accounts, change)
    assert summary["candidates"][1]["excess_net_assets_vs_default"] == "0.00"
    assert (
        summary["layers"]["net_assets"]["first_difference_vs_default"]["quality_first"] == DAYS[2]
    )
    assert summary["layers"]["positions"]["distinct_paths"] == 1


@pytest.mark.parametrize("difference", [{"market": "other"}, {"quantity": 200}])
def test_position_order_is_canonical_but_market_and_quantity_matter(accounts, difference):
    def change(base, other):
        for a in (base, other):
            for point in a["curve"][1:]:
                point["positions"].append({"market": "cn", "code": "600003", "quantity": 100})
        for point in other["curve"][1:]:
            point["positions"].reverse()
        other["curve"][2]["positions"][0].update(difference)

    layer = compare(accounts, change)["layers"]["positions"]
    assert layer["first_difference_vs_default"]["quality_first"] == DAYS[2]


def test_rejection_and_unfilled_reasons_are_distinct_even_when_always_flat(accounts):
    def change(base, other):
        base["orders"][1].update(status="unfilled", reason="suspended")
        other["orders"][1].update(status="unfilled", reason="opening_capacity_insufficient")
        other["orders"][2].update(status="unfilled", reason="suspended")

    summary = compare(accounts, change, flat=True)
    layers = summary["layers"]
    assert layers["submitted_orders"]["distinct_paths"] == 1
    assert layers["execution_results"]["first_difference_vs_default"]["quality_first"] == DAYS[2]
    assert layers["positions"]["distinct_paths"] == layers["net_assets"]["distinct_paths"] == 1
    metric = summary["candidates"][1]
    assert metric["flat_days"] == 4
    assert metric["order_counts"] == {"filled": 0, "rejected": 1, "unfilled": 2}
    assert metric["mean_close_exposure"] == metric["peak_close_exposure"] == "0.00000000"
    assert metric["fees"] == metric["slippage_cost"] == "0.00"


def test_no_requests_and_different_requests_can_have_identical_positions(accounts):
    def change(base, other):
        base["orders"] = []
        other["orders"][0]["order"]["limit_price"] = "10.00"

    summary = compare(accounts, change, flat=True)
    assert summary["candidates"][0]["order_counts"] == {"filled": 0, "rejected": 0, "unfilled": 0}
    assert (
        summary["layers"]["submitted_orders"]["first_difference_vs_default"]["quality_first"]
        == DAYS[1]
    )
    assert summary["layers"]["positions"]["distinct_paths"] == 1


@pytest.mark.parametrize("change", [{"limit_price": "10.00"}, {"quantity": 200}])
def test_request_terms_distinguish_otherwise_identical_rejections(accounts, change):
    def modify(_, other):
        other["orders"][1]["order"].update(change)

    layers = compare(accounts, modify, flat=True)["layers"]
    assert layers["submitted_orders"]["first_difference_vs_default"]["quality_first"] == DAYS[2]
    assert layers["execution_results"]["distinct_paths"] == 1


@pytest.mark.parametrize(
    "mutate,reason",
    [
        (lambda a: a["curve"].pop(), "calendar_mismatch"),
        (lambda a: a["curve"][1].update(date=DAYS[0]), "calendar_mismatch"),
        (lambda a: a["curve"][0].pop("date"), "missing_field:date"),
        (lambda a: a["curve"][2].update(net_assets="0.00"), "nonpositive_net_assets"),
        (lambda a: a["curve"][0].update(cash="50", net_assets="50"), "initial_cash_mismatch"),
        (lambda a: a["curve"][2].update(market_value="NaN"), "invalid_amount"),
        (lambda a: a["curve"][1].update(cumulative_fees="NaN"), "invalid_amount"),
        (lambda a: a["curve"][1].update(cumulative_fees="0.00"), "cumulative_fees_mismatch"),
        (lambda a: a["orders"][0].update(price_adjust="qfq"), "valuation_mismatch"),
        (lambda a: a.update(fees="Infinity"), "invalid_amount"),
        (lambda a: a.update(turnover_over_initial_cash=None), "invalid_amount"),
        (lambda a: a.update(reconciled=False), "unreconciled_account"),
        (lambda a: a["curve"][2].pop("positions"), "missing_field:positions"),
        (lambda a: a["orders"][0].update(policy_id="other"), "execution_policy_mismatch"),
        (lambda a: a["orders"][0].update(policy_version="other"), "execution_policy_mismatch"),
        (lambda a: a["orders"][0].update(execution_version="other"), "execution_policy_mismatch"),
        (lambda a: a["orders"][0]["order"].update(signal_date=DAYS[2]), "order_calendar_mismatch"),
        (lambda a: a["orders"][0].pop("reason"), "missing_field:reason"),
        (lambda a: a["orders"][0]["fees"].pop("total"), "missing_field:total"),
        (lambda a: a.update(slippage_cost="0.00"), "account_cost_mismatch"),
    ],
)
def test_partial_diagnostics_do_not_claim_equality_or_supply_zeroes(accounts, mutate, reason):
    summary = compare(accounts, lambda _, other: mutate(other))
    assert summary["status"] == "not_comparable"
    assert summary["reason"] == reason and summary["scheme"] == "quality_first"
    assert "layers" not in summary and "candidates" not in summary


def test_nonpositive_capital_is_not_a_denominator(accounts):
    assert compare(accounts, lambda *_: None, cash=0)["reason"] == "invalid_initial_cash"


@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong_scheme", "nonfinite_score"])
def test_invalid_managed_evidence_still_fails_closed(tmp_path, monkeypatch, accounts, fault):
    path = make_fixture(tmp_path / "input")
    registry = tmp_path / "registry.db"
    eid = register(registry, path)["experiment_id"]
    loop = ResearchLoop(registry)

    def broken_worker(eid, phase, definitions):
        account = deepcopy(accounts[0])
        account["scheme"] = definitions[0]["scheme"]
        if fault == "wrong_scheme":
            account["scheme"] = "quality_first"
        if fault == "nonfinite_score":
            account["net_assets"] = "NaN"
        count = {"missing": 0, "duplicate": 2}.get(fault, 1)
        manifest = json.loads(path.read_text())
        return {
            "accounts": [account] * count,
            "candidates": definitions,
            "artifact_sha256": manifest[phase]["sha256"],
            "phase": phase,
            "protocol": manifest["format"],
        }

    monkeypatch.setattr(loop, "_evaluate", broken_worker)
    for operation in (loop.validate, loop.lock):
        with pytest.raises(
            ValueError, match="managed validation account|nonfinite validation score"
        ):
            operation(eid)
    assert loop.registry.inspect(eid)["locked_candidate"] is None


def test_equal_profit_tie_uses_declaration_order_even_with_missing_diagnostics(
    tmp_path, monkeypatch
):
    path = make_fixture(tmp_path / "input")
    manifest = json.loads(path.read_text())
    manifest["candidates"] = ["valuation_first", "default", "quality_first"]
    artifact = Path(manifest["validation"]["path"])
    data = json.loads(artifact.read_text())
    for row in data["rows"]:
        if row["code"] == "600002":
            same_day = next(
                item
                for item in data["rows"]
                if item["code"] == "600001" and item["date"] == row["date"]
            )
            row.update(open=same_day["open"], close=same_day["close"])
    artifact.write_text(json.dumps(data))
    manifest["validation"]["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    registry = tmp_path / "registry.db"
    eid = register(registry, path)["experiment_id"]
    loop = ResearchLoop(registry)
    receipt = loop.validate(eid)
    summary = receipt["behavior_summary"]
    assert summary["baseline"]["scheme"] == "default"
    assert summary["layers"]["net_assets"]["distinct_paths"] == 1
    assert summary["layers"]["positions"]["distinct_paths"] == 2
    assert all(
        c["verdict"] == "eligible_for_locked_test"
        for c in receipt["scientific_decision"]["candidates"]
    )

    # A shared gap is invisible to pairwise calendar checks. Keep the original
    # coverage verdict, but never claim equality on these shortened paths.
    managed = loop.registry.managed_result

    def truncated(*args):
        result = managed(*args)
        result["accounts"][0]["curve"].pop(2)
        return result

    monkeypatch.setattr(loop.registry, "managed_result", truncated)
    partial = loop.validate(eid)
    assert partial["behavior_summary"]["reason"] == "calendar_mismatch"
    assert partial["scientific_decision"]["verdict"] == "insufficient_evidence"
    assert partial["research_state"] == "stopped_no_eligible_candidate"

    def missing_detail(*args):
        result = managed(*args)
        result["accounts"][0]["curve"][2].pop("positions")
        return result

    monkeypatch.setattr(loop.registry, "managed_result", missing_detail)
    incomplete = loop.validate(eid)
    assert incomplete["behavior_summary"]["reason"] == "missing_field:positions"
    assert incomplete["scientific_decision"] == receipt["scientific_decision"]
    assert incomplete["research_state"] == receipt["research_state"]
    locked = loop.lock(eid)
    assert locked["scheme"] == "valuation_first" and "behavior_summary" not in locked
