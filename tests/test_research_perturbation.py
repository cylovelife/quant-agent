"""A single known sell-capacity change, separate from screening and the locked test.

@author cylovelife
"""

import hashlib
import json
from pathlib import Path

import pytest
from research_loop_fixture import make_perturbation_fixture

from quant_agent.application.research.controlled_loop import ResearchLoop, register
from quant_agent.application.research.loop_data import InsufficientDataError

SHOCK = {
    "version": "sell_capacity_v1",
    "arm": "fixed_100",
    "scheme": "quality_first",
    "execution_date": "2026-08-05",
    "code": "600001",
    "opening_capacity": 0,
}


def fixture(tmp_path, *, budget=False, scenario="reversal", change=None, keep_test=False):
    path = make_perturbation_fixture(
        tmp_path / "fixture", scenario, "5000.00" if budget else None, keep_test=keep_test
    )
    manifest = json.loads(path.read_text())
    if change:
        artifact = Path(manifest["validation"]["path"])
        data = json.loads(artifact.read_text())
        change(manifest, data)
        artifact.write_text(json.dumps(data))
        manifest["validation"]["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        path.write_text(json.dumps(manifest))
    return path, manifest


def start(path):
    registry = path.parent.parent / "registry.db"
    eid = register(registry, path)["experiment_id"]
    return ResearchLoop(registry), eid


def test_one_failed_sale_preserves_old_position_and_changes_cash_after_recovery(
    tmp_path, monkeypatch
):
    path, protocol = fixture(tmp_path)
    loop, eid = start(path)
    protocol["execution_perturbation"]["opening_capacity"] = 99
    path.write_text(json.dumps(protocol))
    result = loop.validate(eid)
    s = result["perturbation_summary"]
    assert s["status"] == "comparable" and s["policy"] == SHOCK
    assert s["initial_cash"] == "10000.00" and "sizing_comparison" not in s
    assert s["phase"] == "validation" and s["evidence_kind"] == "synthetic"
    assert s["promotion_allowed"] is False and s["independent_new_samples"] == 0
    assert s["event"]["original_capacity"] == 10000 and s["event"]["quantity"] == 100
    assert s["event"]["reason"] == "opening_capacity_insufficient"
    assert s["event"]["skipped_buy"] == "600002"
    assert s["first_deviation_date"] == "2026-08-05"
    assert s["deviation_sessions"] == 1
    assert s["recovery_status"] == "recovered" and s["first_recovery_date"] == "2026-08-06"
    assert s["reference"] == {"cash": "8938.96", "net_assets": "9973.96", "fees": "26.04"}
    assert s["perturbed"] == {"cash": "8983.99", "net_assets": "10018.99", "fees": "5.01"}
    assert s["perturbed_minus_reference"] == {
        "cash": "45.03",
        "net_assets": "45.03",
        "fees": "-21.03",
    }
    assert [d["positions_equal"] for d in s["trajectory"]] == [True, True, False, True]
    assert s["trajectory"][2]["reference"]["code"] == "600002"
    assert s["trajectory"][2]["perturbed"]["code"] == "600001"
    original, changed, third = [v["details"] for v in result["validation"]]
    assert all("perturbed_account" not in other for other in (original, third))
    assert "perturbation_summary" not in changed
    base, alternate = changed["accounts"][0], changed["perturbed_account"]
    assert base["curve"][:2] == alternate["curve"][:2]
    assert base["orders"][0] == alternate["orders"][0]
    assert len(alternate["orders"]) == 2
    reference_sale, failed = base["orders"][1], alternate["orders"][1]
    assert reference_sale["order"] == failed["order"] and reference_sale["status"] == "filled"
    assert failed["status"] == "unfilled" and failed["filled_quantity"] == 0
    assert {**reference_sale["session_facts"], "opening_capacity": 0} == failed["session_facts"]
    event = alternate["decision_trace"]["sessions"][2]
    assert event["decision"] == base["decision_trace"]["sessions"][2]["decision"]
    assert event["submissions"][1]["not_submitted_reason"] == "position_not_closed"
    assert event["submissions"][1]["order_index"] is None
    assert alternate["curve"][2]["positions"] == alternate["curve"][1]["positions"]
    # The perturbed account made a profit in this fixture, the original did not.
    assert result["scientific_decision"]["candidates"][1]["verdict"] == "rejected"
    monkeypatch.setattr(loop, "_evaluate", lambda *args: pytest.fail("worker rerun"))
    replay = loop.validate(eid)
    assert replay["perturbation_summary"] == s
    assert all(v["replayed"] for v in replay["validation"])
    status = loop.status(eid)
    assert "perturbation_summary" not in status and len(status["attempts"]) == 3
    assert all(v["phase"] == "validation" for v in status["attempts"])


@pytest.mark.parametrize(
    "scenario,budget,days,recovery,cash,net",
    [
        ("reversal", True, 1, "2026-08-06", "132.64", "132.64"),
        ("persistent", False, 1, "2026-08-06", "20.00", "20.00"),
        ("persistent", True, 1, "2026-08-06", "89.98", "89.98"),
        ("truncated", False, 1, None, "-27.47", "12.53"),
        ("truncated", True, 1, None, "841.13", "16.13"),
        ("multi", True, 2, "2026-08-07", "92.48", "92.48"),
    ],
)
def test_recovery_counts_actual_sessions_and_requires_same_quantity(
    tmp_path, scenario, budget, days, recovery, cash, net
):
    path, _ = fixture(tmp_path, budget=budget, scenario=scenario)
    loop, eid = start(path)
    result = loop.validate(eid)
    s = result["perturbation_summary"]
    assert s["status"] == "comparable"
    assert s["policy"]["arm"] == ("entry_budget" if budget else "fixed_100")
    if budget:
        assert s["sizing_comparison"]["target_notional"] == "5000.00"
    assert s["deviation_sessions"] == days and s["first_recovery_date"] == recovery
    assert s["recovery_status"] == ("recovered" if recovery else "not_recovered")
    assert s["perturbed_minus_reference"]["cash"] == cash
    assert s["perturbed_minus_reference"]["net_assets"] == net
    if scenario == "multi":
        day = s["trajectory"][3]
        assert day["reference"]["code"] == day["perturbed"]["code"] == "600002"
        assert day["reference"]["quantity"] == 500 and day["perturbed"]["quantity"] == 400
        assert not day["positions_equal"]
    if scenario == "persistent":
        alternate = result["validation"][1]["details"]["perturbed_account"]
        assert alternate["orders"][2]["order"]["signal_date"] == "2026-08-05"
        assert alternate["orders"][2]["session_facts"]["opening_capacity"] == 10000
    if scenario == "truncated":
        assert result["research_state"] == "stopped_no_eligible_candidate"
        assert loop.test(eid)["research_state"] == "stopped_no_eligible_candidate"
        assert len(loop.status(eid)["attempts"]) == 3


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        [SHOCK, SHOCK],
        {},
        {**SHOCK, "version": "v0"},
        {**SHOCK, "arm": "entry_budget"},
        {**SHOCK, "arm": "unknown"},
        {**SHOCK, "code": ""},
        {**SHOCK, "scheme": "undeclared"},
        {**SHOCK, "execution_date": "2026-08-10"},
        {**SHOCK, "execution_date": "2026-08-03"},
        {**SHOCK, "execution_date": "20260805"},
        {**SHOCK, "execution_date": "not-a-date"},
        {**SHOCK, "side": "buy"},
        *[{**SHOCK, "opening_capacity": x} for x in (None, False, True, "0", 0.0, -1)],
    ],
)
def test_bad_perturbation_rejected_before_artifacts(tmp_path, value):
    path, manifest = fixture(tmp_path)
    Path(manifest["validation"]["path"]).unlink()
    manifest["execution_perturbation"] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="perturbation"):
        start(path)
    assert not (tmp_path / "registry.db").exists()


def target_row(data, day="2026-08-05"):
    return next(r for r in data["rows"] if r["date"] == day and r["code"] == "600001")


@pytest.mark.parametrize(
    "change",
    [
        {"opening_capacity": None},
        {"opening_capacity": False},
        {"opening_capacity": -1},
        {"capacity_kind": "unknown"},
    ],
)
def test_unknown_original_capacity_cannot_be_substituted_with_zero(tmp_path, change):
    path, _ = fixture(tmp_path, change=lambda _, data: target_row(data)["facts"].update(change))
    with pytest.raises(InsufficientDataError, match="known opening capacity"):
        start(path)
    assert not (tmp_path / "registry.db").exists()


@pytest.mark.parametrize(
    "edit",
    [
        {"code": "600003"},
        {"execution_date": "2026-08-07"},
        {"execution_date": "2026-08-04"},
        {"opening_capacity": 10000},
    ],
)
def test_reject_absent_target_or_unchanged_condition(tmp_path, edit):
    path, _ = fixture(tmp_path, change=lambda m, _: m["execution_perturbation"].update(edit))
    with pytest.raises(ValueError, match="perturbation"):
        start(path)


@pytest.mark.parametrize(
    "case", ["wrong_side", "already_failed", "still_fills", "missing_later_capacity"]
)
def test_invalid_or_unobservable_intervention_fails_once(tmp_path, case, monkeypatch):
    def change(m, data):
        m["candidates"] = ["quality_first", "default", "valuation_first"]
        if case == "wrong_side":
            m["execution_perturbation"]["code"] = "600002"
        if case == "already_failed":
            target_row(data)["facts"]["trading_status"] = "suspended"
        if case == "still_fills":
            m["execution_perturbation"]["opening_capacity"] = 100
        if case == "missing_later_capacity":
            target_row(data, "2026-08-06")["facts"]["opening_capacity"] = None

    path, _ = fixture(tmp_path, scenario="persistent", change=change)
    loop, eid = start(path)
    if case == "missing_later_capacity":
        error, reason = InsufficientDataError, "opening_liquidity_unknown"
    else:
        error, reason = ValueError, "perturbation"
    with pytest.raises(error, match=reason):
        loop.validate(eid)
    monkeypatch.setattr(loop, "_evaluate", lambda *a: pytest.fail("retried worker"))
    with pytest.raises(error, match="no automatic retry"):
        loop.validate(eid)
    state = loop.status(eid)
    assert state["research_state"] == "validation_incomplete"
    (attempt,) = state["attempts"]
    assert attempt["phase"] == "validation" and attempt["outcome"] == "failed"


def test_negative_effect_and_no_test_or_screening_contamination(tmp_path):
    path, manifest = fixture(
        tmp_path,
        scenario="adverse",
        keep_test=True,
        change=lambda m, _: m["execution_perturbation"].update(opening_capacity=99),
    )
    loop, eid = start(path)
    val = loop.validate(eid)
    summary = val["perturbation_summary"]
    assert summary["policy"]["opening_capacity"] == 99
    assert summary["perturbed_minus_reference"] == {
        "cash": "-59.96",
        "net_assets": "-59.96",
        "fees": "-0.04",
    }
    assert summary["recovery_status"] == "recovered"
    assert summary["reference"]["net_assets"] == "10061.46"
    without = tmp_path / "without"
    without.mkdir()
    plain = without / "protocol.json"
    manifest.pop("execution_perturbation")
    plain.write_text(json.dumps(manifest))
    other_id = register(tmp_path / "other.db", plain)["experiment_id"]
    original = ResearchLoop(tmp_path / "other.db").validate(other_id)
    assert eid != other_id
    assert "perturbation_summary" not in original
    for field in ("research_state", "scientific_decision", "decision_summary", "behavior_summary"):
        assert original[field] == val[field]
    for before, after in zip(original["validation"], val["validation"], strict=True):
        assert before["details"]["accounts"] == after["details"]["accounts"]
        assert "perturbed_account" not in before["details"]
    locked = loop.lock(eid)
    assert locked["scheme"] == "quality_first" and "perturbation_summary" not in locked
    test = loop.test(eid)
    assert test["outcome"] == "succeeded" and "perturbation_summary" not in test
    assert "perturbed_account" not in test["details"]
    assert test["details"]["selected"]["net_assets"] == "10018.99"
    assert loop.test(eid)["replayed"]
    assert len(loop.status(eid)["attempts"]) == 4


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    path, _ = fixture(tmp_path_factory.mktemp("shock"), budget=True, scenario="persistent")
    loop, eid = start(path)
    return loop, eid, loop.validate(eid)


def corrupt(loop, monkeypatch, edit):
    read = loop.registry.managed_result

    def fetch(*args):
        result = read(*args)
        if "perturbed_account" in result:
            edit(result)
        return result

    monkeypatch.setattr(loop.registry, "managed_result", fetch)


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r.pop("perturbed_account"),
        lambda r: r.update(perturbed_account=r["budget_accounts"][0]),
        lambda r: r.update(accounts=[r["perturbed_account"]]),
        lambda r: r.update(budget_accounts=[r["perturbed_account"]]),
        lambda r: r["perturbed_account"]["execution_perturbation"].update(opening_capacity=False),
        lambda r: r["perturbed_account"].update(scheme="default"),
        lambda r: r["perturbed_account"].update(policy_id="other"),
        lambda r: r["perturbed_account"].update(result_version=3.0),
        lambda r: r["perturbed_account"].update(promotion_allowed=True),
        lambda r: r["perturbed_account"].update(independent_new_samples=1),
        lambda r: r["perturbed_account"].update(total_return="0.98"),
        lambda r: r["perturbed_account"].update(corporate_action_coverage="verified"),
        lambda r: r["perturbed_account"]["sizing_comparison"].update(target_notional="4000.00"),
    ],
)
def test_wrong_identity_or_swapped_arms_cannot_be_locked(paired, edit, monkeypatch):
    loop, eid, _ = paired
    corrupt(loop, monkeypatch, edit)
    for action in (loop.validate, loop.lock):
        with pytest.raises(ValueError, match="account"):
            action(eid)


@pytest.mark.parametrize(
    "edit,reason",
    [
        (lambda a: a["curve"].pop(), "calendar_mismatch"),
        (lambda a: a.pop("orders"), "missing_field:orders"),
        (lambda a: a["orders"][1].update(reason="suspended"), "outcome_mismatch"),
        (
            lambda a: a["orders"][1]["session_facts"].update(opening_capacity=1),
            "sell_capacity_event_mismatch",
        ),
        (
            lambda a: a["orders"][2]["session_facts"].update(opening_capacity=9999),
            "execution_facts_mismatch",
        ),
        (
            lambda a: a["orders"][0]["session_facts"].update(source="other"),
            "execution_facts_mismatch",
        ),
        (lambda a: a["orders"][2].update(raw_open="9.99"), "raw_open_mismatch"),
        (lambda a: a["orders"][2].update(cash_after="0"), "order_cash_mismatch"),
        (
            lambda a: a["decision_trace"]["sessions"][2]["submissions"][1].update(order_index=2),
            "invalid_skipped_buy",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][3]["decision"]["ranking"][0].update(score=99),
            "signal_mismatch",
        ),
        (
            lambda a: a["curve"][-1]["positions"][0].update(quantity=100),
            "position_or_cash_mismatch",
        ),
    ],
)
def test_incomplete_or_second_changed_fact_never_claims_recovery(paired, edit, reason, monkeypatch):
    loop, eid, original = paired
    corrupt(loop, monkeypatch, lambda result: edit(result["perturbed_account"]))
    receipt = loop.validate(eid)
    summary = receipt["perturbation_summary"]
    assert summary["status"] == "not_comparable" and summary["reason"] == reason
    assert "trajectory" not in summary and "recovery_status" not in summary
    assert receipt["scientific_decision"] == original["scientific_decision"]


@pytest.fixture(scope="module")
def fixed_pair(tmp_path_factory):
    path, _ = fixture(tmp_path_factory.mktemp("fixed"), scenario="persistent")
    loop, eid = start(path)
    return loop, eid, loop.validate(eid)


@pytest.mark.parametrize(
    "edit,reason",
    [
        (
            lambda r: r["accounts"][0]["orders"][1].update(session_facts=None),
            "invalid_session_facts",
        ),
        (
            lambda r: r["perturbed_account"]["orders"][1].update(execution_phase="close"),
            "opening_instrument_mismatch",
        ),
        (
            lambda r: r["perturbed_account"]["orders"][2]["instrument"].update(code="600002"),
            "opening_instrument_mismatch",
        ),
        (
            lambda r: r["perturbed_account"]["orders"][0]["fees"].update(
                commission="4.00", transfer="1.01"
            ),
            "pre_event_mismatch",
        ),
        (
            lambda r: r["perturbed_account"]["orders"][0].update(reason="suspended"),
            "pre_event_mismatch",
        ),
        (
            lambda r: r["perturbed_account"]["orders"][2].update(quantity_after=500),
            "order_quantity_mismatch",
        ),
        (
            lambda r: r["perturbed_account"]["orders"][1].update(quantity_delta=-100),
            "order_quantity_mismatch",
        ),
        (
            lambda r: r["perturbed_account"]["orders"][2].update(quantity_before=0),
            "order_quantity_mismatch",
        ),
    ],
)
def test_non_capacity_execution_drift_cannot_explain_the_result(
    fixed_pair, edit, reason, monkeypatch
):
    loop, eid, original = fixed_pair
    corrupt(loop, monkeypatch, edit)
    result = loop.validate(eid)
    summary = result["perturbation_summary"]
    assert summary["status"] == "not_comparable" and summary["reason"] == reason
    assert "first_recovery_date" not in summary
    assert result["scientific_decision"] == original["scientific_decision"]


def test_first_recovery_does_not_hide_later_cash_constrained_divergence(tmp_path):
    path, _ = fixture(tmp_path, scenario="relapse")
    loop, eid = start(path)
    result = loop.validate(eid)
    s = result["perturbation_summary"]
    assert s["first_recovery_date"] == "2026-08-06"
    assert s["deviation_sessions"] == 1 and s["total_deviation_sessions"] == 2
    assert s["end_positions_equal"] is False
    assert [d["positions_equal"] for d in s["trajectory"]] == [True, True, False, True, False]
    detail = result["validation"][1]["details"]
    assert detail["accounts"][0]["orders"][-1]["reason"] == "insufficient_cash"
    assert detail["perturbed_account"]["orders"][-1]["status"] == "filled"


def test_same_scores_separate_ledger_and_no_mutation_of_input(tmp_path, monkeypatch):
    from copy import deepcopy

    from quant_agent.application.research import loop_account
    from quant_agent.application.research.model_selection import LONG_SCHEMES
    from quant_agent.domain.research.perturbation import SellCapacity

    _, manifest = fixture(tmp_path, scenario="persistent", budget=True)
    data = json.loads(Path(manifest["validation"]["path"]).read_text())
    point = SellCapacity.parse(manifest["execution_perturbation"])
    candidate = {"scheme": point.scheme, "weights": LONG_SCHEMES[point.scheme]}
    args = (data, candidate, manifest["policy"], manifest["initial_cash"])
    _, reference = loop_account.evaluate_pair(*args, manifest["sizing_comparison"])
    control = deepcopy(data)
    target_row(control)["facts"]["opening_capacity"] = 0
    _, expected = loop_account.evaluate_pair(control, *args[1:], manifest["sizing_comparison"])
    before = deepcopy((data, reference))
    monkeypatch.setattr(loop_account, "long_weight_score", lambda *args: pytest.fail("rescored"))
    observed = loop_account.evaluate_perturbation(*args, point, reference)
    assert (data, reference) == before
    assert {k: observed[k] for k in expected} == expected
