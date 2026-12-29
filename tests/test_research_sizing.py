"""Frozen entry notional versus 100 shares, cash and each arm's own default.

@author cylovelife
"""

import hashlib
import json
from pathlib import Path

import pytest
from research_loop_fixture import make_fixture

from quant_agent.application.research.controlled_loop import ResearchLoop, register
from quant_agent.application.research.loop_data import InsufficientDataError

POLICY = {"version": "entry_notional_v1", "target_notional": "5000.00"}


def fixture(tmp_path, policy=POLICY, **updates):
    path = make_fixture(tmp_path / "fixture")
    manifest = json.loads(path.read_text())
    manifest.update(sizing_comparison=policy, **updates)
    path.write_text(json.dumps(manifest))
    return path, manifest


def start(tmp_path, path):
    registry = tmp_path / "research.db"
    eid = register(registry, path)["experiment_id"]
    return ResearchLoop(registry), eid


@pytest.mark.parametrize(
    "value",
    [
        None,
        False,
        [],
        {},
        {"version": "entry_notional_v1"},
        {**POLICY, "version": "future"},
        {**POLICY, "leverage": 1},
        *[
            {**POLICY, "target_notional": x}
            for x in (
                None,
                True,
                5000,
                0.1,
                "NaN",
                "Infinity",
                "0.00",
                "-1.00",
                "1.234",
                "1.0",
                "1e2",
                " 1.00",
                "10000.01",
                "٠١.٠٠",
            )
        ],
    ],
)
def test_reject_invalid_budget_before_reading_any_artifact(tmp_path, value):
    path, manifest = fixture(tmp_path, value)
    for stage in ("validation", "test"):
        Path(manifest[stage]["path"]).unlink()
    with pytest.raises(ValueError, match="sizing|notional"):
        start(tmp_path, path)
    assert not (tmp_path / "research.db").exists()


def test_same_signals_own_default_cash_and_paired_net_differences(tmp_path, monkeypatch):
    path, manifest = fixture(tmp_path, candidates=["quality_first", "default", "valuation_first"])
    Path(manifest["test"]["path"]).unlink()
    loop, eid = start(tmp_path, path)
    manifest["sizing_comparison"] = {**POLICY, "target_notional": "1000.00"}
    path.write_text(json.dumps(manifest))
    result = loop.validate(eid)
    summary = result["sizing_summary"]
    assert summary["status"] == "comparable"
    assert summary["policy"] == POLICY
    assert summary["phase"] == "validation"
    assert summary["evidence_kind"] == "synthetic"
    assert summary["promotion_allowed"] is False and summary["independent_new_samples"] == 0
    assert summary["cash_baseline"]["net_assets"] == "10000.00"
    assert summary["baseline"]["scheme"] == "default"
    quality, default, valuation = summary["candidates"]
    assert quality["scheme"] == "quality_first"
    assert quality["fixed_100"]["end_net_assets"] == "10018.99"
    assert quality["fixed_100"]["excess_net_assets_vs_default"] == "40.00"
    assert quality["fixed_100"]["excess_net_assets_vs_cash"] == "18.99"
    assert quality["entry_budget"]["end_net_assets"] == "10090.96"
    assert quality["entry_budget"]["excess_net_assets_vs_default"] == "160.00"
    assert quality["entry_budget"]["excess_net_assets_vs_cash"] == "90.96"
    assert quality["entry_budget"]["mean_close_exposure"] == "0.30593624"
    assert quality["budget_minus_fixed"] == {"net_assets": "71.97", "fees": "0.03"}
    for candidate in (default, valuation):
        assert candidate["fixed_100"]["end_net_assets"] == "9978.99"
        assert candidate["entry_budget"]["end_net_assets"] == "9930.96"
        assert candidate["entry_budget"]["excess_net_assets_vs_cash"] == "-69.04"
        assert candidate["entry_budget"]["excess_net_assets_vs_default"] == "0.00"
        assert candidate["entry_budget"]["mean_close_exposure"] == "0.29635576"
        assert candidate["budget_minus_fixed"]["net_assets"] == "-48.03"
    first, second, last = quality["signals"]
    assert first["signal_date"] == "2026-08-03" and first["execution_date"] == "2026-08-04"
    assert first["code"] == "600001" and first["reference_close"] == "10.05"
    assert first["fixed_100"]["target_quantity"] == 100
    assert first["fixed_100"]["actual_quantity"] == 100
    arm = first["entry_budget"]
    assert arm["target_quantity"] == arm["actual_quantity"] == 400
    assert arm["target_value"] == "4020.00" and arm["actual_code"] == first["code"]
    assert arm["buy_notional"] == "4044.00" and arm["fees"] == "5.04"
    assert arm["buy_cost_minus_budget"] == "-950.96"
    assert arm["cash"] == "5950.96" and arm["net_assets"] == "10010.96"
    assert second["entry_budget"]["buy_cost_minus_budget"] is None
    assert last["entry_budget"]["fees"] == "0.00"
    for attempt in result["validation"]:
        detail = attempt["details"]
        assert "sizing_summary" not in detail
        fixed, budget = detail["accounts"][0], detail["budget_accounts"][0]
        assert fixed["result_version"] == 2
        assert "sizing_comparison" not in fixed
        assert budget["sizing_comparison"] == POLICY
        assert fixed["scheme"] == budget["scheme"]
        assert len(fixed["orders"]) == len(budget["orders"]) == 1

    monkeypatch.setattr(loop, "_evaluate", lambda *a: pytest.fail("replayed worker"))
    replay = loop.validate(eid)
    assert all(attempt["replayed"] for attempt in replay["validation"])
    assert replay["sizing_summary"] == summary
    status = loop.status(eid)
    assert "sizing_summary" not in status
    assert len(status["attempts"]) == 3
    assert status["identity"]["parameters"]["protocol"]["sizing_comparison"] == POLICY
    assert loop.lock(eid)["scheme"] == "quality_first"


def test_comparison_opt_in_never_changes_fixed_accounts_selection_or_locked_test(tmp_path):
    path, _ = fixture(tmp_path, {**POLICY, "target_notional": "900.00"})
    loop, eid = start(tmp_path, path)
    paired = loop.validate(eid)
    for row in paired["sizing_summary"]["candidates"]:
        assert row["entry_budget"]["flat_days"] == 4
        assert row["entry_budget"]["excess_net_assets_vs_default"] == "0.00"
        assert row["entry_budget"]["excess_net_assets_vs_cash"] == "0.00"
        assert row["signals"][0]["entry_budget"]["actual_code"] is None
        assert row["signals"][0]["entry_budget"]["reason"] == "budget_below_lot"
    plain_path = make_fixture(tmp_path / "plain" / "fixture")
    plain, old_eid = start(tmp_path / "plain", plain_path)
    original = plain.validate(old_eid)
    assert "sizing_summary" not in original
    for field in ("scientific_decision", "research_state", "behavior_summary", "decision_summary"):
        assert paired[field] == original[field]
    for old, new in zip(original["validation"], paired["validation"], strict=True):
        assert "budget_accounts" not in old["details"]
        assert new["details"]["accounts"] == old["details"]["accounts"]
    lock = loop.lock(eid)
    assert lock["scheme"] == "quality_first" and "sizing_summary" not in lock
    tested = loop.test(eid)["details"]
    assert "sizing_summary" not in tested and "budget_accounts" not in tested
    assert tested["selected"]["net_assets"] == "10018.99"
    assert tested["default_baseline"]["net_assets"] == "9978.99"
    assert loop.test(eid)["replayed"] is True
    assert len(loop.status(eid)["attempts"]) == 4


def edit_validation(path, manifest, change):
    artifact = Path(manifest["validation"]["path"])
    data = json.loads(artifact.read_text())
    for row in data["rows"]:
        change(row)
    artifact.write_text(json.dumps(data))
    manifest["validation"]["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))


def test_profitable_budget_cannot_rescue_stopped_fixed_search(tmp_path):
    path, manifest = fixture(tmp_path)
    Path(manifest["test"]["path"]).unlink()
    # With a two-cent gain per share only the larger size covers the minimum commission.
    edit_validation(path, manifest, lambda r: r.update(open="10.00", close="10.03"))
    loop, eid = start(tmp_path, path)
    result = loop.validate(eid)
    for row in result["sizing_summary"]["candidates"]:
        assert row["fixed_100"]["excess_net_assets_vs_cash"] == "-3.01"
        assert row["entry_budget"]["excess_net_assets_vs_cash"] == "2.96"
    for receipt in (result, loop.lock(eid), loop.test(eid), loop.status(eid)):
        assert receipt["research_state"] == "stopped_no_eligible_candidate"
    state = loop.status(eid)
    assert state["locked_candidate"] is None
    assert len(state["attempts"]) == 3


def test_unknown_capacity_only_needed_by_budget_fails_attempt_once(tmp_path, monkeypatch):
    path, manifest = fixture(tmp_path)
    Path(manifest["test"]["path"]).unlink()

    def capacity(row):
        if row["code"] == "600002":
            if row["date"] == "2026-08-04":
                row["facts"]["opening_capacity"] = 100
            if row["date"] == "2026-08-05":
                row["facts"]["opening_capacity"] = None

    edit_validation(path, manifest, capacity)
    loop, eid = start(tmp_path, path)
    with pytest.raises(InsufficientDataError, match="opening_liquidity_unknown"):
        loop.validate(eid)
    monkeypatch.setattr(loop, "_evaluate", lambda *a: pytest.fail("retried worker"))
    with pytest.raises(InsufficientDataError, match="no automatic retry"):
        loop.validate(eid)
    (attempt,) = loop.status(eid)["attempts"]
    assert attempt["phase"] == "validation" and attempt["outcome"] == "failed"


def test_switch_summary_separates_sell_fee_buy_cost_and_blocked_position(tmp_path):
    path, manifest = fixture(tmp_path)

    def rotate(row):
        if row["date"] == "2026-08-04":
            row["factors"] = {k: 100 - v for k, v in row["factors"].items()}
        if row["date"] == "2026-08-05" and row["code"] == "600001":
            row["facts"]["opening_capacity"] = 100

    edit_validation(path, manifest, rotate)
    loop, eid = start(tmp_path, path)
    summary = loop.validate(eid)["sizing_summary"]
    default, quality, _ = summary["candidates"]
    switch = quality["signals"][1]
    assert switch["code"] == "600002"
    assert switch["fixed_100"]["actual_code"] == "600002"
    assert switch["entry_budget"]["target_quantity"] == 500
    assert switch["entry_budget"]["actual_code"] == "600001"
    assert switch["entry_budget"]["actual_quantity"] == 400
    assert switch["entry_budget"]["buy_cost"] is None
    assert switch["entry_budget"]["fees"] == "0.00"
    # Default sold the original position, then the 400-share reverse buy was blocked.
    other = default["signals"][1]["entry_budget"]
    assert other["action"] == "partially_executed" and other["actual_quantity"] == 0
    assert other["fees"] == "7.00"
    assert other["buy_cost_minus_budget"] is None


@pytest.fixture(scope="module")
def checked_pair(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("checked-pair")
    path, _ = fixture(
        tmp_path,
        candidates=["default"],
        budget={"max_candidates": 1, "max_attempts": 2, "max_attempt_seconds": 30},
    )
    loop, eid = start(tmp_path, path)
    return loop, eid, loop.validate(eid)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.pop("budget_accounts"),
        lambda r: r["budget_accounts"].extend(r["budget_accounts"]),
        lambda r: r["budget_accounts"][0].update(scheme="quality_first"),
        lambda r: r["budget_accounts"][0].update(policy_id="other"),
        lambda r: r["budget_accounts"][0].update(result_version=2),
        lambda r: r["budget_accounts"][0].update(result_version=3.0),
        lambda r: r["budget_accounts"][0]["sizing_comparison"].update(target_notional="5000.01"),
        lambda r: r.update(accounts=r["budget_accounts"]),
    ],
)
def test_reject_wrong_managed_pair_or_frozen_budget(checked_pair, monkeypatch, change):
    loop, eid, _ = checked_pair
    read = loop.registry.managed_result

    def broken(*args):
        result = read(*args)
        change(result)
        return result

    monkeypatch.setattr(loop.registry, "managed_result", broken)
    for operation in (loop.validate, loop.lock):
        with pytest.raises(ValueError, match="account"):
            operation(eid)


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda a: a["curve"].pop(), "calendar_mismatch"),
        (lambda a: a.pop("net_assets"), "missing_field:net_assets"),
        (lambda a: a.update(net_assets="NaN"), "invalid_amount"),
        (lambda a: a["orders"][0].pop("status"), "missing_field:status"),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["ranking"][0].update(
                rank=True
            ),
            "signal_mismatch",
        ),
        (lambda a: a["orders"][0].update(raw_open="0"), "raw_open_mismatch"),
        (lambda a: a["orders"][0].update(cash_after="0"), "order_cash_mismatch"),
        (lambda a: a["orders"][0].update(cash_delta="NaN"), "order_cash_mismatch"),
        (
            lambda a: a["orders"][0]["session_facts"].update(opening_capacity=0),
            "fill_capacity_mismatch",
        ),
        (lambda a: a.pop("orders"), "missing_field:orders"),
        (lambda a: a["curve"][1]["positions"][0].update(quantity=500), "sizing_mismatch"),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["ranking"][0].update(score=30),
            "signal_mismatch",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["sizing"].update(
                reference_close="9.90"
            ),
            "sizing_mismatch",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["submissions"][0].update(order_index=3),
            "invalid_order_link",
        ),
        (
            lambda a: a["curve"][-1]["positions"][0].update(quantity=500),
            "position_or_cash_mismatch",
        ),
        (
            lambda a: a["curve"][1].update(market_value="3981.00", net_assets="10011.96"),
            "raw_close_valuation_mismatch",
        ),
    ],
)
def test_incomplete_detail_never_claims_comparable_or_changes_selection(
    checked_pair, monkeypatch, change, reason
):
    loop, eid, original = checked_pair
    read = loop.registry.managed_result

    def broken(*args):
        result = read(*args)
        change(result["budget_accounts"][0])
        return result

    monkeypatch.setattr(loop.registry, "managed_result", broken)
    receipt = loop.validate(eid)
    result = receipt["sizing_summary"]
    assert result["status"] == "not_comparable" and result["reason"] == reason
    assert "candidates" not in result
    assert receipt["scientific_decision"] == original["scientific_decision"]


@pytest.mark.parametrize("field", ["open", "close"])
def test_boolean_price_cannot_size_or_execute_at_one_yuan(tmp_path, field):
    path, manifest = fixture(tmp_path)
    edit_validation(path, manifest, lambda row: row.update({field: True}))
    with pytest.raises(ValueError, match="raw prices"):
        start(tmp_path, path)
    assert not (tmp_path / "research.db").exists()


def test_equal_budgets_can_buy_different_quantities_and_overshoot_at_next_open(tmp_path):
    path, manifest = fixture(tmp_path)

    def gap(row):
        if row["date"] == "2026-08-03" and row["code"] == "600002":
            row["close"] = "10.00"
        if row["date"] == "2026-08-04" and row["code"] == "600001":
            row["open"] = "12.50"

    edit_validation(path, manifest, gap)
    loop, eid = start(tmp_path, path)
    summary = loop.validate(eid)["sizing_summary"]
    default, quality, _ = summary["candidates"]
    left, right = (c["signals"][0]["entry_budget"] for c in (default, quality))
    assert left["target_quantity"] == left["actual_quantity"] == 500
    assert left["target_value"] == "5000.00" and left["buy_cost"] == "4960.05"
    assert right["target_quantity"] == right["actual_quantity"] == 400
    assert right["target_value"] == "4020.00" and right["buy_cost"] == "5009.05"
    assert right["buy_cost_minus_budget"] == "9.05"


def test_cash_and_mainboard_lot_are_required_before_registration(tmp_path):
    path, manifest = fixture(tmp_path)
    Path(manifest["validation"]["path"]).unlink()
    manifest["policy"]["profiles"].pop("cn_mainboard")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="mainboard"):
        start(tmp_path, path)
    manifest["initial_cash"] = True
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="initial cash"):
        start(tmp_path, path)
