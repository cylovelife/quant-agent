"""Trace close-time choices separately from next-open execution on temporary fixtures.

@author cylovelife
"""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from research_loop_fixture import make_fixture

from quant_agent.application.research.controlled_loop import ResearchLoop, register
from quant_agent.application.research.loop_account import evaluate_account
from quant_agent.application.research.model_selection import LONG_SCHEMES
from quant_agent.domain.research.decision_trace import summarize_decisions


@pytest.fixture
def phase(tmp_path):
    path = make_fixture(tmp_path / "fixture")
    manifest = json.loads(path.read_text())
    return json.loads(Path(manifest["validation"]["path"]).read_text()), manifest


def evaluate(phase, *, scheme="quality_first", cash="10000.00"):
    data, manifest = phase
    definition = {"scheme": scheme, "weights": LONG_SCHEMES[scheme]}
    return evaluate_account(data, definition, manifest["policy"], cash)


def invert_factors(data, day):
    for row in data["rows"]:
        if row["date"] == day:
            row["factors"] = {key: 100 - value for key, value in row["factors"].items()}


def test_full_ranking_signal_cutoff_and_link_to_execution(phase):
    data, _ = phase
    account = evaluate(phase)
    assert account["result_version"] == 2
    trace = account["decision_trace"]
    assert trace["factor_version"] == "synthetic_long_factors_v1"
    assert trace["scoring_version"] == "long_weight_score_v1"
    assert trace["weights"] == LONG_SCHEMES["quality_first"]
    days = trace["sessions"]
    assert [d["execution_date"] for d in days] == data["sessions"]
    assert [d["action"] for d in days] == ["observe", "traded", "hold", "hold"]
    assert days[0]["decision"] is None and days[0]["reason"] == "no_previous_session"
    assert days[0]["submissions"] == []
    first = days[1]["decision"]
    assert first["signal_date"] == data["sessions"][0]
    assert first["cutoff"] == "2026-08-03@close"
    assert [(item["rank"], item["code"]) for item in first["ranking"]] == [
        (1, "600001"),
        (2, "600002"),
    ]
    assert [item["score"] for item in first["ranking"]] == pytest.approx([47 / 0.9, 44 / 0.9])
    for i, item in enumerate(first["ranking"]):
        assert item["market"] == "cn" and item["known_at"] == first["cutoff"]
        assert item["factors"] == data["rows"][i]["factors"]
    assert first["target"] == {"market": "cn", "code": "600001", "quantity": 100}
    assert first["planned_orders"] == [{**first["target"], "side": "buy", "limit_price": None}]
    assert days[1]["submissions"] == [
        {"plan_index": 0, "order_index": 0, "not_submitted_reason": None}
    ]
    assert account["orders"][0]["order"]["signal_date"] == first["signal_date"]
    assert days[2]["decision"]["target"] == first["target"]
    assert days[2]["reason"] == "target_already_held"
    assert days[2]["decision"]["planned_orders"] == days[2]["submissions"] == []
    assert days[-1]["decision"]["signal_date"] == data["sessions"][-2]
    data["rows"][0]["factors"]["v_growth"] = 0
    assert first["ranking"][0]["factors"]["v_growth"] == 50


def test_future_close_factors_and_prices_cannot_change_earlier_choices(phase):
    data, _ = phase
    original = evaluate(phase)
    before = original["decision_trace"]["sessions"]
    # Alter today's close and a later open. Today's open was decided yesterday.
    invert_factors(data, data["sessions"][2])
    for row in data["rows"]:
        if row["date"] == data["sessions"][2]:
            row["close"] = "11.99"
        if row["date"] == data["sessions"][3]:
            row["open"] = "12.50"
    changed = evaluate(phase)
    after = changed["decision_trace"]["sessions"]
    assert before[:3] == after[:3]
    assert before[3]["decision"]["target"] != after[3]["decision"]["target"]
    assert changed["curve"][2]["net_assets"] != original["curve"][2]["net_assets"]
    assert changed["orders"][:1] == original["orders"]
    # There is no decision from the last close, even when those factors change.
    invert_factors(data, data["sessions"][-1])
    assert evaluate(phase) == changed


def test_suspended_exit_blocks_buy_without_rewriting_the_plan(phase):
    data, _ = phase
    invert_factors(data, data["sessions"][1])
    normal = evaluate(phase)
    row = next(
        r for r in data["rows"] if r["date"] == data["sessions"][2] and r["code"] == "600001"
    )
    row["facts"]["trading_status"] = "suspended"
    blocked = evaluate(phase)
    rotation = normal["decision_trace"]["sessions"][2]
    blocked_day = blocked["decision_trace"]["sessions"][2]
    assert rotation["decision"] == blocked_day["decision"]
    assert [(p["code"], p["side"]) for p in rotation["decision"]["planned_orders"]] == [
        ("600001", "sell"),
        ("600002", "buy"),
    ]
    assert [s["order_index"] for s in rotation["submissions"]] == [1, 2]
    assert blocked_day["submissions"] == [
        {"plan_index": 0, "order_index": 1, "not_submitted_reason": None},
        {"plan_index": 1, "order_index": None, "not_submitted_reason": "position_not_closed"},
    ]
    assert blocked_day["action"] == "unable_to_trade" and blocked_day["reason"] == "suspended"
    assert blocked["orders"][1]["status"] == "unfilled"
    assert len(blocked["orders"]) == 2 and blocked["curve"][2]["positions"][0]["code"] == "600001"
    assert blocked["decision_trace"]["sessions"][3]["action"] == "hold"
    assert normal["decision_trace"]["sessions"][3]["action"] == "traded"


def test_filled_sale_followed_by_blocked_purchase_is_partial(phase):
    data, _ = phase
    invert_factors(data, data["sessions"][1])
    for row in data["rows"]:
        if row["date"] == data["sessions"][2] and row["code"] == "600002":
            row["facts"]["opening_capacity"] = 0
    account = evaluate(phase)
    day = account["decision_trace"]["sessions"][2]
    assert day["action"] == "partially_executed"
    assert day["reason"] == "opening_capacity_insufficient"
    assert [s["order_index"] for s in day["submissions"]] == [1, 2]
    assert account["curve"][2]["positions"] == []


def test_rejections_are_submissions_not_holds_or_skipped_orders(phase):
    account = evaluate(phase, cash="100.00")
    for i, day in enumerate(account["decision_trace"]["sessions"][1:]):
        assert day["action"] == "unable_to_trade"
        assert day["reason"] == "insufficient_cash"
        assert day["submissions"][0]["order_index"] == i
        assert day["submissions"][0]["not_submitted_reason"] is None
        assert account["orders"][i]["status"] == "rejected"


def test_tied_scores_are_ranked_by_code_without_rounding(phase):
    data, _ = phase
    for row in data["rows"]:
        row["factors"] = dict.fromkeys(row["factors"], 50)
    data["rows"].reverse()
    data["instruments"].reverse()
    signal = evaluate(phase)["decision_trace"]["sessions"][1]["decision"]
    assert [item["code"] for item in signal["ranking"]] == ["600001", "600002"]
    assert signal["target"]["code"] == "600001"
    for row in data["rows"]:
        if row["code"] == "600002":
            row["factors"]["v_quality"] += 1e-8
    ranked = evaluate(phase)["decision_trace"]["sessions"][1]["decision"]["ranking"]
    assert ranked[0]["code"] == "600002"
    assert 0 < ranked[0]["score"] - ranked[1]["score"] < 1e-8


def compare_decisions(data: dict, accounts: list[dict]) -> dict:
    return summarize_decisions(
        [{"scheme": a["scheme"], "weights": LONG_SCHEMES[a["scheme"]]} for a in accounts],
        accounts,
        sessions=tuple(data["sessions"]),
        universe={(item["market"], item["code"]) for item in data["instruments"]},
        factors=set(data["rows"][0]["factors"]),
        behavior={"status": "comparable", "baseline": {"scheme": "default"}},
    )


def test_ranking_can_change_below_a_common_winner_without_changing_the_plan(phase):
    data, _ = phase
    data["instruments"].append({**data["instruments"][0], "code": "600003"})
    for original in list(data["rows"]):
        if original["code"] == "600001":
            row = deepcopy(original)
            row["code"] = row["facts"]["code"] = "600003"
            row["factors"] = dict.fromkeys(row["factors"], 100)
            data["rows"].append(row)
    accounts = [evaluate(phase, scheme=scheme) for scheme in ("default", "quality_first")]
    layers = compare_decisions(data, accounts)["layers"]
    assert layers["rankings"]["distinct_paths"] == 2
    assert layers["targets"]["distinct_paths"] == layers["planned_orders"]["distinct_paths"] == 1
    assert layers["targets"]["first_difference_vs_default"]["quality_first"] is None
    assert accounts[0]["orders"] == accounts[1]["orders"]


def test_managed_validation_reports_signal_and_execution_dates_separately(tmp_path, monkeypatch):
    path = make_fixture(tmp_path / "input")
    manifest = json.loads(path.read_text())
    Path(manifest["test"]["path"]).unlink()
    registry = tmp_path / "registry.db"
    eid = register(registry, path)["experiment_id"]
    loop = ResearchLoop(registry)
    receipt = loop.validate(eid)
    summary = receipt["decision_summary"]
    assert summary["status"] == "comparable" and summary["date_basis"] == "signal_date"
    assert summary["version"] == 1 and summary["phase"] == "validation"
    assert summary["baseline"] == receipt["behavior_summary"]["baseline"]
    layers = summary["layers"]
    assert layers["scores"]["distinct_paths"] == 3
    assert layers["scores"]["first_difference_vs_default"]["valuation_first"] == "2026-08-03"
    for name in ("rankings", "targets", "planned_orders"):
        assert layers[name]["groups"] == [["default", "valuation_first"], ["quality_first"]]
        assert layers[name]["first_difference_vs_default"] == {
            "default": None,
            "quality_first": "2026-08-03",
            "valuation_first": None,
        }
    execution = receipt["behavior_summary"]["layers"]
    assert (
        execution["submitted_orders"]["first_difference_vs_default"]["quality_first"]
        == "2026-08-04"
    )
    assert execution["net_assets"]["first_difference_vs_default"]["quality_first"] == "2026-08-05"
    for attempt in receipt["validation"]:
        assert "decision_summary" not in attempt["details"]
        assert len(attempt["details"]["accounts"][0]["decision_trace"]["sessions"]) == 4

    Path(manifest["validation"]["path"]).unlink()
    monkeypatch.setattr(ResearchLoop, "_evaluate", lambda *args: pytest.fail("worker rerun"))
    replay = ResearchLoop(registry).validate(eid)
    assert all(a["replayed"] for a in replay["validation"])
    assert replay["decision_summary"] == summary
    assert [a["details"] for a in replay["validation"]] == [
        a["details"] for a in receipt["validation"]
    ]
    state = loop.status(eid)
    assert "decision_summary" not in state and len(state["attempts"]) == 3
    assert all("decision_trace" in a["result_json"] for a in state["attempts"])
    assert state["locked_candidate"] is None


def test_legacy_receipts_do_not_infer_choices_or_change_selection(tmp_path, monkeypatch):
    manifest = make_fixture(tmp_path / "legacy")
    registry = tmp_path / "registry.db"
    eid = register(registry, manifest)["experiment_id"]
    loop = ResearchLoop(registry)
    current = loop.validate(eid)
    read = loop.registry.managed_result

    def legacy(*args):
        result = read(*args)
        account = result["accounts"][0]
        if account["scheme"] == "quality_first":
            del account["result_version"], account["decision_trace"]
        return result

    monkeypatch.setattr(loop.registry, "managed_result", legacy)
    monkeypatch.setattr(ResearchLoop, "_evaluate", lambda *args: pytest.fail("worker rerun"))
    replay = loop.validate(eid)
    diagnostic = replay["decision_summary"]
    assert diagnostic["status"] == "unknown" and diagnostic["scheme"] == "quality_first"
    assert "layers" not in diagnostic
    assert replay["scientific_decision"] == current["scientific_decision"]
    assert replay["behavior_summary"] == current["behavior_summary"]
    locked = loop.lock(eid)
    assert locked["scheme"] == "quality_first" and "decision_summary" not in locked
    assert len(loop.registry.inspect(eid)["attempts"]) == 3


@pytest.mark.parametrize(
    "change, status, reason",
    [
        (lambda a: a.update(result_version=99), "unknown", "trace_unavailable"),
        (
            lambda a: a["decision_trace"].update(factor_version="other"),
            "not_comparable",
            "scoring_contract_mismatch",
        ),
        (
            lambda a: a["decision_trace"].update(weights={}),
            "not_comparable",
            "scoring_contract_mismatch",
        ),
        (lambda a: a["decision_trace"]["sessions"].pop(), "not_comparable", "calendar_mismatch"),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"].pop("ranking"),
            "unknown",
            "missing_field:ranking",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"].update(
                cutoff="2026-08-04@open"
            ),
            "not_comparable",
            "signal_cutoff_mismatch",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["ranking"].pop(),
            "not_comparable",
            "universe_mismatch",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["ranking"][0][
                "factors"
            ].update(v_quality=0),
            "not_comparable",
            "factor_inputs_mismatch",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["ranking"][0].update(
                score=float("nan")
            ),
            "not_comparable",
            "invalid_score",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["ranking"][0].update(
                score=10**400
            ),
            "not_comparable",
            "invalid_score",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["ranking"][0].update(
                score=123
            ),
            "not_comparable",
            "invalid_score",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["ranking"][0].update(score=0),
            "not_comparable",
            "ranking_order_mismatch",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["target"].update(quantity=200),
            "not_comparable",
            "target_mismatch",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["decision"]["planned_orders"].clear(),
            "not_comparable",
            "plan_mismatch",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["submissions"].clear(),
            "not_comparable",
            "missing_plan_disposition",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1]["submissions"][0].update(order_index=1),
            "not_comparable",
            "invalid_order_link",
        ),
        (
            lambda a: a["decision_trace"]["sessions"][1].update(action="hold"),
            "not_comparable",
            "outcome_mismatch",
        ),
    ],
)
def test_partial_trace_does_not_report_a_false_path_match(phase, change, status, reason):
    data, _ = phase
    accounts = [evaluate(phase, scheme=scheme) for scheme in ("default", "quality_first")]
    change(accounts[1])
    before = deepcopy(accounts)
    result = compare_decisions(data, accounts)
    assert accounts == before
    assert result["status"] == status and result["reason"] == reason
    assert result["scheme"] == "quality_first" and "layers" not in result
