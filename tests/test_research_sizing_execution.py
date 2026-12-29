"""Paired synthetic accounts size at the close and execute independently at the open.

@author cylovelife
"""

import json
from pathlib import Path

import pytest
from research_loop_fixture import make_fixture

from quant_agent.application.research import loop_account
from quant_agent.application.research.loop_data import InsufficientDataError
from quant_agent.application.research.model_selection import LONG_SCHEMES


@pytest.fixture
def phase(tmp_path):
    manifest = json.loads(make_fixture(tmp_path / "fixture").read_text())
    return json.loads(Path(manifest["validation"]["path"]).read_text()), manifest["policy"]


def pair(phase, *, budget="5000.00", cash="10000.00", scheme="quality_first"):
    data, policy = phase
    return loop_account.evaluate_pair(
        data,
        {"scheme": scheme, "weights": LONG_SCHEMES[scheme]},
        policy,
        cash,
        {"version": "entry_notional_v1", "target_notional": budget},
    )


def row(phase, day, code="600001"):
    data, _ = phase
    date = data["sessions"][day]
    return next(r for r in data["rows"] if r["date"] == date and r["code"] == code)


def rotate(phase, day):
    for code in ("600001", "600002"):
        item = row(phase, day, code)
        item["factors"] = {k: 100 - v for k, v in item["factors"].items()}


def test_whole_lot_boundary_preserves_ranking_without_zero_share_orders(phase):
    fixed, small = pair(phase, budget="1004.99")
    assert fixed["orders"][0]["filled_quantity"] == 100
    assert small["orders"] == [] and small["net_assets"] == "10000.00"
    for day in small["decision_trace"]["sessions"][1:]:
        assert day["action"] == "unable_to_trade" and day["reason"] == "budget_below_lot"
        assert day["decision"]["sizing"]["reason"] == "budget_below_lot"
        assert day["decision"]["target"] == {"market": "cn", "code": "600001", "quantity": 0}
        assert day["decision"]["planned_orders"] == day["submissions"] == []
    _, exact = pair(phase, budget="1005.00")
    assert exact["orders"][0]["order"]["quantity"] == 100
    assert exact["orders"][0]["filled_quantity"] == 100
    assert exact["decision_trace"]["sessions"][1]["decision"]["sizing"]["target_value"] == "1005.00"


def test_score_once_per_signal_and_keep_existing_size_across_lot_boundary(phase, monkeypatch):
    original = loop_account.long_weight_score
    calls = []

    def counted(panel, weights):
        calls.append(list(panel["code"]))
        return original(panel, weights)

    monkeypatch.setattr(loop_account, "long_weight_score", counted)
    fixed, sized = pair(phase, scheme="default")
    assert calls == [["600001", "600002"]] * 3
    assert fixed["net_assets"] == "9978.99" and sized["net_assets"] == "9930.96"
    assert sized["fees"] == "5.04" and sized["slippage_cost"] == "4.00"
    assert len(sized["orders"]) == 1
    days = sized["decision_trace"]["sessions"]
    first = days[1]["decision"]
    assert first["sizing"]["reference_close"] == "10.05"
    assert first["sizing"]["reason"] == "entry" and first["sizing"]["buy_lot"] == 100
    assert first["sizing"]["target_value"] == "4020.00"
    assert first["target"]["quantity"] == 400
    for i in range(1, 4):
        control = fixed["decision_trace"]["sessions"][i]["decision"]
        assert days[i]["decision"]["ranking"] == control["ranking"]
        assert control["target"]["quantity"] == 100
    # A fresh 5000 entry at the next close (9.95) could buy 500. Keep the actual 400.
    assert days[2]["decision"]["sizing"]["reference_close"] == "9.95"
    for day in days[2:]:
        assert day["action"] == "hold" and day["decision"]["sizing"]["reason"] == "keep_position"
        assert day["decision"]["target"]["quantity"] == 400
        assert day["decision"]["planned_orders"] == day["submissions"] == []


def test_gap_uses_actual_cash_and_fees_without_resizing(phase):
    row(phase, 1)["open"] = "12.48"
    _, funded = pair(phase)
    _, short = pair(phase, cash="5000.00")
    # Gross 4996 fits the nominal 5000. With 5.05 fees only the first account can pay.
    assert (
        funded["decision_trace"]["sessions"][1]["decision"]
        == (short["decision_trace"]["sessions"][1]["decision"])
    )
    fill, reject = funded["orders"][0], short["orders"][0]
    assert fill["order"]["quantity"] == reject["order"]["quantity"] == 400
    assert fill["fill_price"] == "12.49" and fill["fees"]["total"] == "5.05"
    assert fill["cash_after"] == "4998.95"
    assert reject["status"] == "rejected" and reject["reason"] == "insufficient_cash"
    assert reject["cash_after"] == "5000.00" and short["curve"][1]["positions"] == []
    assert short["orders"][1]["order"]["signal_date"] == "2026-08-04"
    assert short["orders"][1]["filled_quantity"] == 400

    row(phase, 1)["open"] = "12.50"
    _, above = pair(phase)
    assert above["orders"][0]["notional"] == "5004.00"
    assert above["orders"][0]["cash_after"] == "4990.95"


def test_capacity_is_checked_independently_for_the_two_lot_sizes(phase):
    facts = row(phase, 1)["facts"]
    facts["opening_capacity"] = 399
    fixed, sized = pair(phase)
    assert fixed["orders"][0]["filled_quantity"] == 100
    assert sized["orders"][0]["status"] == "unfilled"
    assert sized["orders"][0]["reason"] == "opening_capacity_insufficient"
    assert sized["orders"][0]["filled_quantity"] == 0 and sized["curve"][1]["cash"] == "10000.00"
    facts["opening_capacity"] = 400
    assert pair(phase)[1]["orders"][0]["filled_quantity"] == 400
    facts["opening_capacity"] = None
    with pytest.raises(InsufficientDataError, match="opening_liquidity_unknown"):
        pair(phase)


def test_open_at_limit_cannot_fill_despite_sufficient_cash(phase):
    row(phase, 1)["open"] = "15.00"
    fixed, sized = pair(phase)
    for account in (fixed, sized):
        assert account["orders"][0]["status"] == "unfilled"
        assert account["orders"][0]["reason"] == "limit_up_queue_unknown"
        assert account["curve"][1]["positions"] == []


def test_rotation_sells_actual_position_before_buying_and_keeps_the_close_plan(phase):
    rotate(phase, 1)
    _, normal = pair(phase)
    day = normal["decision_trace"]["sessions"][2]
    assert [(p["code"], p["side"], p["quantity"]) for p in day["decision"]["planned_orders"]] == [
        ("600001", "sell", 400),
        ("600002", "buy", 500),
    ]
    sell, buy = normal["orders"][1:3]
    assert sell["filled_quantity"] == 400 and sell["fees"]["total"] == "7.08"
    assert sell["cash_after"] == buy["cash_before"] == "10019.88"
    assert buy["filled_quantity"] == 500 and buy["cash_after"] == "5109.83"

    row(phase, 2)["facts"]["opening_capacity"] = 399
    fixed, blocked = pair(phase)
    failure = blocked["decision_trace"]["sessions"][2]
    assert fixed["decision_trace"]["sessions"][2]["action"] == "traded"
    assert failure["decision"] == day["decision"]
    assert failure["action"] == "unable_to_trade"
    assert failure["reason"] == "opening_capacity_insufficient"
    assert failure["submissions"][1] == {
        "plan_index": 1,
        "order_index": None,
        "not_submitted_reason": "position_not_closed",
    }
    assert len(blocked["orders"]) == 2
    assert blocked["curve"][2]["positions"] == blocked["curve"][1]["positions"]
    assert blocked["decision_trace"]["sessions"][3]["action"] == "hold"


def test_rotation_to_unaffordable_lot_still_exits_the_old_position(phase):
    rotate(phase, 1)
    _, sized = pair(phase, budget="1005.00", scheme="default")
    day = sized["decision_trace"]["sessions"][2]
    assert day["decision"]["target"] == {"market": "cn", "code": "600001", "quantity": 0}
    assert [p["side"] for p in day["decision"]["planned_orders"]] == ["sell"]
    assert day["action"] == "partially_executed" and day["reason"] == "budget_below_lot"
    assert sized["orders"][1]["filled_quantity"] == 100
    assert sized["curve"][2]["positions"] == []
    assert sized["orders"][2]["execution_date"] == "2026-08-06"


def test_future_prices_and_factors_cannot_change_an_earlier_size(phase):
    before = pair(phase)
    row(phase, 1)["open"] = "8.00"
    row(phase, 1)["close"] = "8.50"
    row(phase, 1, "600002")["close"] = "12.00"
    rotate(phase, 1)
    changed = pair(phase)
    for prior, after in zip(before, changed, strict=True):
        original = prior["decision_trace"]["sessions"]
        current = after["decision_trace"]["sessions"]
        assert original[1]["decision"] == current[1]["decision"]
        assert prior["orders"][0]["fill_price"] != after["orders"][0]["fill_price"]
        assert original[2]["decision"]["target"]["code"] != current[2]["decision"]["target"]["code"]
    assert (
        changed[1]["decision_trace"]["sessions"][2]["decision"]["sizing"]["reference_close"]
        == "12.00"
    )
    rotate(phase, 3)
    assert pair(phase) == changed
