"""Historical synthetic accounts using the existing raw execution ledger.

@author cylovelife
"""

from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from quant_agent.application.paper.ledger import PaperLedger
from quant_agent.application.research.loop_data import (
    InsufficientDataError,
    raw_price,
    require_factors,
)
from quant_agent.application.research.model_selection import long_weight_score
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.research.decision_trace import (
    FACTOR_VERSION,
    RESULT_VERSION,
    SCORING_VERSION,
    TARGET_QUANTITY,
    plan_orders,
    session_outcome,
)
from quant_agent.domain.research.perturbation import SellCapacity
from quant_agent.domain.research.sizing import BUDGET_RESULT_VERSION, EntryBudget
from quant_agent.domain.trading.execution import (
    ExecutionPolicy,
    Instrument,
    OpenQuote,
    Order,
    SessionFacts,
    policy_from_definition,
)


def _rank(observations: dict[str, dict], weights: dict) -> list[dict]:
    panel = pd.DataFrame(
        [{"code": code, **require_factors(row)} for code, row in sorted(observations.items())]
    )
    panel["score"] = long_weight_score(panel, weights)
    ranked = panel.sort_values(["score", "code"], ascending=[False, True])
    return [
        {
            "rank": rank,
            "market": "cn",
            "code": code,
            "known_at": observations[code]["known_at"],
            "factors": dict(observations[code]["factors"]),
            "score": score,
        }
        for rank, (code, score) in enumerate(
            ranked[["code", "score"]].itertuples(index=False, name=None), 1
        )
    ]


def _close_decision(
    day: str,
    ranking: list[dict],
    close: Decimal,
    positions: list[dict],
    budget: EntryBudget | None,
) -> dict:
    """Both accounts see the same ranking and price, each sees only its own holdings."""
    code = ranking[0]["code"]
    quantity = TARGET_QUANTITY
    sizing = {}
    if budget is not None:
        quantity, sizing = budget.size(code, close, positions)
    target = {"market": "cn", "code": code, "quantity": quantity}
    return {
        "signal_date": day,
        "cutoff": day + "@close",
        "ranking": ranking,
        "target": target,
        "planned_orders": plan_orders(positions, target),
        **({"sizing": sizing} if budget is not None else {}),
    }


def evaluate_account(
    data: dict, candidate: dict, policy_definition: dict, initial_cash: str
) -> dict:
    """Top one, 100 shares, next supplied open; no automatic portfolio promotion."""
    return _simulate(data, candidate, policy_from_definition(policy_definition), initial_cash)


def evaluate_pair(
    data: dict, candidate: dict, policy_definition: dict, initial_cash: str, sizing_comparison: dict
) -> tuple[dict, dict]:
    """Compute each close signal once. The second ledger receives no first-ledger outcomes."""
    policy = policy_from_definition(policy_definition)
    budget = EntryBudget.parse(sizing_comparison, Decimal(initial_cash), policy)
    fixed = _simulate(data, candidate, policy, initial_cash)
    paired = _simulate(
        data, candidate, policy, initial_cash, rankings=_rankings(fixed), budget=budget
    )
    return fixed, paired


def _rankings(account: dict) -> dict[str, list[dict]]:
    return {
        day["decision"]["signal_date"]: day["decision"]["ranking"]
        for day in account["decision_trace"]["sessions"][1:]
    }


def evaluate_perturbation(
    data: dict,
    candidate: dict,
    policy_definition: dict,
    initial_cash: str,
    point: SellCapacity,
    reference: dict,
) -> dict:
    """Run one independent ledger from the same signals, changing one open fact only."""
    if point.scheme != candidate["scheme"] or reference["scheme"] != point.scheme:
        raise ValueError("perturbation candidate mismatch")
    if ("sizing_comparison" in reference) != (point.arm == "entry_budget"):
        raise ValueError("perturbation arm mismatch")
    point.reference_sale(reference)
    policy = policy_from_definition(policy_definition)
    budget = None
    if point.arm == "entry_budget":
        budget = EntryBudget.parse(reference["sizing_comparison"], Decimal(initial_cash), policy)
    alternate = _simulate(
        data,
        candidate,
        policy,
        initial_cash,
        rankings=_rankings(reference),
        budget=budget,
        perturbation=point,
    )
    point.check_event(reference, alternate)
    facts = {(r["date"], r["code"]): r["facts"] for r in data["rows"]}
    originals = [
        facts[o["execution_date"], o["code"]]
        for account in (reference, alternate)
        for o in account["orders"]
    ]
    return {
        **alternate,
        "execution_perturbation": asdict(point),
        "policy_id": policy.policy_id,
        "original_facts_id": digest(canonical_json(originals)),
    }


def _simulate(
    data: dict,
    candidate: dict,
    policy: ExecutionPolicy,
    initial_cash: str,
    *,
    rankings: dict[str, list[dict]] | None = None,
    budget: EntryBudget | None = None,
    perturbation: SellCapacity | None = None,
) -> dict:
    instruments = {item["code"]: Instrument(**item) for item in data["instruments"]}
    rows = {(row["date"], row["code"]): row for row in data["rows"]}
    dates = data["sessions"]
    orders, curve, sessions = [], [], []
    peak = Decimal(initial_cash)
    drawdown = Decimal(0)
    turnover_notional = Decimal(0)
    slippage = Decimal(0)
    with TemporaryDirectory(prefix="synthetic-research-account-") as directory:
        ledger = PaperLedger.create(Path(directory) / "account.db")
        ledger.create_account("research", initial_cash, dates[0], policy)
        for index, day in enumerate(dates):
            decision = None
            submissions = []
            first_order = len(orders)
            if index:
                previous = dates[index - 1]
                ranking = (
                    rankings[previous]
                    if rankings is not None
                    else _rank(
                        {code: rows[(previous, code)] for code in instruments},
                        candidate["weights"],
                    )
                )
                decision = _close_decision(
                    previous,
                    ranking,
                    raw_price(rows[(previous, ranking[0]["code"])]["close"]),
                    ledger.snapshot("research")["positions"],
                    budget,
                )
                for plan_index, intent in enumerate(decision["planned_orders"]):
                    code, side = intent["code"], intent["side"]
                    # A suspended/limited exit must not turn a one-position policy
                    # into two positions. The actual ledger, not planned sales, wins.
                    if side == "buy" and ledger.snapshot("research")["positions"]:
                        submissions.append(
                            {
                                "plan_index": plan_index,
                                "order_index": None,
                                "not_submitted_reason": "position_not_closed",
                            }
                        )
                        continue
                    row = rows[(day, code)]
                    facts = row["facts"]
                    if (
                        perturbation is not None
                        and side == "sell"
                        and (day, code) == (perturbation.execution_date, perturbation.code)
                    ):
                        facts = {**facts, "opening_capacity": perturbation.opening_capacity}
                    quote = OpenQuote(
                        market="cn",
                        code=code,
                        date=day,
                        open_price=row["open"],
                        adjust="raw",
                        source="synthetic",
                        fetched_at=day + "T09:30:00+08:00",
                        data_version="synthetic_phase_v1",
                        facts=SessionFacts(**facts),
                    )
                    order = Order(
                        order_id=f"{day}:{side}:{code}",
                        signal_date=previous,
                        execution_date=day,
                        **intent,
                    )
                    result = ledger.execute("research", order, instruments[code], quote)
                    if result["status"] == "unavailable":
                        reason = result["reason"]
                        message = f"account execution unavailable: {reason} ({day} {code} {side})"
                        if reason in {
                            "session_source_missing",
                            "future_session_facts",
                            "trading_status_unknown",
                            "price_limits_unknown",
                            "opening_liquidity_unknown",
                        }:
                            raise InsufficientDataError(message)
                        raise ValueError(message)
                    submissions.append(
                        {
                            "plan_index": plan_index,
                            "order_index": len(orders),
                            "not_submitted_reason": None,
                        }
                    )
                    orders.append(result)
                    turnover_notional += Decimal(result["notional"])
                    slippage += Decimal(result["slippage_cost"])
            action, reason = session_outcome(decision, orders[first_order:])
            sessions.append(
                {
                    "execution_date": day,
                    "decision": decision,
                    "submissions": submissions,
                    "action": action,
                    "reason": reason,
                }
            )
            state = ledger.snapshot("research")
            market_value = sum(
                (
                    raw_price(rows[(day, item["code"])]["close"]) * item["quantity"]
                    for item in state["positions"]
                ),
                Decimal(0),
            )
            net_assets = Decimal(state["cash"]) + market_value
            peak = max(peak, net_assets)
            drawdown = max(drawdown, 1 - net_assets / peak)
            curve.append(
                {
                    "date": day,
                    "cash": state["cash"],
                    "market_value": f"{market_value:.2f}",
                    "net_assets": f"{net_assets:.2f}",
                    "positions": state["positions"],
                    "cumulative_fees": state["fees"]["total"],
                }
            )
    return {
        "result_version": RESULT_VERSION if budget is None else BUDGET_RESULT_VERSION,
        **(
            {"sizing_comparison": budget.definition(), "policy_id": policy.policy_id}
            if budget is not None
            else {}
        ),
        "decision_trace": {
            "factor_version": FACTOR_VERSION,
            "scoring_version": SCORING_VERSION,
            "weights": dict(candidate["weights"]),
            "sessions": sessions,
        },
        "scheme": candidate["scheme"],
        "net_assets": curve[-1]["net_assets"],
        "simulated_account_return": str(
            Decimal(curve[-1]["net_assets"]) / Decimal(initial_cash) - 1
        ),
        "max_drawdown": str(drawdown),
        "turnover_over_initial_cash": str(turnover_notional / Decimal(initial_cash)),
        "fees": state["fees"]["total"],
        "slippage_cost": str(slippage),
        "orders": orders,
        "curve": curve,
        "reconciled": state["reconciled"],
        "total_return": None,
        "corporate_action_coverage": "unverified",
        "end_valuation": "raw_close_mark_to_market_no_liquidation",
        "evidence_kind": "synthetic",
        "promotion_allowed": False,
        "independent_new_samples": 0,
    }
