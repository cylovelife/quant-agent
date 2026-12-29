"""Audit validation-only sizing differences from two managed account histories.

@author cylovelife
"""

from decimal import ROUND_HALF_EVEN, Context, Decimal, DecimalException, localcontext

from quant_agent.domain.research.decision_trace import check_alternate_trace
from quant_agent.domain.research.sizing import EntryBudget, RawPrices


def _difference(paired: dict, fixed: dict, asset_key: str) -> dict:
    return {
        "net_assets": f"{Decimal(paired[asset_key]) - Decimal(fixed[asset_key]):.2f}",
        "fees": f"{Decimal(paired['fees']) - Decimal(fixed['fees']):.2f}",
    }


def audited_session(
    account: dict, i: int, prices: dict[tuple[str, str], RawPrices], budget: EntryBudget | None
) -> dict:
    """Check the position and cash movements before reporting realized exposure and spend."""
    prior, point = account["curve"][i - 1 : i + 1]
    entry = account["decision_trace"]["sessions"][i]
    decision = entry["decision"]
    target = decision["target"]
    price = prices[prior["date"], target["code"]].close
    positions = {p["code"]: p["quantity"] for p in prior["positions"]}
    cash = Decimal(prior["cash"])
    fees = Decimal(0)
    buy_notional = buy_cost = None
    for link in entry["submissions"]:
        if link["order_index"] is None:
            continue
        order = account["orders"][link["order_index"]]
        instrument = order["instrument"]
        if (
            order["execution_phase"] != "open"
            or not isinstance(instrument, dict)
            or (instrument["market"], instrument["code"], instrument["profile"])
            != (order["market"], order["code"], "cn_mainboard")
        ):
            raise ValueError("opening_instrument_mismatch")
        if Decimal(str(order["raw_open"])) != prices[point["date"], order["code"]].opening:
            raise ValueError("raw_open_mismatch")
        fee = Decimal(str(order["fees"]["total"]))
        amount = Decimal(str(order["notional"]))
        delta = (amount if order["side"] == "sell" else -amount) - fee
        if (
            Decimal(str(order["cash_before"])) != cash
            or Decimal(str(order["cash_delta"])) != delta
            or Decimal(str(order["cash_after"])) != cash + delta
        ):
            raise ValueError("order_cash_mismatch")
        before = positions.get(order["code"], 0)
        change = order["filled_quantity"] * (1 if order["side"] == "buy" else -1)
        quantities = (order["quantity_before"], order["quantity_delta"], order["quantity_after"])
        if any(type(q) is not int for q in quantities) or quantities != (
            before,
            change,
            before + change,
        ):
            raise ValueError("order_quantity_mismatch")
        if order["status"] != "filled":
            continue
        if order["reason"] != "simulated_open_fill":
            raise ValueError("fill_reason_mismatch")
        if not isinstance(order["session_facts"], dict):
            raise ValueError("invalid_session_facts")
        capacity = order["session_facts"]["opening_capacity"]
        if type(capacity) is not int or capacity < order["filled_quantity"]:
            raise ValueError("fill_capacity_mismatch")
        fees += fee
        cash += delta
        if order["side"] == "sell":
            if positions.pop(order["code"], None) != order["filled_quantity"]:
                raise ValueError("sale_mismatch")
        else:
            positions[order["code"]] = order["filled_quantity"]
            buy_notional, buy_cost = amount, amount + fee

    if (
        len(positions) > 1
        or sorted(("cn", k, v) for k, v in positions.items())
        != [(p["market"], p["code"], p["quantity"]) for p in point["positions"]]
        or cash != Decimal(point["cash"])
    ):
        raise ValueError("position_or_cash_mismatch")
    code, quantity = next(iter(positions.items()), (None, 0))
    value = prices[point["date"], code].close * quantity if code else Decimal(0)
    if value != Decimal(point["market_value"]):
        raise ValueError("raw_close_valuation_mismatch")
    net = Decimal(point["net_assets"])
    return {
        "target_quantity": target["quantity"],
        "target_value": f"{price * target['quantity']:.2f}",
        "actual_code": code,
        "actual_quantity": quantity,
        "market_value": f"{value:.2f}",
        "close_exposure": f"{value / net:.8f}",
        "cash": f"{cash:.2f}",
        "net_assets": f"{net:.2f}",
        "fees": f"{fees:.2f}",
        "buy_notional": None if buy_notional is None else f"{buy_notional:.2f}",
        "buy_cost": None if buy_cost is None else f"{buy_cost:.2f}",
        "buy_cost_minus_budget": (
            f"{buy_cost - budget.target_notional:.2f}"
            if budget is not None and buy_cost is not None
            else None
        ),
        "action": entry["action"],
        "reason": entry["reason"],
    }


def _signals(
    fixed: dict, paired: dict, budget: EntryBudget, prices: dict[tuple[str, str], RawPrices]
) -> list[dict]:
    check_alternate_trace(fixed, paired, budget, prices)
    rows = []
    for i, entry in enumerate(fixed["decision_trace"]["sessions"][1:], start=1):
        decision = entry["decision"]
        code = decision["target"]["code"]
        control = audited_session(fixed, i, prices, None)
        comparison = audited_session(paired, i, prices, budget)
        rows.append(
            {
                "signal_date": decision["signal_date"],
                "execution_date": entry["execution_date"],
                "code": code,
                "reference_close": f"{prices[decision['signal_date'], code].close:.2f}",
                "fixed_100": control,
                "entry_budget": comparison,
                "budget_minus_fixed": _difference(comparison, control, "net_assets"),
            }
        )
    return rows


def _metrics(metrics: dict, initial_cash: Decimal) -> dict:
    return {
        **{k: v for k, v in metrics.items() if k not in ("candidate_id", "scheme")},
        "excess_net_assets_vs_cash": f"{Decimal(metrics['end_net_assets']) - initial_cash:.2f}",
    }


def summarize_sizing(
    accounts: list[dict],
    paired: list[dict],
    *,
    budget: EntryBudget,
    initial_cash: Decimal,
    prices: dict[tuple[str, str], RawPrices],
    decisions: dict,
    behavior: dict,
    budget_behavior: dict,
) -> dict:
    """Compare only complete paired histories. Never infer absent trades or rerank candidates."""
    header = {
        "version": 1,
        "phase": "validation",
        "evidence_kind": "synthetic",
        "policy": budget.definition(),
        "baseline": behavior["baseline"],
        "cash_baseline": {"net_assets": f"{initial_cash:.2f}", "simulated_account_return": "0"},
        "promotion_allowed": False,
        "independent_new_samples": 0,
    }
    for source in (behavior, decisions, budget_behavior):
        if source["status"] != "comparable":
            return {
                **header,
                "status": "not_comparable",
                "reason": source["reason"],
                **({"scheme": source["scheme"]} if "scheme" in source else {}),
            }
    candidates = []
    for fixed, other, control, comparison in zip(
        accounts, paired, behavior["candidates"], budget_behavior["candidates"], strict=True
    ):
        try:
            with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
                candidates.append(
                    {
                        "scheme": control["scheme"],
                        "candidate_id": control["candidate_id"],
                        "fixed_100": _metrics(control, initial_cash),
                        "entry_budget": _metrics(comparison, initial_cash),
                        "budget_minus_fixed": _difference(comparison, control, "end_net_assets"),
                        "signals": _signals(fixed, other, budget, prices),
                    }
                )
        except (ValueError, KeyError, DecimalException) as exc:
            reason = f"missing_field:{exc.args[0]}" if isinstance(exc, KeyError) else str(exc)
            return {
                **header,
                "status": "not_comparable",
                "scheme": fixed["scheme"],
                "reason": reason,
            }
    return {**header, "status": "comparable", "candidates": candidates}
