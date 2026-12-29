"""Versioned close decisions and their next-open outcomes in synthetic accounts.

@author cylovelife
"""

from math import ulp

from quant_agent.domain.market.serialization import canonical_json
from quant_agent.domain.research.behavior import compare_paths
from quant_agent.domain.research.sizing import EntryBudget, RawPrices

RESULT_VERSION = 2
FACTOR_VERSION = "synthetic_long_factors_v1"
SCORING_VERSION = "long_weight_score_v1"
TARGET_QUANTITY = 100


def plan_orders(positions: list[dict], target: dict) -> list[dict]:
    """Plan from previous holdings, before knowing if an exit will fill."""
    holdings = {p["code"]: p["quantity"] for p in positions}
    orders = [
        {"market": "cn", "code": code, "side": "sell", "quantity": qty, "limit_price": None}
        for code, qty in sorted(holdings.items())
        if code != target["code"]
    ]
    if target["quantity"] > 0 and target["code"] not in holdings:
        orders.append({**target, "side": "buy", "limit_price": None})
    return orders


def session_outcome(decision: dict | None, submitted: list[dict]) -> tuple[str, str | None]:
    """Label the open, keeping realized outcomes out of the preceding close."""
    if decision is None:
        return "observe", "no_previous_session"
    if decision["target"]["quantity"] == 0 and all(r["status"] == "filled" for r in submitted):
        return ("partially_executed" if submitted else "unable_to_trade"), "budget_below_lot"
    if not decision["planned_orders"]:
        return "hold", "target_already_held"
    filled = sum(result["status"] == "filled" for result in submitted)
    if filled == len(decision["planned_orders"]):
        return "traded", None
    reason = next(
        (r["reason"] for r in submitted if r["status"] != "filled"), "position_not_closed"
    )
    return ("partially_executed" if filled else "unable_to_trade"), reason


class _TraceMismatch(ValueError):
    """An incomplete diagnostic must never affect the frozen selection rule."""


def _object(value: object) -> dict:
    if not isinstance(value, dict):
        raise _TraceMismatch("invalid_record")
    return value


def _rows(value: object) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise _TraceMismatch("invalid_rows")
    return value


def _ranking(
    decision: dict, signal: str, universe: set[tuple[str, str]], factors: set[str]
) -> tuple[tuple, tuple, tuple]:
    cutoff = signal + "@close"
    if decision["signal_date"] != signal or decision["cutoff"] != cutoff:
        raise _TraceMismatch("signal_cutoff_mismatch")
    ranking = _rows(decision["ranking"])
    # The weighted mean can cross 100 by a few float steps. Allow arithmetic
    # roundoff at the upper bound only, never round the recorded scores or ties.
    upper = 100 + (2 * len(factors) + 1) * ulp(100.0)
    scores, inputs, securities = [], [], []
    for rank, item in enumerate(ranking, 1):
        market, code, score = item["market"], item["code"], item["score"]
        if (
            not isinstance(market, str)
            or not isinstance(code, str)
            or (market, code) not in universe
        ):
            raise _TraceMismatch("universe_mismatch")
        if type(item["rank"]) is not int or item["rank"] != rank or item["known_at"] != cutoff:
            raise _TraceMismatch("invalid_rank_or_cutoff")
        values = _object(item["factors"])
        if values.keys() != factors or any(
            type(x) not in (float, int) or not 0 <= x <= 100 for x in values.values()
        ):
            raise _TraceMismatch("invalid_factors")
        if type(score) not in (float, int) or not 0 <= score <= upper:
            raise _TraceMismatch("invalid_score")
        scores.append((market, code, score))
        inputs.append((market, code, tuple(sorted(values.items()))))
        securities.append((market, code))
    if len(ranking) != len(universe) or set(securities) != universe:
        raise _TraceMismatch("universe_mismatch")
    if scores != sorted(scores, key=lambda row: (-row[2], row[1])):
        raise _TraceMismatch("ranking_order_mismatch")
    # Scores align by security. Ranks compare security order alone, not score magnitudes.
    return tuple(sorted(scores)), tuple(securities), tuple(sorted(inputs))


def _check_submissions(entry: dict, plans: list[dict], orders: list[dict], cursor: int) -> int:
    """Require an explicit disposition for each intent and an exact link for every order."""
    links = _rows(entry["submissions"])
    if len(links) != len(plans):
        raise _TraceMismatch("missing_plan_disposition")
    start = cursor
    for i, (link, plan) in enumerate(zip(links, plans, strict=True)):
        if type(link["plan_index"]) is not int or link["plan_index"] != i:
            raise _TraceMismatch("plan_order_mismatch")
        # A failed sale leaves the previous position in place at this open.
        blocked = (
            plan["side"] == "buy" and cursor > start and orders[cursor - 1]["status"] != "filled"
        )
        if blocked:
            if (
                link["order_index"] is not None
                or link["not_submitted_reason"] != "position_not_closed"
            ):
                raise _TraceMismatch("invalid_skipped_buy")
            continue
        if (
            type(link["order_index"]) is not int
            or link["order_index"] != cursor
            or link["not_submitted_reason"] is not None
            or cursor >= len(orders)
        ):
            raise _TraceMismatch("invalid_order_link")
        order = orders[cursor]["order"]
        if order["execution_date"] != entry["execution_date"] or any(
            order[k] != v for k, v in plan.items()
        ):
            raise _TraceMismatch("submitted_order_mismatch")
        cursor += 1
    if (entry["action"], entry["reason"]) != session_outcome(
        entry["decision"], orders[start:cursor]
    ):
        raise _TraceMismatch("outcome_mismatch")
    return cursor


def _decision_paths(
    account: dict,
    definition: dict,
    sessions: tuple[str, ...],
    universe: set[tuple[str, str]],
    factors: set[str],
) -> tuple[dict[str, tuple], tuple]:
    trace = _object(account["decision_trace"])
    if (
        trace["factor_version"] != FACTOR_VERSION
        or trace["scoring_version"] != SCORING_VERSION
        or trace["weights"] != definition["weights"]
    ):
        raise _TraceMismatch("scoring_contract_mismatch")
    entries = _rows(trace["sessions"])
    if tuple(day["execution_date"] for day in entries) != sessions:
        raise _TraceMismatch("calendar_mismatch")
    if entries[0]["decision"] is not None:
        raise _TraceMismatch("unexpected_first_signal")
    orders = account["orders"]
    cursor = _check_submissions(entries[0], [], orders, 0)
    scores, rankings, targets, plans, inputs = [], [], [], [], []
    for i, entry in enumerate(entries[1:]):
        decision = _object(entry["decision"])
        values, ranked, panel = _ranking(decision, sessions[i], universe, factors)
        target = _object(decision["target"])
        if target != {"market": ranked[0][0], "code": ranked[0][1], "quantity": TARGET_QUANTITY}:
            raise _TraceMismatch("target_mismatch")
        planned = _rows(decision["planned_orders"])
        if planned != plan_orders(account["curve"][i]["positions"], target):
            raise _TraceMismatch("plan_mismatch")
        cursor = _check_submissions(entry, planned, orders, cursor)
        inputs.append(panel)
        scores.append(values)
        rankings.append(ranked)
        targets.append((target["market"], target["code"], target["quantity"]))
        plans.append(tuple(tuple(sorted(order.items())) for order in planned))
    if cursor != len(orders):
        raise _TraceMismatch("unlinked_order")
    return {
        "scores": tuple(scores),
        "rankings": tuple(rankings),
        "targets": tuple(targets),
        "planned_orders": tuple(plans),
    }, tuple(inputs)


def check_alternate_trace(
    control: dict,
    paired: dict,
    budget: EntryBudget | None,
    prices: dict[tuple[str, str], RawPrices],
) -> None:
    """Anchor to the checked control trace, registered raw closes and this ledger's positions."""
    reference = control["decision_trace"]
    trace = _object(paired["decision_trace"])
    if any(
        canonical_json(trace[k]) != canonical_json(reference[k])
        for k in ("factor_version", "scoring_version", "weights")
    ):
        raise _TraceMismatch("scoring_contract_mismatch")
    entries = _rows(trace["sessions"])
    original = reference["sessions"]
    if len(entries) != len(original) or entries[0] != original[0]:
        raise _TraceMismatch("calendar_mismatch")
    cursor = 0
    for i, entry in enumerate(entries[1:]):
        prior = original[i + 1]
        signal = prior["decision"]
        decision = _object(entry["decision"])
        if entry["execution_date"] != prior["execution_date"] or any(
            canonical_json(decision[k]) != canonical_json(signal[k])
            for k in ("signal_date", "cutoff", "ranking")
        ):
            raise _TraceMismatch("signal_mismatch")
        code = signal["target"]["code"]
        positions = paired["curve"][i]["positions"]
        if budget is None:
            quantity = TARGET_QUANTITY
            if "sizing" in decision:
                raise _TraceMismatch("unexpected_sizing")
        else:
            quantity, sizing = budget.size(
                code, prices[signal["signal_date"], code].close, positions
            )
            if canonical_json(decision["sizing"]) != canonical_json(sizing):
                raise _TraceMismatch("sizing_mismatch")
        target = {**signal["target"], "quantity": quantity}
        actual = _object(decision["target"])
        if type(actual["quantity"]) is not int or actual != target:
            raise _TraceMismatch("sizing_mismatch")
        plans = plan_orders(positions, target)
        if decision["planned_orders"] != plans:
            raise _TraceMismatch("plan_mismatch")
        cursor = _check_submissions(entry, plans, paired["orders"], cursor)
    if cursor != len(paired["orders"]):
        raise _TraceMismatch("unlinked_order")


def summarize_decisions(
    definitions: list[dict],
    accounts: list[dict],
    *,
    sessions: tuple[str, ...],
    universe: set[tuple[str, str]],
    factors: set[str],
    behavior: dict,
) -> dict:
    """Compare only recorded close decisions from the same checked validation accounts."""
    header = {
        "version": 1,
        "phase": "validation",
        "evidence_kind": "synthetic",
        "date_basis": "signal_date",
        "baseline": behavior["baseline"],
        "candidate_count": len(definitions),
    }
    if behavior["status"] != "comparable":
        return {**header, "status": "not_comparable", "reason": "account_paths_unavailable"}
    layers: dict[str, dict[str, tuple]] = {}
    shared_inputs = None
    for definition, account in zip(definitions, accounts, strict=True):
        scheme = definition["scheme"]
        version = account.get("result_version")
        if (
            type(version) is not int
            or version != RESULT_VERSION
            or account.get("decision_trace") is None
        ):
            return {**header, "status": "unknown", "scheme": scheme, "reason": "trace_unavailable"}
        try:
            paths, inputs = _decision_paths(account, definition, sessions, universe, factors)
            if shared_inputs is not None and shared_inputs != inputs:
                raise _TraceMismatch("factor_inputs_mismatch")
        except KeyError as exc:
            return {
                **header,
                "status": "unknown",
                "scheme": scheme,
                "reason": f"missing_field:{exc.args[0]}",
            }
        except _TraceMismatch as exc:
            return {**header, "status": "not_comparable", "scheme": scheme, "reason": str(exc)}
        shared_inputs = inputs
        for name, path in paths.items():
            layers.setdefault(name, {})[scheme] = path
    return {
        **header,
        "status": "comparable",
        "layers": {name: compare_paths(paths, sessions[:-1]) for name, paths in layers.items()},
    }
