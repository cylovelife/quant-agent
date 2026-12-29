"""Compare recorded synthetic validation paths without replaying a strategy or ledger.

@author cylovelife
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Context, Decimal, DecimalException, localcontext
from itertools import pairwise

from quant_agent.domain.research.decision import CandidateEvidence
from quant_agent.domain.trading.execution import CENT, EXECUTION_VERSION

_LAYERS = ("submitted_orders", "execution_results", "positions", "net_assets")
_ORDER_STATUSES = ("filled", "unfilled", "rejected")


class _NotComparable(ValueError):
    """Only a diagnostic failed. The caller already made the scientific decision."""


def _record(value: object) -> dict:
    if not isinstance(value, dict):
        raise _NotComparable("invalid_record")
    return value


def _records(value: object) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise _NotComparable("invalid_record_list")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _NotComparable("invalid_text")
    return value


def _quantity(value: object, *, allow_zero: bool = False) -> int:
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise _NotComparable("invalid_quantity")
    return value


def _amount(value: object) -> Decimal:
    number = Decimal(str(value))
    if not number.is_finite() or number < 0 or number != number.quantize(CENT):
        raise _NotComparable("invalid_amount")
    return number


def _positions(items: object) -> tuple:
    holdings = [
        (_text(item["market"]), _text(item["code"]), _quantity(item["quantity"]))
        for item in _records(items)
    ]
    if len({(market, code) for market, code, _ in holdings}) != len(holdings):
        raise _NotComparable("duplicate_position")
    return tuple(sorted(holdings))


@dataclass(frozen=True)
class _Execution:
    status: str
    reason: str
    filled_quantity: int
    fill_price: Decimal | None
    fees: tuple[Decimal, ...]
    slippage: Decimal
    notional: Decimal


def _execution(result: dict, requested: int) -> _Execution:
    status = _text(result["status"])
    filled = _quantity(result["filled_quantity"], allow_zero=True)
    price = None if result["fill_price"] is None else _amount(result["fill_price"])
    charges = _record(result["fees"])
    components = tuple(_amount(charges[k]) for k in ("commission", "stamp_duty", "transfer"))
    fee = _amount(charges["total"])
    slip = _amount(result["slippage_cost"])
    traded = _amount(result["notional"])
    if status not in _ORDER_STATUSES or fee != sum(components):
        raise _NotComparable("invalid_execution")
    if status == "filled":
        if filled != requested or not price or price * filled != traded:
            raise _NotComparable("invalid_fill")
    elif filled or price is not None or traded or fee or slip:
        raise _NotComparable("invalid_nonfill")
    return _Execution(status, _text(result["reason"]), filled, price, components, slip, traded)


def _order_paths(
    account: dict,
    sessions: tuple[str, ...],
    initial_cash: Decimal,
    policy_id: str,
    policy_version: str,
) -> tuple[tuple, tuple, dict]:
    previous = {day: prior for prior, day in pairwise(sessions)}
    requests = defaultdict(list)
    executions = defaultdict(list)
    counts = dict.fromkeys(_ORDER_STATUSES, 0)
    slippage = notional = Decimal(0)
    for result in _records(account["orders"]):
        if (result["policy_id"], result["policy_version"], result["execution_version"]) != (
            policy_id,
            policy_version,
            EXECUTION_VERSION,
        ):
            raise _NotComparable("execution_policy_mismatch")
        if result["price_adjust"] != "raw":
            raise _NotComparable("valuation_mismatch")
        order = _record(result["order"])
        day = _text(result["execution_date"])
        if (
            day != order["execution_date"]
            or day not in previous
            or order["signal_date"] != previous[day]
        ):
            raise _NotComparable("order_calendar_mismatch")
        side = _text(order["side"])
        instrument = (_text(order["market"]), _text(order["code"]), side)
        if side not in ("buy", "sell") or instrument != (
            result["market"],
            result["code"],
            result["side"],
        ):
            raise _NotComparable("order_identity_mismatch")
        quantity = _quantity(order["quantity"])
        limit = order["limit_price"]
        requests[day].append(
            (order["signal_date"], instrument, quantity, None if limit is None else _amount(limit))
        )

        execution = _execution(result, quantity)
        counts[execution.status] += 1
        slippage += execution.slippage
        notional += execution.notional
        executions[day].append((instrument, execution))

    fees = Decimal(0)
    for point in account["curve"]:
        for _, execution in executions[point["date"]]:
            fees += sum(execution.fees)
        if fees != _amount(point["cumulative_fees"]):
            raise _NotComparable("cumulative_fees_mismatch")
    turnover = notional / initial_cash
    if (
        fees != _amount(account["fees"])
        or slippage != _amount(account["slippage_cost"])
        or turnover != Decimal(str(account["turnover_over_initial_cash"]))
    ):
        raise _NotComparable("account_cost_mismatch")
    return (
        tuple(tuple(requests[day]) for day in sessions),
        tuple(tuple(executions[day]) for day in sessions),
        {
            "order_counts": counts,
            "fees": f"{fees:.2f}",
            "slippage_cost": f"{slippage:.2f}",
            "turnover_over_initial_cash": format(turnover, "f"),
        },
    )


def _curve_paths(
    account: dict, sessions: tuple[str, ...], initial_cash: Decimal
) -> tuple[tuple, tuple, dict]:
    if account["reconciled"] is not True:
        raise _NotComparable("unreconciled_account")
    if (
        account["evidence_kind"] != "synthetic"
        or account["end_valuation"] != "raw_close_mark_to_market_no_liquidation"
    ):
        raise _NotComparable("valuation_mismatch")
    curve = _records(account["curve"])
    if tuple(point["date"] for point in curve) != sessions:
        raise _NotComparable("calendar_mismatch")
    positions, assets, exposures = [], [], []
    for point in curve:
        holdings = _positions(point["positions"])
        cash = _amount(point["cash"])
        market_value = _amount(point["market_value"])
        net = _amount(point["net_assets"])
        if not net:
            raise _NotComparable("nonpositive_net_assets")
        if cash + market_value != net or bool(holdings) != bool(market_value):
            raise _NotComparable("invalid_close_valuation")
        positions.append(holdings)
        assets.append(net)
        exposures.append(market_value / net)
    if positions[0] or assets[0] != initial_cash:
        raise _NotComparable("initial_cash_mismatch")
    if assets[-1] != _amount(account["net_assets"]):
        raise _NotComparable("end_net_assets_mismatch")
    return (
        tuple(positions),
        tuple(assets),
        {
            "end_net_assets": f"{assets[-1]:.2f}",
            "mean_close_exposure": f"{sum(exposures) / len(exposures):.8f}",
            "peak_close_exposure": f"{max(exposures):.8f}",
            "flat_days": positions.count(()),
        },
    )


def account_paths(
    account: dict,
    *,
    sessions: tuple[str, ...],
    initial_cash: Decimal,
    policy_id: str,
    policy_version: str,
) -> tuple[tuple, tuple]:
    """Validate a single managed ledger against its frozen calendar, capital and costs."""
    return (
        _curve_paths(account, sessions, initial_cash),
        _order_paths(account, sessions, initial_cash, policy_id, policy_version),
    )


def compare_paths(paths: dict[str, tuple], sessions: tuple[str, ...]) -> dict:
    """Group complete economic paths and date their first differences from default."""
    groups = defaultdict(list)
    first = {}
    baseline = paths["default"]
    for scheme, path in paths.items():
        groups[path].append(scheme)
        first[scheme] = next(
            (
                day
                for day, current, reference in zip(sessions, path, baseline, strict=True)
                if current != reference
            ),
            None,
        )
    return {
        "distinct_paths": len(groups),
        "groups": list(groups.values()),
        "first_difference_vs_default": first,
    }


def summarize_behavior(
    candidates: list[CandidateEvidence],
    accounts: list[dict],
    *,
    sessions: tuple[str, ...],
    initial_cash: Decimal,
    policy_id: str,
    policy_version: str,
) -> dict:
    """Take identities from the frozen candidates and economics from this arm's accounts."""
    schemes = [item.scheme for item in candidates]
    if (
        len(set(schemes)) != len(schemes)
        or "default" not in schemes
        or len({item.candidate_id for item in candidates}) != len(candidates)
        or [account.get("scheme") for account in accounts] != schemes
    ):
        raise ValueError("expected one managed account for each frozen candidate including default")
    baseline = candidates[schemes.index("default")]
    header = {
        "version": 1,
        "phase": "validation",
        "evidence_kind": "synthetic",
        "baseline": {"scheme": baseline.scheme, "candidate_id": baseline.candidate_id},
        "candidate_count": len(candidates),
    }
    if not initial_cash.is_finite() or initial_cash <= 0:
        return {**header, "status": "not_comparable", "reason": "invalid_initial_cash"}
    try:
        valid_calendar = (
            len(sessions) >= 2
            and all(date.fromisoformat(day).isoformat() == day for day in sessions)
            and sessions == tuple(sorted(set(sessions)))
        )
    except (TypeError, ValueError):
        valid_calendar = False
    if not valid_calendar:
        return {**header, "status": "not_comparable", "reason": "invalid_calendar"}

    paths: dict[str, dict[str, tuple]] = {layer: {} for layer in _LAYERS}
    metrics = []
    for candidate, account in zip(candidates, accounts, strict=True):
        scheme = candidate.scheme
        try:
            # Match the isolated worker's decimal context even on replay by a
            # Python caller with different precision or rounding.
            with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
                (positions, assets, exposure), (requests, executions, costs) = account_paths(
                    account,
                    sessions=sessions,
                    initial_cash=initial_cash,
                    policy_id=policy_id,
                    policy_version=policy_version,
                )
        except _NotComparable as exc:
            reason = str(exc)
        except KeyError as exc:
            reason = f"missing_field:{exc.args[0]}"
        except DecimalException:
            reason = "invalid_amount"
        else:
            paths["submitted_orders"][scheme] = requests
            paths["execution_results"][scheme] = executions
            paths["positions"][scheme] = positions
            paths["net_assets"][scheme] = assets
            metrics.append(
                {
                    "scheme": scheme,
                    "candidate_id": candidate.candidate_id,
                    **exposure,
                    **costs,
                }
            )
            continue
        return {**header, "status": "not_comparable", "scheme": scheme, "reason": reason}

    # Each sizing arm must use its own checked default, even when declaration
    # order places default after the first candidate.
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        assets_by_scheme = paths["net_assets"]
        for row in metrics:
            excess = assets_by_scheme[row["scheme"]][-1] - assets_by_scheme["default"][-1]
            row["excess_net_assets_vs_default"] = f"{excess:.2f}"
    return {
        **header,
        "status": "comparable",
        "layers": {name: compare_paths(layer, sessions) for name, layer in paths.items()},
        "candidates": metrics,
    }
