"""One predeclared sell-capacity intervention on a synthetic validation ledger.

@author cylovelife
"""

from dataclasses import asdict, dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Context, Decimal, DecimalException, localcontext

from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.research.behavior import account_paths
from quant_agent.domain.research.decision_trace import check_alternate_trace
from quant_agent.domain.research.sizing import EntryBudget, RawPrices
from quant_agent.domain.research.sizing_comparison import audited_session


@dataclass(frozen=True)
class SellCapacity:
    version: str
    scheme: str
    arm: str
    execution_date: str
    code: str
    opening_capacity: int

    @classmethod
    def parse(cls, value: object) -> "SellCapacity":
        if not isinstance(value, dict) or set(value) != {
            "version",
            "scheme",
            "arm",
            "execution_date",
            "code",
            "opening_capacity",
        }:
            raise ValueError("one explicit execution perturbation required")
        point = cls(**value)
        if (
            point.version != "sell_capacity_v1"
            or point.arm not in ("fixed_100", "entry_budget")
            or not isinstance(point.scheme, str)
            or not isinstance(point.code, str)
            or not point.code.strip()
            or type(point.opening_capacity) is not int
            or point.opening_capacity < 0
            or not isinstance(point.execution_date, str)
        ):
            raise ValueError("invalid sell capacity perturbation")
        try:
            day = date.fromisoformat(point.execution_date)
        except ValueError as exc:
            raise ValueError("invalid perturbation date") from exc
        if day.isoformat() != point.execution_date:
            raise ValueError("noncanonical perturbation date")
        return point

    def sale(self, account: dict) -> dict:
        matches = [
            o
            for o in account["orders"]
            if (o["execution_date"], o["code"], o["side"])
            == (self.execution_date, self.code, "sell")
        ]
        if len(matches) != 1:
            raise ValueError("perturbation requires one matching sale")
        return matches[0]

    def reference_sale(self, account: dict) -> dict:
        sale = self.sale(account)
        if sale["status"] != "filled" or sale["filled_quantity"] <= self.opening_capacity:
            raise ValueError("perturbation must block an otherwise filled sale")
        return sale

    def check_event(self, reference: dict, perturbed: dict) -> dict:
        sale = self.reference_sale(reference)
        failed = self.sale(perturbed)
        if not isinstance(sale["session_facts"], dict):
            raise ValueError("invalid_session_facts")
        expected = {**sale["session_facts"], "opening_capacity": self.opening_capacity}
        if (
            canonical_json(failed["order"]) != canonical_json(sale["order"])
            or canonical_json(failed["session_facts"]) != canonical_json(expected)
            or failed["status"] != "unfilled"
            or failed["reason"] != "opening_capacity_insufficient"
        ):
            raise ValueError("sell_capacity_event_mismatch")
        return sale


def _event(point: SellCapacity, reference: dict, perturbed: dict, index: int) -> dict:
    sale = point.check_event(reference, perturbed)
    control = reference["decision_trace"]["sessions"]
    observed = perturbed["decision_trace"]["sessions"]
    if (
        canonical_json(control[:index]) != canonical_json(observed[:index])
        or reference["curve"][:index] != perturbed["curve"][:index]
        or control[index]["decision"] != observed[index]["decision"]
    ):
        raise ValueError("pre_event_mismatch")
    # Restore just this capacity. Both order streams must now reflect the
    # original artifact, including any later trades unique to one branch.
    facts = []
    failed = point.sale(perturbed)
    for account in (reference, perturbed):
        for order in account["orders"]:
            facts.append(sale["session_facts"] if order is failed else order["session_facts"])
    if digest(canonical_json(facts)) != perturbed["original_facts_id"]:
        raise ValueError("execution_facts_mismatch")
    day = observed[index]
    plans = day["decision"]["planned_orders"]
    skipped = next(
        (
            plans[link["plan_index"]]["code"]
            for link in day["submissions"]
            if link["not_submitted_reason"] == "position_not_closed"
        ),
        None,
    )
    return {
        "signal_date": sale["order"]["signal_date"],
        "original_capacity": sale["session_facts"]["opening_capacity"],
        "quantity": sale["filled_quantity"],
        "reason": failed["reason"],
        "skipped_buy": skipped,
    }


def _holding(row: dict) -> dict:
    position = row["positions"][0] if row["positions"] else None
    return {
        "code": position["code"] if position else None,
        "quantity": position["quantity"] if position else 0,
        "cash": row["cash"],
        "net_assets": row["net_assets"],
    }


def _end(account: dict) -> dict:
    point = account["curve"][-1]
    return {"cash": point["cash"], "net_assets": point["net_assets"], "fees": account["fees"]}


def _comparison(reference: dict, perturbed: dict, index: int) -> dict:
    trajectory = []
    for base, changed in zip(reference["curve"], perturbed["curve"], strict=True):
        left, right = _holding(base), _holding(changed)
        trajectory.append(
            {
                "date": base["date"],
                "reference": left,
                "perturbed": right,
                "positions_equal": (left["code"], left["quantity"])
                == (right["code"], right["quantity"]),
            }
        )
    if trajectory[index]["positions_equal"]:
        raise ValueError("missing_position_deviation")
    recovery = next(
        (i for i in range(index + 1, len(trajectory)) if trajectory[i]["positions_equal"]), None
    )
    control, observed = _end(reference), _end(perturbed)
    return {
        "first_deviation_date": trajectory[index]["date"],
        "deviation_sessions": (len(trajectory) if recovery is None else recovery) - index,
        "total_deviation_sessions": sum(not d["positions_equal"] for d in trajectory),
        "first_recovery_date": None if recovery is None else trajectory[recovery]["date"],
        "recovery_status": "not_recovered" if recovery is None else "recovered",
        "end_positions_equal": trajectory[-1]["positions_equal"],
        "observed_through": trajectory[-1]["date"],
        "reference": control,
        "perturbed": observed,
        "perturbed_minus_reference": {
            k: f"{Decimal(observed[k]) - Decimal(control[k]):.2f}" for k in control
        },
        "trajectory": trajectory,
    }


def summarize_perturbation(
    point: SellCapacity,
    reference: dict,
    perturbed: dict,
    *,
    candidate_id: str,
    reference_summary: dict,
    budget: EntryBudget | None,
    prices: dict[tuple[str, str], RawPrices],
    sessions: tuple[str, ...],
    initial_cash: Decimal,
    policy_id: str,
    policy_version: str,
) -> dict:
    """First recovery concerns closing holdings only. Cash and net wealth remain separate."""
    header = {
        "version": 1,
        "phase": "validation",
        "evidence_kind": "synthetic",
        "policy": asdict(point),
        "initial_cash": f"{initial_cash:.2f}",
        "policy_id": policy_id,
        **({"sizing_comparison": budget.definition()} if budget is not None else {}),
        "candidate_id": candidate_id,
        "promotion_allowed": False,
        "independent_new_samples": 0,
    }
    if reference_summary["status"] != "comparable":
        return {**header, "status": "not_comparable", "reason": "reference_path_unavailable"}
    try:
        with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
            index = sessions.index(point.execution_date)
            prefixes = []
            for account in (reference, perturbed):
                _, (requests, executions, _) = account_paths(
                    account,
                    sessions=sessions,
                    initial_cash=initial_cash,
                    policy_id=policy_id,
                    policy_version=policy_version,
                )
                prefixes.append((requests[:index], executions[:index]))
            if prefixes[0] != prefixes[1]:
                raise ValueError("pre_event_mismatch")
            check_alternate_trace(reference, perturbed, budget, prices)
            event = _event(point, reference, perturbed, index)
            for i in range(1, len(sessions)):
                audited_session(reference, i, prices, budget)
                audited_session(perturbed, i, prices, budget)
            comparison = _comparison(reference, perturbed, index)
    except (ValueError, KeyError, DecimalException) as exc:
        reason = f"missing_field:{exc.args[0]}" if isinstance(exc, KeyError) else str(exc)
        return {**header, "status": "not_comparable", "reason": reason}
    return {**header, "status": "comparable", "event": event, **comparison}
