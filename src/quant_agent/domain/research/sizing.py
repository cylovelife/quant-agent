"""Frozen synthetic entry sizing. Only the signal close and existing holdings are visible.

@author cylovelife
"""

import re
from dataclasses import dataclass
from decimal import Decimal

from quant_agent.domain.trading.execution import ExecutionPolicy

BUDGET_RESULT_VERSION = 3
_VERSION = "entry_notional_v1"


@dataclass(frozen=True)
class RawPrices:
    """Registered daily prices for diagnostics, separate from the sizing input."""

    opening: Decimal
    close: Decimal


@dataclass(frozen=True)
class EntryBudget:
    target_notional: Decimal
    buy_lot: int

    @classmethod
    def parse(cls, value: object, cash: Decimal, policy: ExecutionPolicy) -> "EntryBudget":
        if (
            not isinstance(value, dict)
            or set(value) != {"version", "target_notional"}
            or value["version"] != _VERSION
        ):
            raise ValueError("explicit entry_notional_v1 sizing comparison required")
        amount = value["target_notional"]
        if (
            not isinstance(amount, str)
            or not re.fullmatch(r"(0|[1-9][0-9]{0,12})\.[0-9]{2}", amount)
            or not 0 < Decimal(amount) <= cash
        ):
            raise ValueError("target_notional must be positive canonical cents within initial cash")
        profile = policy.profile("cn_mainboard")
        if profile is None or type(profile.buy_lot) is not int:
            raise ValueError("mainboard buy lot required for sizing comparison")
        return cls(Decimal(amount), profile.buy_lot)

    def definition(self) -> dict:
        return {"version": _VERSION, "target_notional": f"{self.target_notional:.2f}"}

    def size(self, code: str, close: Decimal, positions: list[dict]) -> tuple[int, dict]:
        held = next((p["quantity"] for p in positions if p["code"] == code), 0)
        if held:
            quantity, reason = held, "keep_position"
        else:
            quantity = int(self.target_notional // (close * self.buy_lot)) * self.buy_lot
            reason = "entry" if quantity else "budget_below_lot"
        return quantity, {
            "reference_close": f"{close:.2f}",
            "buy_lot": self.buy_lot,
            "reason": reason,
            "target_value": f"{close * quantity:.2f}",
        }
