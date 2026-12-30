"""Daily, paired diagnostics for one market's frozen forward observations.

@author cylovelife
"""

from collections import Counter, defaultdict
from datetime import date
from math import isfinite
from statistics import fmean, mean

from quant_agent.domain.research.factors import MIN_OBS
from quant_agent.domain.research.statistics import _rank_corr

_GROUPS = ("selected", "reserve", "watch")
_STATUSES = ("mature", "pending", "open", "unavailable", "revised")


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _validate(record: dict) -> None:
    day = record.get("signal_date")
    if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
        raise ValueError("invalid signal date")
    policy = record.get("policy_id")
    if not isinstance(policy, str) or not policy.strip() or not _finite(record.get("threshold")):
        raise ValueError("missing policy identity or threshold")
    if not isinstance(record.get("rows"), list):
        raise ValueError("missing daily observations")
    seen = set()
    for row in record["rows"]:
        code = row.get("code")
        if not isinstance(code, str) or not code.strip() or code in seen:
            raise ValueError("missing or duplicate daily instrument")
        seen.add(code)
        if row.get("group") not in _GROUPS or row.get("status") not in _STATUSES:
            raise ValueError("unknown forward group or status")
        if not _finite(row.get("score")) or (row["group"] == "watch") != (
            row["score"] < record["threshold"]
        ):
            raise ValueError("score inconsistent with registered group")
        if row["status"] == "mature" and not _finite(row.get("ret")):
            raise ValueError("missing mature return")


def _top_two(eligible: list[dict]) -> float:
    """Split the places left after strictly higher scores across the cutoff ties."""
    cutoff = sorted((r["score"] for r in eligible), reverse=True)[1]
    higher = [r["ret"] for r in eligible if r["score"] > cutoff]
    tied = [r["ret"] for r in eligible if r["score"] == cutoff]
    return (sum(higher) + (2 - len(higher)) * mean(tied)) / 2


def _daily(rows: list[dict]) -> dict[str, float]:
    """Each contrast uses both sides of the same complete registration date."""
    returns = {g: [r["ret"] for r in rows if r["group"] == g] for g in _GROUPS}
    # Keep exact sums through division. Rounding the sum first can turn three
    # identical returns versus one into a spurious win or loss.
    metrics = {g: mean(values) for g, values in returns.items() if values}
    unselected = returns["reserve"] + returns["watch"]
    if returns["selected"] and unselected:
        metrics["gap"] = metrics["selected"] - mean(unselected)
    eligible = [r for r in rows if r["group"] != "watch"]
    if eligible:
        baseline = mean(r["ret"] for r in eligible)
        if returns["watch"]:
            metrics["gate_gap"] = baseline - metrics["watch"]
        if len(eligible) > 2:
            metrics["top2_gap"] = _top_two(eligible) - baseline
    if len(rows) >= MIN_OBS:
        rank = _rank_corr([r["score"] for r in rows], [r["ret"] for r in rows])
        if rank is not None:
            metrics["rank_ic"] = rank
    return metrics


def _summary(records: list[dict]) -> dict:
    first = records[0]
    status = Counter()
    groups = Counter()
    daily = defaultdict(list)
    complete = 0
    for record in records:
        if record["threshold"] != first["threshold"]:
            raise ValueError("threshold changed under the same policy")
        rows = record["rows"]
        status.update(r["status"] for r in rows)
        groups.update(r["group"] for r in rows)
        if not rows or any(r["status"] != "mature" for r in rows):
            continue
        complete += 1
        for key, value in _daily(rows).items():
            daily[key].append(value)

    gaps = sorted(daily["gap"])
    result = {
        "policy_id": first["policy_id"],
        "threshold": first["threshold"],
        "first": first["signal_date"],
        "last": records[-1]["signal_date"],
        "days": len(records),
        "n": status.total(),
        "mature": status["mature"],
        "pending": status["pending"] + status["open"],
        "blocked": status["unavailable"] + status["revised"],
        "complete_days": complete,
        "better_days": sum(g > 0 for g in gaps),
        "worse_days": sum(g < 0 for g in gaps),
        "tied_days": sum(g == 0 for g in gaps),
        # The lowest leave-one-out mean omits the best day, and vice versa.
        "leave_one_out_min": fmean(gaps[:-1]) if len(gaps) > 1 else None,
        "leave_one_out_max": fmean(gaps[1:]) if len(gaps) > 1 else None,
    }
    for group in _GROUPS:
        result[f"{group}_n"] = groups[group]
        result[f"{group}_avg"] = fmean(daily[group]) if daily[group] else None
    for name, key in (
        ("gap", "gap"),
        ("gate", "gate_gap"),
        ("top2", "top2_gap"),
        ("rank", "rank_ic"),
    ):
        result[f"{name}_days"] = len(daily[key])
        result[key] = fmean(daily[key]) if daily[key] else None
    return result


def summarize_forward(records: list[dict]) -> list[dict]:
    """Summarize a single market up to the caller's cutoff, newest policy first.

    Counts cover all registrations. Estimates average equally across qualifying
    complete days. Returns and differences are fractions, with None for no estimate.
    """
    by_day = {}
    for record in records:
        _validate(record)
        day = record["signal_date"]
        if day in by_day:
            raise ValueError("duplicate market date")
        by_day[day] = record
    policies = defaultdict(list)
    for day in sorted(by_day):
        record = by_day[day]
        policies[record["policy_id"]].append(record)
    return sorted((_summary(p) for p in policies.values()), key=lambda p: p["last"], reverse=True)
