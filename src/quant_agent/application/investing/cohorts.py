"""Read-only comparisons on originally published short lists, by market and version.

@author cylovelife
"""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from math import isfinite
from pathlib import Path
from statistics import fmean

from quant_agent.domain.trading.labels import LABEL_VERSION, SUPPORTED_MARKETS, LabelSpec

Key = tuple[str, str, str, str]  # signal day, market, instrument, label identity


def _day(value: str | None) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class _Outcome:
    score: float
    ret: float
    entry: str
    end: str


def _read_feedback(path: Path, label_id: str, asof: str) -> tuple[dict[Key, _Outcome], set[Key]]:
    """Drop future outcomes before resolving duplicates, so later rows cannot alter a replay."""
    outcomes: dict[Key, _Outcome] = {}
    conflicts: set[Key] = set()
    if not path.exists():
        return outcomes, conflicts
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (
                row.get("market") not in SUPPORTED_MARKETS
                or row.get("label_version") != LABEL_VERSION
                or row.get("label_id") != label_id
                or row.get("status") != "mature"
            ):
                continue
            day, entry, end = (row.get(k) for k in ("signal_date", "entry_date", "label_end_date"))
            if not all(_day(d) for d in (day, entry, end)) or not day < entry <= end <= asof:
                continue
            if row.get("date", day) != day:
                continue
            try:
                score, ret = float(row["score"]), float(row["ret"])
            except (TypeError, KeyError, ValueError):
                continue
            if not isfinite(score) or not isfinite(ret) or ret <= -1:
                continue
            key = (day, row["market"], row["code"], label_id)
            outcome = _Outcome(score, ret, entry, end)
            if outcomes.setdefault(key, outcome) != outcome:
                conflicts.add(key)
    return outcomes, conflicts


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


def _win(values: list[float]) -> float | None:
    return fmean(v > 0 for v in values) if values else None


def _top_two(rows: list[_Outcome]) -> float:
    """Allocate two slots, splitting ties at the second score without using returns."""
    cutoff = sorted((row.score for row in rows), reverse=True)[1]
    better = [row.ret for row in rows if row.score > cutoff]
    tied = [row.ret for row in rows if row.score == cutoff]
    return (sum(better) + (2 - len(better)) * fmean(tied)) / 2


@dataclass
class _Cohort:
    total: int = 0
    matched: int = 0
    conflicts: int = 0
    days: int = 0
    incomplete_days: int = 0
    returns: list[float] = field(default_factory=list)
    eligible: list[float] = field(default_factory=list)
    deltas: list[float] = field(default_factory=list)
    mixed: list[float] = field(default_factory=list)
    top: list[float] = field(default_factory=list)

    def observe(self, count: int, rows: list[_Outcome], threshold: float) -> None:
        self.total += count
        self.matched += len(rows)
        if count != len(rows):
            self.incomplete_days += 1
            return
        self.days += 1
        base = [row.ret for row in rows]
        eligible = [row.ret for row in rows if row.score >= threshold]
        self.returns.extend(base)
        self.eligible.extend(eligible)
        if eligible:
            delta = fmean(eligible) - fmean(base)
            self.deltas.append(delta)
            if len(eligible) < count:
                self.mixed.append(delta)
        if count > 2:
            self.top.append(_top_two(rows) - fmean(base))

    def summary(self, threshold: float) -> dict:
        return {
            "threshold": threshold,
            "days": self.days,
            "incomplete_days": self.incomplete_days,
            "total": self.total,
            "matched": self.matched,
            "conflicts": self.conflicts,
            "n": len(self.returns),
            "avg": _mean(self.returns),
            "win": _win(self.returns),
            "eligible_n": len(self.eligible),
            "eligible_avg": _mean(self.eligible),
            "eligible_win": _win(self.eligible),
            "paired_days": len(self.deltas),
            "daily_delta": _mean(self.deltas),
            "mixed_days": len(self.mixed),
            "mixed_delta": _mean(self.mixed),
            "top2_days": len(self.top),
            "top2_delta": _mean(self.top),
        }


def evaluate_cohorts(state: Path, params: dict, asof: str) -> dict:
    """Returns use only fully settled market days. Deltas compare same-day means.

    The original lists and the configured return policy define the sample. Threshold
    replay only filters those lists, and cannot promote previously unobserved names.
    """
    if not _day(asof):
        raise ValueError("asof must be an ISO date")
    threshold = float(params["score_threshold"])
    if not isfinite(threshold):
        raise ValueError("nonfinite score threshold")
    spec = LabelSpec.from_params(params)
    label_id = spec.label_id
    feedback, conflicts = _read_feedback(state / "outcomes_v2.csv", label_id, asof)
    groups: dict[tuple[str, str], _Cohort] = defaultdict(_Cohort)
    for path in sorted(state.glob("picks_v2_*.json")):
        day = path.stem.removeprefix("picks_v2_")
        if not _day(day) or day > asof:
            continue
        archive = json.loads(path.read_text(encoding="utf-8"))
        if (
            archive.get("date") != day
            or archive.get("label_version") != LABEL_VERSION
            or archive.get("label_id") != label_id
            or archive.get("label_spec") != spec.to_dict()
        ):
            continue
        version = archive.get("screening", {"version": "legacy"}).get("version")
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"invalid screening version in {path.name}")
        frozen: dict[str, dict[Key, float]] = defaultdict(dict)
        for pick in archive["picks"]:
            market = pick["market"]
            if market not in SUPPORTED_MARKETS:
                continue
            key = (day, market, str(pick["code"]), label_id)
            score = pick.get("score")
            previous = frozen[market].setdefault(key, score)
            if (
                not isinstance(score, (float, int))
                or not isfinite(score)
                or previous != score
                or pick.get("label_version") != LABEL_VERSION
                or pick.get("label_id") != label_id
                or pick.get("label_spec") != spec.to_dict()
                or pick.get("signal_date") != day
            ):
                conflicts.add(key)
        for market, members in frozen.items():
            cohort = groups[market, version]
            rows = []
            for key, score in members.items():
                outcome = feedback.get(key)
                if key in conflicts or (outcome and outcome.score != score):
                    cohort.conflicts += 1
                elif outcome is not None:
                    rows.append(outcome)
            cohort.observe(len(members), rows, threshold)
    result = {}
    for (market, version), cohort in groups.items():
        result.setdefault(market, {})[version] = cohort.summary(threshold)
    return result
