"""Single-market forward diagnostics on synthetic, pre-registered groups.

@author cylovelife
"""

import json
from copy import deepcopy
from math import sqrt

import pytest

from quant_agent.domain.research.forward_metrics import summarize_forward


def row(code, score, group, ret=None, status="mature"):
    return dict(code=code, score=score, group=group, status=status, ret=ret)


def day(number, *rows, policy="p1", threshold=62):
    return dict(
        signal_date=f"2026-01-{number:02d}", policy_id=policy, threshold=threshold, rows=list(rows)
    )


def test_policies_sorted_by_last_date_and_kept_separate():
    assert summarize_forward([]) == []
    records = [
        day(3, row("A", 62, "selected", 0.1)),
        day(2, row("A", 63, "watch", -0.2), policy="p2", threshold=65),
        day(1),
    ]
    original = deepcopy(records)
    current, previous = summarize_forward(records)
    assert records == original
    assert current["policy_id"] == "p1" and current["threshold"] == 62
    assert current["first"] == "2026-01-01" and current["last"] == "2026-01-03"
    assert current["days"] == 2 and current["complete_days"] == current["n"] == 1
    assert current["selected_avg"] == 0.1 and current["watch_avg"] is None
    assert previous["policy_id"] == "p2" and previous["threshold"] == 65
    assert previous["days"] == previous["complete_days"] == 1
    assert previous["watch_avg"] == -0.2 and previous["selected_avg"] is None
    assert current["gap"] is previous["gap"] is None


def test_registered_counts_include_incomplete_days_but_estimates_exclude_entire_date():
    records = [
        day(1),
        day(
            2,
            row("001", 80, "selected", 0.8),
            row("002", 79, "selected", 0.2),
            row("003", 70, "reserve", 0.1),
            row("004", 61, "watch", -0.3),
            row("005", 60, "watch", 0.02),
            row("006", 58, "watch", status="pending"),
        ),
        day(3, row("001", 70, "selected", 0.5, "open"), row("002", 47, "watch", -0.2)),
        day(4, row("001", 70, "selected", -0.1), row("002", 69, "reserve", status="unavailable")),
        day(5, row("001", 70, "selected", -0.1), row("002", 40, "watch", status="revised")),
    ]
    (result,) = summarize_forward(records)
    assert result["days"] == 5 and result["complete_days"] == 0
    assert result["n"] == 12 and result["mature"] == 8
    assert result["pending"] == result["blocked"] == 2
    assert (result["selected_n"], result["reserve_n"], result["watch_n"]) == (5, 2, 5)
    for key in (
        "gap_days",
        "gate_days",
        "top2_days",
        "rank_days",
        "better_days",
        "worse_days",
        "tied_days",
    ):
        assert result[key] == 0
    for key in (
        "selected_avg",
        "reserve_avg",
        "watch_avg",
        "gap",
        "gate_gap",
        "top2_gap",
        "rank_ic",
        "leave_one_out_min",
        "leave_one_out_max",
    ):
        assert result[key] is None


def test_pair_by_date_then_average_equally_and_keep_unpaired_group_observations():
    records = [
        day(
            1,
            row("01", 82, "selected", 0.1),
            row("02", 80, "selected", 0.3),
            row("03", 70, "reserve", 0.0),
            row("04", 50, "watch", 0.0),
            row("05", 40, "watch", -0.3),
        ),
        day(2, row("01", 62, "selected", -0.1), row("02", 50, "watch", 0.1)),
        day(3, row("01", 70, "selected", 0.0), row("02", 65, "reserve", 0.0)),
        day(4, row("01", 44, "watch", 0.2)),
        day(5, row("01", 75, "selected", 0.4)),
        day(6, row("01", 76, "selected", 0.9), row("02", 53, "watch", status="pending")),
    ]
    (result,) = summarize_forward(records)
    assert result["complete_days"] == 5 and result["days"] == 6
    assert result["selected_avg"] == pytest.approx(0.125)
    assert result["reserve_avg"] == 0 and result["watch_avg"] == pytest.approx(0.05)
    # Daily gaps are +0.3, -0.2 and zero. Every unselected name has the same weight.
    assert result["gap_days"] == 3 and result["gap"] == pytest.approx(0.1 / 3)
    assert (result["better_days"], result["worse_days"], result["tied_days"]) == (1, 1, 1)
    assert result["leave_one_out_min"] == pytest.approx(-0.1)
    assert result["leave_one_out_max"] == pytest.approx(0.15)
    assert result["gate_days"] == 2 and result["gate_gap"] == pytest.approx(1 / 24)
    assert result["top2_days"] == 1 and result["top2_gap"] == pytest.approx(1 / 15)
    json.dumps(result, allow_nan=False)


def test_top_two_split_the_cutoff_even_across_groups_and_rank_uses_all_scores():
    tied = day(
        1,
        row("a", 90, "selected", 0.3),
        row("b", 80, "selected", 0.1),
        row("c", 80, "reserve", 0.2),
        row("d", 80, "reserve", -0.1),
        row("e", 62, "reserve", -0.2),
        row("f", 61, "watch", -0.3),
    )
    (result,) = summarize_forward([tied])
    tied["rows"].reverse()
    assert summarize_forward([tied]) == [result]
    assert result["top2_days"] == 1
    assert result["top2_gap"] == pytest.approx((0.3 + 0.2 / 3) / 2 - 0.3 / 5)
    assert (
        result["gap_days"] == 1
        and result["leave_one_out_min"] is result["leave_one_out_max"] is None
    )
    assert result["rank_ic"] == pytest.approx(sqrt(31 / 35))
    # A second valid date should have equal weight despite fewer names.
    reverse = day(2, *(row(str(i), 58 - i, "watch", i / 100) for i in range(5)))
    few = day(3, *(row(str(i), 55 + i, "watch", i / 100) for i in range(4)))
    constant = day(4, *(row(str(i), 58, "watch", i / 100) for i in range(5)))
    flat = day(5, *(row(str(i), 58 - i, "watch", 0.1) for i in range(5)))
    (mixed,) = summarize_forward([tied, reverse, few, constant, flat])
    assert mixed["rank_days"] == 2 and mixed["rank_ic"] == pytest.approx((sqrt(31 / 35) - 1) / 2)


def test_top_tie_spans_two_slots_and_comparison_requires_more_than_two_eligible():
    records = [
        day(
            1,
            row("a", 78, "selected", 0.3),
            row("b", 78, "reserve", -0.1),
            row("c", 78, "reserve", 0.1),
            row("d", 65, "reserve", -0.3),
        ),
        day(2, row("a", 73, "selected", 0.1), row("b", 72, "reserve", -0.2)),
    ]
    (result,) = summarize_forward(records)
    assert result["top2_days"] == 1 and result["top2_gap"] == pytest.approx(0.1)
    assert result["gate_days"] == 0 and result["gate_gap"] is None


@pytest.mark.parametrize(
    "records",
    [
        [day(1), day(1)],
        [day(1), day(1, policy="p2")],
        [day(1), day(2, threshold=65)],
        [day(1, policy=" ")],
        [day(1, threshold=float("inf"))],
        [day(32)],
        [day(1, row("a", 70, "selected", 0.1), row("a", 65, "reserve", 0.1))],
        [day(1, row("a", 62, "watch", 0.1))],
        [day(1, row("a", 61, "reserve", 0.1))],
        [day(1, row("a", 61, "selected", 0.1))],
        [day(1, row("a", 64, "other", 0.1))],
        [day(1, row("a", 62, "selected", status="unknown"))],
        [day(1, row("a", float("nan"), "watch", 0.2))],
        [day(1, row("a", 70, "selected", None))],
        [day(1, row("a", 70, "selected", float("inf")))],
    ],
)
def test_reject_invalid_or_ambiguous_records(records):
    with pytest.raises(ValueError):
        summarize_forward(records)


def test_identical_returns_cannot_be_a_win_or_a_loss_due_to_group_sizes():
    record = day(
        1,
        row("a", 80, "selected", 0.1),
        row("b", 75, "selected", 0.1),
        row("c", 64, "selected", 0.1),
        row("d", 61, "watch", 0.1),
    )
    (result,) = summarize_forward([record])
    assert result["tied_days"] == result["gap_days"] == 1
    assert result["better_days"] == result["worse_days"] == 0
    assert result["gap"] == result["gate_gap"] == result["top2_gap"] == 0


def test_zero_rank_ic_and_gate_without_selections_are_observed():
    record = day(
        1,
        row("a", 58, "watch", 0.1),
        row("b", 59, "watch", 0.5),
        row("c", 60, "watch", 0.4),
        row("d", 62, "reserve", 0.3),
        row("e", 78, "reserve", 0.2),
    )
    (result,) = summarize_forward([record])
    assert result["rank_days"] == 1 and result["rank_ic"] == 0
    assert result["gate_days"] == 1 and result["gate_gap"] == pytest.approx(-1 / 12)
    assert result["gap_days"] == 0 and result["gap"] is None
