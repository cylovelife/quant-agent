"""Forward validation freezes only observations available by the manual run's cutoff.

@author cylovelife
"""

import json
from copy import deepcopy

import pandas as pd
import pytest

from quant_agent.domain.research.forward_labels import freeze_prices, resolve_forward
from quant_agent.domain.trading.labels import LabelSpec, resolve_trade

DAYS = ["2026-09-28", "2026-09-29", "2026-09-30", "2026-10-09", "2026-10-12", "2026-10-13"]
SIGNAL = DAYS[1]
SPEC = LabelSpec(hold_days=3, stop_loss=-0.05, take_profit=0.08)


@pytest.fixture
def bars():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(DAYS),
            "open": [97, 99, 100, 102, 104, 101],
            "high": [101, 102, 106, 109, 110, 105],
            "low": [96, 94, 99, 98, 101, 90],
            "close": [98, 101, 102, 104, 105, 92],
            "volume": 100,
            "amount": 1000,
        }
    )
    frame.attrs["adjust"] = "qfq"
    return frame


@pytest.fixture
def frozen(bars):
    return freeze_prices(bars.iloc[:2])


def test_freeze_serializable_ohlc_and_provenance(bars):
    bars.attrs = {"data_provenance": {"adjust": "qfq"}}
    frozen = freeze_prices(bars.iloc[:2])
    bars.loc[1, "close"] = 96
    assert json.loads(json.dumps(frozen, allow_nan=False)) == {
        DAYS[0]: [97, 101, 96, 98],
        SIGNAL: [99, 102, 94, 101],
    }


def test_manual_run_skipping_sessions_uses_first_subsequent_open_and_frozen_rule(bars, frozen):
    result = resolve_forward(bars, SIGNAL, SPEC, DAYS[-1], DAYS, frozen)
    truth = resolve_trade(bars, SIGNAL, SPEC, asof=DAYS[-1], calendar=DAYS)
    for key in ("entry_date", "entry_price", "label_id", "label_end_date", "reason", "ret"):
        assert result[key] == truth[key]
    assert result["status"] == "mature"
    assert result["ret"] == pytest.approx(0.05)
    assert result["label_end_date"] == DAYS[4]
    assert list(result["seen_prices"]) == DAYS[1:5]


def test_partial_runs_never_settle_early_or_look_ahead(bars, frozen):
    first = resolve_forward(bars, SIGNAL, SPEC, SIGNAL, DAYS, frozen)
    assert first["status"] == "pending" and first["seen_prices"] == {SIGNAL: frozen[SIGNAL]}
    partial = resolve_forward(bars, SIGNAL, SPEC, DAYS[2], DAYS, frozen, first)
    assert partial["status"] == "open"
    for result in (first, partial):
        assert result["label_id"] == SPEC.label_id
        assert result["ret"] is None and result["label_end_date"] is None
    bars.loc[3:, "open"] = -1
    bars.loc[4:, "date"] = pd.Timestamp(DAYS[4])
    repeat = resolve_forward(bars, SIGNAL, SPEC, DAYS[2], DAYS, frozen, partial)
    assert repeat == partial
    assert list(repeat["seen_prices"]) == DAYS[1:3]


def test_early_exit_and_mature_are_immutable(bars, frozen):
    bars.loc[2, ["high", "close"]] = [111, 109]
    done = resolve_forward(bars, SIGNAL, SPEC, DAYS[-1], DAYS, frozen)
    assert done["status"] == "mature" and done["ret"] == pytest.approx(0.09)
    assert done["label_end_date"] == DAYS[2] and done["reason"] == "止盈"
    assert list(done["seen_prices"]) == DAYS[1:3]
    bars.loc[2, "close"] = 99
    assert resolve_forward(bars, SIGNAL, SPEC, DAYS[-1], DAYS, frozen, done) == done
    assert resolve_forward(None, SIGNAL, SPEC, DAYS[-1], [], frozen, done) == done


@pytest.mark.parametrize(
    "attrs",
    [
        {},
        {"adjust": "raw"},
        {"data_provenance": {"adjust": "hfq"}},
        {"adjust": "qfq", "data_provenance": {"adjust": "raw"}},
    ],
)
def test_reject_unknown_or_wrong_adjustment(bars, frozen, attrs):
    bars.attrs = attrs
    with pytest.raises(ValueError, match="qfq"):
        freeze_prices(bars)
    outcome = resolve_forward(bars, SIGNAL, SPEC, DAYS[-1], DAYS, frozen)
    assert outcome["status"] == "unavailable" and outcome["ret"] is None


@pytest.mark.parametrize("dates", [[], DAYS[2:], DAYS[:-1], DAYS[:3] + DAYS[4:], DAYS + [DAYS[-1]]])
def test_reference_calendar_must_cover_signal_cutoff_and_expected_path(bars, frozen, dates):
    out = resolve_forward(bars, SIGNAL, SPEC, DAYS[-1], dates, frozen)
    assert out["status"] == "unavailable" and out["ret"] is None and out["reason"]


@pytest.mark.parametrize(
    "problem",
    [
        "missing_signal",
        "missing_entry",
        "missing_middle",
        "no_cutoff",
        "bad_price",
        "zero_volume",
        "duplicate_day",
        "unsorted",
    ],
)
def test_incomplete_or_invalid_input_never_creates_returns(bars, frozen, problem):
    if problem.startswith("missing_") or problem == "no_cutoff":
        bars = bars.drop(
            index={"missing_signal": 1, "missing_entry": 2, "missing_middle": 3, "no_cutoff": 5}[
                problem
            ]
        )
    elif problem == "bad_price":
        bars.loc[3, "open"] = 0
    elif problem == "zero_volume":
        bars.loc[2, "volume"] = 0
    elif problem == "duplicate_day":
        bars.loc[2, "date"] = bars.loc[1, "date"]
    else:
        bars = bars.iloc[::-1]
    out = resolve_forward(bars, SIGNAL, SPEC, DAYS[-1], DAYS, frozen)
    assert out["status"] == "unavailable" and out["ret"] is None and out["label_end_date"] is None


@pytest.mark.parametrize("row,column", [(0, "open"), (1, "close"), (2, "low"), (3, "high")])
def test_history_revision_includes_prior_open_prefix_and_is_terminal(bars, frozen, row, column):
    partial = resolve_forward(bars, SIGNAL, SPEC, DAYS[3], DAYS, frozen)
    saved = deepcopy(partial)
    changed = bars.copy()
    changed.loc[row, column] += 1
    result = resolve_forward(changed, SIGNAL, SPEC, DAYS[-1], DAYS, frozen, partial)
    assert result["status"] == "revised" and result["ret"] is None
    assert result["seen_prices"] == saved["seen_prices"] and partial == saved
    assert resolve_forward(bars, SIGNAL, SPEC, DAYS[-1], DAYS, frozen, result) == result


def test_missing_bar_preserves_prior_prefix_for_recovery(bars, frozen):
    opened = resolve_forward(bars, SIGNAL, SPEC, DAYS[3], DAYS, frozen)
    failed = resolve_forward(None, SIGNAL, SPEC, DAYS[4], DAYS, frozen, opened)
    assert failed["status"] == "unavailable"
    failed = resolve_forward(bars.drop(index=2), SIGNAL, SPEC, DAYS[4], DAYS, frozen, failed)
    assert failed["status"] == "unavailable" and failed["seen_prices"] == opened["seen_prices"]
    bars.loc[:, "volume"] = 1000
    bars.loc[:, "amount"] = 500
    done = resolve_forward(bars.iloc[1:], SIGNAL, SPEC, DAYS[-1], DAYS, frozen, failed)
    assert done["status"] == "mature" and done["ret"] == pytest.approx(0.05)


def test_prior_with_different_label_cannot_be_reused(bars, frozen):
    old = resolve_forward(bars, SIGNAL, SPEC, DAYS[3], DAYS, frozen)
    with pytest.raises(ValueError, match="label"):
        resolve_forward(bars, SIGNAL, LabelSpec(1), DAYS[4], DAYS, frozen, old)


def test_nonempty_history_must_end_at_registration_date(bars, frozen):
    with pytest.raises(ValueError, match="signal"):
        resolve_forward(bars, SIGNAL, SPEC, DAYS[3], DAYS, {})
    with pytest.raises(ValueError, match="signal"):
        resolve_forward(bars, SIGNAL, SPEC, DAYS[3], DAYS, freeze_prices(bars))


def test_small_change_cannot_turn_a_prior_open_trade_into_an_early_exit(bars, frozen):
    spec = LabelSpec(hold_days=3, take_profit=0.020000000005)
    old = resolve_forward(bars, SIGNAL, spec, DAYS[2], DAYS, frozen)
    assert old["status"] == "open"
    bars["close"] = bars["close"].astype(float)
    bars.loc[2, "close"] += 1e-9
    revised = resolve_forward(bars, SIGNAL, spec, DAYS[3], DAYS, frozen, old)
    assert revised["status"] == "revised" and revised["ret"] is None
    assert revised["seen_prices"] == old["seen_prices"]


def test_history_freeze_rejects_duplicate_dates_and_zero_prices(bars):
    with pytest.raises(ValueError, match="invalid daily prices"):
        freeze_prices(bars.iloc[[0, 1, 1]])
    bars.loc[0, "low"] = 0
    with pytest.raises(ValueError, match="invalid daily prices"):
        freeze_prices(bars)


def test_reject_later_observation_supplied_to_earlier_cutoff(bars, frozen):
    settled = resolve_forward(bars, SIGNAL, SPEC, DAYS[-1], DAYS, frozen)
    with pytest.raises(ValueError, match="cutoff"):
        resolve_forward(bars, SIGNAL, SPEC, DAYS[2], DAYS, frozen, settled)


def test_unconfirmed_or_missing_origin_does_not_register_a_new_path(bars, frozen):
    outcome = resolve_forward(bars.iloc[2:], SIGNAL, SPEC, DAYS[-1], DAYS, frozen)
    assert outcome["status"] == "unavailable" and outcome["ret"] is None
    assert outcome["seen_prices"] == {SIGNAL: frozen[SIGNAL]}
