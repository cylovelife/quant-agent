"""Frozen cohorts, label cutoffs and a non-consuming weight diagnostic.

@author cylovelife
"""

import json
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from quant_agent.application.investing import evaluation as ev
from quant_agent.domain.trading.labels import LABEL_VERSION, LabelSpec


@pytest.fixture
def params(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "STATE", str(tmp_path))
    monkeypatch.setattr(ev, "PARAMS_DIR", str(tmp_path))
    return {
        "score_threshold": 62.0,
        "backtest": {"hold_days": 5, "stop_loss": -0.05, "take_profit": 0.08},
        "weights": {name: 1 / 6 for name in ev.KEY.values()},
        "iteration": {"last_used_date": "2025-12-01"},
    }


def pick(code, score, market="cn"):
    return {"market": market, "code": code, "score": score}


def freeze(day, picks, params, **kwargs):
    path = ev.save_today_picks(picks, {}, day, params=params, **kwargs)
    return json.loads(Path(path).read_text())


def labels(record, returns):
    day = record["date"]
    entry = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    return [
        {
            **p,
            "date": day,
            "entry_date": entry,
            "status": "mature",
            "label_end_date": entry,
            "ret": r,
        }
        for p, r in zip(record["picks"], returns, strict=True)
    ]


def read_cohorts(state, params, asof="2026-03-01"):
    from quant_agent.application.investing.cohorts import evaluate_cohorts

    return evaluate_cohorts(state, params, asof)


def test_diagnostic_satisfies_both_window_limits_without_consuming_feedback(params, tmp_path):
    rows = []
    for i in range(21):
        for j in range(16):
            rows.append(
                {
                    "date": f"2026-01-{i + 1:02d}",
                    "market": "cn",
                    "code": f"{j:06d}",
                    "ret": (j - 8) / 100,
                    **{field: j for field in ev.FACTORS},
                    "label_id": LabelSpec.from_params(params).label_id,
                    "label_version": LABEL_VERSION,
                }
            )
    frame = pd.DataFrame(rows)
    file = tmp_path / "outcomes_v2.csv"
    frame.to_csv(file, index=False)
    before = deepcopy(params)
    snapshot = file.read_bytes()
    window = ev._recent_complete_dates(frame, 200, min_days=20)
    assert len(window) == 320 and window.date.min() == "2026-01-02"
    assert len(ev._recent_complete_dates(frame, 321, min_days=20)) == 336
    for _ in range(2):
        result = ev.update_weights(params, apply=False)
        assert not result["updated"] and result["n_days"] == 20 and result["samples"] == 320
        assert "冻结" in result["reason"] and result["n_eff"] > 0
        assert (
            params == before
            and list(tmp_path.iterdir()) == [file]
            and file.read_bytes() == snapshot
        )
    frame.iloc[:100].to_csv(file, index=False)
    result = ev.update_weights(params, apply=False)
    assert result["n_days"] == 7 and "有效交易日不足" in result["reason"]
    assert params == before


def test_no_feedback_is_not_effective_evidence(params, tmp_path):
    result = ev.update_weights(params, apply=False)
    assert result["n_days"] == result["n_eff"] == 0 and not result["updated"]
    assert read_cohorts(tmp_path, params) == {}


def test_threshold_and_screening_version_preserve_frozen_archive(params, tmp_path):
    day = "2026-01-12"
    picks = [
        pick("000001", 61.9),
        pick("000002", 62),
        pick("159001", 60, "etf"),
        pick("000003", 72),
    ]
    screen = {"version": "v2", "observed": ["000001", "000002", "159001", "000003"]}
    context = {
        "series": {
            f"{p['market']}:{p['code']}": {"new_signal_allowed": p["code"] != "000003"}
            for p in picks
        }
    }
    rec = freeze(day, picks, params, screening=screen, data_context=context)
    assert [p["code"] for p in rec["picks"]] == ["000002"]
    assert rec["screening"] == screen
    assert freeze(day, [pick("000004", 80)], params, screening={"version": "v3"}) == rec
    assert (
        ev.save_today_picks(
            [pick("000001", float("inf"))], {}, "2026-01-13", params=params, screening=screen
        )
        is None
    )
    with pytest.raises(ValueError):
        freeze("2026-01-14", picks, params, screening={})


def test_matching_uses_whole_market_days_asof_and_versions(params, tmp_path):
    first = freeze(
        "2026-01-05", [pick("000001", 65), pick("000002", 60), pick("000001", 80, "etf")], params
    )
    second = freeze(
        "2026-01-06",
        [pick("000001", 80), pick("000002", 70), pick("000003", 70), pick("000004", 55)],
        params,
    )
    third = freeze("2026-01-07", [pick("000001", 70)], params, screening={"version": "v2"})
    rows = (
        labels(first, [0.1, -0.1, 0.08])
        + labels(second, [0.1, 0.2, 0, -0.1])
        + labels(third, [0.16])
    )
    rows[1]["label_end_date"] = "2026-01-09"
    rows += [
        rows[0],
        {**rows[1], "label_id": "unrelated"},
        {**rows[0], "code": "999999", "ret": 0.8},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "outcomes_v2.csv", index=False)
    partial = read_cohorts(tmp_path, params, "2026-01-06")
    assert set(partial["cn"]) == {"legacy"}
    cn = partial["cn"]["legacy"]
    assert (cn["total"], cn["matched"], cn["n"], cn["days"]) == (6, 1, 0, 0)
    assert cn["avg"] is None and cn["win"] is None and cn["daily_delta"] is None
    assert partial["etf"]["legacy"]["avg"] == pytest.approx(0.08)
    completed = read_cohorts(tmp_path, params)
    cn = completed["cn"]["legacy"]
    assert (cn["total"], cn["matched"], cn["n"], cn["days"]) == (6, 6, 6, 2)
    assert cn["avg"] == pytest.approx(0.2 / 6) and cn["win"] == pytest.approx(0.5)
    assert cn["eligible_n"] == 4 and cn["eligible_avg"] == pytest.approx(0.1)
    assert cn["eligible_win"] == pytest.approx(0.75)
    assert cn["paired_days"] == 2 and cn["daily_delta"] == pytest.approx(0.075)
    assert cn["top2_days"] == 1 and cn["top2_delta"] == pytest.approx(0.05)
    assert completed["cn"]["v2"]["avg"] == pytest.approx(0.16)
    assert completed["cn"]["v2"]["top2_delta"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"score": 88},
        {"status": "open"},
        {"label_version": "wrong"},
        {"entry_date": "2026-01-05"},
        {"label_end_date": "2026-01-05"},
        {"label_end_date": "2026-04-01"},
        {"signal_date": "2026-01-04"},
        {"ret": "nan"},
        {"date": "2026-01-08"},
    ],
)
def test_invalid_feedback_cannot_improve_a_partial_day(params, tmp_path, change):
    rec = freeze("2026-01-05", [pick("000001", 65), pick("000002", 62)], params)
    rows = labels(rec, [0.09, -0.04])
    rows[1].update(change)
    pd.DataFrame(rows).to_csv(tmp_path / "outcomes_v2.csv", index=False)
    info = read_cohorts(tmp_path, params)["cn"]["legacy"]
    assert info["matched"] == 1 and info["n"] == 0 and info["eligible_avg"] is None


def test_conflicting_duplicates_withhold_only_that_market_day(params, tmp_path):
    rec = freeze(
        "2026-01-05", [pick("000001", 65), pick("000002", 67), pick("159001", 53, "etf")], params
    )
    rows = labels(rec, [0.06, -0.07, -0.03])
    rows.append({**rows[1], "ret": 0.4})
    pd.DataFrame(rows).to_csv(tmp_path / "outcomes_v2.csv", index=False)
    result = read_cohorts(tmp_path, params)
    cn = result["cn"]["legacy"]
    assert cn["conflicts"] == 1 and cn["n"] == 0 and cn["matched"] == 1
    etf = result["etf"]["legacy"]
    assert etf["n"] == 1 and etf["eligible_n"] == 0 and etf["daily_delta"] is None


def test_settling_another_day_does_not_hide_conflicts(params, tmp_path):
    first = freeze("2026-01-05", [pick("000001", 65)], params)
    freeze("2026-01-06", [pick("000002", 76)], params)
    rows = labels(first, [0.08])
    rows.append({**rows[0], "ret": -0.08})
    file = tmp_path / "outcomes_v2.csv"
    pd.DataFrame(rows).to_csv(file, index=False)
    bars = pd.DataFrame(
        {
            "date": ["2026-01-06", "2026-01-07"],
            "open": [10.0, 10.0],
            "close": [10.0, 11.0],
            "low": [9.0, 10.0],
            "high": [10.0, 11.0],
        }
    )
    result = ev.evaluate_previous(None, "2026-01-07", kline_fn=lambda *a: bars)
    assert result["count"] == 1
    info = read_cohorts(tmp_path, params)["cn"]["legacy"]
    assert info["n"] == 1 and info["conflicts"] == 1
    assert info["avg"] == pytest.approx(0.1)


def test_duplicate_outcomes_after_cutoff_do_not_change_asof_evidence(params, tmp_path):
    rec = freeze("2026-01-05", [pick("000001", 65)], params)
    rows = labels(rec, [0.09])
    rows.append({**rows[0], "label_end_date": "2026-01-09", "ret": -0.07})
    pd.DataFrame(rows).to_csv(tmp_path / "outcomes_v2.csv", index=False)
    initial = read_cohorts(tmp_path, params, "2026-01-06")["cn"]["legacy"]
    assert initial["n"] == 1 and initial["avg"] == pytest.approx(0.09)
    assert initial["paired_days"] == 1 and initial["daily_delta"] == 0
    assert initial["mixed_days"] == 0 and initial["mixed_delta"] is None
    later = read_cohorts(tmp_path, params, "2026-01-09")["cn"]["legacy"]
    assert later["n"] == 0 and later["conflicts"] == 1


def test_malformed_or_conflicting_pick_invalidates_its_market_day(params, tmp_path):
    rec = freeze("2026-01-05", [pick("000001", 65), pick("000002", 76)], params)
    pd.DataFrame(labels(rec, [0.08, -0.05])).to_csv(tmp_path / "outcomes_v2.csv", index=False)
    rec["picks"].append({**rec["picks"][1], "score": 71})
    path = tmp_path / "picks_v2_2026-01-05.json"
    path.write_text(json.dumps(rec))
    report = read_cohorts(tmp_path, params)["cn"]["legacy"]
    assert report["total"] == 2 and report["n"] == 0 and report["conflicts"] == 1
    assert read_cohorts(tmp_path, {**params, "backtest": {"hold_days": 1}}) == {}
