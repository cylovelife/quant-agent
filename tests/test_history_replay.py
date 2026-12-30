"""Check ranking reconstruction separately from admissible outcome pairs.

@author cylovelife
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from quant_agent.application.investing import evaluation, replay
from quant_agent.application.investing.selection import RatedPool


@pytest.fixture
def history(tmp_path, monkeypatch):
    source = tmp_path / "source"
    state = source / "state"
    settled = tmp_path / "settled"
    state.mkdir(parents=True)
    settled.mkdir()
    monkeypatch.setattr(evaluation, "STATE", str(state))
    cfg = {"top_picks_per_market": 3, "backtest_top_n": 4}
    params = {"score_threshold": 62}
    inputs = {}
    rows = []

    def load(root, contract, day, config, settings):
        assert root == source and contract["asof"] == day
        return inputs[day]

    monkeypatch.setattr(replay, "load_inputs", load)

    def add(day, picks, *, blocked=(), version=None):
        contract = {"asof": day, "series": {}}
        pools, bars, archive = {}, {}, []
        for market, candidates in picks.items():
            rated = pd.DataFrame(candidates, columns=["code", "score", "ret"]).astype(
                {"score": float}
            )
            codes = rated.code.tolist()
            pools[market] = RatedPool(market, rated, codes, codes, rated)
            for code, score, ret in candidates:
                bars[market, code] = pd.DataFrame({"close": [10.0] * 100})
                contract["series"][f"{market}:{code}"] = {
                    "new_signal_allowed": code not in blocked,
                    "data_usable": True,
                }
                if code in codes[:3] and code not in blocked:
                    archive.append({"code": code, "score": score, "market": market, "ret": ret})
        path = evaluation.save_today_picks(
            archive, {}, day, params=params, data_context=contract, screening=version
        )
        inputs[day] = pools, bars
        record = json.loads((state / f"picks_v2_{day}.json").read_text())
        for p in record["picks"]:
            rows.append(
                {
                    **p,
                    "status": "mature",
                    "date": day,
                    "entry_date": "2026-01-21",
                    "label_end_date": "2026-01-23",
                }
            )
        return path

    def run(asof="2026-01-31"):
        from quant_agent.application.investing.history_replay import replay_history

        pd.DataFrame(rows).to_csv(settled / "outcomes_v2.csv", index=False)
        return replay_history(source, settled, cfg, params, asof)

    return add, run, inputs, rows


def test_complete_days_are_equal_weighted_and_versions_separated(history):
    add, run, _, _ = history
    add("2026-01-05", {"cn": [("001", 66, 0.1), ("002", 61, -0.3)], "etf": [("001", 70, -0.2)]})
    add("2026-01-06", {"cn": [("001", 62, 0.3)]})
    add("2026-01-07", {"cn": [("001", 61, -0.2)]})
    add("2026-01-08", {"cn": [("001", 99, 0.5)]}, version={"version": "v2"})
    result = run()
    cn = result["cn"]
    assert cn["days"] == cn["verified_days"] == 3
    assert cn["before_n"] == 4 and cn["after_n"] == cn["paired_days"] == 2
    assert cn["before_avg"] == pytest.approx(0.1)
    assert cn["after_avg"] == pytest.approx(0.2)
    assert cn["delta"] == pytest.approx(0.1)
    assert result["etf"]["before_avg"] == -0.2 and result["etf"]["delta"] == 0
    assert run("2026-01-22")["cn"]["delta"] is None


def test_replacements_are_unknown_even_if_csv_has_unregistered_outcome(history):
    add, run, _, rows = history
    add(
        "2026-01-05",
        {
            "cn": [
                ("001", 75, -0.1),
                ("002", 74, 0.05),
                ("003", 63, -0.05),
                ("004", 62, 0.2),
            ]
        },
        blocked={"002"},
    )
    rows.append({**rows[0], "code": "004", "ret": 0.7, "score": 62})
    cn = run()["cn"]
    assert cn["verified_days"] == 1 and cn["before_n"] == 2 and cn["after_n"] == 3
    assert cn["unknown"] == ["2026-01-05:004"]
    assert cn["paired_days"] == 0 and cn["before_avg"] is cn["after_avg"] is cn["delta"] is None


@pytest.mark.parametrize("error", ["score", "order", "missing"])
def test_rank_verification_precedes_return_comparison(history, error):
    add, run, inputs, _ = history
    day = "2026-01-05"
    add(day, {"cn": [("001", 66, 0.1), ("002", 66, -0.3)], "etf": [("001", 68, 0.02)]})
    pools, _ = inputs[day]
    if error == "score":
        pools["cn"].rated.loc[0, "score"] += 0.1
    elif error == "order":
        pools["cn"].rated = pools["cn"].rated.iloc[::-1]
    else:
        del pools["cn"]
    out = run()
    assert out["cn"]["days"] == 1 and out["cn"]["verified_days"] == 0
    assert out["cn"]["delta"] is None and out["etf"]["paired_days"] == 1


@pytest.mark.parametrize("error", ["score", "missing", "conflict"])
def test_incomplete_baseline_excludes_whole_date_even_for_removed_names(history, error):
    add, run, _, rows = history
    add("2026-01-05", {"cn": [("001", 70, 0.1), ("002", 55, -0.3)]})
    if error == "score":
        rows[1]["score"] += 0.1
    elif error == "missing":
        rows.pop()
    else:
        rows.append({**rows[1], "ret": 0.2})
    cn = run()["cn"]
    assert cn["verified_days"] == 1 and cn["paired_days"] == 0 and cn["delta"] is None


def test_single_day_can_drive_average(history):
    add, run, _, _ = history
    add("2026-01-05", {"cn": [("001", 80, 0.3), ("002", 59, -0.3)]})
    add("2026-01-06", {"cn": [("001", 62, -0.1), ("002", 60, 0.1)]})
    add("2026-01-07", {"cn": [("001", 66, 0.2)]})
    cn = run()["cn"]
    assert (cn["better_days"], cn["worse_days"], cn["tied_days"]) == (1, 1, 1)
    assert cn["leave_one_out_min"] == pytest.approx(-0.05)
    assert cn["leave_one_out_max"] == pytest.approx(0.15)
    assert run("2026-01-05")["cn"]["leave_one_out_min"] is None


@pytest.mark.parametrize("error", ["score", "code", "picks", "label", "snapshot"])
def test_incomplete_archive_does_not_certify_old_list_or_block_other_days(history, error):
    add, run, inputs, _ = history
    day = "2026-01-05"
    file = Path(add(day, {"cn": [("001", 70, 0.1)]}))
    add("2026-01-06", {"cn": [("002", 62, -0.1)]})
    archive = json.loads(file.read_text())
    if error == "snapshot":
        del inputs[day]
    elif error == "label":
        archive["picks"][0]["label_id"] = "unexpected"
    elif error == "picks":
        del archive["picks"]
    else:
        del archive["picks"][0][error]
    file.write_text(json.dumps(archive))
    cn = run()["cn"]
    assert cn["days"] == 2 and cn["verified_days"] == cn["paired_days"] == 1
    assert cn["delta"] == 0 and cn["leave_one_out_min"] is None


def test_conflicting_copy_and_missing_source_cannot_be_verified(history, tmp_path):
    add, run, _, _ = history
    for day in ("2026-01-05", "2026-01-06"):
        file = Path(add(day, {"cn": [("001", 70, 0.1)]}))
        archive = json.loads(file.read_text())
        if day == "2026-01-05":
            archive["picks"][0]["score"] = 69
        else:
            file.unlink()
        (tmp_path / "settled" / file.name).write_text(json.dumps(archive))
    cn = run()["cn"]
    assert cn["days"] == 2 and cn["verified_days"] == cn["paired_days"] == 0
