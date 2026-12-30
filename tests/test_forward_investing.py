"""Exercise the manual forward screen across snapshots, reruns and missing sessions.

@author cylovelife
"""

import json
from datetime import datetime
from unittest.mock import patch

import pandas as pd
import pytest

from quant_agent.application.data_contracts import freeze_data_contract
from quant_agent.application.investing.forward import (
    forward_status,
    register_screens,
    review_screens,
)
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.trading.labels import LabelSpec


def bars(day, change=0):
    dates = pd.bdate_range("2026-01-01", day)
    frame = pd.DataFrame(
        dict(date=dates, open=10.0, high=11.0, low=9.0, close=10.0, volume=100.0, amount=1000.0)
    )
    frame.loc[frame.date > "2026-06-01", "close"] += change
    frame.attrs.update(source="fixture", adjust="qfq", fetched_at=day + "T17:00:00+08:00")
    return frame


def observation(
    state,
    day="2026-06-01",
    market="cn",
    threshold=62.0,
    new=True,
    quick=False,
    hold=2,
    source="fixture",
    now=None,
    captured=None,
    board_time=None,
):
    ref = bars(day)
    data = {("etf", "510300"): ref}
    cfg = dict(
        filters={market: {}}, kline_budget={market: 3}, top_picks_per_market=1, backtest_top_n=2
    )
    params = dict(weights={"rsi": 1.0}, score_threshold=threshold, backtest={"hold_days": hold})
    codes = ["000001", "000002", "000003"] if new else []
    data.update({(market, c): bars(day) for c in codes})
    con = freeze_data_contract(
        {(*k, "qfq"): v for k, v in data.items()},
        {market: codes},
        day,
        str(state / "data_contract"),
        reference_key=("etf", "510300", "qfq"),
    )
    con["universe_observation"] = {
        "markets": {
            market: {"source": source, "observed_at": board_time or (day + "T17:00:00+08:00")}
        }
    }
    con["captured_at"] = captured or day + "T17:01:00+08:00"
    con.pop("record_id")
    con["record_id"] = digest(canonical_json(con))
    spec = LabelSpec.from_params(params)
    entries = [
        dict(code=c, score=score, decision=decision, name="fixture")
        for c, score, decision in zip(
            codes, [81.0, 70.0, 54.0], ["selected", "outside_limit", "observation"]
        )
    ]
    info = dict(trace=entries, budget_codes=codes, selected_codes=codes[:1], filter={})
    screen = dict(
        asof=day,
        observed=day,
        version="screen-v1",
        threshold=threshold,
        weights=params["weights"],
        indicators={},
        label_id=spec.label_id,
        limit=1,
        bt_limit=2,
        min_history=100,
        markets={market: info},
        snapshot_id=con["snapshot_id"],
        record_id=con["record_id"],
        intraday=False,
    )
    screen["trace_digest"] = digest(canonical_json(screen))
    if not new:
        screen = {}
    with patch(
        "quant_agent.application.investing.forward._now",
        create=True,
        return_value=datetime.fromisoformat(now or day + "T17:02:00+08:00"),
    ):
        reg = register_screens(
            state, [market], screen, con, params, cfg, observed=day, after_close=True, quick=quick
        )
    return reg, con, data


def review(state, day, change=None, skip=False, missing=(), quick=False, mutate=None):
    actions, contract, cache = observation(state, day, new=False, quick=quick)
    seen = []

    def fetch(code, market):
        seen.append((market, code))
        if code in missing:
            return None
        v = bars(day, (change or {}).get(code, 0.0))
        if mutate:
            mutate(v)
        return v

    result = review_screens(state, actions, contract, cache, fetch=fetch, skip_eval=skip)
    return result["markets"]["cn"], seen


def test_first_registration_immutable_and_market_scoped(tmp_path):
    first, _, _ = observation(tmp_path)
    assert first["markets"]["cn"]["action"] == "registered"
    root = tmp_path / "forward_screening"
    file = root / "cn" / "2026-06-01" / "registration.json"
    saved = file.read_bytes()
    assert observation(tmp_path, hold=4)[0]["markets"]["cn"]["action"] == "reused"
    assert observation(tmp_path, market="etf")[0]["markets"]["etf"]["action"] == "registered"
    assert file.read_bytes() == saved
    summary = forward_status(tmp_path, "2026-06-01")["markets"]
    for m in ["cn", "etf"]:
        (s,) = summary[m]["groups"]
        assert (s["selected_n"], s["reserve_n"], s["watch_n"], s["mature"], s["days"]) == (
            1,
            1,
            1,
            0,
            1,
        )
    assert not (tmp_path / "outcomes_v2.csv").exists()


def test_skip_days_and_replay_have_no_lookahead_or_double_count(tmp_path):
    observation(tmp_path)
    none, seen = review(tmp_path, "2026-06-02", skip=True)
    assert not seen and none["groups"][0]["pending"] == 3
    done, seen = review(tmp_path, "2026-06-04", {"000001": 0.4, "000002": 0.2, "000003": -0.2})
    assert done["new_mature"] == len(seen) == 3
    (group,) = done["groups"]
    assert group["days"] == group["complete_days"] == group["gap_days"] == 1
    assert group["selected_avg"] == pytest.approx(0.04)
    assert group["gap"] == pytest.approx(0.04)
    assert group["gate_gap"] == pytest.approx(0.05)
    older = forward_status(tmp_path, "2026-06-02")["markets"]["cn"]["groups"][0]
    assert older["pending"] == 3 and older["mature"] == 0
    again, seen = review(tmp_path, "2026-06-04", {"000001": -0.9})
    assert not seen and again["groups"] == done["groups"] and again["new_mature"] == 0
    assert len(list((tmp_path / "forward_screening").rglob("registration.json"))) == 1


def test_partial_blocked_then_recovered_without_mixing_policy(tmp_path):
    observation(tmp_path)
    info, _ = review(tmp_path, "2026-06-03", missing=["000002"])
    first = info["groups"][0]
    assert first["mature"] == 2 and first["blocked"] == 1 and first["complete_days"] == 0
    assert first["selected_avg"] is None and first["gap"] is None
    retry, seen = review(tmp_path, "2026-06-03")
    assert seen == [("cn", "000002")] and retry["new_mature"] == 1
    assert retry["groups"][0]["complete_days"] == 1
    observation(tmp_path, "2026-06-04", hold=3)
    groups = forward_status(tmp_path, "2026-06-04")["markets"]["cn"]["groups"]
    assert len(groups) == 2 and groups[0]["mature"] == 0 and groups[1]["mature"] == 3


def test_revision_quarantines_market_day_and_preserves_old_prefix(tmp_path):
    observation(tmp_path)
    opened, _ = review(tmp_path, "2026-06-02")
    assert opened["groups"][0]["pending"] == 3

    def revised(frame):
        frame.loc[frame.date == "2026-06-02", "close"] = 9.8

    broken, _ = review(tmp_path, "2026-06-03", mutate=revised)
    assert broken["groups"][0]["blocked"] == 3
    later, seen = review(tmp_path, "2026-06-04")
    assert not seen and later["groups"][0]["complete_days"] == 0


def test_preview_quick_or_missing_contract_never_register(tmp_path):
    initial, _, _ = observation(tmp_path, quick=True)
    assert initial["markets"]["cn"]["action"] == "quick"
    empty = register_screens(
        tmp_path,
        ["cn", "hk"],
        {},
        {"asof": "2026-06-01"},
        {},
        {},
        observed="2026-06-02",
        after_close=False,
        quick=False,
    )
    assert (
        set(empty["markets"]) == {"cn"} and empty["markets"]["cn"]["action"] == "observation_only"
    )
    assert not (tmp_path / "forward_screening").exists()


def test_do_not_recreate_corrupt_registration(tmp_path):
    observation(tmp_path)
    file = next((tmp_path / "forward_screening").rglob("registration.json"))
    obj = json.loads(file.read_text())
    obj["rows"][0]["score"] = 0
    file.write_text(json.dumps(obj))
    info, seen = review(tmp_path, "2026-06-03")
    assert info["errors"] and not info["groups"] and not seen
    assert json.loads(file.read_text())["rows"][0]["score"] == 0


def test_read_only_cli_has_no_data_or_directory_side_effects(tmp_path):
    import os
    import subprocess
    import sys

    missing = tmp_path / "does-not-exist"
    command = [sys.executable, "run.py", "--forward-status"]
    result = subprocess.run(
        command,
        env={**os.environ, "QUANT_AGENT_HOME": str(missing)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and "只读" in result.stdout
    assert not missing.exists()
    conflict = subprocess.run(
        command + ["--mode", "all"],
        env={**os.environ, "QUANT_AGENT_HOME": str(missing)},
        capture_output=True,
        text=True,
    )
    assert conflict.returncode and not missing.exists()


def test_first_writer_preserves_earliest_evidence(tmp_path):
    from quant_agent.infrastructure.persistence.forward import read_journal

    observation(tmp_path)
    journal = read_journal(tmp_path, "cn", "2026-06-01", "2026-06-03")
    labels = {row["code"]: {"status": "pending"} for row in journal.registration["rows"]}
    assert journal.append("2026-06-02", labels, {})
    assert not journal.append("2026-06-03", labels, {})
    assert read_journal(tmp_path, "cn", "2026-06-01", "2026-06-03").checked_on == "2026-06-02"


def test_same_symbol_due_on_two_days_fetched_once_and_does_not_change_screen_cache(tmp_path):
    observation(tmp_path)
    observation(tmp_path, "2026-06-02")
    actions, contract, cache = observation(tmp_path, "2026-06-04", new=False)
    cache["cn", "000001"] = bars("2026-06-04")
    codes = []

    def fetch(c, m):
        codes.append(c)
        return bars("2026-06-04")

    result = review_screens(tmp_path, actions, contract, cache, fetch=fetch)
    assert sorted(codes) == ["000002", "000003"]
    assert set(cache) == {("etf", "510300"), ("cn", "000001")}
    assert result["markets"]["cn"]["new_mature"] == 6


@pytest.mark.parametrize(
    "inputs",
    [
        dict(now="2026-06-02T00:00:01+08:00"),
        dict(now="2026-06-01T15:59:59+08:00"),
        dict(captured="2026-06-03T17:00:00+08:00"),
        dict(captured="2026-06-01T16:00:00"),
        dict(board_time="2026-06-01T09:30:00+08:00"),
    ],
)
def test_refuse_late_or_premarket_observation(tmp_path, inputs):
    result, _, _ = observation(tmp_path, **inputs)
    assert result["markets"]["cn"]["action"] != "registered"
    assert not (tmp_path / "forward_screening").exists()


def test_static_fallback_is_a_different_policy(tmp_path):
    observation(tmp_path, market="etf", source="eastmoney_clist")
    observation(tmp_path, "2026-06-03", market="etf", source="tencent_quote_list")
    status = forward_status(tmp_path, "2026-06-03")["markets"]["etf"]
    assert len(status["groups"]) == 2
