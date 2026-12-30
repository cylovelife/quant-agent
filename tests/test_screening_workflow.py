"""Smoke test the production short entry with synthetic source adapters.

@author cylovelife
"""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quant_agent.application.investing import evaluation, workflow
from quant_agent.entrypoints.cli import parse_args


@pytest.mark.parametrize("completed,skip", [(False, False), (True, False), (True, True)])
def test_screened_workflow_never_updates_or_backdates(tmp_path, monkeypatch, completed, skip):
    w = workflow
    day = datetime.now(ZoneInfo("Asia/Shanghai")).date()

    class ManualClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(f"{day}T17:10:00+08:00").astimezone(tz)

    monkeypatch.setattr(w, "datetime", ManualClock)
    monkeypatch.setattr("quant_agent.application.data_contracts.datetime", ManualClock)
    monkeypatch.setattr(
        "quant_agent.application.investing.forward._now",
        lambda: ManualClock.now(ZoneInfo("Asia/Shanghai")),
    )
    dates = pd.date_range(end=day, periods=110)
    daily = pd.DataFrame(
        dict(date=dates, open=10.0, close=10.0, high=10.0, low=10.0, amount=1000.0, volume=100.0)
    )
    daily.attrs.update(source="test", fetched_at="2026-01-01T16:01:00+08:00")
    spot = pd.DataFrame(dict(code=["000001"], price=10.0, pct=-2.0, name="X", amount=2e8))
    cfg = {
        "markets": ["cn"],
        "filters": {"cn": {}},
        "kline_budget": {"cn": 1},
        "backtest_top_n": 1,
        "top_picks_per_market": 1,
        "exit_model": {"enabled": False},
        "model_select": {"enabled": False},
    }
    params = dict(
        weights=dict(boll=0, rsi=0, macd=0, volume=1, trend=0, drawdown=0),
        score_threshold=62.0,
        backtest=dict(hold_days=1),
    )
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(w, "ROOT", str(tmp_path))
    monkeypatch.setattr(evaluation, "STATE", str(tmp_path / "state"))
    monkeypatch.setattr(w, "apply_runtime_config", lambda cfg: None)
    monkeypatch.setattr(w, "log", lambda *a: None)
    monkeypatch.setattr(w, "completed_date", lambda: str(dates[-1 if completed else -2])[:10])
    monkeypatch.setattr(w, "load_configs", lambda: (params, cfg))
    monkeypatch.setattr(w, "kline_fn", lambda *a: daily)
    monkeypatch.setattr(w.fetcher, "fetch_cn_rank", lambda *a: spot)
    monkeypatch.setattr(w.store, "enabled", lambda: False)
    monkeypatch.setattr(w.store, "record_health", lambda *a, **k: None)
    monkeypatch.setattr(w.dsbase, "sources_enabled", lambda: False)
    monkeypatch.setattr(w.csc_source, "available", lambda: False)
    monkeypatch.setattr(w.msel, "save_result", lambda *a: None)
    monkeypatch.setattr(w.rpt, "generate_report", lambda *a, **k: ("file", "file"))
    calls = []
    monkeypatch.setattr(
        w, "update_weights", lambda *a, **kw: calls.append(kw.get("apply")) or {"updated": False}
    )
    if not completed:
        cfg["exit_model"]["enabled"] = True
        yesterday = dates[-2].date().isoformat()
        (tmp_path / "state").mkdir()
        frozen = tmp_path / "state" / f"picks_v2_{yesterday}.json"
        frozen.write_text(
            json.dumps(
                {"date": yesterday, "picks": [{"code": "000001", "market": "cn", "score": 64}]}
            )
        )
        monkeypatch.setattr(w.portfolio, "load_book", lambda: {"positions": []})
        monkeypatch.setattr(w.portfolio, "latest_picks_file", lambda **kw: None)
        monkeypatch.setattr(w.portfolio, "save_book", lambda *a: None)
        monkeypatch.setattr(
            w.portfolio, "add_positions", lambda *a: pytest.fail("must not add positions intraday")
        )
        monkeypatch.setattr(w, "cached_phase", lambda *a, **kw: None)
    w.run(parse_args(["--mode", "short"] + (["--no-eval"] if skip else [])))
    assert calls == ([] if skip else [False])
    state = tmp_path / "state"
    manifest = json.loads(next(state.glob("run_manifest_*")).read_text())
    progress = manifest["forward"]["markets"]["cn"]
    assert progress["action"] == ("registered" if completed else "observation_only")
    assert progress["skipped_eval"] is (skip or not completed)
    if completed:
        assert progress["groups"][0]["selected_n"] == 1 and progress["new_mature"] == 0
    else:
        assert not (state / "forward_screening").exists()
    assert manifest["iteration"]["weights_frozen"]
    assert manifest["iteration"]["settlement_enabled"] is not skip
    screen = manifest["screening"]
    assert screen["intraday"] is not completed and set(screen["panel"]) == {"cn"}
    assert screen["markets"]["cn"]["selected_codes"] == ["000001"]
    assert (state / "screening" / (screen["record_id"] + ".json")).is_file()
    assert len(list(state.glob("picks_v2_*"))) == 1

    if completed:
        from quant_agent.application.investing.replay import load_inputs

        contract = json.loads((state / "data_contract/latest.json").read_text())
        pools, _ = load_inputs(tmp_path, contract, day.isoformat(), cfg, params)
        assert pools["cn"].budgeted == ["000001"]
        with pytest.raises(ValueError, match="screening"):
            load_inputs(tmp_path, contract, day.isoformat(), cfg, dict(params, score_threshold=71))
        trace = state / "screening" / (screen["record_id"] + ".json")
        obj = json.loads(trace.read_text())
        obj["markets"]["cn"]["trace"][0]["price"] = 9.9
        trace.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="screening"):
            load_inputs(tmp_path, contract, day.isoformat(), cfg, params)


def test_daily_screen_does_not_use_sealed_model_selection(monkeypatch):
    def phase(name, *args, **kwargs):
        assert name != "select_short"

    monkeypatch.setattr(workflow, "cached_phase", phase)
    cfg = dict(
        model_select={"enabled": True},
        temporal_validation={"test_end": "2026-12-30"},
        exit_model={"enabled": False},
    )
    for market in ("cn", "etf"):
        info = workflow._screen_diagnostics({}, market, cfg, {}, True)
        assert "selection_error" not in info and info["selection_status"] == "observation_only"
