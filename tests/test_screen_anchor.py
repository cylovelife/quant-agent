"""A same-day anchor pins only the first eligible intraday budget, never any old quotes.

@author cylovelife
"""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from quant_agent.application.investing.screen_anchor import (
    load_anchor,
    publish_anchors,
    read_anchor,
)
from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.trading.labels import LabelSpec
from quant_agent.infrastructure.persistence.snapshots import atomic_json

DAY = "2026-06-01"
ASOF = "2026-05-29"


@pytest.fixture
def inputs():
    cfg = {
        "kline_budget": {"cn": 2, "etf": 2},
        "top_picks_per_market": 1,
        "backtest_top_n": 2,
        "filters": {"cn": {}, "etf": {}},
    }
    params = {"version": "v1", "weights": {"rsi": 1.0}, "score_threshold": 62.0}
    rows = [
        dict(code=f"00000{i}", price=10.0, pct=-i, amount=2e8, name=f"X{i}") for i in range(1, 4)
    ]
    codes = [row["code"] for row in rows]
    info = dict(
        trace=rows,
        budgeted=2,
        observed=3,
        prefiltered=3,
        filtered_codes=codes[::-1],
        budget_codes=codes[:0:-1],
        filter={},
        stability={"mode": "regular", "base_budget": 2},
    )
    screen = dict(
        observed=DAY,
        asof=ASOF,
        intraday=True,
        version="screen-v2",
        min_history=100,
        weights=params["weights"],
        indicators={},
        params_version="v1",
        label_id=LabelSpec.from_params(params).label_id,
        threshold=62.0,
        limit=1,
        bt_limit=2,
        snapshot_id="f" * 64,
        markets={"cn": info, "etf": deepcopy(info)},
    )
    observations = {
        m: dict(source=source, observed_at=DAY + "T01:30:00+00:00")
        for m, source in (("cn", "tencent_rank_pct"), ("etf", "eastmoney_clist"))
    }
    contract = dict(
        universe={"cn": codes, "etf": codes},
        universe_observation={"markets": observations},
        asof=ASOF,
        freshness_asof=ASOF,
        captured_at=DAY + "T09:31:00+08:00",
        snapshot_id=screen["snapshot_id"],
        calendar=dict(reference=["etf", "510300", "qfq"], usable_at_cutoff=True, sessions=[ASOF]),
        series={
            f"{m}:{c}": dict(data_usable=True, new_signal_allowed=True)
            for m in ("cn", "etf")
            for c in codes
        },
    )
    contract["series"]["etf:510300"] = {"data_usable": True}
    return screen, contract, cfg, params


def archive(state, screen, contract, *_):
    contract["record_id"] = digest(canonical_json(contract))
    screen["record_id"] = contract["record_id"]
    screen["trace_digest"] = digest(canonical_json(screen))
    atomic_json(state / "data_contract" / f"check_{contract['record_id']}.json", contract)
    atomic_json(state / "screening" / f"{contract['record_id']}.json", screen)


def test_first_per_market_pin_exposes_members_no_quotes_and_resolves_original(tmp_path, inputs):
    second = deepcopy(inputs)
    second[1]["captured_at"] = DAY + "T15:59:00+08:00"
    second[0]["markets"]["cn"]["trace"][2]["name"] = "New"
    inputs[1]["universe_observation"]["markets"]["etf"]["source"] = "tencent_quote_list"
    for item in (inputs, second):
        archive(tmp_path, *item)
        publish_anchors(tmp_path, *item, quick=False)
    screen, _, cfg, params = inputs
    assert load_anchor(tmp_path, "cn", DAY, cfg, params) == dict(
        record_id=screen["record_id"],
        trace_digest=screen["trace_digest"],
        source="tencent_rank_pct",
        observed_at=DAY + "T01:30:00+00:00",
        members=[{"code": "000003", "name": "X3"}, {"code": "000002", "name": "X2"}],
    )
    assert load_anchor(tmp_path, "etf", DAY, cfg, params)["record_id"] == second[0]["record_id"]
    assert load_anchor(tmp_path, "cn", "2026-06-02", cfg, params) is None
    replay = read_anchor(tmp_path, "cn", DAY, cfg, params, second[0]["record_id"])
    assert replay["members"][0]["name"] == "New"
    assert not (tmp_path / "forward_screening").exists()


@pytest.mark.parametrize(
    "invalid",
    [
        "quick",
        "weekend",
        "premarket",
        "postmarket",
        "stale",
        "naive",
        "after_freeze",
        "late_freeze",
        "partial",
        "cross_market",
        "plan_source",
        "wrong_snapshot",
        "shuffled",
        "wrong_mode",
        "not_intraday",
        "after_close",
        "v1",
        "missing",
        "reference",
        "wrong_universe",
        "short_budget",
    ],
)
def test_ineligible_observations_do_not_claim_a_day(tmp_path, inputs, invalid):
    screen, contract, cfg, params = inputs
    board = contract["universe_observation"]["markets"]["cn"]
    info = screen["markets"]["cn"]
    if invalid == "weekend":
        screen["observed"] = "2026-05-30"
        board["observed_at"] = "2026-05-30T10:00:00+08:00"
        contract["captured_at"] = "2026-05-30T10:30:00+08:00"
    elif invalid == "premarket":
        board["observed_at"] = DAY + "T09:29:59+08:00"
    elif invalid == "postmarket":
        board["observed_at"] = DAY + "T16:00:00+08:00"
        contract["captured_at"] = DAY + "T16:01:00+08:00"
    elif invalid == "stale":
        board["observed_at"] = "2026-05-29T12:00:00+08:00"
    elif invalid == "naive":
        board["observed_at"] = DAY + "T09:30:00"
    elif invalid == "after_freeze":
        board["observed_at"] = DAY + "T09:32:00+08:00"
    elif invalid == "late_freeze":
        contract["captured_at"] = DAY + "T16:00:00+08:00"
    elif invalid == "partial":
        info["budget_codes"].pop()
    elif invalid == "cross_market":
        board["source"] = "eastmoney_clist"
    elif invalid == "plan_source":
        info["stability"]["source"] = "eastmoney_clist"
    elif invalid == "wrong_snapshot":
        contract["snapshot_id"] = screen["snapshot_id"] = ""
    elif invalid == "shuffled":
        info["budget_codes"].reverse()
    elif invalid == "wrong_mode":
        info["stability"]["mode"] = "held"
    elif invalid == "not_intraday":
        screen["intraday"] = False
    elif invalid == "after_close":
        screen["asof"] = contract["asof"] = DAY
    elif invalid == "v1":
        screen["version"] = "screen-v1"
    elif invalid == "missing":
        contract["series"]["cn:000003"]["data_usable"] = False
    elif invalid == "reference":
        contract["calendar"]["usable_at_cutoff"] = False
    elif invalid == "wrong_universe":
        contract["universe"]["cn"] = ["000002", "000003"]
    elif invalid == "short_budget":
        info["stability"]["base_budget"] = 1
    archive(tmp_path, *inputs)
    publish_anchors(tmp_path, *inputs, quick=invalid == "quick")
    assert load_anchor(tmp_path, "cn", screen["observed"], cfg, params) is None


@pytest.mark.parametrize(
    "change", ["check", "trace", "index", "removed", "weights", "budget", "filter", "threshold"]
)
def test_no_fallback_to_other_observations_after_corruption_or_drift(tmp_path, inputs, change):
    archive(tmp_path, *inputs)
    publish_anchors(tmp_path, *inputs, quick=False)
    screen, _, cfg, params = deepcopy(inputs)
    rid = screen["record_id"]
    assert load_anchor(tmp_path, "cn", DAY, cfg, params)
    if change == "trace":
        (tmp_path / "screening" / f"{rid}.json").write_text("{}")
    if change == "index":
        pin = tmp_path / "screening" / "anchors" / DAY / "cn.json"
        raw = json.loads(pin.read_bytes())
        pin.write_bytes(canonical_json({**raw, "record_id": "../invalid"}))
    if change == "removed":
        (tmp_path / "screening" / f"{rid}.json").unlink()
    if change == "check":
        (tmp_path / "data_contract" / f"check_{rid}.json").write_text("[]")
    if change == "weights":
        params["weights"]["rsi"] = 0.9
    if change == "budget":
        cfg["kline_budget"]["cn"] = 3
    if change == "filter":
        cfg["filters"]["cn"]["min_price"] = 15
    if change == "threshold":
        params["score_threshold"] = 60
    assert load_anchor(tmp_path, "cn", DAY, cfg, params) is None
    if change != "index":
        with pytest.raises(ValueError):
            read_anchor(tmp_path, "cn", DAY, cfg, params, rid)


def test_concurrent_publication_and_invalid_paths(tmp_path, inputs):
    archive(tmp_path, *inputs)
    with ThreadPoolExecutor(max_workers=3) as threads:
        list(threads.map(lambda _: publish_anchors(tmp_path, *inputs, quick=False), range(6)))
    _, _, cfg, params = inputs
    assert load_anchor(tmp_path, "etf", DAY, cfg, params)
    with pytest.raises(ValueError):
        read_anchor(tmp_path, "etf", DAY, cfg, params, "../other")
    assert load_anchor(tmp_path, "../etf", DAY, cfg, params) is None
    assert load_anchor(tmp_path, "cn", "../../etc", cfg, params) is None


@pytest.mark.parametrize("case", ["contract", "screen"])
def test_cannot_mix_mutated_inputs_and_frozen_trace(tmp_path, inputs, case):
    archive(tmp_path, *inputs)
    screen, contract, cfg, params = inputs
    if case == "contract":
        contract["universe_observation"]["markets"]["cn"]["source"] = "eastmoney_clist"
    else:
        screen["markets"]["cn"]["budget_codes"].reverse()
    publish_anchors(tmp_path, *inputs, quick=False)
    assert load_anchor(tmp_path, "cn", DAY, cfg, params) is None
