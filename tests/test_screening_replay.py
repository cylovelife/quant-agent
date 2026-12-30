"""Test boundaries of the offline screening replay.

@author cylovelife
"""

import pytest

from quant_agent.application.investing.replay import load_inputs
from quant_agent.domain.market.serialization import canonical_json, digest


def test_reject_rewritten_contract(tmp_path):
    contract = {"universe": {"cn": ["a"]}, "snapshot_id": "0" * 64}
    contract["record_id"] = digest(canonical_json(contract))
    contract["universe"]["cn"].append("b")
    with pytest.raises(ValueError, match="record"):
        load_inputs(tmp_path, contract, "2026-11-02", {}, {})
    assert not list(tmp_path.iterdir())


def test_offline_dispatch_no_overwrite(tmp_path):
    import json

    from quant_agent.entrypoints.cli import main

    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            dict(
                source=str(tmp_path / "in"),
                settled=str(tmp_path / "settled"),
                observed="2026-12-30",
                output=str(tmp_path),
            )
        )
    )
    assert main(["--replay-screening", str(request)]) != 0
    assert list(tmp_path.iterdir()) == [request]
    with pytest.raises(SystemExit):
        main(["--replay-screening", str(request), "--mode", "all"])


def test_board_restricts_universe_and_rejects_missing(tmp_path):
    import sqlite3
    from contextlib import closing

    from quant_agent.infrastructure.persistence.screening import archived_rank

    db = tmp_path / "test.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "CREATE TABLE rank_snapshot(market,board,snap_date,code,name,price,pct,amount, PRIMARY KEY(market,board,snap_date,code))"
        )
        conn.executemany(
            "INSERT INTO rank_snapshot VALUES('cn','pct_down','2026-12-30',?,'n',1,-1,100)",
            [("001",), ("002",)],
        )
        conn.commit()
    raw = db.read_bytes()
    assert archived_rank(db, "2026-12-30", "cn", ["001"]).code.tolist() == ["001"]
    with pytest.raises(ValueError, match="coverage"):
        archived_rank(db, "2026-12-30", "cn", ["003"])
    assert db.read_bytes() == raw


def test_null_return_for_no_historical_entries():
    import json

    import pandas as pd

    from quant_agent.application.investing.screening_comparison import _report_rows

    sample = pd.DataFrame(
        [
            dict(
                code="a",
                name="n",
                score=70.0,
                bt_signals=0,
                bt_at_score=0,
                bt_avg_ret=None,
                bt_win_rate=None,
                bt_max_dd=None,
            ),
            dict(
                code="b",
                name="x",
                score=68.0,
                bt_signals=1,
                bt_at_score=0,
                bt_avg_ret=0.01,
                bt_win_rate=1.0,
                bt_max_dd=0.0,
            ),
        ]
    )
    rows = _report_rows(sample)
    assert rows[0]["bt_avg_ret"] is None
    assert rows[1]["bt_avg_ret"] == 0.01
    json.dumps(rows, allow_nan=False)
    assert _report_rows(pd.DataFrame()) == []
