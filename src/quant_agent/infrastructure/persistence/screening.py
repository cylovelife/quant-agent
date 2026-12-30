"""Read-only fallback for rankings preceding per-run screening traces.

@author cylovelife
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd


def archived_rank(db: Path, date: str, market: str, codes: list[str]) -> pd.DataFrame:
    """Read an inactive archive, never create a database or checkpoint its WAL."""
    wal = db.with_name(db.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("requires a closed archive with a checkpointed WAL")
    board = {"cn": "pct_down", "etf": "amount"}[market]
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        frame = pd.read_sql_query(
            "SELECT code,name,price,pct,amount FROM rank_snapshot "
            "WHERE market=? AND board=? AND snap_date=? LIMIT 1001",
            conn,
            params=(market, board, date),
        )
    if len(frame) > 1000:
        raise ValueError("ranking exceeds replay limit")
    frame = frame.loc[frame.code.isin(codes)]
    if set(frame.code) != set(codes) or frame.code.duplicated().any():
        raise ValueError("ranking coverage mismatch")
    return frame
