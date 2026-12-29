"""Small, deterministic research-only inputs; never read market caches.

@author cylovelife
"""

import hashlib
import json
from copy import deepcopy
from pathlib import Path


def make_fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    policy = json.loads(
        (Path(__file__).resolve().parents[1] / "params/execution_v1.json").read_text()
    )
    instruments = [
        {"market": "cn", "code": code, "exchange": "SSE", "profile": "cn_mainboard"}
        for code in ("600001", "600002")
    ]
    artifacts = {}
    for phase, dates in (
        ("validation", ["2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06"]),
        ("test", ["2026-08-10", "2026-08-11", "2026-08-12", "2026-08-13"]),
    ):
        rows = []
        for index, day in enumerate(dates):
            for stock, instrument in enumerate(instruments):
                price = 10 + index * (1 if stock == 0 else -1) / 10
                rows.append(
                    {
                        "date": day,
                        "code": instrument["code"],
                        "adjust": "raw",
                        "open": f"{price:.2f}",
                        "close": f"{price + 0.05:.2f}",
                        "known_at": day + "@close",
                        "factors": {
                            "v_quality": 75 if stock == 0 else 25,
                            "v_valuation": 10 if stock == 0 else 95,
                            "v_growth": 50,
                            "v_cashflow": 50,
                            "v_balance": 50,
                        },
                        "facts": {
                            "date": day,
                            "source": "synthetic",
                            "known_at": day + "@open",
                            "trading_status": "trading",
                            "instrument_status": "regular",
                            "lower_limit": "5.00",
                            "upper_limit": "15.00",
                            "opening_capacity": 10000,
                            "capacity_kind": "assumed",
                            "previous_session": dates[max(index - 1, 0)],
                            "market": "cn",
                            "code": instrument["code"],
                        },
                    }
                )
        data = {
            "kind": "synthetic",
            "no_corporate_actions": True,
            "sessions": dates,
            "instruments": instruments,
            "rows": rows,
        }
        path = root / f"{phase}.json"
        path.write_text(json.dumps(data, sort_keys=True))
        artifacts[phase] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest = {
        "format": "synthetic_long_weights_v1",
        **artifacts,
        "split": {
            "validation_start": "2026-08-03",
            "test_start": "2026-08-10",
            "test_end": "2026-08-13",
        },
        "candidates": ["default", "quality_first", "valuation_first"],
        "policy": policy,
        "initial_cash": "10000.00",
        "scientific_policy": {
            "version": "synthetic_economic_v1",
            "min_sessions": 4,
            "min_filled_orders": 1,
        },
        "budget": {"max_candidates": 3, "max_attempts": 4, "max_attempt_seconds": 30},
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True))
    return path


PERTURBATION_SCENARIOS = ("reversal", "persistent", "truncated", "multi", "adverse", "relapse")


def make_perturbation_fixture(
    root: Path, scenario: str, target_notional: str | None, *, keep_test: bool = False
) -> Path:
    """Prepare a common control path for both ledgers before freezing any intervention."""
    if scenario not in PERTURBATION_SCENARIOS:
        raise ValueError("unknown perturbation scenario")
    path = make_fixture(root)
    manifest = json.loads(path.read_text())
    if not keep_test:
        Path(manifest["test"]["path"]).unlink()
    artifact = Path(manifest["validation"]["path"])
    data = json.loads(artifact.read_text())
    if scenario == "truncated":
        data["sessions"].pop()
        data["rows"] = data["rows"][:-2]
    if scenario in ("multi", "relapse"):
        data["sessions"].append("2026-08-07")
        for row in deepcopy(data["rows"][-2:]):
            row.update(date="2026-08-07", known_at="2026-08-07@close")
            row["facts"].update(
                date="2026-08-07", known_at="2026-08-07@open", previous_session="2026-08-06"
            )
            data["rows"].append(row)
    for row in data["rows"]:
        day = row["date"]
        if (
            day == "2026-08-04"
            or (scenario in ("persistent", "adverse") and day >= "2026-08-04")
            or (scenario == "multi" and day == "2026-08-05")
            or (scenario == "relapse" and day == "2026-08-06")
        ):
            row["factors"] = {k: 100 - v for k, v in row["factors"].items()}
        if scenario == "multi" and day == "2026-08-05" and row["code"] == "600002":
            row["close"] = "10.01"
        if scenario == "relapse" and day == "2026-08-07" and row["code"] == "600002":
            row.update(open="10.75", close="10.75")
        if scenario == "adverse" and day == "2026-08-06":
            if row["code"] == "600001":
                row["open"] = "9.50"
            else:
                row["close"] = "10.50"
    if scenario == "relapse":
        # On the last open only one ledger has enough cash for the next lot.
        manifest["initial_cash"] = "1100.00"
    manifest["execution_perturbation"] = {
        "version": "sell_capacity_v1",
        "scheme": "quality_first",
        "arm": "fixed_100" if target_notional is None else "entry_budget",
        "execution_date": "2026-08-05",
        "code": "600001",
        "opening_capacity": 0,
    }
    if target_notional is not None:
        manifest["sizing_comparison"] = {
            "version": "entry_notional_v1",
            "target_notional": target_notional,
        }
    artifact.write_text(json.dumps(data, sort_keys=True))
    manifest["validation"]["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest, sort_keys=True))
    return path
