"""Publish immutable screen records and append-only, per-market follow-up checks.

@author cylovelife
"""

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from quant_agent.domain.market.serialization import canonical_json, digest
from quant_agent.domain.trading.labels import SUPPORTED_MARKETS


def _folder(state: Path, market: str, day: str) -> Path:
    if market not in SUPPORTED_MARKETS or date.fromisoformat(day).isoformat() != day:
        raise ValueError("invalid market or registration date")
    return state / "forward_screening" / market / day


def _publish(path: Path, data: dict) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json({**data, "digest": digest(canonical_json(data))})
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".new-") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        try:
            os.link(stream.name, path)
        except FileExistsError:
            return False
    return True


def _read(path: Path) -> dict:
    item = json.loads(path.read_bytes())
    if not isinstance(item, dict):
        raise ValueError("invalid forward record")
    checksum = item.pop("digest", None)
    if digest(canonical_json(item)) != checksum:
        raise ValueError("forward record integrity mismatch")
    return {**item, "digest": checksum}


def register_once(state: Path, record: dict) -> bool:
    folder = _folder(state, record["market"], record["signal_date"])
    return _publish(folder / "registration.json", record)


def registered_dates(state: Path, market: str, asof: str) -> list[str]:
    root = _folder(state, market, asof).parent
    return sorted(p.parent.name for p in root.glob("*/registration.json") if p.parent.name <= asof)


@dataclass(frozen=True)
class ForwardJournal:
    directory: Path
    registration: dict
    checked_on: str
    labels: dict[str, dict]
    head: str
    revision: int

    def append(self, day: str, labels: dict[str, dict], evidence: dict) -> bool:
        """Use the next sequence number as a CAS. A concurrent winner is never replaced."""
        if day < self.checked_on or day <= self.registration["signal_date"]:
            raise ValueError("cannot append an earlier forward check")
        return _publish(
            self.directory / f"check-{self.revision + 1:06d}.json",
            {
                "previous": self.head,
                "checked_on": day,
                "labels": labels,
                "evidence": evidence,
            },
        )


def read_journal(state: Path, market: str, day: str, asof: str) -> ForwardJournal:
    folder = _folder(state, market, day)
    rec = _read(folder / "registration.json")
    if rec["market"] != market or rec["signal_date"] != day or day > asof:
        raise ValueError("wrong forward registration")
    head = rec["digest"]
    labels = {}
    checked = day
    revision = 0
    for file in sorted(folder.glob("check-*.json")):
        item = _read(file)
        if item["checked_on"] > asof:
            break
        if (
            file.name != f"check-{revision + 1:06d}.json"
            or item["previous"] != head
            or item["checked_on"] < checked
            or item["checked_on"] <= day
            or set(item["labels"]) != {r["code"] for r in rec["rows"]}
        ):
            raise ValueError("inconsistent forward check chain")
        checked, head, labels = item["checked_on"], item["digest"], item["labels"]
        revision += 1
    return ForwardJournal(folder, rec, checked, labels, head, revision)
