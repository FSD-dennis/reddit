from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def slugify(value: str) -> str:
    cleaned = [character.lower() if character.isalnum() else "_" for character in value]
    return "".join(cleaned).strip("_") or "query"


def month_windows(start_date: date, end_date: date) -> Iterator[tuple[date, date]]:
    current_start = start_date
    while current_start <= end_date:
        if current_start.month == 12:
            next_month = date(current_start.year + 1, 1, 1)
        else:
            next_month = date(current_start.year, current_start.month + 1, 1)
        current_end = min(end_date, next_month - timedelta(days=1))
        yield current_start, current_end
        current_start = current_end + timedelta(days=1)


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True))
            handle.write("\n")