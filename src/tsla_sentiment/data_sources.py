from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from .utils import month_windows, read_jsonl, slugify, write_jsonl


PULLPUSH_ENDPOINT = "https://api.pullpush.io/reddit/search/submission/"
STOOQ_ENDPOINT = "https://stooq.com/q/d/l/?s=tsla.us&i=d"


def load_reddit_posts_from_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["id", "title", "selftext", "created_at", "created_utc", "score", "num_comments"])
    return pd.DataFrame.from_records(read_jsonl(path))


def load_market_prices_from_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    frame = pd.read_csv(path)
    frame.columns = [column.strip().lower() for column in frame.columns]
    for column in ("open", "high", "low", "close", "volume"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    return frame.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


class RedditPublicArchiveClient:
    def __init__(self, timeout_seconds: int = 30, page_size: int = 500) -> None:
        self.timeout_seconds = timeout_seconds
        self.page_size = page_size
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "tsla-sentiment-research/0.1"})

    def fetch_posts(
        self,
        query: str,
        start_date: date,
        end_date: date,
        cache_dir: Path,
        use_cache_only: bool,
        refresh_cache: bool,
    ) -> pd.DataFrame:
        all_records: list[dict] = []
        for window_start, window_end in month_windows(start_date, end_date):
            cache_path = cache_dir / f"reddit_{slugify(query)}_{window_start:%Y%m%d}_{window_end:%Y%m%d}.jsonl"
            if cache_path.exists() and not refresh_cache:
                all_records.extend(read_jsonl(cache_path))
                continue

            if use_cache_only:
                raise FileNotFoundError(f"Missing Reddit cache slice: {cache_path}")

            fetched_rows = self._fetch_window(query=query, start_date=window_start, end_date=window_end)
            write_jsonl(cache_path, fetched_rows)
            all_records.extend(fetched_rows)

        if not all_records:
            return pd.DataFrame(columns=["id", "title", "selftext", "created_at", "created_utc", "score", "num_comments"])

        frame = pd.DataFrame.from_records(all_records)
        if "id" in frame.columns:
            frame = frame.drop_duplicates(subset="id")
        return frame.sort_values("created_utc").reset_index(drop=True)

    def _fetch_window(self, query: str, start_date: date, end_date: date) -> list[dict]:
        window_start = self._to_timestamp(start_date)
        window_end = self._to_timestamp(end_date + timedelta(days=1))
        cursor = window_start
        fetched_rows: list[dict] = []
        seen_ids: set[str] = set()

        while cursor < window_end:
            response = self.session.get(
                PULLPUSH_ENDPOINT,
                params={
                    "q": query,
                    "after": cursor,
                    "before": window_end,
                    "size": self.page_size,
                    "sort": "asc",
                    "sort_type": "created_utc",
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            batch = payload.get("data", [])
            if not batch:
                break

            last_created_utc = cursor
            for item in batch:
                normalized = self._normalize_record(item)
                if normalized["id"] in seen_ids:
                    continue
                seen_ids.add(normalized["id"])
                fetched_rows.append(normalized)
                last_created_utc = max(last_created_utc, int(normalized["created_utc"]))

            if len(batch) < self.page_size or last_created_utc <= cursor:
                break
            cursor = last_created_utc + 1

        return fetched_rows

    @staticmethod
    def _normalize_record(item: dict) -> dict:
        title = (item.get("title") or "").strip()
        selftext = (item.get("selftext") or "").strip()
        created_utc = int(item.get("created_utc") or 0)
        created_at = datetime.fromtimestamp(created_utc, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        return {
            "id": str(item.get("id") or ""),
            "title": title,
            "selftext": selftext,
            "created_utc": created_utc,
            "created_at": created_at,
            "author": item.get("author") or "",
            "score": item.get("score") or 0,
            "num_comments": item.get("num_comments") or 0,
            "permalink": item.get("permalink") or "",
            "url": item.get("url") or "",
        }

    @staticmethod
    def _to_timestamp(day: date) -> int:
        return int(datetime.combine(day, time.min, tzinfo=timezone.utc).timestamp())


class StooqMarketDataClient:
    def __init__(self, timeout_seconds: int = 30) -> None:
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "tsla-sentiment-research/0.1"})

    def load_prices(
        self,
        start_date: date,
        end_date: date,
        cache_path: Path,
        use_cache_only: bool,
        refresh_cache: bool,
    ) -> pd.DataFrame:
        if not cache_path.exists() or refresh_cache:
            if use_cache_only and not cache_path.exists():
                raise FileNotFoundError(f"Missing TSLA market cache: {cache_path}")
            response = self.session.get(STOOQ_ENDPOINT, timeout=self.timeout_seconds)
            response.raise_for_status()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(response.text, encoding="utf-8")

        frame = load_market_prices_from_csv(cache_path)
        mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
        return frame.loc[mask].reset_index(drop=True)