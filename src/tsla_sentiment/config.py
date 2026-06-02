from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass(slots=True, frozen=True)
class RunConfig:
    start_date: str
    end_date: str
    query: str = "TSLA"
    train_ratio: float = 0.8
    random_seed: int = 42
    request_timeout_seconds: int = 30
    page_size: int = 500
    use_cache_only: bool = False
    refresh_cache: bool = False
    sentiment_backend: str = "vader"
    demo_start_date: str = "2023-01-03"
    demo_end_date: str = "2023-01-24"

    @property
    def sample_reddit_path(self) -> Path:
        return CACHE_DIR / "reddit_posts_sample.jsonl"

    @property
    def sample_market_path(self) -> Path:
        return CACHE_DIR / "tsla_prices_sample.csv"

    @property
    def market_cache_path(self) -> Path:
        return CACHE_DIR / "tsla_us_daily.csv"

    def ensure_directories(self) -> None:
        for path in (DATA_DIR, CACHE_DIR, OUTPUT_DIR):
            path.mkdir(parents=True, exist_ok=True)

    def run_output_dir(self, mode: str) -> Path:
        if mode == "demo":
            run_name = "demo"
        else:
            run_name = f"{self.query.lower()}_{self.start_date}_{self.end_date}"
        return OUTPUT_DIR / run_name