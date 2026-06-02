from __future__ import annotations

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class VaderSentimentScorer:
    def __init__(self) -> None:
        self.analyzer = SentimentIntensityAnalyzer()

    def score(self, text: str) -> float:
        cleaned = " ".join((text or "").split())
        if not cleaned:
            return 0.0
        return float(self.analyzer.polarity_scores(cleaned)["compound"])


def build_sentiment_scorer(backend: str) -> VaderSentimentScorer:
    normalized_backend = backend.strip().lower()
    if normalized_backend != "vader":
        raise ValueError(f"Unsupported sentiment backend: {backend}")
    return VaderSentimentScorer()