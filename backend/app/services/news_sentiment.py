"""Headline-level financial sentiment and as-of-safe stock summaries."""

import math
import re
import unicodedata
from collections import Counter
from datetime import datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, Field, HttpUrl, computed_field, model_validator

from app.infrastructure.providers.fundamental_snapshots import Member

MODEL = "arsentev-ai/finbert-alternative-financial-sentiment"
REVISION = "88bb270ecd073901c6ae23a177cf66d78a5c5062"
MODEL_VERSION = f"{MODEL}@{REVISION}"
Label = Literal["positive", "negative", "neutral"]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
FINANCIAL = re.compile(
    r"\b(shares?|stocks?|earnings|profits?|revenue|sales|dividends?|acqui\w+|merger|"
    r"invest\w*|orders?|contracts?|equity|results?|debt|quarter\w*|loss(?:es)?|"
    r"buyback|stake|deal|ceo|guidance|expansion|capex|funding|regulator|lawsuit|"
    r"nse|bse|q[1-4])\b",
    re.I,
)


class Probabilities(BaseModel):
    positive: Probability
    negative: Probability
    neutral: Probability

    @model_validator(mode="after")
    def normalized(self) -> Self:
        if not math.isclose(self.positive + self.neutral + self.negative, 1, abs_tol=1e-5):
            raise ValueError("Expected a three-class probability distribution")
        return self

    @property
    def label(self) -> Label:
        if self.neutral >= max(self.positive, self.negative):
            return "neutral"
        return "positive" if self.positive >= self.negative else "negative"


class Article(BaseModel):
    title: str = Field(min_length=1, max_length=1000)
    publisher: str
    url: HttpUrl
    published_at: AwareDatetime | None = None
    provider_seen_at: AwareDatetime
    discovered_at: AwareDatetime
    matched_term: str
    probabilities: Probabilities | None = None
    classified_at: AwareDatetime | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def classification(self) -> Label | None:
        return self.probabilities.label if self.probabilities else None

    @property
    def news_time(self) -> datetime:
        return self.published_at or self.provider_seen_at


class NewsSnapshot(BaseModel):
    symbol: str
    isin: str
    model_version: str = MODEL_VERSION
    window_days: int = Field(default=7, ge=1, le=30)
    refreshed_at: AwareDatetime | None = None
    attempted_at: AwareDatetime | None = None
    failure: str | None = None
    articles: list[Article] = Field(default_factory=list)


class Summary(BaseModel):
    symbol: str
    status: Literal["available", "insufficient_data"] = "insufficient_data"
    source: str = "The GDELT Project (https://www.gdeltproject.org/)"
    model_version: str
    input_scope: Literal["English headline"] = "English headline"
    window_days: int
    last_updated_at: AwareDatetime | None = None
    last_attempt_at: AwareDatetime | None = None
    latest_news_at: AwareDatetime | None = None
    stale: bool = True
    article_count: int = 0
    classified_count: int = 0
    counts: dict[str, int] = Field(default_factory=dict)
    weighted_tone: float | None = None
    classification: Label | None = None
    missing_information: list[str] = Field(default_factory=list)


def normalized(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def names(member: Member) -> list[str]:
    official = member.name.strip()
    short = re.sub(r"\s+(?:ltd\.?|limited)$", "", official, flags=re.I).strip()
    terms = [official, *member.news_aliases]
    if short:
        terms.append(short)
    return list(dict.fromkeys(term for term in terms if normalized(term)))


def matching_term(member: Member, title: str) -> str | None:
    if not FINANCIAL.search(title):
        return None
    if re.search(r"(?<!\w)(?:NSE\s*:\s*|\$)" + re.escape(member.symbol) + r"(?!\w)", title, re.I):
        return member.symbol
    padded = " " + normalized(title) + " "
    for term in names(member):
        phrase = normalized(term)
        # Bare single-word names require an explicitly curated unambiguous alias.
        if (len(phrase.split()) > 1 or term in member.news_aliases) and f" {phrase} " in padded:
            return term
        if re.search(
            rf"\b{re.escape(phrase)} (?:reports|posts|announces) "
            r"(?:(?:higher|lower|quarterly|annual|record|net) )*(?:earnings|profits?|loss|dividend)\b",
            padded,
        ):
            return term
    return None


def eligible(snapshot: NewsSnapshot, now: datetime) -> list[Article]:
    if snapshot.refreshed_at is None or any(
        stamp and stamp > now for stamp in (snapshot.refreshed_at, snapshot.attempted_at)
    ):
        return []
    start = now - timedelta(days=snapshot.window_days)
    return [
        a
        if a.classified_at is not None and a.discovered_at <= a.classified_at <= now
        else a.model_copy(update={"probabilities": None, "classified_at": None})
        for a in snapshot.articles
        if start <= a.news_time <= now and a.provider_seen_at <= now and a.discovered_at <= now
    ]


def summarize(snapshot: NewsSnapshot, now: datetime) -> Summary:
    if any(stamp and stamp > now for stamp in (snapshot.refreshed_at, snapshot.attempted_at)):
        raise ValueError("A later refresh cannot reconstruct an earlier news snapshot")
    articles = eligible(snapshot, now)
    scores = [
        a
        for a in articles
        if a.probabilities is not None
        and a.classified_at is not None
        and a.discovered_at <= a.classified_at <= now
    ]
    counts: Counter[str] = Counter()
    weighted = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    weight_sum = 0.0
    for a in scores:
        assert a.probabilities is not None
        counts[a.probabilities.label] += 1
        weight = 0.5 ** ((now - a.news_time).total_seconds() / (3 * 86400))
        for label in weighted:
            weighted[label] += weight * getattr(a.probabilities, label)
        weight_sum += weight
    stale = snapshot.refreshed_at is None or not timedelta(
        0
    ) <= now - snapshot.refreshed_at <= timedelta(days=1)
    missing = []
    if snapshot.failure:
        missing.append(snapshot.failure)
    if stale:
        missing.append("Current verified refresh")
    if len(scores) < len(articles):
        missing.append("Headline classifications")
    if len(scores) < 2:
        missing.append("At least two distinct classified headlines")
    result = Summary(
        symbol=snapshot.symbol,
        model_version=snapshot.model_version,
        window_days=snapshot.window_days,
        last_updated_at=snapshot.refreshed_at,
        last_attempt_at=snapshot.attempted_at,
        latest_news_at=max((a.news_time for a in articles), default=None),
        stale=stale,
        article_count=len(articles),
        classified_count=len(scores),
        counts={label: counts[label] for label in weighted},
        missing_information=missing,
    )
    if not missing:
        distribution = Probabilities.model_validate(
            {k: v / weight_sum for k, v in weighted.items()}
        )
        result.weighted_tone = distribution.positive - distribution.negative
        result.classification = distribution.label
        result.status = "available"
    return result
