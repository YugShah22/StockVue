from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from scripts.refresh_news import merge_articles, refresh_all, refresh_stock

from app.api.fundamentals import load_roster
from app.core.config import settings
from app.infrastructure.providers.fundamental_snapshots import Member, Roster
from app.infrastructure.providers.gdelt_news import GdeltNews, canonical_url
from app.infrastructure.providers.technical_snapshots import read_snapshot, stock_path
from app.main import create_app
from app.services.headline_model import HeadlineModel
from app.services.news_sentiment import (
    Article,
    NewsSnapshot,
    Probabilities,
    matching_term,
    summarize,
)

NOW = datetime(2025, 2, 1, 12, tzinfo=UTC)
POS = Probabilities(positive=0.9, negative=0.05, neutral=0.05)
NEG = Probabilities(positive=0.05, negative=0.9, neutral=0.05)


def roster() -> Roster:
    members = [
        Member(symbol=f"TEST{i}", isin=f"IN{i:010}", name=f"Firm {i} Limited", sector="unknown")
        for i in range(50)
    ]
    members[0] = members[0].model_copy(
        update={"name": "Titan Limited", "news_aliases": ["Titan Jewellery"]}
    )
    return Roster(as_of=NOW.date(), source_url="https://example.org/roster", members=members)


def article(title: str, slug: str, age: int = 0) -> Article:
    return Article(
        title=title,
        url=f"https://example.org/{slug}",
        publisher="example.org",
        provider_seen_at=NOW - timedelta(days=age),
        discovered_at=NOW,
        matched_term="test",
    )


def test_matching_and_provider_metadata() -> None:
    member = roster().members[0]
    assert matching_term(member, "Titan shares a recipe") is None
    assert matching_term(member, "Titan Jewellery exhibition opens") is None
    assert matching_term(member, "Titan Jewellery raises earnings guidance") == "Titan Jewellery"
    assert matching_term(member, "NSE:TEST0 announces results") == "TEST0"
    assert matching_term(member, "NSE:TEST01 announces results") is None
    sample = {
        "title": "Titan Jewellery reports higher profits",
        "domain": "example.org",
        "url": "https://example.org/item?id=2&utm_source=feed#part",
        "language": "English",
        "seendate": "20250129T010203Z",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["timespan"] == "7d"
        assert "titan jewellery" in request.url.params["query"]
        return httpx.Response(
            200,
            json={
                "articles": [
                    sample,
                    dict(sample, language="Spanish"),
                    dict(sample, url="javascript:alert"),
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows = GdeltNews(client).discover(member, 7, 10)
    assert len(rows) == 1
    assert rows[0].published_at is None
    assert rows[0].provider_seen_at < rows[0].discovered_at
    assert str(rows[0].url) == canonical_url(sample["url"]) == "https://example.org/item?id=2"


def test_rate_limit_stops_requests_for_remaining_stocks() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(429, headers={"Retry-After": "60"})

    members = roster().members
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = GdeltNews(client)
        with pytest.raises(httpx.HTTPStatusError):
            provider.discover(members[0], 3, 10)
        with pytest.raises(RuntimeError, match="rate limit"):
            provider.discover(members[1], 3, 10)
    assert len(requests) == 1


def test_dedup_as_of_and_weighted_tone() -> None:
    universe = roster()
    m = universe.members[0]
    prior = NewsSnapshot(symbol=m.symbol, isin=m.isin)
    positive = article("Titan Limited reports record earnings", "a")
    negative = article("Titan Jewellery reports weaker sales", "b", 3)
    rows = merge_articles(
        m,
        universe,
        prior,
        [
            positive,
            positive.model_copy(update={"url": negative.url}),
            negative.model_copy(update={"url": article("copy", "c").url}),
            article("Titan Limited and Firm 1 announce merger", "d"),
            article("Titan Limited reports outdated sales", "e", 8),
        ],
        7,
        NOW,
    )
    assert len(rows) == 2
    for row in rows:
        row.probabilities = POS if row.title == positive.title else NEG
        row.classified_at = NOW
    snapshot = prior.model_copy(update={"articles": rows, "refreshed_at": NOW})
    summary = summarize(snapshot, NOW)
    assert summary.status == "available"
    assert summary.counts == {"positive": 1, "negative": 1, "neutral": 0}
    assert summary.weighted_tone == pytest.approx(0.85 / 3)
    assert summary.classification == "positive"
    assert summarize(snapshot, NOW + timedelta(days=2)).stale
    assert summarize(snapshot, NOW + timedelta(days=10)).weighted_tone is None
    with pytest.raises(ValueError):
        summarize(snapshot, NOW - timedelta(seconds=1))
    rows[0].classified_at = NOW + timedelta(days=1)
    assert summarize(snapshot, NOW).classified_count == 1
    rows[1].discovered_at = NOW + timedelta(minutes=1)
    assert summarize(snapshot, NOW).article_count == 1


def test_cpu_adapter_full_distribution_and_batch(monkeypatch) -> None:
    model = HeadlineModel()

    def pipeline(titles, **options):
        assert len(titles) == 2 and options["batch_size"] == 8 and options["top_k"] is None
        return [
            [{"label": k, "score": v} for k, v in scores.model_dump().items()]
            for scores in (POS, NEG)
        ]

    monkeypatch.setitem(model.__dict__, "pipeline", pipeline)
    assert model.classify(["a", "b"]) == [POS, NEG]
    with pytest.raises(ValidationError):
        Probabilities(positive=1, negative=1, neutral=0)


def test_refresh_batch_cache_failures_and_api(tmp_path: Path, monkeypatch) -> None:
    universe = roster()
    first = universe.members[0]
    attempted = []
    batches = []

    def discover(member, days, limit):
        attempted.append(member.symbol)
        if member == universe.members[1]:
            raise ConnectionError
        return (
            [
                article("Titan Limited reports higher revenue", "a"),
                article("Titan Jewellery reports lower sales", "b"),
            ]
            if member == first
            else []
        )

    def classify(titles):
        batches.append(list(titles))
        return [POS for _ in titles]

    assert refresh_all(universe, tmp_path, discover, classify, clock=lambda: NOW) == 1
    assert len(attempted) == 50 and len(batches) == 1
    assert refresh_stock(first, universe, tmp_path, discover, classify, 7, 75, lambda: NOW)
    assert len(batches) == 1

    def fail(*args):
        raise RuntimeError

    path = stock_path(tmp_path, first.symbol, first.isin)
    previous = read_snapshot(path, NewsSnapshot)
    assert previous is not None
    for provider in (fail, lambda *_: [article("Titan Limited reports new earnings", "new")]):
        assert not refresh_stock(first, universe, tmp_path, provider, fail, 7, 75, lambda: NOW)
        saved = read_snapshot(path, NewsSnapshot)
        assert saved is not None and saved.failure and saved.articles == previous.articles
    monkeypatch.setattr(settings, "NEWS_CACHE", str(tmp_path))
    app = create_app()
    app.dependency_overrides[load_roster] = lambda: universe
    with TestClient(app) as client:
        result = client.get("/api/v1/news/nifty50")
        assert result.status_code == 200 and len(result.json()["stocks"]) == 50
        single = client.get("/api/v1/news/stocks/test0").json()
        assert single["summary"] == result.json()["stocks"][0]
        assert single["summary"]["status"] == "insufficient_data"
        assert single["headlines"] == []  # fixture is outside the recent window
        assert client.get("/api/v1/news/stocks/missing").status_code == 404
