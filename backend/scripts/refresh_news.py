"""Refresh English financial headline metadata and local sentiment snapshots."""

import argparse
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from app.core.config import settings
from app.infrastructure.providers.fundamental_snapshots import Member, Roster
from app.infrastructure.providers.gdelt_news import GdeltNews
from app.infrastructure.providers.technical_snapshots import (
    read_snapshot,
    stock_path,
    write_snapshot,
)
from app.services.headline_model import HeadlineModel
from app.services.news_sentiment import (
    MODEL_VERSION,
    Article,
    NewsSnapshot,
    Probabilities,
    matching_term,
    normalized,
)

Discover = Callable[[Member, int, int], list[Article]]
Classify = Callable[[list[str]], list[Probabilities]]


def utc_now() -> datetime:
    return datetime.now(UTC)


def merge_articles(
    member: Member,
    roster: Roster,
    previous: NewsSnapshot,
    incoming: list[Article],
    days: int,
    now: datetime,
) -> list[Article]:
    old = {str(a.url): a for a in previous.articles}
    scored_titles = {a.title: a for a in previous.articles if a.probabilities is not None}
    # The newest observation of the same URL wins, even when its headline changed.
    combined = dict(old)
    for article in sorted(incoming, key=lambda a: a.provider_seen_at):
        if article.provider_seen_at <= now and article.discovered_at <= now:
            combined[str(article.url)] = article
    results: list[Article] = []
    seen: set[str] = set()
    for url, article in sorted(
        combined.items(), key=lambda item: (item[1].news_time, item[0]), reverse=True
    ):
        if not now - timedelta(days=days) <= article.news_time <= now:
            continue
        matched = matching_term(member, article.title)
        if not matched or any(
            peer.isin != member.isin and matching_term(peer, article.title)
            for peer in roster.members
        ):
            continue
        key = normalized(article.title)
        if key in seen:
            continue
        seen.add(key)
        current = article.model_copy(
            update={"matched_term": matched, "probabilities": None, "classified_at": None}
        )
        cached = old.get(url)
        if cached and cached.title == current.title:
            current.discovered_at = min(current.discovered_at, cached.discovered_at)
            current.provider_seen_at = min(current.provider_seen_at, cached.provider_seen_at)
        scored = scored_titles.get(current.title)
        if scored and scored.classified_at and previous.model_version == MODEL_VERSION:
            current.probabilities = scored.probabilities
            current.classified_at = max(current.discovered_at, scored.classified_at)
        if current.news_time >= now - timedelta(days=days):
            results.append(current)
    return results


def refresh_stock(
    member: Member,
    roster: Roster,
    directory: Path,
    discover: Discover,
    classify: Classify,
    days: int,
    limit: int,
    clock: Callable[[], datetime],
) -> bool:
    path = stock_path(directory, member.symbol, member.isin)
    prior = read_snapshot(path, NewsSnapshot)
    if prior is None or (prior.symbol, prior.isin) != (member.symbol, member.isin):
        prior = NewsSnapshot(symbol=member.symbol, isin=member.isin, window_days=days)
    try:
        incoming = discover(member, days, limit)
        now = clock()
        articles = merge_articles(member, roster, prior, incoming, days, now)
    except Exception as exc:
        prior.failure = f"GDELT discovery failed ({type(exc).__name__})"
        prior.attempted_at = clock()
        write_snapshot(path, prior)
        return False
    snapshot = NewsSnapshot(
        symbol=member.symbol,
        isin=member.isin,
        articles=articles,
        refreshed_at=now,
        attempted_at=now,
        window_days=days,
    )
    pending = [a for a in snapshot.articles if a.probabilities is None]
    try:
        if pending:
            outputs = classify([a.title for a in pending])
            if len(outputs) != len(pending):
                raise ValueError("Incomplete inference batch")
            classified_at = clock()
            for item, scores in zip(pending, outputs, strict=True):
                item.probabilities = scores
                item.classified_at = classified_at
    except Exception as exc:
        if any(a.probabilities is not None for a in prior.articles):
            snapshot = prior
        snapshot.failure = f"Local financial classifier unavailable ({type(exc).__name__})"
    snapshot.attempted_at = clock()
    if not snapshot.failure:
        snapshot.refreshed_at = snapshot.attempted_at
    write_snapshot(path, snapshot)
    return snapshot.failure is None


def refresh_all(
    roster: Roster,
    directory: Path,
    discover: Discover,
    classify: Classify,
    days: int = 7,
    limit: int = 75,
    clock: Callable[[], datetime] = utc_now,
) -> int:
    if not 1 <= days <= 30 or not 1 <= limit <= 250:
        raise ValueError("Expected days in 1..30 and limit in 1..250")
    failures = 0
    for member in roster.members:
        try:
            ok = refresh_stock(member, roster, directory, discover, classify, days, limit, clock)
        except (OSError, ValueError):
            ok = False
        if not ok:
            failures += 1
            print(f"{member.symbol}: refresh failed")
    print(
        f"News refresh completed for {len(roster.members) - failures}/{len(roster.members)} stocks"
    )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, choices=range(1, 31), default=7)
    parser.add_argument("--limit", type=int, choices=range(1, 251), default=75)
    parser.add_argument(
        "--download-model", action="store_true", help="Allow download of pinned model weights"
    )
    args = parser.parse_args()
    roster = (
        read_snapshot(Path(settings.FUNDAMENTAL_ROSTER), Roster)
        if settings.FUNDAMENTAL_ROSTER
        else None
    )
    if roster is None or (utc_now().date() - roster.as_of).days > 14:
        parser.error("Configure FUNDAMENTAL_ROSTER with a verified current Nifty 50 roster")
    with httpx.Client(timeout=25, headers={"User-Agent": "StockVue-News/1.0"}) as client:
        return int(
            refresh_all(
                roster,
                Path(settings.NEWS_CACHE),
                GdeltNews(client).discover,
                HeadlineModel(download=args.download_model).classify,
                args.days,
                args.limit,
            )
            != 0
        )


if __name__ == "__main__":
    raise SystemExit(main())
