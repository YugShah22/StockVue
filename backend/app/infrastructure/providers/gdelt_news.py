"""GDELT DOC 2.0 ArticleList metadata. Publisher URLs are never fetched."""

import re
import time
from datetime import UTC, datetime
from html import unescape
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from pydantic import HttpUrl

from app.infrastructure.providers.fundamental_snapshots import Member
from app.services.news_sentiment import Article, matching_term, names, normalized

ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"


def canonical_url(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Expected a publisher HTTP(S) URL")
    query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}
    ]
    return urlunsplit(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, urlencode(query), "")
    )


class GdeltNews:
    def __init__(self, client: httpx.Client) -> None:
        self.client = client
        self.next_request = 0.0
        self.rate_limited = False

    def discover(self, member: Member, days: int, limit: int) -> list[Article]:
        if not 1 <= days <= 30 or not 1 <= limit <= 250:
            raise ValueError("News window or result limit out of bounds")
        if self.rate_limited:
            raise RuntimeError("GDELT rate limit reached")
        terms = list(dict.fromkeys(normalized(term) for term in [*names(member), member.symbol]))
        query = " OR ".join(f'"{term}"' for term in terms if term)
        time.sleep(max(0, self.next_request - time.monotonic()))
        self.next_request = time.monotonic() + 6
        response = self.client.get(
            ENDPOINT,
            params={
                "query": f"({query}) sourcelang:english"
                if " OR " in query
                else f"{query} sourcelang:english",
                "timespan": f"{days}d",
                "maxrecords": limit,
                "mode": "artlist",
                "sort": "datedesc",
                "format": "json",
            },
        )
        if response.status_code == 429:
            self.rate_limited = True
        response.raise_for_status()
        rows = response.json()["articles"]
        if not isinstance(rows, list):
            raise ValueError("Invalid ArticleList payload")
        now = datetime.now(UTC)
        articles = []
        for row in rows:
            if not isinstance(row, dict) or str(row.get("language", "")).lower() != "english":
                continue
            try:
                title = " ".join(unescape(row["title"]).split())
                if re.search(r"<[^>]+>", title):
                    continue
                matched = matching_term(member, title)
                if not matched:
                    continue
                url = HttpUrl(canonical_url(row["url"]))
                if not url.host:
                    continue
                seen = datetime.strptime(row["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
                if seen > now:
                    continue
                articles.append(
                    Article(
                        title=title,
                        url=url,
                        publisher=url.host,
                        provider_seen_at=seen,
                        discovered_at=now,
                        matched_term=matched,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return articles
