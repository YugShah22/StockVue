"""Authorized input manifest and atomic local analysis snapshots."""

from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self

from pydantic import AwareDatetime, BaseModel, Field, HttpUrl, model_validator

from app.domain.enums.price_basis import PriceBasis
from app.infrastructure.providers.fundamental_snapshots import Ticker
from app.services.technical_analysis import TechnicalReport


class SeriesEvidence(BaseModel):
    symbol: Ticker
    source_url: HttpUrl
    verified_at: AwareDatetime
    start: date
    through: date
    price_basis: PriceBasis
    volume_shares_since: date | None = None
    excluded_sessions: set[date] = Field(default_factory=set)

    @model_validator(mode="after")
    def validate_coverage(self) -> Self:
        if self.start > self.through or self.price_basis == PriceBasis.UNKNOWN:
            raise ValueError("Series requires a known price basis and verified date range")
        if (
            self.volume_shares_since is not None
            and not self.start <= self.volume_shares_since <= self.through
        ):
            raise ValueError("Comparable volume date is outside verified coverage")
        return self


class InputManifest(BaseModel):
    sessions: list[date] = Field(min_length=1)
    calendar_source: HttpUrl
    calendar_verified_at: AwareDatetime
    stocks: dict[str, SeriesEvidence]
    market: SeriesEvidence | None = None
    sectors: dict[str, SeriesEvidence] = Field(default_factory=dict)
    india_vix: SeriesEvidence | None = None

    @model_validator(mode="after")
    def validate_sessions(self) -> Self:
        if self.sessions != sorted(set(self.sessions)):
            raise ValueError("Verified session dates must be unique and ascending")
        return self


class MarketOverview(BaseModel):
    market: TechnicalReport
    sectors: dict[str, TechnicalReport] = Field(default_factory=dict)
    india_vix: TechnicalReport
    calendar_source: str | None = None
    last_updated_at: datetime | None = None


def read_snapshot[Model: BaseModel](path: Path, model: type[Model]) -> Model | None:
    try:
        return model.model_validate_json(path.read_bytes())
    except (OSError, ValueError):
        return None


def write_snapshot(path: Path, report: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(report.model_dump_json().encode("utf-8"))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def stock_path(directory: Path, symbol: Ticker, isin: str) -> Path:
    return directory / f"{symbol}-{isin}.json"
