"""Verified CSV provider adapter for historical NSE / Nifty Indices constituent records.

Source Coverage & Limitation Note:
    NSE / Nifty Indices discontinued programmatic updates to the legacy consolidated
    ``IndexInclExcl.xls`` file around mid-2020 and serves post-2020 snapshots/circulars
    via gated web downloads and monthly PDF/CSV reports rather than an unauthenticated
    historical membership API. StockVue therefore never scrapes unverified third-party
    websites or fabricates history from today's constituent list; instead, verified
    official NSE/Nifty Indices records are imported via this documented CSV adapter.
"""

from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path
from typing import Final

from app.core.exceptions import DataProviderError
from app.domain.entities.index_constituent import normalize_index_code
from app.domain.enums.index_code import IndexCode
from app.domain.providers.index_constituents import (
    IndexConstituentsProvider,
    IndexMembershipEvent,
)

_REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset(
    {"index_code", "symbol", "action", "effective_date", "source"}
)


class CsvIndexConstituentsProvider(IndexConstituentsProvider):
    """Reads audited index constituent transition events from a verified CSV archive.

    Documented CSV Schema (UTF-8, header row required):
        - ``index_code``: e.g. ``NIFTY_50``
        - ``symbol``: NSE ticker symbol (e.g. ``RELIANCE``, ``YESBANK``)
        - ``action``: ``add`` or ``remove``
        - ``effective_date``: ISO-8601 ``YYYY-MM-DD`` market effective date
        - ``source``: Verifiable source label (e.g. ``NSE Circular NSE/CMTR/...``)
        - ``exchange_code`` (optional, default ``NSE``)
        - ``isin`` (optional)
        - ``recorded_at`` (optional ISO-8601 timezone-aware timestamp)
        - ``source_reference`` (optional archive URL / document identifier)
        - ``notes`` (optional)
    """

    name: str = "CsvIndexConstituentsProvider"

    def __init__(self, csv_path: Path | str) -> None:
        self._csv_path = Path(csv_path)

    @property
    def csv_path(self) -> Path:
        return self._csv_path

    def get_membership_events(
        self,
        index_code: IndexCode | str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[IndexMembershipEvent]:
        normalized_index = normalize_index_code(index_code)
        if start_date is not None and end_date is not None and start_date > end_date:
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")

        if not self._csv_path.is_file():
            raise DataProviderError(f"Index constituent archive file not found: {self._csv_path}")

        try:
            with self._csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None:
                    raise DataProviderError(
                        f"CSV constituent archive is empty or missing header row: {self._csv_path}"
                    )

                headers = {h.strip() for h in reader.fieldnames if h is not None}
                missing_cols = _REQUIRED_COLUMNS - headers
                if missing_cols:
                    raise DataProviderError(
                        f"CSV constituent archive {self._csv_path} missing required columns: "
                        f"{sorted(missing_cols)}"
                    )

                events: list[IndexMembershipEvent] = []
                for row_num, raw_row in enumerate(reader, start=2):
                    # Skip blank lines
                    if not any(v and v.strip() for v in raw_row.values() if v is not None):
                        continue

                    row_index_raw = (raw_row.get("index_code") or "").strip().upper()
                    if row_index_raw != normalized_index.value:
                        continue

                    raw_date = (raw_row.get("effective_date") or "").strip()
                    try:
                        effective_date = date.fromisoformat(raw_date)
                    except ValueError as exc:
                        raise DataProviderError(
                            f"Invalid effective_date {raw_date!r} at {self._csv_path}:{row_num}"
                        ) from exc

                    if start_date is not None and effective_date < start_date:
                        continue
                    if end_date is not None and effective_date > end_date:
                        continue

                    raw_recorded = (raw_row.get("recorded_at") or "").strip()
                    recorded_at: datetime | None = None
                    if raw_recorded:
                        try:
                            recorded_at = datetime.fromisoformat(raw_recorded)
                        except ValueError as exc:
                            raise DataProviderError(
                                f"Invalid recorded_at {raw_recorded!r} at {self._csv_path}:{row_num}"
                            ) from exc
                        if recorded_at.tzinfo is None:
                            raise DataProviderError(
                                f"recorded_at at {self._csv_path}:{row_num} must be timezone-aware"
                            )

                    events.append(
                        IndexMembershipEvent(
                            index_code=row_index_raw,
                            symbol=(raw_row.get("symbol") or "").strip().upper(),
                            action=(raw_row.get("action") or "").strip().lower(),
                            effective_date=effective_date,
                            source=(raw_row.get("source") or "").strip(),
                            exchange_code=(
                                (raw_row.get("exchange_code") or "NSE").strip().upper() or "NSE"
                            ),
                            isin=(raw_row.get("isin") or "").strip().upper() or None,
                            recorded_at=recorded_at,
                            source_reference=(raw_row.get("source_reference") or "").strip()
                            or None,
                            notes=(raw_row.get("notes") or "").strip() or None,
                        )
                    )
                return sorted(
                    events,
                    key=lambda e: (
                        e.effective_date,
                        0 if str(e.action).strip().lower() == "add" else 1,
                        e.symbol,
                    ),
                )
        except DataProviderError:
            raise
        except Exception as exc:
            raise DataProviderError(
                f"Failed to read index constituent archive {self._csv_path}: {exc}"
            ) from exc
