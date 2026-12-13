"""Fundamental calculations on normalized, consolidated statements."""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from app.domain.entities.fundamental_record import FundamentalRecord

Sector = Literal["non_financial", "financial", "unknown"]
Basis = Literal["quarter", "annual", "ttm"]
Status = Literal["available", "unavailable", "not_applicable"]
Assessment = Literal["strong", "moderate", "weak", "insufficient_data"]

FLOW = frozenset(
    {
        "revenue",
        "net_income",
        "operating_profit",
        "ebit",
        "interest_expense",
        "operating_cash_flow",
        "capex",
        "ebitda",
    }
)
BALANCE = frozenset(
    {"equity", "capital_employed", "total_debt", "current_assets", "current_liabilities"}
)
MARKET = frozenset({"market_cap", "enterprise_value"})
INPUTS = FLOW | BALANCE | MARKET | {"diluted_eps"}


class Evidence(BaseModel):
    metric: str
    period_end: date
    fiscal_year: int | None
    fiscal_quarter: int | None
    currency: str | None
    source_url: str | None
    published_at: datetime | None
    available_at: datetime | None
    observed_at: datetime | None
    revised_at: datetime | None


class Metric(BaseModel):
    status: Status
    value: Decimal | None = None
    unit: str
    basis: Basis
    period_end: date | None = None
    reason: str | None = None
    stale: bool | None = None
    inputs: list[Evidence] = []


class Analysis(BaseModel):
    metrics: dict[str, Metric]
    assessment: Assessment
    strengths: list[str]
    weaknesses: list[str]
    missing_information: list[str]
    last_updated_at: datetime | None


@dataclass(frozen=True)
class Input:
    value: Decimal
    records: tuple[FundamentalRecord, ...]


def _ttm_keys(key: tuple[int, int]) -> list[tuple[int, int]]:
    year, quarter = key
    return [((year * 4 + quarter - 1 - lag) // 4, (quarter - 1 - lag) % 4 + 1) for lag in range(4)]


def analyze(
    records: list[FundamentalRecord], sector: Sector, now: datetime, *, historical: bool = False
) -> Analysis:
    visible = [
        r
        for r in records
        if r.value.is_finite()
        and r.period_end <= now.date()
        and (r.published_at is None or r.published_at <= now)
        and (r.available_at is None or r.available_at <= now)
        and (r.observed_at is None or r.observed_at <= now or historical)
        and (not historical or r.available_at is not None)
        and (not historical or r.revised_at is None or r.revised_at <= now)
    ]
    statements: dict[tuple[int, int], dict[str, FundamentalRecord]] = {}
    ambiguous: set[tuple[int, int]] = set()
    markets: dict[str, FundamentalRecord] = {}
    for record in visible:
        if record.metric_name in MARKET:
            prior = markets.get(record.metric_name)
            if prior is None or record.period_end > prior.period_end:
                markets[record.metric_name] = record
        elif record.metric_name in INPUTS and record.fiscal_year is not None:
            key = (record.fiscal_year, record.fiscal_quarter or 0)
            facts = statements.setdefault(key, {})
            if record.metric_name in facts:
                ambiguous.add(key)
            facts[record.metric_name] = record

    def dates(key: tuple[int, int]) -> date | None:
        ends = {r.period_end for r in statements.get(key, {}).values()}
        return next(iter(ends)) if key not in ambiguous and len(ends) == 1 else None

    quarter = max((key for key in statements if key[1]), default=(0, 0))
    annual = max((key for key in statements if key[1] == 0), default=(0, 0))
    year, q = quarter
    prior_q = (year, q - 1) if q > 1 else (year - 1, 4)
    prior_y = (year - 1, q)

    def gap(new: tuple[int, int], old: tuple[int, int], low: int, high: int) -> bool:
        end, start = dates(new), dates(old)
        return end is not None and start is not None and low <= (end - start).days <= high

    def get(key: tuple[int, int], name: str) -> Input | None:
        record = statements.get(key, {}).get(name)
        if record is None or dates(key) is None:
            return None
        return Input(record.value, (record,))

    rolling = _ttm_keys(quarter)
    contiguous = q != 0 and all(
        gap(new, old, 70, 110) for new, old in zip(rolling, rolling[1:], strict=False)
    )

    def combine(items: list[Input | None], *, average: bool = False) -> Input | None:
        facts = [item for item in items if item is not None]
        rows = tuple(r for item in facts for r in item.records)
        if len(facts) != len(items) or not rows or not _same_currency(rows):
            return None
        total = sum((item.value for item in facts), Decimal(0))
        return Input(total / len(facts) if average else total, rows)

    metrics: dict[str, Metric] = {}

    def metric(
        name: str,
        basis: Basis,
        end: date | None,
        top: Input | None,
        bottom: Input | None = None,
        *,
        unit: str = "percent",
        mode: str = "ratio",
        industrial_only: bool = False,
        positive_inputs: bool = False,
    ) -> None:
        rows = top.records if top is not None else ()
        if bottom is not None:
            rows += bottom.records
        value: Decimal | None = None
        status: Status = "unavailable"
        reason: str | None = None
        if industrial_only and sector == "financial":
            status, reason = "not_applicable", "Financial-sector statements use a different basis."
        elif industrial_only and sector == "unknown":
            reason = "Sector classification is required."
        elif top is None or (mode != "amount" and bottom is None):
            reason = "Required inputs are missing or reporting periods are incompatible."
        elif not _same_currency(rows):
            reason = "Inputs require a common verified currency."
        elif positive_inputs and top.value < 0:
            reason = "A nonnegative numerator is required."
        elif bottom is not None and (bottom.value <= 0 and mode != "difference"):
            reason = "A positive denominator is required."
        elif name == "eps_growth_yoy" and (
            rows[0].eps_basis is None or rows[0].eps_basis != rows[-1].eps_basis
        ):
            reason = "A common verified split-adjusted EPS basis is required."
        elif mode == "difference" and bottom is not None and bottom.value < 0:
            reason = "Capital expenditure must be a nonnegative outflow."
        else:
            if mode == "amount":
                value = top.value
            elif bottom is not None:
                if mode == "difference":
                    value = top.value - bottom.value
                elif mode == "growth":
                    value = (top.value / bottom.value - 1) * 100
                else:
                    value = top.value / bottom.value * (100 if unit == "percent" else 1)
            status = "available"
        metrics[name] = Metric(
            status=status,
            value=value,
            unit=(rows[0].currency or "currency") if rows and unit == "currency" else unit,
            basis=basis,
            period_end=end,
            reason=reason,
            stale=(now.date() - end).days > (450 if basis == "annual" else 180)
            if end is not None
            else None,
            inputs=[
                Evidence(
                    metric=r.metric_name,
                    period_end=r.period_end,
                    fiscal_year=r.fiscal_year,
                    fiscal_quarter=r.fiscal_quarter,
                    currency=r.currency,
                    source_url=r.source_url,
                    published_at=r.published_at,
                    available_at=r.available_at,
                    observed_at=r.observed_at,
                    revised_at=r.revised_at,
                )
                for r in rows
            ],
        )

    for field, label in (
        ("revenue", "revenue"),
        ("net_income", "net_profit"),
        ("diluted_eps", "eps"),
    ):
        periods = [("yoy", prior_y, 350, 380)]
        if field != "diluted_eps":
            periods.append(("qoq", prior_q, 70, 110))
        for suffix, previous, low, high in periods:
            metric(
                f"{label}_growth_{suffix}",
                "quarter",
                dates(quarter),
                get(quarter, field),
                get(previous, field) if gap(quarter, previous, low, high) else None,
                mode="growth",
                positive_inputs=field == "revenue",
            )

    latest = (
        quarter
        if dates(quarter) and (dates(quarter) or date.min) >= (dates(annual) or date.min)
        else annual
    )
    statement_basis: Basis = "quarter" if latest[1] else "annual"
    end = dates(latest)
    for name, field in (
        ("operating_profit_margin", "operating_profit"),
        ("net_profit_margin", "net_income"),
    ):
        metric(
            name,
            statement_basis,
            end,
            get(latest, field),
            get(latest, "revenue"),
            industrial_only=field == "operating_profit",
        )
    for name, num, denom in (
        ("debt_to_equity", "total_debt", "equity"),
        ("current_ratio", "current_assets", "current_liabilities"),
    ):
        metric(
            name,
            statement_basis,
            end,
            get(latest, num),
            get(latest, denom),
            unit="multiple",
            industrial_only=True,
            positive_inputs=True,
        )

    # If a newer quarter exists, require its contiguous TTM rather than silently
    # falling back to an older annual statement.
    basis: Basis = "ttm" if latest[1] else "annual"
    previous_year = (latest[0] - 1, latest[1])

    def flow(name: str) -> Input | None:
        if basis == "annual":
            return get(latest, name)
        return combine([get(key, name) for key in rolling]) if contiguous else None

    def average_balance(name: str) -> Input | None:
        if not gap(latest, previous_year, 350, 380):
            return None
        balances = [get(latest, name), get(previous_year, name)]
        if any(item is None or item.value <= 0 for item in balances):
            return None
        return combine(balances, average=True)

    for name, num, denom in (
        ("roe", "net_income", "equity"),
        ("roce", "ebit", "capital_employed"),
    ):
        metric(name, basis, end, flow(num), average_balance(denom), industrial_only=name == "roce")
    metric(
        "interest_coverage",
        basis,
        end,
        flow("ebit"),
        flow("interest_expense"),
        unit="multiple",
        industrial_only=True,
    )
    metric(
        "operating_cash_flow",
        basis,
        end,
        flow("operating_cash_flow"),
        unit="currency",
        mode="amount",
        industrial_only=True,
    )
    metric(
        "free_cash_flow",
        basis,
        end,
        flow("operating_cash_flow"),
        flow("capex"),
        unit="currency",
        mode="difference",
        industrial_only=True,
    )

    for name, num, valuation_denominator in (
        ("pe_ratio", "market_cap", flow("net_income")),
        ("pb_ratio", "market_cap", get(latest, "equity")),
        ("ev_to_ebitda", "enterprise_value", flow("ebitda")),
    ):
        quote = markets.get(num)
        usable = (
            quote is not None
            and quote.value > 0
            and end is not None
            and end <= quote.period_end
            and (now.date() - quote.period_end).days <= 7
            and (now.date() - end).days <= (180 if latest[1] else 450)
        )
        metric(
            name,
            statement_basis if name == "pb_ratio" else basis,
            end,
            Input(quote.value, (quote,)) if quote is not None and usable else None,
            valuation_denominator,
            unit="multiple",
            industrial_only=name == "ev_to_ebitda",
            positive_inputs=True,
        )

    signals = {
        "non_financial": ("revenue_growth_yoy", "operating_profit_margin", "operating_cash_flow"),
        "financial": ("net_profit_growth_yoy", "roe"),
        "unknown": (),
    }[sector]
    strengths: list[str] = []
    weaknesses: list[str] = []
    missing = [name for name, result in metrics.items() if result.status == "unavailable"]
    assessment: Assessment = "insufficient_data"
    fresh = end is not None and (now.date() - end).days <= (180 if latest[1] else 450)
    for name in signals:
        result = metrics[name]
        if result.value is None or not fresh or result.period_end != end:
            continue
        if result.value > 0:
            strengths.append(f"{name} is positive")
        else:
            weaknesses.append(f"{name} is zero or negative")
    if signals and len(strengths) + len(weaknesses) == len(signals):
        assessment = "strong" if not weaknesses else "weak" if not strengths else "moderate"
    if not fresh:
        missing.append("recent verified statements")
    if sector == "unknown":
        missing.append("verified sector classification")
    return Analysis(
        metrics=metrics,
        assessment=assessment,
        strengths=strengths,
        weaknesses=weaknesses,
        missing_information=missing,
        last_updated_at=max((r.observed_at for r in visible if r.observed_at), default=None),
    )


def _same_currency(rows: tuple[FundamentalRecord, ...]) -> bool:
    return bool(rows) and rows[0].currency is not None and len({r.currency for r in rows}) == 1
