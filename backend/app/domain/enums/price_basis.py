"""Explicit price adjustment provenance for market bars and corporate distributions."""

from enum import StrEnum


class PriceBasis(StrEnum):
    """Indicates whether historical prices/distributions are raw, split-adjusted, or unknown."""

    RAW = "raw"
    SPLIT_ADJUSTED = "split_adjusted"
    UNKNOWN = "unknown"
