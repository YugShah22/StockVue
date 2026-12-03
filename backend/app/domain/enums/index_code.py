"""Index identifier and membership transition enumerations."""

from enum import StrEnum


class IndexCode(StrEnum):
    """Supported equity index identifiers."""

    NIFTY_50 = "NIFTY_50"


class IndexMembershipAction(StrEnum):
    """Normalized constituent membership transition events."""

    ADD = "add"
    REMOVE = "remove"
