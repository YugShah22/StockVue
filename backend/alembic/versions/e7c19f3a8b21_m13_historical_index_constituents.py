"""m13 historical index constituents

Revision ID: e7c19f3a8b21
Revises: d4f8b2a19c30
Create Date: 2026-12-03 08:15:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ExcludeConstraint

# revision identifiers, used by Alembic.
revision: str = "e7c19f3a8b21"
down_revision: str | Sequence[str] | None = "d4f8b2a19c30"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create bitemporal ``index_constituents`` table with PostgreSQL GIST overlap exclusion."""
    op.execute("CREATE EXTENSION IF NOT EXISTS btree_gist")
    op.create_table(
        "index_constituents",
        sa.Column("constituent_id", sa.Uuid(), nullable=False),
        sa.Column("index_code", sa.String(length=50), nullable=False),
        sa.Column("instrument_id", sa.Uuid(), nullable=False),
        sa.Column("effective_from", sa.Date(), nullable=False),
        sa.Column("effective_to", sa.Date(), nullable=True),
        sa.Column("source", sa.String(length=150), nullable=False),
        sa.Column("source_reference", sa.String(length=255), nullable=True),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("superseded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("superseded_by_id", sa.Uuid(), nullable=True),
        sa.ForeignKeyConstraint(
            ["instrument_id"],
            ["instruments.instrument_id"],
        ),
        sa.ForeignKeyConstraint(
            ["superseded_by_id"],
            ["index_constituents.constituent_id"],
        ),
        sa.PrimaryKeyConstraint("constituent_id"),
        sa.CheckConstraint(
            "effective_to IS NULL OR effective_to > effective_from",
            name="ck_index_constituents_effective_range",
        ),
        sa.CheckConstraint(
            "superseded_at IS NULL OR superseded_at >= recorded_at",
            name="ck_index_constituents_bitemporal_order",
        ),
        ExcludeConstraint(
            (sa.column("index_code"), "="),
            (sa.column("instrument_id"), "="),
            (sa.func.daterange(sa.column("effective_from"), sa.column("effective_to"), "[)"), "&&"),
            name="excl_index_constituents_no_overlap",
            using="gist",
            where=sa.text("superseded_at IS NULL"),
        ),
    )
    op.create_index(
        "ix_index_constituents_as_of",
        "index_constituents",
        ["index_code", "effective_from", "effective_to", "recorded_at", "superseded_at"],
        unique=False,
    )
    op.create_index(
        "ix_index_constituents_instrument_period",
        "index_constituents",
        ["index_code", "instrument_id", "effective_from"],
        unique=False,
    )


def downgrade() -> None:
    """Drop ``index_constituents`` table and indexes."""
    op.drop_index(
        "ix_index_constituents_instrument_period",
        table_name="index_constituents",
    )
    op.drop_index(
        "ix_index_constituents_as_of",
        table_name="index_constituents",
    )
    op.drop_table("index_constituents")
