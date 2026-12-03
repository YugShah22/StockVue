"""m12 price basis and corporate action hardening

Revision ID: d4f8b2a19c30
Revises: c5b169a9b0c2
Create Date: 2026-12-03 07:40:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d4f8b2a19c30"
down_revision: str | Sequence[str] | None = "c5b169a9b0c2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema with fail-closed ``unknown`` provenance for legacy rows."""
    op.add_column(
        "market_bars",
        sa.Column(
            "price_basis",
            sa.String(length=20),
            nullable=False,
            server_default="unknown",
        ),
    )
    op.add_column(
        "corporate_actions",
        sa.Column(
            "price_basis",
            sa.String(length=20),
            nullable=False,
            server_default="unknown",
        ),
    )
    op.drop_constraint(
        "uq_corporate_action_instrument_date_type",
        "corporate_actions",
        type_="unique",
    )
    op.create_index(
        "ix_corporate_actions_instrument_date_type",
        "corporate_actions",
        ["instrument_id", "execution_date", "action_type"],
        unique=False,
    )
    op.create_table(
        "quarantined_corporate_actions",
        sa.Column("quarantine_id", sa.Uuid(), nullable=False),
        sa.Column("instrument_id", sa.Uuid(), nullable=False),
        sa.Column("raw_action_type", sa.String(length=50), nullable=False),
        sa.Column("execution_date", sa.Date(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("raw_value", sa.Numeric(precision=24, scale=6), nullable=True),
        sa.Column("currency", sa.String(length=10), nullable=True),
        sa.Column("description", sa.String(length=255), nullable=True),
        sa.Column("provider", sa.String(length=100), nullable=False, server_default=""),
        sa.Column("quarantined_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["instrument_id"],
            ["instruments.instrument_id"],
        ),
        sa.PrimaryKeyConstraint("quarantine_id"),
    )
    op.create_index(
        "ix_quarantined_corporate_actions_instrument_date",
        "quarantined_corporate_actions",
        ["instrument_id", "execution_date"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "ix_quarantined_corporate_actions_instrument_date",
        table_name="quarantined_corporate_actions",
    )
    op.drop_table("quarantined_corporate_actions")
    op.drop_index(
        "ix_corporate_actions_instrument_date_type",
        table_name="corporate_actions",
    )
    op.create_unique_constraint(
        "uq_corporate_action_instrument_date_type",
        "corporate_actions",
        ["instrument_id", "execution_date", "action_type"],
    )
    op.drop_column("corporate_actions", "price_basis")
    op.drop_column("market_bars", "price_basis")
