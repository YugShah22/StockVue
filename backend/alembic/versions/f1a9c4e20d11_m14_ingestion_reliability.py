"""m14 ingestion reliability constraints and run tracking

Revision ID: f1a9c4e20d11
Revises: e7c19f3a8b21
Create Date: 2026-12-03 16:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f1a9c4e20d11"
down_revision: str | Sequence[str] | None = "e7c19f3a8b21"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add ``quarantined_count`` tracking and NULL-safe fundamental natural-key uniqueness."""
    op.add_column(
        "ingestion_runs",
        sa.Column(
            "quarantined_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.create_check_constraint(
        "ck_ingestion_runs_status",
        "ingestion_runs",
        "status IN ('RUNNING', 'SUCCESS', 'COMPLETED', 'PARTIALLY_FAILED', 'FAILED')",
    )
    op.create_check_constraint(
        "ck_ingestion_runs_non_negative_counts",
        "ingestion_runs",
        "received_count >= 0 AND inserted_count >= 0 AND updated_count >= 0 "
        "AND skipped_count >= 0 AND quarantined_count >= 0",
    )
    op.create_index(
        "ux_fundamental_records_natural_key",
        "fundamental_records",
        [
            "instrument_id",
            "period_end",
            "metric_name",
            sa.text("COALESCE(fiscal_year, -1)"),
            sa.text("COALESCE(fiscal_quarter, -1)"),
        ],
        unique=True,
    )


def downgrade() -> None:
    """Revert M1.4 ingestion reliability constraints and audit column."""
    op.drop_index(
        "ux_fundamental_records_natural_key",
        table_name="fundamental_records",
    )
    op.drop_constraint(
        "ck_ingestion_runs_non_negative_counts",
        "ingestion_runs",
        type_="check",
    )
    op.drop_constraint(
        "ck_ingestion_runs_status",
        "ingestion_runs",
        type_="check",
    )
    op.drop_column("ingestion_runs", "quarantined_count")
