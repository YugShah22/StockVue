"""Store provenance for normalized fundamental inputs."""

import sqlalchemy as sa
from alembic import op

revision = "a63b11f90d22"
down_revision = "f1a9c4e20d11"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("fundamental_records", sa.Column("source_url", sa.String(2048)))
    op.add_column("fundamental_records", sa.Column("observed_at", sa.DateTime(timezone=True)))
    op.add_column("fundamental_records", sa.Column("eps_basis", sa.String(100)))
    op.add_column("fundamental_records", sa.Column("revised_at", sa.DateTime(timezone=True)))


def downgrade() -> None:
    for column in ("revised_at", "eps_basis", "observed_at", "source_url"):
        op.drop_column("fundamental_records", column)
