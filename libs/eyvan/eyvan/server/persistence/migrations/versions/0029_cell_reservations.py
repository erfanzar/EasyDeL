# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Persist whole-cell reservation windows by pool and workload."""

import sqlalchemy as sa
from alembic import op

revision = "0029_cell_reservations"
down_revision = "0028_local_grants"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "cell_reservations",
        sa.Column("id", sa.String(96), primary_key=True),
        sa.Column("pool_id", sa.String(192), nullable=False),
        sa.Column("workload_id", sa.String(96), nullable=False),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
    )
    op.create_index("ix_cell_reservations_pool", "cell_reservations", ["pool_id", "starts_at", "id"])
    op.create_index("ix_cell_reservations_workload", "cell_reservations", ["workload_id", "starts_at", "id"])


def downgrade() -> None:
    op.drop_table("cell_reservations")
