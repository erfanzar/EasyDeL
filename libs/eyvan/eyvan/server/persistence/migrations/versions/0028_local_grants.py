# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Persist local quota and priority grants by team member and project."""

import sqlalchemy as sa
from alembic import op

revision = "0028_local_grants"
down_revision = "0027_workload_watches"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "local_grants",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("subject", sa.String(64), nullable=False),
        sa.Column("org_id", sa.String(128), nullable=False),
        sa.Column("project_id", sa.String(128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
    )
    op.create_index("ix_local_grants_scope", "local_grants", ["subject", "org_id", "project_id", "created_at", "id"])


def downgrade() -> None:
    op.drop_table("local_grants")
