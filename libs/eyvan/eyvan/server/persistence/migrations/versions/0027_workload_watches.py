# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Add personal workload watches and independent acknowledgment receipts."""

import sqlalchemy as sa
from alembic import op

revision = "0027_workload_watches"
down_revision = "0026_inference_deployments"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "workload_watches",
        sa.Column("id", sa.String(96), primary_key=True),
        sa.Column("subject", sa.String(256), nullable=False),
        sa.Column("org_id", sa.String(128), nullable=False),
        sa.Column("project_id", sa.String(128), nullable=False),
        sa.Column("workload_id", sa.String(96), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("stopped_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("delivery_due_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("data", sa.JSON(), nullable=False),
    )
    op.create_index("ix_workload_watches_expires_at", "workload_watches", ["expires_at"])
    scope = ["subject", "org_id", "project_id"]
    op.create_index("ix_workload_watches_personal", "workload_watches", [*scope, "stopped_at", "id"])
    op.create_index("ix_workload_watches_job", "workload_watches", [*scope, "workload_id", "stopped_at", "id"])
    due = sa.text("stopped_at IS NULL AND delivery_due_at IS NOT NULL")
    op.create_index(
        "ix_workload_watches_due",
        "workload_watches",
        ["delivery_due_at", "id"],
        postgresql_where=due,
        sqlite_where=due,
    )
    op.create_table(
        "alert_acks",
        sa.Column("id", sa.String(96), primary_key=True),
        sa.Column("watch_id", sa.String(96), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
    )
    op.create_index("ix_alert_acks_watch_id", "alert_acks", ["watch_id"])


def downgrade() -> None:
    op.drop_table("alert_acks")
    op.drop_table("workload_watches")
