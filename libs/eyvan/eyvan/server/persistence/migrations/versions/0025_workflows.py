# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Add durable EasyDeL workflows, immutable revisions, and launch history.

Three new tables, nothing altered. Existing ``workloads`` documents decode with
``extra='forbid'``, so workflows live in their own tables rather than adding
fields to ``WorkloadRecord``: an older build rolled back over this reads every
existing record unchanged and simply ignores tables it does not know about.

Revision ID: 0025_workflows
Revises: 0024_research_plans
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0025_workflows"
down_revision = "0024_research_plans"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "workflows",
        sa.Column("id", sa.String(length=32), primary_key=True),
        sa.Column("org_id", sa.String(length=128), nullable=False),
        sa.Column("project_id", sa.String(length=128), nullable=False),
        sa.Column("owner", sa.String(length=256), nullable=False),
        sa.Column("visibility", sa.String(length=16), nullable=False),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("trainer_type", sa.String(length=96), nullable=True),
        sa.Column("forked_from_id", sa.String(length=32), nullable=True),
        sa.Column("archived", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
    )
    op.create_index("ix_workflows_org_id", "workflows", ["org_id"])
    op.create_index("ix_workflows_project_id", "workflows", ["project_id"])
    op.create_index("ix_workflows_owner", "workflows", ["owner"])
    op.create_index("ix_workflows_visibility", "workflows", ["visibility"])
    op.create_index("ix_workflows_mode", "workflows", ["mode"])
    op.create_index("ix_workflows_trainer_type", "workflows", ["trainer_type"])
    op.create_index("ix_workflows_forked_from_id", "workflows", ["forked_from_id"])
    op.create_index("ix_workflows_archived", "workflows", ["archived"])
    op.create_index("ix_workflows_updated_at", "workflows", ["updated_at"])
    op.create_index("ix_workflows_scope_vis", "workflows", ["org_id", "project_id", "visibility", "archived"])

    op.create_table(
        "workflow_revisions",
        sa.Column("workflow_id", sa.String(length=32), primary_key=True),
        sa.Column("version", sa.Integer(), primary_key=True),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
        sa.CheckConstraint("version >= 1", name="ck_workflow_revisions_version_positive"),
    )

    op.create_table(
        "workflow_launches",
        sa.Column("id", sa.String(length=32), primary_key=True),
        sa.Column("workflow_id", sa.String(length=32), nullable=False),
        sa.Column("workload_id", sa.String(length=96), nullable=False),
        sa.Column("org_id", sa.String(length=128), nullable=False),
        sa.Column("project_id", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
    )
    op.create_index("ix_workflow_launches_workflow_id", "workflow_launches", ["workflow_id"])
    op.create_index("ix_workflow_launches_workload_id", "workflow_launches", ["workload_id"], unique=True)
    op.create_index("ix_workflow_launches_org_id", "workflow_launches", ["org_id"])
    op.create_index("ix_workflow_launches_project_id", "workflow_launches", ["project_id"])
    op.create_index("ix_workflow_launches_created_at", "workflow_launches", ["created_at"])
    op.create_index("ix_workflow_launches_wf_created", "workflow_launches", ["workflow_id", "created_at"])


def downgrade() -> None:
    for index in (
        "ix_workflow_launches_wf_created",
        "ix_workflow_launches_created_at",
        "ix_workflow_launches_project_id",
        "ix_workflow_launches_org_id",
        "ix_workflow_launches_workload_id",
        "ix_workflow_launches_workflow_id",
    ):
        op.drop_index(index, table_name="workflow_launches")
    op.drop_table("workflow_launches")

    op.drop_table("workflow_revisions")

    for index in (
        "ix_workflows_scope_vis",
        "ix_workflows_updated_at",
        "ix_workflows_archived",
        "ix_workflows_forked_from_id",
        "ix_workflows_trainer_type",
        "ix_workflows_mode",
        "ix_workflows_visibility",
        "ix_workflows_owner",
        "ix_workflows_project_id",
        "ix_workflows_org_id",
    ):
        op.drop_index(index, table_name="workflows")
    op.drop_table("workflows")
