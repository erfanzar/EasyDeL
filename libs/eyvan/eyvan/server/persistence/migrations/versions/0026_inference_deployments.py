# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Add durable managed inference deployments, replicas, and audit decisions.

Three additive tables, nothing altered. Existing ``workloads`` and ``cells``
documents decode with ``extra='forbid'``, so managed inference deployments live
in their own tables rather than adding fields to ``WorkloadRecord`` or
``CellRecord``: an older build rolled back over this reads every existing
record unchanged and ignores tables it does not know about.

Revision ID: 0026_inference_deployments
Revises: 0025_workflows
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0026_inference_deployments"
down_revision = "0025_workflows"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "inference_deployments",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("org_id", sa.String(length=128), nullable=False),
        sa.Column("project_id", sa.String(length=128), nullable=False),
        sa.Column("slug", sa.String(length=64), nullable=False),
        sa.Column("coordinator_workload_id", sa.String(length=96), nullable=False),
        sa.Column("state", sa.String(length=32), nullable=False),
        sa.Column("model_name", sa.String(length=256), nullable=False),
        sa.Column("api_key_sha256", sa.String(length=64), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
        sa.UniqueConstraint("org_id", "project_id", "slug", name="uq_inference_deployments_scope_slug"),
    )
    op.create_index("ix_inference_deployments_org_id", "inference_deployments", ["org_id"])
    op.create_index("ix_inference_deployments_project_id", "inference_deployments", ["project_id"])
    op.create_index("ix_inference_deployments_slug", "inference_deployments", ["slug"])
    op.create_index(
        "ix_inference_deployments_coordinator_workload_id",
        "inference_deployments",
        ["coordinator_workload_id"],
        unique=True,
    )
    op.create_index("ix_inference_deployments_state", "inference_deployments", ["state"])
    op.create_index("ix_inference_deployments_model_name", "inference_deployments", ["model_name"])
    op.create_index(
        "ix_inference_deployments_api_key_sha256",
        "inference_deployments",
        ["api_key_sha256"],
        unique=True,
    )
    op.create_index("ix_inference_deployments_updated_at", "inference_deployments", ["updated_at"])
    op.create_index(
        "ix_inference_deployments_scope_state",
        "inference_deployments",
        ["org_id", "project_id", "state"],
    )

    op.create_table(
        "inference_replicas",
        sa.Column("replica_id", sa.String(length=96), primary_key=True),
        sa.Column("deployment_id", sa.String(length=64), nullable=False),
        sa.Column("state", sa.String(length=32), nullable=False),
        sa.Column("cell_id", sa.String(length=96), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
    )
    op.create_index("ix_inference_replicas_deployment_id", "inference_replicas", ["deployment_id"])
    op.create_index("ix_inference_replicas_state", "inference_replicas", ["state"])
    op.create_index("ix_inference_replicas_cell_id", "inference_replicas", ["cell_id"])
    op.create_index("ix_inference_replicas_updated_at", "inference_replicas", ["updated_at"])
    op.create_index(
        "ix_inference_replicas_dep_state",
        "inference_replicas",
        ["deployment_id", "state"],
    )

    op.create_table(
        "inference_decisions",
        sa.Column("deployment_id", sa.String(length=64), primary_key=True),
        sa.Column("sequence", sa.Integer(), primary_key=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
        sa.CheckConstraint("sequence >= 1", name="ck_inference_decisions_sequence_positive"),
    )
    op.create_index("ix_inference_decisions_decided_at", "inference_decisions", ["decided_at"])


def downgrade() -> None:
    op.drop_index("ix_inference_decisions_decided_at", table_name="inference_decisions")
    op.drop_table("inference_decisions")

    for index in (
        "ix_inference_replicas_dep_state",
        "ix_inference_replicas_updated_at",
        "ix_inference_replicas_cell_id",
        "ix_inference_replicas_state",
        "ix_inference_replicas_deployment_id",
    ):
        op.drop_index(index, table_name="inference_replicas")
    op.drop_table("inference_replicas")

    for index in (
        "ix_inference_deployments_scope_state",
        "ix_inference_deployments_updated_at",
        "ix_inference_deployments_api_key_sha256",
        "ix_inference_deployments_model_name",
        "ix_inference_deployments_state",
        "ix_inference_deployments_coordinator_workload_id",
        "ix_inference_deployments_slug",
        "ix_inference_deployments_project_id",
        "ix_inference_deployments_org_id",
    ):
        op.drop_index(index, table_name="inference_deployments")
    op.drop_table("inference_deployments")
