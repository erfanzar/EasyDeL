# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Safe programmatic Alembic entrypoint shipped inside the Eyvan wheel."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import typing as tp
from dataclasses import dataclass
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.script.revision import RevisionError
from alembic.util.exc import CommandError
from sqlalchemy import URL, inspect, make_url, text
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from eyvan._internal.compat import StrEnum

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
DEFAULT_DATABASE_URL = "postgresql+asyncpg://eyvan@127.0.0.1:5432/eyvan"


class MigrationConnectionError(RuntimeError):
    """The configured database could not be reached."""


def _redacted_url(url: str) -> str:
    """Return only driver, host, port, and database without credentials or query params."""

    try:
        parsed = make_url(url)
    except (ArgumentError, ValueError):
        return "<unparseable database URL>"
    return URL.create(
        drivername=parsed.drivername,
        host=parsed.host,
        port=parsed.port,
        database=parsed.database,
    ).render_as_string()


class UnsafeAutomaticMigrationError(RuntimeError):
    """Raised when the packaged migration policy refuses a database state."""


class MigrationClassification(StrEnum):
    """Relationship between the database revision and the packaged graph."""

    FRESH = "fresh"
    EXACT_HEAD = "exact_head"
    BEHIND = "behind"
    UNKNOWN = "unknown"
    AHEAD = "ahead"
    DIVERGED = "diverged"
    MULTIPLE_CURRENT_REVISIONS = "multiple_current_revisions"
    MULTIPLE_PACKAGED_HEADS = "multiple_packaged_heads"
    INVALID_PACKAGED_GRAPH = "invalid_packaged_graph"


@dataclass(frozen=True, slots=True)
class MigrationDatabaseState:
    """Database facts and their relationship to the packaged Alembic graph."""

    tables: tuple[str, ...]
    current_revisions: tuple[str, ...]
    expected_heads: tuple[str, ...]
    classification: MigrationClassification

    @property
    def is_fresh(self) -> bool:
        return self.classification is MigrationClassification.FRESH

    @property
    def is_at_head(self) -> bool:
        return self.classification is MigrationClassification.EXACT_HEAD

    @property
    def requires_maintenance(self) -> bool:
        return self.classification is MigrationClassification.BEHIND


__all__ = (
    "DEFAULT_DATABASE_URL",
    "MIGRATIONS_DIR",
    "MigrationClassification",
    "MigrationDatabaseState",
    "UnsafeAutomaticMigrationError",
    "build_alembic_config",
    "classify_database_state",
    "inspect_database_state",
    "main",
    "require_safe_migration",
)


def build_alembic_config(database_url: str | None = None) -> Config:
    """Build an Alembic config bound to the packaged migrations."""

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    url = database_url or os.getenv("EYVAN_DATABASE_URL") or DEFAULT_DATABASE_URL
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    config.attributes["eyvan_explicit_database_url"] = database_url is not None
    return config


def _resolves_exactly(script_directory: ScriptDirectory, revision: str) -> bool:
    try:
        resolved = script_directory.get_revision(revision)
    except (CommandError, RevisionError):
        return False
    return resolved is not None and resolved.revision == revision


def _is_ancestor(script_directory: ScriptDirectory, ancestor: str, descendant: str) -> bool:
    if ancestor == descendant:
        return True
    try:
        tuple(script_directory.iterate_revisions(descendant, ancestor))
    except (CommandError, RevisionError):
        return False
    return True


def classify_database_state(
    *,
    tables: tp.Iterable[str],
    current_revisions: tp.Iterable[str],
    script_directory: ScriptDirectory,
) -> MigrationDatabaseState:
    """Classify database facts against an Alembic revision graph (fail-closed)."""

    normalized_tables = tuple(sorted(str(table) for table in tables))
    normalized_current = tuple(sorted(str(revision) for revision in current_revisions))
    expected_heads = tuple(sorted(str(revision) for revision in script_directory.get_heads()))

    if not expected_heads:
        classification = MigrationClassification.INVALID_PACKAGED_GRAPH
    elif len(expected_heads) > 1:
        classification = MigrationClassification.MULTIPLE_PACKAGED_HEADS
    elif not _resolves_exactly(script_directory, expected_heads[0]):
        classification = MigrationClassification.INVALID_PACKAGED_GRAPH
    elif len(normalized_current) > 1:
        classification = MigrationClassification.MULTIPLE_CURRENT_REVISIONS
    elif not normalized_tables and not normalized_current:
        classification = MigrationClassification.FRESH
    elif not normalized_current or not _resolves_exactly(script_directory, normalized_current[0]):
        classification = MigrationClassification.UNKNOWN
    elif normalized_current[0] == expected_heads[0]:
        classification = MigrationClassification.EXACT_HEAD
    elif _is_ancestor(script_directory, normalized_current[0], expected_heads[0]):
        classification = MigrationClassification.BEHIND
    elif _is_ancestor(script_directory, expected_heads[0], normalized_current[0]):
        classification = MigrationClassification.AHEAD
    else:
        classification = MigrationClassification.DIVERGED

    return MigrationDatabaseState(
        tables=normalized_tables,
        current_revisions=normalized_current,
        expected_heads=expected_heads,
        classification=classification,
    )


async def _inspect_database_state(config: Config) -> MigrationDatabaseState:
    url = config.get_main_option("sqlalchemy.url")
    if not url:
        raise ValueError("Alembic configuration is missing sqlalchemy.url")
    engine = create_async_engine(url, poolclass=NullPool)
    try:
        async with engine.connect() as connection:

            def read_state(sync_conn: tp.Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
                tables = tuple(sorted(inspect(sync_conn).get_table_names()))
                revisions: tuple[str, ...] = ()
                if "alembic_version" in tables:
                    rows = sync_conn.execute(text("SELECT version_num FROM alembic_version"))
                    revisions = tuple(sorted(str(row[0]) for row in rows))
                return tables, revisions

            tables, revisions = await connection.run_sync(read_state)
    finally:
        await engine.dispose()
    return classify_database_state(
        tables=tables,
        current_revisions=revisions,
        script_directory=ScriptDirectory.from_config(config),
    )


def inspect_database_state(config: Config) -> MigrationDatabaseState:
    """Return the database state used by the safe-upgrade gate."""

    return asyncio.run(_inspect_database_state(config))


def require_safe_migration(state: MigrationDatabaseState, *, maintenance_acknowledged: bool) -> None:
    """Apply the fail-closed migration policy to one classified state."""

    classification = state.classification
    current = ", ".join(state.current_revisions) or "no Alembic revision"
    expected = ", ".join(state.expected_heads) or "no packaged head"

    if classification in {MigrationClassification.FRESH, MigrationClassification.EXACT_HEAD}:
        if maintenance_acknowledged:
            raise UnsafeAutomaticMigrationError(
                "refusing an unnecessary --maintenance-acknowledged flag "
                f"for migration state {classification.value}; remove the one-use acknowledgement"
            )
        return

    if classification is MigrationClassification.BEHIND:
        if maintenance_acknowledged:
            return
        raise UnsafeAutomaticMigrationError(
            "refusing to upgrade a known-behind schema outside acknowledged maintenance "
            f"(database: {current}; packaged head: {expected}). Quiesce every writer, "
            "verify a backup, rehearse restore, then rerun with --maintenance-acknowledged. "
            "A failed rollout is repaired forward; never run an Alembic downgrade as rollback."
        )

    raise UnsafeAutomaticMigrationError(
        "refusing an unsafe Alembic revision relationship "
        f"({classification.value}; database: {current}; packaged head: {expected}). "
        "--maintenance-acknowledged authorizes only one exact, known ancestor of a single packaged head."
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Upgrade the Eyvan control-plane database safely")
    parser.add_argument(
        "revision",
        nargs="?",
        default="head",
        help="Alembic target for offline SQL only; online upgrades are fixed to head",
    )
    parser.add_argument("--database-url", help="override EYVAN_DATABASE_URL for this invocation")
    parser.add_argument(
        "--sql",
        action="store_true",
        help="render offline upgrade SQL without inspecting or changing a database",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="evaluate the migration policy without changing the database",
    )
    parser.add_argument(
        "--maintenance-acknowledged",
        action="store_true",
        help="acknowledge that writers are quiesced and backup/restore preparation is complete",
    )
    return parser


def main(argv: tp.Sequence[str] | None = None) -> int:
    """Inspect the configured database, then safely upgrade it to ``head``."""

    parser = _parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    config = build_alembic_config(args.database_url)
    if args.sql:
        if args.check or args.maintenance_acknowledged:
            parser.error("--sql cannot be combined with --check or --maintenance-acknowledged")
        command.upgrade(config, args.revision, sql=True)
        return 0
    if args.revision != "head":
        raise UnsafeAutomaticMigrationError(
            "online migration targets are fixed to packaged head; use --sql for offline rehearsal"
        )

    try:
        state = inspect_database_state(config)
    except OSError as exc:
        url = str(config.get_main_option("sqlalchemy.url") or "")
        source = "EYVAN_DATABASE_URL" if os.getenv("EYVAN_DATABASE_URL") else "the local-development default"
        raise MigrationConnectionError(
            f"could not reach the control-plane database at {_redacted_url(url)} (from {source}): {exc}.\n"
            "If this control plane runs with --local-daemon its state is a versioned local document, "
            "which needs no migration. Otherwise start PostgreSQL or pass --database-url."
        ) from exc
    require_safe_migration(state, maintenance_acknowledged=args.maintenance_acknowledged)
    if args.check:
        status = {
            MigrationClassification.FRESH: "fresh",
            MigrationClassification.EXACT_HEAD: "at packaged head",
            MigrationClassification.BEHIND: "known behind; maintenance acknowledged",
        }[state.classification]
        print(f"Eyvan migration check passed: {status}.")
        return 0
    command.upgrade(config, "head")
    return 0


def console_main(argv: tp.Sequence[str] | None = None) -> int:
    """Entry point for the ``eyvan-migrate`` script."""

    try:
        return main(argv)
    except (MigrationConnectionError, UnsafeAutomaticMigrationError) as error:
        print(f"eyvan-migrate: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(console_main())
