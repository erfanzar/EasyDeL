# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Platform-owned Eyvan routing configuration."""

from __future__ import annotations

import os
import typing as tp
from dataclasses import dataclass, field, replace
from pathlib import Path

from eyvan._internal.json_types import JsonValue, is_json_object, is_json_value

if tp.TYPE_CHECKING:
    from eyvan.capacity.automatic import AutomaticCapacityProfile
    from eyvan.config import EyvanSettings

DEFAULT_PLATFORM_CONFIG_PATH = Path("/etc/eyvan/platform.yaml")
REMOVED_TEAM_MODE_VARIABLE = "EYVAN_TEAM_MODE"
REMOVED_TEAM_MODE_MESSAGE = (
    f"{REMOVED_TEAM_MODE_VARIABLE} is set, but it no longer turns on team mode. Remove it and use "
    "`eyvan-server --team` or `team: true` in the platform file (/etc/eyvan/platform.yaml, or the path in "
    "EYVAN_PLATFORM_CONFIG_PATH). Starting anyway would bring a team plane back without team accounts."
)


@dataclass(frozen=True, slots=True)
class EyvanPlatformConfig:
    """Resolved platform routing defaults available to the control plane."""

    default_agent_endpoint: str | None = None
    team: bool = False
    automatic_capacity: AutomaticCapacityProfile | None = field(default=None, repr=False)

    @classmethod
    def from_document(cls, value: JsonValue) -> EyvanPlatformConfig:
        if not is_json_object(value):
            raise ValueError("Eyvan platform YAML must be a mapping")
        if unknown := sorted(set(value) - {"version", "agents", "team", "automatic_capacity"}):
            raise ValueError(f"unknown Eyvan platform field {unknown[0]!r}")
        version = value.get("version", 1)
        if isinstance(version, bool) or not isinstance(version, int) or version != 1:
            raise ValueError("Eyvan platform version must be 1")
        team = value.get("team", False)
        if not isinstance(team, bool):
            raise ValueError("Eyvan platform team must be true or false")
        profile = None
        if "automatic_capacity" in value:
            from eyvan.capacity.automatic import AutomaticCapacityProfile

            try:
                profile = AutomaticCapacityProfile.model_validate(value["automatic_capacity"])
            except ValueError:
                # Validation errors can echo provider identity and runtime configuration.
                raise ValueError("invalid automatic_capacity profile in Eyvan platform configuration") from None
        agents = value.get("agents", {})
        if not isinstance(agents, dict):
            raise ValueError("Eyvan platform agents must be a mapping")
        if unknown_agents := sorted(set(agents) - {"default"}):
            raise ValueError(f"unknown Eyvan platform agent {unknown_agents[0]!r}")
        default = agents.get("default")
        if default is None:
            return cls(team=team, automatic_capacity=profile)
        if not isinstance(default, dict) or set(default) != {"endpoint"}:
            raise ValueError("Eyvan platform default agent must contain only endpoint")
        endpoint = default.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint.strip() or endpoint != endpoint.strip():
            raise ValueError("Eyvan platform default agent endpoint must be a non-empty trimmed string")
        return cls(default_agent_endpoint=endpoint, team=team, automatic_capacity=profile)


def load_platform_config(path: Path | str = DEFAULT_PLATFORM_CONFIG_PATH) -> EyvanPlatformConfig:
    """Load a platform YAML file, treating an absent optional file as defaults."""

    target = Path(path).expanduser()
    if not target.exists():
        return EyvanPlatformConfig()
    import yaml

    try:
        value = yaml.safe_load(target.read_text(encoding="utf-8"))
        if not is_json_value(value):
            raise ValueError("Eyvan platform YAML must contain only JSON-compatible values")
        return EyvanPlatformConfig.from_document(value)
    except (OSError, yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"invalid Eyvan platform configuration {target}: {exc}") from exc


def resolve_team_mode(settings: EyvanSettings, *, flag: bool, platform: EyvanPlatformConfig) -> EyvanSettings:
    return replace(settings, team_mode=settings.team_mode or flag or platform.team)


def refuse_removed_team_variable(environ: tp.Mapping[str, str] | None = None) -> None:
    if REMOVED_TEAM_MODE_VARIABLE in (os.environ if environ is None else environ):
        raise ValueError(REMOVED_TEAM_MODE_MESSAGE)


__all__ = (
    "DEFAULT_PLATFORM_CONFIG_PATH",
    "REMOVED_TEAM_MODE_MESSAGE",
    "REMOVED_TEAM_MODE_VARIABLE",
    "EyvanPlatformConfig",
    "load_platform_config",
    "refuse_removed_team_variable",
    "resolve_team_mode",
)
