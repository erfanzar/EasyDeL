# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Comprehensive tests for Phase 1: EasyDeL workflow catalog, security, validation, and renderer."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from eyvan import assistant_knowledge as ak
from eyvan.assistant_knowledge import runtime as ak_runtime
from eyvan.assistant_knowledge import security as ak_security
from eyvan.records import WorkloadSetup

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATOR = REPO_ROOT / "scripts" / "generate_easydel_catalog.py"
KNOWLEDGE_DIR = REPO_ROOT / "eyvan" / "assistant_knowledge"
_MONOREPO_EASYDEL = REPO_ROOT.parent / "easydel" / "easydel" / "trainers"
EASYDEL_SOURCE = (
    _MONOREPO_EASYDEL
    if _MONOREPO_EASYDEL.is_dir()
    else REPO_ROOT.parent / "EasyDeL" / "libs" / "easydel" / "easydel" / "trainers"
)

FAKE_MAIN_SHA = "a" * 40
FAKE_BRANCH_SHA = "b" * 40


def _pkt(line: str) -> bytes:
    data = line.encode("ascii")
    return f"{len(data) + 4:04x}".encode("ascii") + data


_FAKE_ADVERTISEMENT = (
    _pkt("# service=git-upload-pack\n")
    + b"0000"
    + _pkt(f"{FAKE_MAIN_SHA} HEAD\0multi_ack\n")
    + _pkt(f"{FAKE_MAIN_SHA} refs/heads/main\n")
    + _pkt(f"{FAKE_BRANCH_SHA} refs/heads/custom-opt\n")
    + b"0000"
)


def _public_resolver(_hostname: str) -> list[str]:
    return ["140.82.121.4"]


# --------------------------------------------------------------------------- 1. Catalog & layering


def test_full_catalog_has_all_modes_sections_environments_and_parsers() -> None:
    cat = ak.get_full_catalog()
    assert len(cat["etag"]) == 64
    assert cat["etag"] == cat["catalog_sha256"] == ak.catalog_sha256()

    expected_modes = {"sft", "preference", "online_rl", "agent_flow", "distillation", "reward", "eval", "serve"}
    assert set(cat["modes"]) == expected_modes

    # Every trainer in the catalog is assigned to a family and appears in trainers_by_family.
    all_trainer_ids = {t["id"] for t in cat["trainers"]}
    grouped_ids = {t["id"] for group in cat["trainers_by_family"].values() for t in group}
    assert grouped_ids == all_trainer_ids
    assert {"sft", "dpo", "grpo", "gspo", "agent_flow", "distillation", "reward", "ppo"} <= all_trainer_ids

    # Every eLarge section + all 8 eSurge subsections are present.
    sections = cat["elarge_schema"]["sections"]
    assert {
        "model",
        "loader",
        "sharding",
        "quantization",
        "base_config",
        "mixture",
        "esurge",
        "eval",
        "serve",
        "platform",
    } <= set(sections)
    assert {
        "runtime",
        "cache",
        "context",
        "workers",
        "parsing",
        "vision",
        "distributed",
        "drafter",
    } == set(sections["esurge"]["subsections"])
    assert "tool_parser_name" in sections["serve"]["deprecated_fields"]
    assert {"endpoints", "count", "auth_token", "base_control_port"} <= set(sections["serve"]["replicas_fields"])

    # Actions, environments, harnesses, tool parsers, reasoning parsers.
    assert {"validate", "train", "eval", "serve", "serve_replica", "to_yaml", "to_json"} <= set(cat["actions"])
    env_ids = {e["id"] for e in cat["environments"]["registered"]}
    assert {"code_judge", "harness", "prime_hub", "python_tir", "swe_repo", "terminal"} <= env_ids
    harness_ids = {h["id"] for h in cat["environments"]["harnesses"]}
    assert {"claude_code", "codex", "aider", "hermes"} <= harness_ids

    tool_ids = {p["id"] for p in cat["tool_parsers"]}
    reasoning_ids = {p["id"] for p in cat["reasoning_parsers"]}
    assert {"hermes", "mistral", "openai", "qwen3_coder", "deepseek_v3"} <= tool_ids
    assert {"qwen3", "deepseek_r1", "deepseek_v3", "mistral", "identity"} <= reasoning_ids

    # All 29 official EasyDeL benchmarks and new EvalKwargs fields are present via pure AST.
    benchmarks = cat["benchmarks"]
    by_cat = cat["benchmarks_by_category"]
    assert len(benchmarks) == 29
    assert {k: len(v) for k, v in by_cat.items()} == {
        "math": 7,
        "science": 5,
        "coding": 4,
        "agentic": 4,
        "lm_eval": 9,
    }
    by_id = {b["id"]: b for b in benchmarks}
    assert by_id["aime25"]["category"] == "math"
    assert by_id["aime25"]["num_items"] == 30
    assert by_id["aime25"]["default_k"] == 8
    assert by_id["aime25"]["primary_metric"] == "avg_at_k"
    assert by_id["lcb_v6"]["requires_code_execution"] is True
    assert by_id["lcb_v6"]["primary_metric"] == "pass_at_k"
    assert by_id["deep_swe_1_1"]["runner"] == "harbor"
    assert by_id["deep_swe_1_1"]["requires_docker"] is True
    assert by_id["deep_swe_1_1"]["default_agent"] == "claude-code"
    assert by_id["deep_swe_1_1"]["primary_metric"] == "pass_rate"
    assert by_id["mmlu"]["runner"] == "lm_eval"

    eval_fields = set(sections["eval"]["fields"])
    assert {
        "openai_url",
        "anthropic_url",
        "served_model",
        "max_tokens",
        "reasoning_effort",
        "k",
        "concurrency",
        "agent",
        "claude_max_output_tokens",
        "use_eyvan_track",
        "eyvan_track_owner",
    } <= eval_fields


def test_render_eval_action_unconditionally_attributes_owner() -> None:
    doc = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "actions": [
            {
                "eval": {
                    "tasks": ["aime25"],
                    "use_eyvan_track": True,
                    "eyvan_track_owner": "spoofed_user",
                }
            }
        ],
    }
    rendered = ak.render_elarge_workflow(
        doc,
        runtime={"install_mode": "preinstalled"},
        tracking={"auto_link_eyvan_track": True, "run_tags": ["nightly"]},
        workflow_meta={"owner": "real_launcher", "launch_name": "eval-aime25"},
    )
    parsed_yaml = yaml.safe_load(rendered["yaml"])
    eval_action = parsed_yaml["actions"][0]["eval"]
    assert eval_action["use_eyvan_track"] is True
    assert eval_action["eyvan_track_owner"] == "real_launcher"
    assert eval_action["eyvan_track_name"] == "eval-aime25"
    assert "nightly" in eval_action["eyvan_track_tags"]


def test_every_curated_mode_preset_template_validates_cleanly() -> None:
    cat = ak.get_full_catalog()
    for mode_id, mode_spec in cat["modes"].items():
        res = ak.validate_elarge_document(mode_spec["template"])
        assert res["valid"] is True, f"Mode preset {mode_id!r} failed validation: {res['errors']}"
        assert res["errors"] == []


def test_get_trainer_schema_returns_untruncated_fields_and_validated_choices() -> None:
    grpo = ak.get_trainer_schema("grpo")
    assert grpo["id"] == "grpo"
    assert grpo["family"] == "online_rl"
    assert grpo["mro"][-1] == "TrainingArguments"
    fields_by_name = {f["name"]: f for f in grpo["fields"]}
    assert len(fields_by_name) == grpo["total_fields"] > 100
    is_mode = fields_by_name["esurge_importance_sampling_mode"]
    assert {"token_icepop", "token_kpop", "sequence_icepop", "sequence_kpop"} <= set(is_mode["choices"])
    assert "dynamic_sampling" in fields_by_name
    assert "generation_batch_size" in fields_by_name

    # Alias lookup works identically.
    assert ak.get_trainer_schema("nash_md")["id"] == "nash-md"
    with pytest.raises(ak.UnknownTrainerError):
        ak.get_trainer_schema("totally_fake_trainer")


def test_zero_sibling_imports_and_zero_os_environ_knobs() -> None:
    forbidden_pkgs = {"easydel", "spectrax", "ejkernel", "eformer", "eray", "surgecore", "jax"}
    files_to_audit = [
        GENERATOR,
        KNOWLEDGE_DIR / "__init__.py",
        KNOWLEDGE_DIR / "security.py",
        KNOWLEDGE_DIR / "runtime.py",
    ]
    for path in files_to_audit:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & forbidden_pkgs), f"{path} imported forbidden sibling(s): {imported & forbidden_pkgs}"
        # Never add os.environ / os.getenv knobs in Phase 1 modules.
        env_reads = [
            f"{node.value.id}.{node.attr}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
            and node.attr in {"environ", "getenv"}
        ]
        assert not env_reads, f"{path} must not read os.environ/os.getenv: {env_reads}"


@pytest.mark.skipif(not EASYDEL_SOURCE.is_dir(), reason="EasyDeL source checkout not present")
def test_generator_check_detects_schema_drift_and_passes_clean(tmp_path: Path) -> None:
    clean = subprocess.run(
        [sys.executable, "-I", str(GENERATOR), "--check", "--source", str(EASYDEL_SOURCE)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=REPO_ROOT,
    )
    assert clean.returncode == 0, clean.stdout + clean.stderr
    assert clean.stdout.startswith("ok:")

    # Mutated schema file triggers drift failure on --check.
    stale_schema = tmp_path / "stale_schema.json"
    stale_schema.write_text('{"stale": true}\n', encoding="utf-8")
    drifted = subprocess.run(
        [
            sys.executable,
            "-I",
            str(GENERATOR),
            "--check",
            "--source",
            str(EASYDEL_SOURCE),
            "--schema-output",
            str(stale_schema),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=REPO_ROOT,
    )
    assert drifted.returncode == 1
    assert "stale" in drifted.stderr


# --------------------------------------------------------------------------- 2. Security & secret scanner


@pytest.mark.parametrize(
    ("env", "expected_code"),
    [
        ({"HF_TOKEN": "plain-secret"}, "secret_env_name"),
        ({"WANDB_API_KEY": "some-key"}, "secret_env_name"),
        ({"PRIME_API_KEY": "prime-val"}, "secret_env_name"),
        ({"OPENAI_API_KEY": "key"}, "secret_env_name"),
        ({"ANTHROPIC_API_KEY": "key"}, "secret_env_name"),
        ({"AWS_SECRET_ACCESS_KEY": "key"}, "secret_env_name"),
        ({"GH_TOKEN": "tok"}, "secret_env_name"),
        ({"CUSTOM_VAR": "hf_abcdefghijklmnop"}, "secret_token_prefix"),
        ({"CUSTOM_VAR": "ghp_1234567890abcdef"}, "secret_token_prefix"),
        ({"CUSTOM_VAR": "gho_1234567890abcdef"}, "secret_token_prefix"),
        ({"CUSTOM_VAR": "sk-proj-secret12345"}, "secret_token_prefix"),
        ({"CUSTOM_VAR": "AIzaSyD-fake-key-123"}, "secret_token_prefix"),
        ({"CUSTOM_VAR": "wandb_v1_secret"}, "secret_token_prefix"),
        ({"CUSTOM_VAR": "eyv_live_token_1234"}, "secret_token_prefix"),
    ],
)
def test_secret_scanner_blocks_sensitive_env_names_and_token_prefixes(env: dict[str, str], expected_code: str) -> None:
    findings = ak_security.scan_environment_secrets(env)
    assert findings and findings[0]["code"] == expected_code


def test_secret_scanner_yaml_paths_allow_env_placeholders_and_nlp_special_tokens() -> None:
    # Plaintext literals at blocked paths are rejected.
    bad_cfg = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "mixture": {"save": {"output_path": "out", "hub_token": "hf_literal_token"}},
        "esurge": {"distributed": {"distributed_auth_token": "hardcoded-secret"}},
        "actions": [
            {
                "serve": {
                    "admin_key": "super-secret-admin",
                    "replicas": {"auth_token": "replica-secret"},
                }
            }
        ],
    }
    findings = ak_security.scan_elarge_config_secrets(bad_cfg)
    flagged_paths = {f["path"] for f in findings}
    assert {
        "mixture.save.hub_token",
        "esurge.distributed.distributed_auth_token",
        "actions[0].serve.admin_key",
        "actions[0].serve.replicas.auth_token",
    } <= flagged_paths

    # ${ENV_VAR} placeholders AND NLP special tokens like think_start_token are allowed!
    good_cfg = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "eval": {"think_start_token": "<think>", "think_end_token": "</think>"},
        "mixture": {"save": {"output_path": "out", "hub_token": "${HF_TOKEN}"}},
        "esurge": {"distributed": {"distributed_auth_token": "${ESURGE_AUTH_TOKEN}"}},
        "actions": [
            {
                "serve": {
                    "admin_key": "${SERVE_ADMIN_KEY}",
                    "replicas": {"auth_token": "${REPLICA_AUTH_TOKEN}"},
                }
            }
        ],
    }
    assert ak_security.scan_elarge_config_secrets(good_cfg) == []


def test_secret_scanner_blocks_embedded_repo_credentials() -> None:
    findings = ak_security.scan_extra_packages_secrets(
        [
            {"id": "p1", "kind": "git", "repo": "https://alice:ghp_secret@github.com/alice/repo.git"},
            {"id": "p2", "kind": "pypi", "package_spec": "pkg @ https://tok:x@pypi.example.com/pkg.whl"},
        ],
        runtime_repo="https://user:pass@github.com/erfanzar/EasyDeL.git",
    )
    assert len(findings) == 3
    assert all(f["code"] == "secret_repo_credentials" for f in findings)


@pytest.mark.parametrize("good", ["my_pkg", "my_opt.register", "a.b_1.c2"])
def test_validate_python_import_accepts_valid_dotted_paths(good: str) -> None:
    assert ak_security.validate_python_import(good) == good


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "my_pkg; rm -rf /",
        "os.system('id')",
        "123bad",
        "a..b",
        "import.bad",
        "pkg:func",
        "a/b",
    ],
)
def test_validate_python_import_rejects_malicious_inputs(bad: str) -> None:
    with pytest.raises(ValueError):
        ak_security.validate_python_import(bad)


def test_validate_hook_entrypoint_strict_format() -> None:
    assert ak_security.validate_hook_entrypoint("my_opt.muon:make_muon") == ("my_opt.muon", "make_muon")
    assert ak_security.validate_hook_entrypoint("pkg.mod:RewardFactory.build") == ("pkg.mod", "RewardFactory.build")
    for bad in (
        "no_colon",
        "a:b:c",
        "os:__builtins__",
        "pkg.mod:fn()",
        "pkg.mod:fn; import os",
        "pkg:lambda",
        ":attr",
        "mod:",
    ):
        with pytest.raises(ValueError, match=r"entrypoint|dunder|keyword|identifier"):
            ak_security.validate_hook_entrypoint(bad)


def test_ssrf_git_url_validation_and_ref_resolution() -> None:
    # Default allowlist accepts github.com with public IP.
    url = ak_security.validate_git_repository_url("alice/muon-opt", resolver=_public_resolver)
    assert url == "https://github.com/alice/muon-opt.git"

    # Rejects unlisted host, non-https, embedded creds, and custom ports.
    for bad in (
        "https://evil.example.com/alice/repo.git",
        "http://github.com/alice/repo.git",
        "file:///etc/passwd",
        "git@github.com:alice/repo.git",
        "https://user:pass@github.com/alice/repo.git",
        "https://github.com:8443/alice/repo.git",
    ):
        with pytest.raises(ValueError):
            ak_security.validate_git_repository_url(bad, resolver=_public_resolver)

    # Explicit parameter allowlist works without any os.environ knob.
    custom = ak_security.validate_git_repository_url(
        "https://git.corp.example/team/opt.git",
        allowed_hosts=("git.corp.example",),
        resolver=_public_resolver,
    )
    assert custom == "https://git.corp.example/team/opt.git"

    # Blocks private, loopback, link-local / cloud metadata, CGNAT, and IPv4-mapped IPv6!
    for blocked_ip in (
        "127.0.0.1",
        "169.254.169.254",
        "10.0.0.5",
        "172.16.0.1",
        "192.168.1.10",
        "100.64.0.1",
        "::1",
        "::ffff:127.0.0.1",
    ):
        with pytest.raises(ValueError, match=r"SSRF|non-public"):
            ak_security.validate_git_repository_url("alice/muon-opt", resolver=lambda _h, ip=blocked_ip: [ip])

    # resolve_git_ref pins branch to commit using SSRF checks.
    resolved_url, commit = ak_runtime.resolve_git_ref(
        "alice/muon-opt",
        "custom-opt",
        resolver=_public_resolver,
        fetcher=lambda _u: _FAKE_ADVERTISEMENT,
    )
    assert resolved_url == "https://github.com/alice/muon-opt.git"
    assert commit == FAKE_BRANCH_SHA


# --------------------------------------------------------------------------- 3. validate_elarge_document


def test_validate_elarge_document_trainer_constraints_and_rl_satisfaction() -> None:
    base_grpo: dict[str, Any] = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "sharding": {"axis_dims": [1, 1, -1, 1, 1, 1], "axis_names": ["pp", "dp", "fsdp", "ep", "tp", "sp"]},
        "trainer": {
            "trainer_type": "grpo",
            "total_batch_size": 16,
            "generation_batch_size": 24,  # NOT divisible by 16!
            "dynamic_sampling": True,
            "num_generations": 1,  # Must be >= 2!
            "esurge_importance_sampling_mode": "token_icepop",
            "betta": 0.04,  # Typo -> suggestion "beta"
        },
        "actions": ["validate", "train"],
    }
    res = ak.validate_elarge_document(base_grpo)
    assert res["valid"] is False
    codes = {e["code"] for e in res["errors"]}
    assert {"unknown_trainer_field", "trainer_constraint", "missing_reward_signal"} <= codes
    typo = next(e for e in res["errors"] if e["code"] == "unknown_trainer_field")
    assert typo["suggestion"] == "beta"
    constraint_msgs = " ".join(e["message"] for e in res["errors"] if e["code"] == "trainer_constraint")
    assert "generation_batch_size" in constraint_msgs and "dynamic_sampling" in constraint_msgs

    # Fix batch divisibility and dynamic_sampling, then verify ALL 4 RL reward satisfaction paths!
    valid_grpo = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "trainer": {
            "trainer_type": "grpo",
            "total_batch_size": 16,
            "generation_batch_size": 32,
            "dynamic_sampling": True,
            "num_generations": 4,
            "esurge_importance_sampling_mode": "sequence_kpop",
        },
        "actions": ["validate", "train"],
    }
    # (a) reward_model satisfies
    r_model = ak.validate_elarge_document({**valid_grpo, "reward_model": {"name_or_path": "org/rm"}})
    assert r_model["valid"] is True, r_model["errors"]

    # (b) trainer.environment satisfies
    r_env = ak.validate_elarge_document(
        {**valid_grpo, "trainer": {**valid_grpo["trainer"], "environment": "python_tir"}}
    )
    assert r_env["valid"] is True, r_env["errors"]

    # (c) trainer.prime_hub_envs satisfies
    r_prime = ak.validate_elarge_document(
        {**valid_grpo, "trainer": {**valid_grpo["trainer"], "prime_hub_envs": "primeintellect/math"}}
    )
    assert r_prime["valid"] is True, r_prime["errors"]

    # (d) enabled reward_func hook satisfies; disabled hook does NOT!
    hook_disabled = {
        "python_hooks": [{"id": "h1", "label": "R", "target": "reward_func", "entrypoint": "my_r:fn", "enabled": False}]
    }
    assert ak.validate_elarge_document(valid_grpo, runtime=hook_disabled)["valid"] is False

    hook_enabled = {
        "python_hooks": [{"id": "h1", "label": "R", "target": "reward_func", "entrypoint": "my_r:fn", "enabled": True}]
    }
    assert ak.validate_elarge_document(valid_grpo, runtime=hook_enabled)["valid"] is True

    # (e) enabled env_factory hook satisfies both GRPO and agentic-moshpit!
    env_hook = {
        "python_hooks": [
            {"id": "e1", "label": "E", "target": "env_factory", "entrypoint": "my_env:make_env", "enabled": True}
        ]
    }
    assert ak.validate_elarge_document(valid_grpo, runtime=env_hook)["valid"] is True
    moshpit = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "trainer": {"trainer_type": "agentic-moshpit"},
        "actions": ["validate", "train"],
    }
    assert ak.validate_elarge_document(moshpit)["valid"] is False
    assert ak.validate_elarge_document(moshpit, runtime=env_hook)["valid"] is True


def test_validate_elarge_document_serve_deprecation_parsers_sharding_and_sizing() -> None:
    bad_serve = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "sharding": {"axis_dims": [1, 1, 4, 1, 3, 1], "axis_names": ["pp", "dp", "fsdp", "ep", "tp", "sp"]},
        "esurge": {
            "runtime": {"max_model_len": 8192, "max_num_seqss": 32},  # typo warning
            "parsing": {"tool_parser": "hermess", "reasoning_parser": "qwen3"},
        },
        "actions": [
            {
                "serve": {
                    "host": "0.0.0.0",
                    "port": 11556,
                    "tool_parser_name": "hermes",  # deprecated error!
                    "replicas": {"count": 1},  # must be >= 2
                }
            }
        ],
    }
    res = ak.validate_elarge_document(bad_serve, hardware={"shape": "v5p-16", "pods": 1})
    assert res["valid"] is False
    codes = {e["code"] for e in res["errors"]}
    assert {"deprecated_field", "sharding_invalid", "unknown_parser", "invalid_value"} <= codes
    # Typo warning suggests max_num_seqs
    assert any(w.get("suggestion") == "max_num_seqs" for w in res["warnings"])
    # Sizing populated for Qwen3-8B on v5p-16 (8 chips, 95 GiB/chip)
    assert res["sizing"] is not None
    assert res["sizing"]["inferred_parameters"] == 8_000_000_000
    assert res["sizing"]["selected_hardware"]["chips"] == 8
    assert res["sizing"]["selected_hardware"]["hbm_per_chip_gib"] == 95.0

    # Clean serve config on v5p-128 x 2 pods (128 chips) with dp=2, tp=64 passes!
    good_serve = {
        "model": {"name_or_path": "Qwen/Qwen3-70B"},
        "sharding": {"axis_dims": [1, 2, 1, 1, 64, 1], "axis_names": ["pp", "dp", "fsdp", "ep", "tp", "sp"]},
        "esurge": {
            "runtime": {"max_model_len": 8192, "max_num_seqs": 64},
            "parsing": {"tool_parser": "hermes", "reasoning_parser": "qwen3"},
        },
        "actions": [{"serve": {"host": "0.0.0.0", "port": 11556, "replicas": {"count": 2}}}],
    }
    ok = ak.validate_elarge_document(good_serve, hardware={"shape": "v5p-128", "pods": 2})
    assert ok["valid"] is True, ok["errors"]
    assert ok["sizing"]["selected_hardware"]["chips"] == 128


def test_validate_elarge_document_custom_optimizer_and_yaml_syntax_errors() -> None:
    cfg = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "trainer": {"trainer_type": "sft", "optimizer": "my_muon"},
        "actions": ["validate", "train"],
    }
    # Without extensions, unknown optimizer fails.
    no_ext = ak.validate_elarge_document(cfg)
    assert no_ext["valid"] is False
    assert any(e["code"] == "invalid_choice" and e["path"] == "trainer.optimizer" for e in no_ext["errors"])

    # With python_imports or register_optimizer hook, custom optimizer is allowed with soft warning.
    with_ext = ak.validate_elarge_document(cfg, runtime={"python_imports": ["my_muon_pkg.register"]})
    assert with_ext["valid"] is True, with_ext["errors"]
    assert any(w["code"] == "custom_optimizer" for w in with_ext["warnings"])

    # Malformed YAML reports line/column.
    broken = ak.validate_elarge_document("model:\n  name_or_path: [unclosed\n")
    assert broken["valid"] is False
    assert broken["errors"][0]["code"] == "yaml_syntax_error"
    assert "line" in broken["errors"][0]


# --------------------------------------------------------------------------- 4. Renderer, base64 safety, launcher exec


def test_render_elarge_workflow_plain_and_heredoc_injection_proof(tmp_path: Path) -> None:
    # Adversarial YAML content attempting heredoc EOF spoofing and shell command substitution!
    adversarial_cfg = {
        "model": {"name_or_path": "org/model"},
        "trainer": {
            "trainer_type": "sft",
            "save_directory": "dir\nEOF\nrm -rf /\n$(whoami) `id` 'single' \"double\"",
        },
        "actions": ["validate", "train"],
    }
    rendered = ak.render_elarge_workflow(
        adversarial_cfg,
        runtime={
            "install_mode": "easydel_setup",
            "repo": "erfanzar/EasyDeL",
            "ref": "main",
            "resolved_commit": FAKE_MAIN_SHA,
            "accelerator": "tpu",
            "torch_cpu": True,
        },
        tracking={"auto_link_eyvan_track": True, "experiment_id": "exp_1", "run_tags": ["nightly"]},
        workflow_meta={"workflow_id": "wf_abc123", "version": 3, "owner": "alice", "name": "sft-run"},
    )
    assert rendered["launcher_python"] is None
    assert isinstance(rendered["setup"], WorkloadSetup)
    assert rendered["setup"].args == (
        "--repo",
        "https://github.com/erfanzar/EasyDeL.git",
        "--ref",
        FAKE_MAIN_SHA,
        "--accelerator",
        "tpu",
        "--torch-cpu",
    )
    assert rendered["tracking_env"]["EYVAN_WORKFLOW_ID"] == "wf_abc123"
    assert "python -m easydel.scripts.elarge --config easydel-workflow.yaml" in rendered["command"]
    assert "base64 -d <<'EOF' > easydel-workflow.yaml" in rendered["command"]

    # Tracking fields were injected into YAML without overwriting save_directory.
    parsed_yaml = yaml.safe_load(rendered["yaml"])
    assert parsed_yaml["trainer"]["use_eyvan_track"] is True
    assert parsed_yaml["trainer"]["eyvan_track_experiment"] == "exp_1"
    assert "workflow:wf_abc123" in parsed_yaml["trainer"]["eyvan_track_tags"]
    assert "workflow_v:3" in parsed_yaml["trainer"]["eyvan_track_tags"]

    # Verify syntax with bash -n and actually run the base64 write step to prove byte-exact roundtrip!
    if shutil.which("bash") and shutil.which("base64"):
        assert subprocess.run(["bash", "-n"], input=rendered["command"], text=True, check=False).returncode == 0
        # Drop the final python execution line so bash writes the YAML into tmp_path only.
        write_only = "\n".join(rendered["command"].splitlines()[:-1]) + "\n"
        completed = subprocess.run(["bash", "-c", write_only], cwd=tmp_path, capture_output=True, text=True, check=False)
        assert completed.returncode == 0, completed.stderr
        written = (tmp_path / "easydel-workflow.yaml").read_text(encoding="utf-8")
        assert written == rendered["yaml"]
        assert yaml.safe_load(written)["trainer"]["save_directory"] == adversarial_cfg["trainer"]["save_directory"]


def test_render_elarge_workflow_executes_launcher_with_all_hook_targets(tmp_path: Path) -> None:
    cfg = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "mixture": {"informs": [{"type": "json", "data_files": "data.jsonl"}]},
        "trainer": {"trainer_type": "grpo", "optimizer": "adamw"},
        "actions": ["validate", "train", {"custom_step": {"id": "export_step"}}],
    }
    runtime = {
        "install_mode": "preinstalled",
        "python_imports": ["user_ext.register_me"],
        "python_hooks": [
            {
                "id": "init_h",
                "label": "PreInit",
                "target": "pre_init",
                "entrypoint": "user_ext.hooks:on_pre_init",
                "invoke_mode": "call",
                "inputs": {"seed": 42},
            },
            {
                "id": "opt_h",
                "label": "Muon",
                "target": "register_optimizer",
                "entrypoint": "user_ext.hooks:register_muon",
                "invoke_mode": "call",
                "inputs": {"name": "my_muon"},
            },
            {
                "id": "rew_h",
                "label": "MathReward",
                "target": "reward_func",
                "entrypoint": "user_ext.hooks:math_reward",
                "invoke_mode": "pass_ref",
                "inputs": {"strict": True},
            },
            {
                "id": "env_h",
                "label": "EnvFactory",
                "target": "env_factory",
                "entrypoint": "user_ext.hooks:make_env_factory",
                "invoke_mode": "factory",
                "inputs": {"max_steps": 5},
            },
            {
                "id": "data_h",
                "label": "Fmt",
                "target": "data_transform",
                "entrypoint": "user_ext.hooks:format_row",
                "invoke_mode": "pass_ref",
                "inputs": {"prefix": "Q: "},
            },
            {
                "id": "pre_act",
                "label": "PreAct",
                "target": "pre_action",
                "entrypoint": "user_ext.hooks:on_pre_action",
                "invoke_mode": "call",
                "inputs": {"tag": "before"},
            },
            {
                "id": "export_step",
                "label": "ExportStep",
                "target": "custom_step",
                "entrypoint": "user_ext.hooks:on_custom_step",
                "invoke_mode": "call",
                "inputs": {"dest": "gs://bucket/out"},
            },
            {
                "id": "post_act",
                "label": "PostAct",
                "target": "post_action",
                "entrypoint": "user_ext.hooks:on_post_action",
                "invoke_mode": "call",
                "inputs": {"notify": True},
            },
        ],
    }

    rendered = ak.render_elarge_workflow(cfg, runtime=runtime)
    launcher_src = rendered["launcher_python"]
    assert launcher_src is not None
    # Verify AST contains ZERO eval/exec calls!
    tree = ast.parse(launcher_src)
    called_names = {
        node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not (called_names & {"eval", "exec", "__import__"})

    # Execute the generated launcher against lightweight stub modules in tmp_path.
    trace_file = tmp_path / "trace.json"
    (tmp_path / "easydel-workflow.yaml").write_text(rendered["yaml"], encoding="utf-8")
    (tmp_path / "run_easydel_workflow.py").write_text(launcher_src, encoding="utf-8")

    # Stub user_ext package
    user_pkg = tmp_path / "user_ext"
    user_pkg.mkdir()
    (user_pkg / "__init__.py").write_text("", encoding="utf-8")
    (user_pkg / "register_me.py").write_text(
        "import json, pathlib\n"
        f"TRACE = pathlib.Path({str(trace_file)!r})\n"
        "def record(event):\n"
        "    data = json.loads(TRACE.read_text()) if TRACE.exists() else []\n"
        "    data.append(event)\n"
        "    TRACE.write_text(json.dumps(data))\n"
        "record(['import', 'user_ext.register_me'])\n",
        encoding="utf-8",
    )
    (user_pkg / "hooks.py").write_text(
        "from user_ext.register_me import record\n"
        "def on_pre_init(seed):\n"
        "    record(['pre_init', seed])\n"
        "def register_muon(name):\n"
        "    record(['register_optimizer', name])\n"
        "    return name\n"
        "def math_reward(completion, strict=False):\n"
        "    return 1.0 if strict and completion == '42' else 0.0\n"
        "def make_env_factory(max_steps):\n"
        "    def _factory():\n"
        "        return {'max_steps': max_steps}\n"
        "    return _factory\n"
        "def format_row(row, prefix=''):\n"
        "    return {'text': prefix + row['text']}\n"
        "def on_pre_action(elm, tag):\n"
        "    record(['pre_action', tag, elm.config['trainer']['optimizer']])\n"
        "def on_custom_step(elm, results, dest):\n"
        "    record(['custom_step', dest, len(results)])\n"
        "    return {'exported': dest}\n"
        "def on_post_action(elm, results, notify):\n"
        "    record(['post_action', notify, [name for name, _ in results]])\n",
        encoding="utf-8",
    )

    # Stub easydel package (pure test harness inside tmp_path, zero real EasyDeL import)
    ed_pkg = tmp_path / "easydel"
    (ed_pkg / "infra").mkdir(parents=True)
    (ed_pkg / "scripts").mkdir(parents=True)
    (ed_pkg / "__init__.py").write_text("", encoding="utf-8")
    (ed_pkg / "infra" / "__init__.py").write_text(
        "import yaml\n"
        "from user_ext.register_me import record\n"
        "class eLargeModel:\n"
        "    def __init__(self, config):\n"
        "        self.config = config\n"
        "    @classmethod\n"
        "    def from_yaml(cls, path):\n"
        "        doc = yaml.safe_load(open(path, encoding='utf-8'))\n"
        "        return cls(doc)\n"
        "    def train(self, **kwargs):\n"
        "        rew_val = kwargs['reward_funcs']('42')\n"
        "        env_val = kwargs['env_factory']()\n"
        "        fmt_cb = self.config['mixture']['informs'][0]['format_callback']\n"
        "        fmt_val = fmt_cb({'text': 'hi'})\n"
        "        record(['train', self.config['trainer']['optimizer'], rew_val, env_val, fmt_val])\n"
        "        return {'loss': 0.1}\n",
        encoding="utf-8",
    )
    (ed_pkg / "scripts" / "__init__.py").write_text("", encoding="utf-8")
    (ed_pkg / "scripts" / "elarge.py").write_text(
        "from user_ext.register_me import record\n"
        "def _extract_config_and_actions(doc):\n"
        "    return doc, doc['actions']\n"
        "def _parse_action(item):\n"
        "    if isinstance(item, str):\n"
        "        return item, None\n"
        "    k, v = next(iter(item.items()))\n"
        "    return k, v\n"
        "def _run_action(elm, name, value):\n"
        "    record(['action', name])\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    completed = subprocess.run(
        [sys.executable, str(tmp_path / "run_easydel_workflow.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    assert trace == [
        ["import", "user_ext.register_me"],
        ["pre_init", 42],
        ["register_optimizer", "my_muon"],
        ["pre_action", "before", "my_muon"],
        ["action", "validate"],
        ["train", "my_muon", 1.0, {"max_steps": 5}, {"text": "Q: hi"}],
        ["custom_step", "gs://bucket/out", 2],
        ["post_action", True, ["validate", "train", "custom_step:export_step"]],
    ]


def test_render_extra_packages_shell_syntax_and_flags() -> None:
    cfg = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "trainer": {"trainer_type": "sft"},
        "actions": ["validate", "train"],
    }
    rendered = ak.render_elarge_workflow(
        cfg,
        runtime={
            "install_mode": "easydel_setup",
            "repo": "erfanzar/EasyDeL",
            "ref": "main",
            "resolved_commit": FAKE_MAIN_SHA,
            "extra_packages": [
                {
                    "id": "pkg_muon",
                    "kind": "git",
                    "label": "my-muon-opt",
                    "repo": "alice/muon-opt",
                    "ref": "custom-opt",
                    "subdirectory": "packages/muon",
                    "extras": ["tpu"],
                    "no_deps": True,
                    "editable": True,
                    "auth_secret_mount": "GH_TOKEN",
                },
                {
                    "id": "pkg_optax",
                    "kind": "pypi",
                    "package_spec": "optax>=0.2.4",
                    "no_deps": False,
                },
            ],
        },
        secret_mounts={"GH_TOKEN": "secret://project/gh_token"},
        resolve_refs=True,
        resolve_dns=True,
        resolver=_public_resolver,
        fetcher=lambda _u: _FAKE_ADVERTISEMENT,
    )
    assert rendered["setup_summary"]["extra_packages"][0]["resolved_commit"] == FAKE_BRANCH_SHA
    cmd = rendered["command"]
    assert "_eyvan_install_git_pkg" in cmd
    assert "https://github.com/alice/muon-opt.git" in cmd
    assert FAKE_BRANCH_SHA in cmd
    assert "packages/muon" in cmd
    assert "GH_TOKEN" in cmd
    assert "optax>=0.2.4" in cmd
    if shutil.which("bash"):
        assert subprocess.run(["bash", "-n"], input=cmd, text=True, check=False).returncode == 0


def test_secret_scanner_covers_hooks_schema_defaults_custom_script_and_extra_deps() -> None:
    # 1. python_hooks[*].inputs: catches secret keys, token prefixes, and URL creds; allows ${ENV} & NLP tokens.
    hook_inputs_findings = ak_security.scan_workflow_secrets(
        runtime={
            "python_hooks": [
                {
                    "id": "h1",
                    "target": "reward_func",
                    "entrypoint": "pkg.mod:fn",
                    "inputs": {
                        "api_key": "raw-plaintext-key",
                        "nested": {"bearer_token": "another-raw-secret"},
                        "prompt_hint": "hf_abcdefghijklmnop",
                        "headers": ["Authorization: Bearer sk-proj-secret1234"],
                        "endpoint": "https://alice:pw123@api.example.com/v1",
                        "safe_placeholder": "${MY_SECRET}",
                        "auth_token": "${AUTH_TOKEN}",
                        "pad_token": "<pad>",
                        "think_start_token": "<think>",
                    },
                }
            ]
        }
    )
    flagged_paths = {f["path"] for f in hook_inputs_findings}
    assert flagged_paths == {
        "runtime.python_hooks[0].inputs.api_key",
        "runtime.python_hooks[0].inputs.nested.bearer_token",
        "runtime.python_hooks[0].inputs.prompt_hint",
        "runtime.python_hooks[0].inputs.headers[0]",
        "runtime.python_hooks[0].inputs.endpoint",
    }

    # 2. python_hooks[*].input_schema[*].default: catches sensitive defaults, prefixes, URL creds & nested JSON.
    schema_findings = ak_security.scan_workflow_secrets(
        runtime={
            "python_hooks": [
                {
                    "id": "h2",
                    "target": "reward_func",
                    "entrypoint": "pkg.mod:fn",
                    "input_schema": [
                        {"name": "api_key", "value_type": "str", "default": "literal-default"},
                        {"name": "api_key_placeholder", "value_type": "str", "default": "${API_KEY}"},
                        {"name": "eos_token", "value_type": "str", "default": "</s>"},
                        {"name": "note", "value_type": "str", "default": "ghp_1234567890abcdef"},
                        {"name": "url", "value_type": "str", "default": "https://user:pass@example.com/data"},
                        {"name": "cfg", "value_type": "json", "default": {"secret_key": "nested-secret"}},
                        {"name": "empty_key", "value_type": "str", "default": None},
                    ],
                }
            ]
        }
    )
    schema_paths = {f["path"] for f in schema_findings}
    assert schema_paths == {
        "runtime.python_hooks[0].input_schema[0].default",
        "runtime.python_hooks[0].input_schema[3].default",
        "runtime.python_hooks[0].input_schema[4].default",
        "runtime.python_hooks[0].input_schema[5].default.secret_key",
    }

    # 3. custom_setup_script: catches embedded URL creds, known token prefixes & PEM keys; allows benign scripts.
    bad_script_creds = ak_security.scan_workflow_secrets(
        runtime={"custom_setup_script": "#!/usr/bin/env bash\ngit clone https://alice:pass@github.com/o/r.git\n"}
    )
    assert any(
        f["code"] == "secret_repo_credentials" and f["path"] == "runtime.custom_setup_script" for f in bad_script_creds
    )

    bad_script_tok = ak_security.scan_workflow_secrets(
        runtime={"custom_setup_script": '#!/usr/bin/env bash\nexport TOKEN="hf_secret123456"\n'}
    )
    assert any(f["code"] == "secret_token_prefix" and f["path"] == "runtime.custom_setup_script" for f in bad_script_tok)

    for label in ("PRIVATE KEY", "RSA PRIVATE KEY", "OPENSSH PRIVATE KEY"):
        script = f"#!/usr/bin/env bash\ncat <<'K'\n-----BEGIN {label}-----\nabc\nK\n"
        findings = ak_security.scan_workflow_secrets(runtime={"custom_setup_script": script})
        assert any(f["code"] == "secret_token_prefix" and f["path"] == "runtime.custom_setup_script" for f in findings)

    benign_script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# disk-usage check --mask-token use_hf_transfer\n"
        'echo "${HF_TOKEN:-}" >/dev/null\n'
        'uv pip install --python "$EYVAN_PYTHON" datasets>=3.0\n'
    )
    assert ak_security.scan_workflow_secrets(runtime={"custom_setup_script": benign_script}) == []

    # 4. extra_dependencies: catches URL creds & token prefixes; allows normal PyPI specs & torch CPU URLs.
    bad_deps = ak_security.scan_workflow_secrets(
        runtime={
            "extra_dependencies": [
                "datasets>=3.0",
                "pkg @ https://user:pass@pypi.example.com/pkg-1.0.whl",
                "hf_literal_token_value",
                "other @ https://pypi.example.com/o.whl#token=sk-proj-secret123",
            ]
        }
    )
    assert [(f["path"], f["code"]) for f in bad_deps] == [
        ("runtime.extra_dependencies[1]", "secret_repo_credentials"),
        ("runtime.extra_dependencies[2]", "secret_token_prefix"),
        ("runtime.extra_dependencies[3]", "secret_token_prefix"),
    ]
    assert ak_security.scan_workflow_secrets(runtime={"extra_dependencies": ak.torch_cpu_requirements()}) == []

    # validate_elarge_document rejects all of these at validation time.
    base_doc = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "trainer": {"trainer_type": "sft"},
        "actions": ["validate", "train"],
    }
    res = ak.validate_elarge_document(
        base_doc,
        runtime={
            "install_mode": "custom_setup",
            "custom_setup_script": "export K=sk-proj-secret1234",
            "extra_dependencies": ["pkg @ https://u:p@example.com/p.whl"],
            "python_hooks": [
                {
                    "id": "h1",
                    "target": "pre_init",
                    "entrypoint": "pkg.mod:fn",
                    "inputs": {"api_key": "raw"},
                    "input_schema": [{"name": "secret_key", "value_type": "str", "default": "raw-default"}],
                }
            ],
        },
    )
    assert res["valid"] is False
    err_paths = {e["path"] for e in res["errors"]}
    assert {
        "runtime.custom_setup_script",
        "runtime.extra_dependencies[0]",
        "runtime.python_hooks[0].inputs.api_key",
        "runtime.python_hooks[0].input_schema[0].default",
    } <= err_paths


def test_validate_elarge_document_enforces_hardware_checkpointable_invariant() -> None:
    doc = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "trainer": {"trainer_type": "sft"},
        "actions": ["validate", "train"],
    }
    missing_both = ak.validate_elarge_document(doc, hardware={"checkpointable": True})
    assert missing_both["valid"] is False
    assert {e["path"] for e in missing_both["errors"]} >= {
        "hardware.checkpoint_hook",
        "hardware.checkpoint_output_uri",
    }

    missing_hook = ak.validate_elarge_document(
        doc,
        hardware={"checkpointable": True, "checkpoint_output_uri": "gs://bucket/ckpt"},
    )
    assert missing_hook["valid"] is False
    assert any(e["path"] == "hardware.checkpoint_hook" for e in missing_hook["errors"])

    disabled_with_fields = ak.validate_elarge_document(
        doc,
        hardware={"checkpointable": False, "checkpoint_hook": "save.sh"},
    )
    assert disabled_with_fields["valid"] is False
    assert any(e["path"] == "hardware.checkpoint_hook" for e in disabled_with_fields["errors"])

    valid_ckpt = ak.validate_elarge_document(
        doc,
        hardware={
            "checkpointable": True,
            "checkpoint_hook": "save.sh",
            "checkpoint_output_uri": "gs://bucket/ckpt",
        },
    )
    assert valid_ckpt["valid"] is True, valid_ckpt["errors"]


def test_inject_tracking_unconditionally_overrides_eyvan_track_owner() -> None:
    spoofed_cfg = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "trainer": {
            "trainer_type": "sft",
            "use_eyvan_track": True,
            "eyvan_track_owner": "spoofed-author",
        },
        "actions": ["validate", "train"],
    }
    rendered = ak.render_elarge_workflow(
        spoofed_cfg,
        runtime={"install_mode": "preinstalled"},
        tracking={"auto_link_eyvan_track": True},
        workflow_meta={"workflow_id": "wf_1", "version": 1, "owner": "bob"},
    )
    parsed = yaml.safe_load(rendered["yaml"])
    assert parsed["trainer"]["eyvan_track_owner"] == "bob"

    # Even with auto_link_eyvan_track=False, explicit eyvan_track_owner cannot be spoofed.
    rendered_disabled = ak.render_elarge_workflow(
        spoofed_cfg,
        runtime={"install_mode": "preinstalled"},
        tracking={"auto_link_eyvan_track": False},
        workflow_meta={"workflow_id": "wf_1", "version": 1, "owner": "bob"},
    )
    parsed_disabled = yaml.safe_load(rendered_disabled["yaml"])
    assert parsed_disabled["trainer"]["eyvan_track_owner"] == "bob"


def test_extra_elarge_args_validation_and_strict_launcher_argparse(tmp_path: Path) -> None:
    doc = {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "trainer": {"trainer_type": "sft"},
        "actions": ["validate", "train"],
    }

    # --dry-run is accepted; arbitrary flags are rejected by validator and renderer.
    ok_val = ak.validate_elarge_document(
        doc,
        runtime={"install_mode": "preinstalled", "extra_elarge_args": ["--dry-run"]},
    )
    assert ok_val["valid"] is True, ok_val["errors"]

    bad_val = ak.validate_elarge_document(
        doc,
        runtime={"install_mode": "preinstalled", "extra_elarge_args": ["--bogus-flag"]},
    )
    assert bad_val["valid"] is False
    assert any(e["path"] == "runtime.extra_elarge_args[0]" for e in bad_val["errors"])

    with pytest.raises(ValueError, match=r"Unsupported runtime\.extra_elarge_args"):
        ak.render_elarge_workflow(
            doc,
            runtime={"install_mode": "preinstalled", "extra_elarge_args": ["--bogus-flag"]},
        )

    # Generated run_easydel_workflow.py accepts --dry-run and fails loudly on unexpected CLI arguments.
    rendered = ak.render_elarge_workflow(
        doc,
        runtime={
            "install_mode": "preinstalled",
            "python_imports": ["json"],
            "extra_elarge_args": ["--dry-run"],
        },
    )
    assert rendered["launcher_python"] is not None
    launcher = tmp_path / "run_easydel_workflow.py"
    launcher.write_text(rendered["launcher_python"], encoding="utf-8")

    dry = subprocess.run(
        [sys.executable, str(launcher), "--dry-run"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert json.loads(dry.stdout)["python_imports"] == ["json"]

    unknown = subprocess.run(
        [sys.executable, str(launcher), "--unexpected-flag"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unknown.returncode == 2
    assert "unrecognized arguments: --unexpected-flag" in unknown.stderr
