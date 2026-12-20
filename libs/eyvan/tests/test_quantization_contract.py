# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline eLarge YAML precision contract; never import the accelerator runtime."""

import pytest
import yaml

from eyvan.assistant_knowledge import validate_elarge_document

pytestmark = pytest.mark.fast


@pytest.mark.parametrize(
    "quant",
    [
        {},
        {"apply_quantization": False},
        {"apply_quantization": True},  # inherit the checkpoint's selection, not implicit NF4
        {"method": "a8bit", "linear_group_size": 32},
        {"apply_quantization": True, "model": {"dtype": "nf4", "bits": 4, "group_size": 64}},
        {"apply_quantization": True, "model": {"dtype": "w4a8"}},
        {"apply_quantization": True, "model": {"dtype": "mxfp8", "group_size": 32}},
        {"kv_cache": {"dtype": "int8", "simulate": True}},
        {"training": "w4a16", "training_tile_size": 64, "training_module_path": ".*mlp.*"},
        {"training": "intmp", "training_config_path": "rules.json"},
        {"training": "int8"},
    ],
)
def test_precision_roundtrip(quant):
    doc = {"model": {"name_or_path": "org/model"}, "quantization": quant, "actions": ["validate", "train"]}
    result = validate_elarge_document(yaml.safe_dump(doc))
    assert result["valid"], result["errors"]
    assert not any(w["code"] == "unknown_key" for w in result["warnings"])
    assert result["normalized_config"] == yaml.safe_load(result["canonical_yaml"]) == doc


@pytest.mark.parametrize(
    ("quant", "path"),
    [
        ("int8", ""),
        ({"quant_type": "nf4"}, ".quant_type"),
        ({"model": {"quant_type": "nf4"}}, ".model.quant_type"),
        ({"kv_cache": {"quant_type": "turboquant"}}, ".kv_cache.quant_type"),
        ({"model": "int8"}, ".model"),
        ({"kv_cache": []}, ".kv_cache"),
        ({"model": {"dtype": "nf4"}}, ".apply_quantization"),
        ({"model": {"dtype": "nf4"}, "apply_quantization": False}, ".apply_quantization"),
        ({"apply_quantization": "false"}, ".apply_quantization"),
        ({"method": "fp8"}, ".method"),
        ({"method": "nf4", "model": {"dtype": "int8"}}, ".method"),
        ({"group_size": 32}, ".group_size"),
        ({"kv_cache": {"dtype": "int8"}}, ".kv_cache.simulate"),
        ({"kv_cache": {"dtype": "fp8", "simulate": True}}, ".kv_cache.dtype"),
        ({"kv_cache": {"dtype": "turboquant"}}, ".kv_cache.dtype"),
        ({"kv_cache": {"dtype": "w4a8", "simulate": True}}, ".kv_cache.dtype"),
        ({"kv_cache": {"dtype": "int8", "simulate": True, "runtime_dtype": "nf4"}}, ".kv_cache.runtime_dtype"),
        ({"training": {"enabled": True}}, ".training"),
        ({"training": "made_up"}, ".training"),
        ({"training": "intmp"}, ".training_config_path"),
        ({"training": "int8", "training_config_path": "ignored.json"}, ".training_config_path"),
        ({"training_tile_size": 0}, ".training_tile_size"),
        ({"training": "int8", "training_tile_size": True}, ".training_tile_size"),
    ],
)
def test_bad_precision_blocks_launch_without_rewriting_manual_yaml(quant, path):
    doc = {"config": {"model": {"name_or_path": "org/model"}, "quantization": quant}, "actions": ["train"]}
    result = validate_elarge_document(yaml.safe_dump(doc))
    assert not result["valid"]
    assert "config.quantization" + path in {issue["path"] for issue in result["errors"]}
    assert result["normalized_config"] == yaml.safe_load(result["canonical_yaml"]) == doc


@pytest.mark.parametrize(
    ("model", "field"),
    [
        ({}, "dtype"),
        ({"dtype": ["int8"]}, "dtype"),
        ({"dtype": "binary"}, "dtype"),
        ({"dtype": "nf4", "bitz": 8}, "bitz"),
        ({"dtype": "nf4", "bits": 8}, "bits"),
        ({"dtype": "int8", "jax_native": True}, "jax_native"),
        ({"dtype": "affine", "group_size": 3}, "group_size"),
        ({"dtype": "nvfp4", "group_size": 32}, "group_size"),
        ({"dtype": "w4a8", "activation_bits": 16}, "activation_bits"),
        ({"dtype": "w8a8", "runtime_dtype": "nf4"}, "runtime_dtype"),
        ({"dtype": "nf4", "activation_bits": 4}, "activation_bits"),
        ({"dtype": "channelwise", "activation_policy": "explicit"}, "activation_bits"),
    ],
)
def test_weight_precision_restrictions(model, field):
    result = validate_elarge_document(
        {"model": {"name_or_path": "org/model"}, "quantization": {"model": model, "apply_quantization": True}}
    )
    assert not result["valid"]
    assert f"quantization.model.{field}" in {issue["path"] for issue in result["errors"]}


@pytest.mark.parametrize(
    ("config", "path"),
    [
        ({"quant_type": "nf4"}, "quant_type"),
        ({"loader": {"param_dtype": "bf61"}}, "loader.param_dtype"),
        ({"loader": {"precision": "higest"}}, "loader.precision"),
        ({"loader": {"quantization": "int8"}}, "loader.quantization"),
        ({"quantization": {"kv_cache": {"dtype": "int8", "simulate": True}}}, "quantization.kv_cache"),
        (
            {"base_config": {"values": {"kv_cache_quantization_config": {"quant_type": "int8"}}}},
            "base_config.values.kv_cache_quantization_config.quant_type",
        ),
    ],
)
def test_ignored_or_unsupported_precision_cannot_be_launched(config, path):
    result = validate_elarge_document({"model": {"name_or_path": "org/model"}, **config, "actions": ["serve"]})
    assert not result["valid"]
    assert path in {issue["path"] for issue in result["errors"]}
