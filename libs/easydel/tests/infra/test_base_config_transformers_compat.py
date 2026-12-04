# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json

import jax.numpy as jnp
import pytest
from easydel.infra.base_config import EasyDeLBaseConfig

# Pure config serialization and dtype-coercion tests: no array computation.
pytestmark = pytest.mark.cpu_ok


def test_save_pretrained_works_with_transformers5_generation_api(tmp_path):
    config = EasyDeLBaseConfig()
    config.save_pretrained(tmp_path)
    assert (tmp_path / "config.json").is_file()


def test_save_pretrained_warns_on_generation_parameters(tmp_path):
    config = EasyDeLBaseConfig()
    config.temperature = 0.7

    with pytest.warns(UserWarning, match="Non-default generation parameters"):
        config.save_pretrained(tmp_path)


def test_save_pretrained_serializes_nested_dtype_like_fields(tmp_path):
    config = EasyDeLBaseConfig()
    config.custom_dtype = jnp.dtype(jnp.bfloat16)
    config.nested_dtype_values = {
        "kvdtype": jnp.dtype(jnp.float16),
        "values": [jnp.bfloat16],
    }

    config.save_pretrained(tmp_path)

    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["custom_dtype"] == "bfloat16"
    assert saved["nested_dtype_values"]["kvdtype"] == "float16"
    assert saved["nested_dtype_values"]["values"] == ["bfloat16"]


def test_to_json_string_normalizes_dtype_like_values_from_diff(monkeypatch):
    config = EasyDeLBaseConfig()

    monkeypatch.setattr(
        EasyDeLBaseConfig,
        "to_diff_dict",
        lambda self: {"leftover_dtype": jnp.dtype(jnp.bfloat16)},
    )

    saved = json.loads(config.to_json_string(use_diff=True))
    assert saved["leftover_dtype"] == "bfloat16"


def test_from_pretrained_rehydrates_dtype_strings(tmp_path):
    config = EasyDeLBaseConfig(
        attn_dtype="bfloat16",
        kvdtype="float16",
        attn_softmax_dtype="float32",
        mla_attn_dtype="fp32",
        mla_attn_softmax_dtype="bf16",
    )
    config.save_pretrained(tmp_path)

    reloaded = EasyDeLBaseConfig.from_pretrained(tmp_path)
    assert reloaded.attn_dtype == jnp.dtype(jnp.bfloat16)
    assert reloaded.kvdtype == jnp.dtype(jnp.float16)
    assert reloaded.attn_softmax_dtype == jnp.dtype(jnp.float32)
    assert reloaded.mla_attn_dtype == jnp.dtype(jnp.float32)
    assert reloaded.mla_attn_softmax_dtype == jnp.dtype(jnp.bfloat16)


def test_from_pretrained_unpins_mla_dtypes_saved_as_copies_of_the_dense_dtypes(tmp_path):
    """A saved ``mla_attn_dtype == attn_dtype`` reloads as ``None``, so MLA attention falls back to ``attn_dtype``."""
    config = EasyDeLBaseConfig(
        attn_dtype="float32",
        attn_softmax_dtype="float32",
        mla_attn_dtype="float32",
        mla_attn_softmax_dtype="float32",
    )
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["mla_attn_dtype"] == saved["attn_dtype"] == "float32"

    reloaded = EasyDeLBaseConfig.from_pretrained(tmp_path)
    assert reloaded.attn_dtype == jnp.dtype(jnp.float32)
    assert reloaded.mla_attn_dtype is None
    assert reloaded.mla_attn_softmax_dtype is None


def test_from_dict_unpins_mla_dtype_copies_inside_nested_text_config():
    from easydel.modules.glm5_next.glm5_next_configuration import Glm5NextConfig

    text = {
        "attn_dtype": "bfloat16",
        "attn_softmax_dtype": "float32",
        "mla_attn_dtype": "bfloat16",
        "mla_attn_softmax_dtype": "bfloat16",
    }
    config = Glm5NextConfig.from_dict({"model_type": "glm5_next", "text_config": text})
    assert config.text_config.mla_attn_dtype is None
    # Differs from the saved attn_softmax_dtype, so it is an explicit override and stays.
    assert config.text_config.mla_attn_softmax_dtype == jnp.dtype(jnp.bfloat16)


def test_from_json_file_applies_the_from_dict_load_rules(tmp_path):
    config = EasyDeLBaseConfig(
        attn_dtype="bfloat16",
        attn_softmax_dtype="float32",
        mla_attn_dtype="bfloat16",
        mla_attn_softmax_dtype="bfloat16",
    )
    path = tmp_path / "config.json"
    config.to_json_file(path)

    reloaded = EasyDeLBaseConfig.from_json_file(path)
    assert reloaded.mla_attn_dtype is None
    assert reloaded.mla_attn_softmax_dtype == jnp.dtype(jnp.bfloat16)


def test_from_dict_reads_saved_old_defaults_of_the_automatic_settings_as_none():
    """Configs saved before these settings defaulted to ``None`` store the old defaults; those load as ``None``."""
    from easydel.modules.glm5_next.glm5_next_configuration import Glm5NextConfig

    old = {
        "moe_row_gather_kernel": False,
        "kda_chunk_impl": "scan",
        "index_scoring_kernel": "xla",
        "dsa_pool_kernel": "bitmap",
        "moe_defer_tp_reduce": False,
    }
    reloaded = EasyDeLBaseConfig.from_dict(dict(old))
    assert {key: getattr(reloaded, key) for key in old} == dict.fromkeys(old)
    nested = Glm5NextConfig.from_dict(
        {"model_type": "glm5_next", "text_config": {**old, "hc_use_fused_coefficients": False}}
    )
    assert nested.text_config.hc_use_fused_coefficients is None
    assert {key: getattr(nested.text_config, key) for key in old} == dict.fromkeys(old)
    chosen = {
        "moe_row_gather_kernel": True,
        "kda_chunk_impl": "kda_chunk",
        "index_scoring_kernel": "pallas",
        "dsa_pool_kernel": "gather",
        "moe_chunk_size": 0,
    }
    kept = EasyDeLBaseConfig.from_dict(dict(chosen))
    assert {key: getattr(kept, key) for key in chosen} == chosen


def test_to_json_string_normalizes_dtype_inside_to_dict_objects(monkeypatch):
    class ToDictWithDtype:
        def to_dict(self):
            return {"inner_dtype": jnp.dtype(jnp.bfloat16)}

    config = EasyDeLBaseConfig()

    monkeypatch.setattr(
        EasyDeLBaseConfig,
        "to_diff_dict",
        lambda self: {"wrapped": ToDictWithDtype()},
    )

    saved = json.loads(config.to_json_string(use_diff=True))
    assert saved["wrapped"]["inner_dtype"] == "bfloat16"


def test_to_json_string_normalizes_torch_dtype(monkeypatch):
    torch = pytest.importorskip("torch")
    config = EasyDeLBaseConfig()

    monkeypatch.setattr(
        EasyDeLBaseConfig,
        "to_diff_dict",
        lambda self: {"dtype": torch.bfloat16},
    )

    saved = json.loads(config.to_json_string(use_diff=True))
    assert saved["dtype"] == "bfloat16"


def test_coerce_runtime_dtype_fields_accepts_torch_dtype_strings():
    config = EasyDeLBaseConfig()
    config.dtype = "torch.bfloat16"
    config.attn_dtype = "torch.float16"
    config._coerce_runtime_dtype_fields()
    assert config.dtype == jnp.dtype(jnp.bfloat16)
    assert config.attn_dtype == jnp.dtype(jnp.float16)


def test_coerce_runtime_dtype_fields_preserves_torch_dtype_objects():
    torch = pytest.importorskip("torch")
    config = EasyDeLBaseConfig()
    config.dtype = torch.bfloat16
    config._coerce_runtime_dtype_fields()
    assert config.dtype is torch.bfloat16
    assert config.torch_dtype is torch.bfloat16


def test_coerce_runtime_dtype_fields_accepts_fp8_fp4_aliases():
    config = EasyDeLBaseConfig()
    config.dtype = "fp8"
    config.attn_dtype = "fp8_e4m3"
    config.kvdtype = "fp4"
    config._coerce_runtime_dtype_fields()
    assert config.dtype == jnp.dtype(jnp.float8_e5m2)
    assert config.attn_dtype == jnp.dtype(jnp.float8_e4m3)
    assert config.kvdtype == jnp.dtype(jnp.float4_e2m1fn)
