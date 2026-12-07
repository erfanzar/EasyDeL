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

"""Pure-Python contract tests for eSurge slot pooling and packed conv1d across Mamba-family models.

Zero array computation: inspects class contracts, forward signatures, output dataclasses,
cache mixin delegation, and AST invariants on CPU.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_ok

_MODULES_ROOT = Path(__file__).resolve().parents[3] / "easydel" / "modules"

_TARGET_FILES = (
    "nemotron_h/modeling_nemotron_h.py",
    "falcon_h1/modeling_falcon_h1.py",
    "falcon_mamba/modeling_falcon_mamba.py",
    "mamba/modeling_mamba.py",
    "mamba2/modeling_mamba2.py",
)


def test_all_five_mamba_mixers_declare_slots_contract() -> None:
    """Every Mamba/SSM mixer declares ``esurge_recurrent_slot_contract == 'slots'``."""
    from easydel.inference.esurge.runners.slot_contract import (
        RECURRENT_SLOT_CONTRACT_ATTR,
        declared_slot_contract,
        lowest_slot_contract,
    )
    from easydel.modules.falcon_h1.modeling_falcon_h1 import FalconH1Mixer
    from easydel.modules.falcon_mamba.modeling_falcon_mamba import FalconMambaMixer
    from easydel.modules.mamba.modeling_mamba import MambaMixer
    from easydel.modules.mamba2.modeling_mamba2 import Mamba2Mixer
    from easydel.modules.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

    mixers = (
        NemotronHMamba2Mixer,
        FalconH1Mixer,
        FalconMambaMixer,
        MambaMixer,
        Mamba2Mixer,
    )
    for cls in mixers:
        assert getattr(cls, RECURRENT_SLOT_CONTRACT_ATTR, None) == "slots"
    contracts = [declared_slot_contract(object.__new__(cls)) for cls in mixers]
    assert contracts == ["slots"] * len(mixers)
    assert lowest_slot_contract(contracts, num_recurrent_layers=len(mixers)) == "slots"


def test_only_mixer_classes_declare_slot_contract_in_target_files() -> None:
    """Blocks and model containers must not declare ``esurge_recurrent_slot_contract`` (avoids overcounting)."""
    from easydel.modules.mamba.modeling_mamba import MambaBlock, MambaForCausalLM, MambaModel
    from easydel.modules.mamba2.modeling_mamba2 import Mamba2Block, Mamba2ForCausalLM, Mamba2Model
    from easydel.modules.nemotron_h.modeling_nemotron_h import NemotronHBlock, NemotronHForCausalLM, NemotronHModel

    non_mixers = (
        MambaBlock,
        MambaModel,
        MambaForCausalLM,
        Mamba2Block,
        Mamba2Model,
        Mamba2ForCausalLM,
        NemotronHBlock,
        NemotronHModel,
        NemotronHForCausalLM,
    )
    for cls in non_mixers:
        assert getattr(cls, "esurge_recurrent_slot_contract", None) is None, (
            f"{cls.__name__} must not declare esurge_recurrent_slot_contract"
        )


def test_mamba_family_models_accept_explicit_esurge_serving_kwargs() -> None:
    """Backbones and CausalLM heads expose explicit eSurge serving kwargs."""
    from easydel.modules.falcon_h1.modeling_falcon_h1 import FalconH1ForCausalLM, FalconH1Model
    from easydel.modules.falcon_mamba.modeling_falcon_mamba import FalconMambaForCausalLM, FalconMambaModel
    from easydel.modules.mamba.modeling_mamba import MambaForCausalLM, MambaModel
    from easydel.modules.mamba2.modeling_mamba2 import Mamba2ForCausalLM, Mamba2Model
    from easydel.modules.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM, NemotronHModel

    required_base = {"past_key_values", "cache_metadata", "position_ids"}
    required_causal = required_base | {"apply_lm_head"}

    for cls in (NemotronHModel, FalconH1Model, FalconMambaModel, MambaModel, Mamba2Model):
        params = set(inspect.signature(cls.forward).parameters)
        missing = required_base - params
        assert not missing, f"{cls.__name__}.forward missing explicit serving kwargs: {sorted(missing)}"

    for cls in (
        NemotronHForCausalLM,
        FalconH1ForCausalLM,
        FalconMambaForCausalLM,
        MambaForCausalLM,
        Mamba2ForCausalLM,
    ):
        params = set(inspect.signature(cls.forward).parameters)
        missing = required_causal - params
        assert not missing, f"{cls.__name__}.forward missing explicit serving kwargs: {sorted(missing)}"


def test_mamba_and_mamba2_outputs_expose_past_key_values() -> None:
    """eSurge reads ``outputs.past_key_values`` from Mamba / Mamba2 model and CausalLM outputs."""
    from easydel.modules.mamba.modeling_mamba import MambaCausalLMOutput, MambaOutput
    from easydel.modules.mamba2.modeling_mamba2 import Mamba2CausalLMOutput, Mamba2Output

    for out_cls in (MambaOutput, MambaCausalLMOutput, Mamba2Output, Mamba2CausalLMOutput):
        field_names = {f.name for f in dataclasses.fields(out_cls)}
        assert "past_key_values" in field_names, f"{out_cls.__name__} missing past_key_values field"
        assert "last_hidden_state" in field_names, f"{out_cls.__name__} missing last_hidden_state field"


def test_nemotron_h_cache_mixin_delegates_operations_cache_to_generation() -> None:
    """``_NemotronHCacheMixin`` keeps only ``create_recurrent_cache_config`` and delegates to ``generation.py``."""
    from easydel.infra.mixins.generation import EasyGenerationMixin
    from easydel.modules.nemotron_h.modeling_nemotron_h import (
        NemotronHForCausalLM,
        NemotronHModel,
        _NemotronHCacheMixin,
    )

    assert "create_recurrent_cache_config" in _NemotronHCacheMixin.__dict__
    assert "init_operations_cache_config" not in _NemotronHCacheMixin.__dict__
    assert "init_operations_cache" not in _NemotronHCacheMixin.__dict__

    for cls in (NemotronHModel, NemotronHForCausalLM):
        assert cls.init_operations_cache_config is EasyGenerationMixin.init_operations_cache_config
        assert cls.init_operations_cache is EasyGenerationMixin.init_operations_cache


_SHARED_MAMBA_FILE = _MODULES_ROOT.parent / "layers" / "linear_attention" / "_mamba.py"


def _assert_no_range_unrolled_stack(tree: ast.AST, label: str) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "stack":
            for arg in node.args:
                if isinstance(arg, ast.ListComp):
                    for gen in arg.generators:
                        if (
                            isinstance(gen.iter, ast.Call)
                            and isinstance(gen.iter.func, ast.Name)
                            and gen.iter.func.id == "range"
                        ):
                            pytest.fail(f"{label}:{node.lineno} contains a range()-unrolled stack call")


def test_target_mamba_files_use_ragged_causal_conv1d_and_no_width_stack_loops() -> None:
    """Shared Mamba mixers dispatch packed conv through ``ragged_causal_conv1d`` with zero width-unrolled stacks."""
    shared_tree = ast.parse(_SHARED_MAMBA_FILE.read_text(encoding="utf-8"), filename=str(_SHARED_MAMBA_FILE))
    _assert_no_range_unrolled_stack(shared_tree, "layers/linear_attention/_mamba.py")

    uses_ragged_conv = False
    uses_state_indices = False
    for node in ast.walk(shared_tree):
        if isinstance(node, ast.Constant) and node.value == "ragged_causal_conv1d":
            uses_ragged_conv = True
        if isinstance(node, ast.Constant) and node.value == "recurrent_state_indices":
            uses_state_indices = True
    assert uses_ragged_conv, "layers/linear_attention/_mamba.py does not invoke OperationRegistry 'ragged_causal_conv1d'"
    assert uses_state_indices, "layers/linear_attention/_mamba.py does not read 'recurrent_state_indices'"

    for rel_path in _TARGET_FILES:
        path = _MODULES_ROOT / rel_path
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        _assert_no_range_unrolled_stack(tree, rel_path)
        inherits_shared = any(
            isinstance(node, ast.ClassDef)
            and any(
                (isinstance(base, ast.Name) and base.id in {"Mamba1Mixer", "Mamba2Mixer", "_SharedMamba2Mixer"})
                or (isinstance(base, ast.Attribute) and base.attr in {"Mamba1Mixer", "Mamba2Mixer"})
                for base in node.bases
            )
            for node in ast.walk(tree)
        )
        assert inherits_shared, f"{rel_path} must inherit from shared Mamba1Mixer/Mamba2Mixer"


def test_mixers_do_not_shadow_ssm_op_in_operation_cache_discovery() -> None:
    """Stored ``ragged_causal_conv1d`` ops on Mamba mixers must set ``requires_cache=False`` so ``self.ssm_op`` is never shadowed."""
    shared_tree = ast.parse(_SHARED_MAMBA_FILE.read_text(encoding="utf-8"), filename=str(_SHARED_MAMBA_FILE))
    for node in ast.walk(shared_tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                    and isinstance(node.value, ast.Call)
                ):
                    call_src = ast.unparse(node.value)
                    if "ragged_causal_conv1d" in call_src:
                        assert "requires_cache=False" in call_src, (
                            f"layers/linear_attention/_mamba.py:{node.lineno} stores ragged_causal_conv1d on "
                            f"self.{target.attr} without requires_cache=False, which would shadow self.ssm_op "
                            "in operation_cache.py Phase-2 discovery"
                        )
