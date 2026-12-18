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

"""Structural protocol and shared array type aliases for EasyDeL modules."""

from __future__ import annotations

import collections.abc
import os
import typing as tp
from abc import ABCMeta, abstractmethod

import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int, Shaped
from spectrax import common_types

from easydel.layers import QuantizationConfig

from ..base_config import EasyDeLBaseConfig
from ..loss_utils import LossConfig, LossMetrics

_T = tp.TypeVar("_T")
Self = tp.TypeVar("Self")

AnyArray = Shaped[Array, "..."]
Tokens = Int[Array, "batch seq_len"]
TokenEmbeds = Float[Array, "batch seq_len hidden_dim"]
AttentionMask = Bool[Array, "batch ..."]
PositionIds = Int[Array, "batch ..."]
SegmentIds = Int[Array, "batch ..."]
TokenTypeIds = Int[Array, "batch ..."]
HeadMask = Bool[Array, "..."]
EncoderHiddenStates = Float[Array, "batch ..."]
EncoderAttentionMask = Bool[Array, "batch ..."]
DecoderInputIds = Int[Array, "batch dec_seq_len"]
DecoderAttentionMask = Bool[Array, "batch dec_seq_len"]
DecoderPositionIds = Int[Array, "batch dec_seq_len"]
PixelValues = Float[Array, "batch ..."]
VideoPixelValues = Float[Array, "batch ..."]
ImageSizes = Int[Array, "batch ..."]
VisualPosMasks = Bool[Array, "batch ..."]
DeepstackVisualEmbeds = list[Float[Array, "..."]]
RopeDeltas = Int[Array, "..."]
CachePosition = Int[Array, "..."]
LogSnr = Float[Array, "..."]
NoiseMask = Bool[Array, "..."]
AudioFeatures = Float[Array, "batch n_mels frames"]
Labels = AnyArray
RecurrentState = list[Float[Array, "..."]]

if tp.TYPE_CHECKING:
    from transformers import PreTrainedModel

    from easydel.caching import (
        HybridCache,
        OperationsMetadata,
        RaggedPagesCache,
        RaggedPagesMetadata,
        RecurrentCache,
        TransformerCache,
        TransformerMetadata,
    )
    from easydel.infra.base_state import EasyDeLState


def return_type_adjuster(
    original_return_type: type[_T],
) -> tp.Callable[[tp.Callable[..., spx.Module]], tp.Callable[..., _T]]:
    """Decorator factory casting a SpectraX module factory's static return type to ``_T``."""

    def decorator(func: tp.Callable[..., spx.Module]) -> tp.Callable[..., _T]:
        def wrapper(*args: tp.Any, **kwargs: tp.Any) -> _T:
            return tp.cast(_T, func(*args, **kwargs))

        return wrapper

    return decorator


class BaseModuleProtocol(metaclass=ABCMeta):
    """Abstract protocol defining the common interface shared by all EasyDeL modules."""

    config_class: type[EasyDeLBaseConfig]
    config: EasyDeLBaseConfig
    base_model_prefix: str
    _model_task: str | None = None
    _model_type: str | None = None

    @abstractmethod
    def __call__(
        self,
        *args: tp.Any,
        input_ids: Tokens | None = None,
        inputs_embeds: TokenEmbeds | None = None,
        attention_mask: AttentionMask | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: PositionIds | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | RecurrentCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **kwargs: tp.Any,
    ) -> tp.Any:
        """Execute the module forward pass."""

    @abstractmethod
    def mesh_call(
        self,
        *args: tp.Any,
        input_ids: Tokens | None = None,
        inputs_embeds: TokenEmbeds | None = None,
        attention_mask: AttentionMask | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: PositionIds | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | RecurrentCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **kwargs: tp.Any,
    ) -> tp.Any:
        """Execute the module forward pass inside the configured device mesh."""

    @abstractmethod
    def compute_loss(
        self,
        *,
        labels: Labels | None = None,
        loss_config: LossConfig | None = None,
        loss_kwargs: dict | None = None,
        **batch: tp.Any,
    ) -> tuple[tp.Any, LossMetrics]:
        """Compute loss and metrics for a forward pass."""

    @property
    @abstractmethod
    def graphdef(self) -> spx.GraphDef:
        """Return the static SpectraX graph definition of the model."""

    @property
    @abstractmethod
    def trainable_selector(self) -> spx.SelectorSugar:
        """Return the SpectraX selector used to extract trainable state."""

    @property
    @abstractmethod
    def parameters(self) -> spx.State:
        """Return the trainable state subtree selected by ``trainable_selector``."""

    @property
    @abstractmethod
    def graphstate(self) -> spx.State:
        """Return the default selected trainable state of the model."""

    @property
    @abstractmethod
    def graphother(self) -> spx.State:
        """Return the non-trainable remainder of the model state."""

    @abstractmethod
    def to_dtype(self: Self, dtype) -> Self:
        """Convert model parameters to the specified JAX dtype."""

    @abstractmethod
    def half(self, change_runtime_dtype: bool = True):
        """Convert model parameters to float16."""

    @abstractmethod
    def float(self, change_runtime_dtype: bool = True):
        """Convert model parameters to float32."""

    @abstractmethod
    def _reformat_dtype(self, dtype):
        """Convert model parameters to ``dtype`` internally."""

    @abstractmethod
    def _get_mesh(self, mesh: spx.SpxMesh | None = None) -> spx.SpxMesh:
        """Return the provided mesh or fall back to ``config.mesh``."""

    @abstractmethod
    def _apply_sharding_fns(self, sharding_fns: collections.abc.Mapping[str, tp.Callable]):
        """Apply per-parameter sharding callables to the model state."""

    @abstractmethod
    def shard_model(self, mesh: spx.SpxMesh | None = None):
        """Shard model parameters across the device mesh."""

    @abstractmethod
    def gather_model(self, mesh: spx.SpxMesh | None = None):
        """Gather model parameters from the device mesh."""

    @property
    @abstractmethod
    def _shard_fns(self):
        """Return the per-parameter sharding callable map."""

    @abstractmethod
    def quantize(
        self: Self,  # pyright: ignore[reportInvalidTypeVarUse]
        quantization_config: QuantizationConfig | None = None,
        apply_quantization: bool = True,
        verbose: bool | None = None,
    ):
        """Quantize the model's linear layers."""

    @abstractmethod
    def to_state(
        self, state_class: type[EasyDeLState] | None = None, *, trainable_selector: spx.SelectorSugar | None = None
    ) -> EasyDeLState:
        """Convert the model into an ``EasyDeLState`` container."""

    @abstractmethod
    def to_torch(self) -> PreTrainedModel:
        """Convert the EasyDeL model to a HuggingFace PyTorch ``PreTrainedModel``."""

    @abstractmethod
    def prepare_inputs_for_call(self, **kwargs):
        """Prepare and validate keyword inputs before calling the model."""

    @abstractmethod
    def get_static_arguments(self) -> tuple:
        """Return argument names treated as static during JIT compilation."""

    @classmethod
    @abstractmethod
    def lazy_init(cls: type[Self], *args, **kwargs) -> Self:
        """Initialize the model lazily using ``spx.eval_shape``."""

    @abstractmethod
    def apply_lora_to_layers(
        self: Self, lora_rank: int, lora_pattern: str | None = None, verbose: bool = False, rngs: spx.Rngs | None = None
    ) -> Self:
        """Apply LoRA adapters to matching linear layers."""

    @abstractmethod
    def merge_lora_parameters(self: Self, pytree: dict) -> Self:
        """Merge LoRA parameters into the base model parameters."""

    @abstractmethod
    def split_lora_parameters(self: Self) -> dict:  # pyright: ignore[reportInvalidTypeVarUse]
        """Extract LoRA adaptation parameters as a separate pytree."""

    @abstractmethod
    def unwrap_lora_to_layers(self, verbose: bool = False):
        """Remove LoRA adapters from linear layers."""

    @property
    @abstractmethod
    def transform_fn(self) -> tp.Callable:
        """Return the transform function converting PyTorch weights to EasyDeL format."""

    @property
    @abstractmethod
    def pure_transform_fn(self) -> tp.Callable:
        """Return a pure weight transform function suitable for JAX transforms."""

    @abstractmethod
    def parameter_values(
        self,
        *,
        selector: spx.SelectorSugar | None = None,
        extract_fn: tp.Callable | None = None,
        remove_none: bool = True,
    ) -> dict[str, tp.Any]:
        """Return a flat ``path -> array`` mapping for the selected parameters."""

    @abstractmethod
    def merge_parameters(self, tree: spx.State, *, selector: spx.SelectorSugar | None = None) -> Self:
        """Merge a parameter tree into the model."""

    @abstractmethod
    def split_parameters(self, selector: spx.SelectorSugar | None = None) -> spx.State:
        """Split the model into its parameter state tree."""

    @abstractmethod
    def merge_parameter_values(self, parameter_values: dict, *, selector: spx.SelectorSugar | None = None) -> Self:
        """Merge flat parameter values into the model."""

    @abstractmethod
    def _flop(self, *args, **kwargs) -> float | None:
        """Estimate the forward-pass FLOP count from JaxPr."""

    @abstractmethod
    def save_pretrained(
        self,
        save_directory: str | os.PathLike,
        push_to_hub: bool = False,
        token: str | bool | None = None,
        float_dtype: jnp.dtype | None = None,
        step: int | None = None,
        upload_num_threads: int | None = None,
        **kwargs,
    ):
        """Save the model and configuration to disk and optionally push to the Hub."""

    @abstractmethod
    def push_to_hub(
        self,
        repo_id: str,
        use_temp_dir: bool | None = None,
        commit_message: str | None = None,
        private: bool | None = None,
        token: bool | str | None = None,
        create_pr: bool = False,
        float_dtype: jnp.dtype | None = None,
        verbose: bool = True,
        mismatch_allowed: bool = True,
        revision: str | None = None,
        commit_description: str | None = None,
        upload_num_threads: int | None = None,
    ) -> str:
        """Push the model and configuration to the Hugging Face Hub."""

    @classmethod
    @abstractmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | os.PathLike | None, **kwargs):
        """Load an EasyDeL model from a local path or Hub repository."""

    @classmethod
    @abstractmethod
    def can_generate(cls) -> bool:
        """Return whether this model supports autoregressive ``.generate()``."""

    @classmethod
    @abstractmethod
    def get_torch_loader(cls):
        """Return the matching PyTorch ``AutoModel`` loader class."""

    @abstractmethod
    def generate(
        self,
        input_ids: Tokens,
        generation_config: tp.Any | None = None,
        prng_key: AnyArray | None = None,
        trace: bool = True,
        logits_processor: tp.Any | None = None,
        **kwargs,
    ):
        """Generate token sequences autoregressively."""

    @abstractmethod
    def init_cache(
        self,
        batch_size: int,
        max_length: int,
        starts: int | None = None,
        shardings: dict | None = None,
        pad_token_id: int | None = None,
    ):
        """Initialize and return a standard KV cache."""

    @abstractmethod
    def get_inference_cache_type(self) -> str:
        """Return the required inference cache type (e.g. ``'hybrid'`` or ``'ragged'``)."""

    @abstractmethod
    def prepare_inputs_for_generation(
        self,
        input_ids: Tokens,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        shardings: int | None = None,
        attention_mask: AttentionMask | None = None,
        token_type_ids: TokenTypeIds | None = None,
        mask_info: tp.Any | None = None,
    ) -> dict[str, tp.Any]:
        """Prepare initial inputs for autoregressive generation."""

    @abstractmethod
    def update_inputs_for_generation(self, model_outputs: tp.Any, model_kwargs: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Update generation keyword arguments between decoding steps."""
