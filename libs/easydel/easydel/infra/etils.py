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

"""Enumerations, type aliases, and CLI flag helpers for EasyDeL configuration."""

import argparse
import typing as tp
from enum import StrEnum

from spectrax.runtime import (
    DualPipeV,
    Eager1F1B,
    GPipe,
    Interleaved1F1BPlusOne,
    InterleavedGPipe,
    InterleavedH1,
    KimiK2,
    Schedule,
    Std1F1B,
    ZeroBubbleH1,
)


class EasyDeLOptimizers(StrEnum):
    """Available training optimizers in EasyDeL."""

    ADAFACTOR = "adafactor"
    ADAMW = "adamw"
    MARS = "mars"
    MUON = "muon"
    RMSPROP = "rmsprop"
    LION = "lion"
    SKEW = "skew"
    QUAD = "quad"
    FUSED_ADAMW = "fused_adamw"
    FUSED_LION = "fused_lion"
    FUSED_RMSPROP = "fused_rmsprop"


class EasyDeLSchedulers(StrEnum):
    """Available learning-rate schedulers in EasyDeL."""

    NONE = "none"
    LINEAR = "linear"
    COSINE = "cosine"


class EasyDeLGradientCheckPointers(StrEnum):
    """Activation / gradient checkpointing policies available in EasyDeL."""

    EVERYTHING_SAVEABLE = "everything_saveable"
    NOTHING_SAVEABLE = "nothing_saveable"
    CHECKPOINT_DOTS = "checkpoint_dots"
    CHECKPOINT_DOTS_WITH_NO_BATCH_DMIS = "checkpoint_dots_with_no_batch_dims"
    NONE = ""
    DOTS_SAVEABLE = "dots_saveable"
    DOTS_WITH_NO_BATCH_DIMS_AVAILABLE = "dots_with_no_batch_dims_saveable"
    SAVE_ANYTHING_EXCEPT_THESE_NAMES = "save_anything_except_these_names"
    SAVE_ANY_NAMES_BUT_THESE = "save_any_names_but_these"
    SAVE_ONLY_THESE_NAMES = "save_only_these_names"
    MLP_NOTSAVEABLE = "mlp_notsaveable"
    ATTN_NOTSAVEABLE = "attn_notsaveable"
    MLP_ATTN_NOTSAVEABLE = "mlp_attn_notsaveable"
    LMHEAD_NOTSAVEABLE = "lmhead_notsaveable"
    ATTN_LMHEAD_NOTSAVEABLE = "attn_lmhead_notsaveable"
    MLP_LMHEAD_NOTSAVEABLE = "mlp_lmhead_notsaveable"
    SAVE_FROM_BOTH_POLICIES = "save_from_both_policies"


class EasyDeLPlatforms(StrEnum):
    """Kernel execution platforms supported by EasyDeL."""

    JAX = "jax"
    TRITON = "triton"
    PALLAS = "pallas"


class EasyDeLBackends(StrEnum):
    """JAX hardware backend targets supported by EasyDeL."""

    CPU = "cpu"
    GPU = "gpu"
    TPU = "tpu"
    TT = "tt"


AVAILABLE_GRADIENT_CHECKPOINTS = tp.Literal[
    "everything_saveable",
    "nothing_saveable",
    "checkpoint_dots",
    "checkpoint_dots_with_no_batch_dims",
    "",
    "dots_saveable",
    "dots_with_no_batch_dims_saveable",
    "save_anything_except_these_names",
    "save_any_names_but_these",
    "save_only_these_names",
    "mlp_notsaveable",
    "attn_notsaveable",
    "mlp_attn_notsaveable",
    "lmhead_notsaveable",
    "attn_lmhead_notsaveable",
    "mlp_lmhead_notsaveable",
    "save_from_both_policies",
]

AVAILABLE_SCHEDULERS = tp.Literal["linear", "cosine", "none"]

AVAILABLE_OPTIMIZERS = tp.Literal[
    "adafactor",
    "adamw",
    "mars",
    "muon",
    "rmsprop",
    "lion",
    "skew",
    "quad",
    "fused_adamw",
    "fused_lion",
    "fused_rmsprop",
]

AVAILABLE_MOE_METHODS = tp.Literal["fused_moe", "standard_moe", "dense_moe"]

KDA_CHUNK_IMPLS = ("scan", "kda_chunk")
KDA_CHUNK_PRECISIONS = ("highest", "default")
INDEX_SCORING_KERNELS = ("xla", "pallas")
DSA_POOL_KERNELS = ("bitmap", "gather")

AVAILABLE_ATTENTION_MECHANISMS = tp.Literal[
    "auto",
    "vanilla",
    "flash_attn2",
    "blocksparse",
    "ring",
    "cudnn",
    "blockwise",
    "sdpa",
    "autoregressive_decodeattn",
    "cuda_flash_attn2",
    "ragged_page_attention_v2",
    "ragged_page_attention_v3",
    "multi_latent_ragged_page_attention_v1",
    "multi_latent_ragged_page_attention_v2",
    "page_attention",
    "unified_attention",
    "paged_flash_attention",
]

DEFAULT_ATTENTION_MECHANISM = "vanilla"
DEFAULT_MLA_ATTENTION_MECHANISM = "auto"

AVAILABLE_SPARSE_MODULE_TYPES = tp.Literal["bcoo", "bcsr", "coo", "csr"]

AVAILABLE_GRADIENT_CHECKPOINT_TARGETS = tp.Literal[
    "attn_dense",
    "attn_gate",
    "attn_key",
    "attn_key_value",
    "attn_output",
    "attn_qkv",
    "attn_query",
    "attn_query_a",
    "attn_receptance",
    "attn_value",
    "attn_weights",
    "embeddings",
    "indexer_topk",
    "layer_output",
    "lm_head_output",
    "mhc_coefficients",
    "mhc_logits",
    "mlp_down",
    "mlp_gate",
    "mlp_gate_raw",
    "mlp_gate_up",
    "mlp_output",
    "mlp_up",
    "model_output",
    "moe_combine",
    "moe_dispatch",
    "moe_expert_output",
    "moe_expert_v1",
    "moe_expert_w1",
    "moe_expert_w2",
    "moe_gate",
    "moe_gate_up",
    "moe_gate_logits",
    "moe_output",
    "moe_router_logits",
    "moe_up",
    "mtp_attn_residual",
    "mtp_fused",
    "mtp_mlp_residual",
    "mtp_output",
    "normed_input",
    "projector_linear",
    "projector_linear1",
    "projector_linear2",
    "residual",
    "residual_attn",
    "residual_mlp",
    "ssm_dt_proj",
    "ssm_input_proj",
    "ssm_output_proj",
    "ssm_x_proj",
    "text_projection_output",
    "vision_attn_output",
    "vision_embeddings",
    "vision_layer_output",
    "vision_mlp_down",
    "vision_mlp_gate",
    "vision_mlp_gate_up",
    "vision_mlp_output",
    "vision_mlp_up",
    "vision_model_output",
    "visual_projection_output",
]

GRADIENT_CHECKPOINT_TARGETS: tuple[AVAILABLE_GRADIENT_CHECKPOINT_TARGETS, ...] = tp.get_args(
    AVAILABLE_GRADIENT_CHECKPOINT_TARGETS
)


def define_flags_with_default(
    _required_fields: list | None = None, **kwargs
) -> tuple[argparse.Namespace, dict[str, tp.Any]]:
    """Build an ``argparse`` CLI from keyword defaults and parse ``sys.argv``.

    Args:
        _required_fields: Flag names that must not remain empty strings after parsing.
        **kwargs: Mapping from flag name to default value (type inferred from default).

    Returns:
        Tuple ``(parsed_args, default_values)``.

    Raises:
        ValueError: If a required field is empty after parsing.
    """
    _required_fields = _required_fields if _required_fields is not None else []
    parser = argparse.ArgumentParser()
    default_values = {}

    def parse_bool(value):
        normalized = value.lower()
        if normalized in ("true", "1", "yes", "on"):
            return True
        if normalized in ("false", "0", "no", "off"):
            return False
        raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")

    for name, value in kwargs.items():
        default_values[name] = value
        if isinstance(value, bool):
            parser.add_argument(f"--{name}", type=parse_bool, default=value, help=f"Value for {name} (True/False)")
        elif isinstance(value, tuple):
            parser.add_argument(
                f"--{name}",
                type=str,
                default=value,
                help=f"Value for {name} (comma-separated integers)",
                action=StoreTupleAction,
            )
        else:
            parser.add_argument(f"--{name}", type=type(value), default=value, help=f"Value for {name}")

    args = parser.parse_args()
    for key in _required_fields:
        if getattr(args, key) == "":
            raise ValueError(f"Required field {key} for argument parser.")
    return args, default_values


class StoreTupleAction(argparse.Action):
    """Argparse action parsing comma-separated integers into an ``int`` tuple."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str,
        option_string: str | None = None,
    ) -> None:
        """Parse ``values`` into a tuple of ints and store on ``namespace``."""
        try:
            setattr(namespace, self.dest, tuple(int(v) for v in values.split(",")))
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid value for {option_string}: {values} (should be comma-separated integers)"
            ) from None


MpMdSchedulers = (
    DualPipeV
    | Eager1F1B
    | GPipe
    | Interleaved1F1BPlusOne
    | InterleavedGPipe
    | InterleavedH1
    | KimiK2
    | Schedule
    | Std1F1B
    | ZeroBubbleH1
)
