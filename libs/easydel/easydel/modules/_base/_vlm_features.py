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

"""Reusable Vision-Language Model (VLM) feature helpers and multimodal tensor utilities."""

import itertools
import typing as tp

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int


def has_concrete_no_tokens(
    token_type_ids: tp.Any,
    values: tuple[int, ...] = (1,),
) -> bool:
    """Return True only when ``token_type_ids`` is concrete (not a JAX tracer) and contains none of ``values``.

    Used by multimodal text backbones (Gemma-3, Gemma-4, PaliGemma) to skip
    building bidirectional vision/prefix attention masks on pure-text batches
    without forcing device synchronization on traced inputs.

    Args:
        token_type_ids: Token-type array/tensor, or ``None``.
        values: Token-type integer values whose absence allows the fast path
            (e.g. ``(1,)`` for Gemma-3 images, ``(1, 2)`` for Gemma-4 vision
            tokens, ``(0,)`` for PaliGemma prefix tokens).

    Returns:
        ``True`` if ``token_type_ids`` is ``None`` or is a concrete array
        containing no entry in ``values``; ``False`` for tracers or when any
        matching token is present.
    """
    if token_type_ids is None:
        return True
    if isinstance(token_type_ids, jax.core.Tracer):
        return False
    if isinstance(token_type_ids, np.ndarray):
        return not bool(np.isin(token_type_ids, values).any())
    if isinstance(token_type_ids, jax.Array):
        has_token = jnp.zeros(token_type_ids.shape, dtype=jnp.bool_)
        for value in values:
            has_token = has_token | (token_type_ids == value)
        return not bool(jnp.any(has_token))
    return not bool(np.isin(np.asarray(token_type_ids), values).any())


def _torch_bicubic_resize_weights(
    in_size: int,
    out_size: int,
    dtype: tp.Any = np.float64,
) -> np.ndarray:
    """Build the 1-D resampling matrix of torch's bicubic ``F.interpolate``.

    Mirrors ``aten/src/ATen/native/UpSample.h`` for ``mode="bicubic"`` with
    ``align_corners=False`` and an explicit output ``size``: source coordinate
    ``(dst + 0.5) * in / out - 0.5`` (no clamping for cubic), Keys cubic
    convolution with ``A = -0.75`` over the 4 neighbours, and out-of-range
    neighbour indices clamped to the border. No antialiasing is applied when
    downsampling (unlike ``jax.image.resize``).

    Args:
        in_size: Input length along the resized axis.
        out_size: Output length along the resized axis.
        dtype: NumPy/JAX floating dtype for arithmetic and returned matrix.
            Defaults to ``np.float64``.

    Returns:
        np.ndarray: ``(out_size, in_size)`` interpolation matrix in ``dtype``.
    """
    dt = np.dtype(dtype)
    scalar = dt.type
    a = scalar(-0.75)
    one = scalar(1.0)
    two = scalar(2.0)
    three = scalar(3.0)
    four = scalar(4.0)
    five = scalar(5.0)
    eight = scalar(8.0)

    real = (np.arange(out_size, dtype=dt) + scalar(0.5)) * (scalar(in_size) / scalar(out_size)) - scalar(0.5)
    base = np.floor(real)
    t = (real - base).astype(dt)

    def near(x):
        return ((a + two) * x - (a + three)) * x * x + one

    def far(x):
        return ((a * x - five * a) * x + eight * a) * x - four * a

    coefficients = (far(t + one), near(t), near(one - t), far(two - t))
    weights = np.zeros((out_size, in_size), dtype=dt)
    rows = np.arange(out_size)
    for offset, coefficient in enumerate(coefficients):
        cols = np.clip(base.astype(np.int64) - 1 + offset, 0, in_size - 1)
        np.add.at(weights, (rows, cols), coefficient)
    return weights


def torch_bicubic_resize(x: Array, height: int, width: int) -> Array:
    """Resize the two leading axes exactly like torch bicubic ``F.interpolate``.

    Equivalent to ``F.interpolate(x.permute(C, H, W)[None], size=(height, width),
    mode="bicubic", align_corners=False)`` (the HF default used for ViT/SigLIP
    and MoonViT position-embedding interpolation). The separable resampling is
    expressed as two small static matmuls, so ``height``/``width`` must be
    concrete Python ints.

    Args:
        x: Array of shape ``(H, W, *rest)``.
        height: Output height.
        width: Output width.

    Returns:
        Array: Resized array of shape ``(height, width, *rest)`` in ``x.dtype``
        (computed in float32).
    """
    in_h, in_w = int(x.shape[0]), int(x.shape[1])
    height, width = int(height), int(width)
    if (in_h, in_w) == (height, width):
        return x
    weights_h = jnp.asarray(_torch_bicubic_resize_weights(in_h, height), dtype=jnp.float32)
    weights_w = jnp.asarray(_torch_bicubic_resize_weights(in_w, width), dtype=jnp.float32)
    out = jnp.einsum("oh,hw...->ow...", weights_h, x.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
    out = jnp.einsum("pw,ow...->op...", weights_w, out, precision=jax.lax.Precision.HIGHEST)
    return out.astype(x.dtype)


def pixel_unshuffle_grid(x: Array, out_d1: int, out_d2: int) -> Array:
    """Space-to-channel rearrangement of a ``[B, d1, d2, C]`` patch grid (vision "pixel shuffle" downsampler).

    The shared reshape/transpose order of the Llama-4, InternVL and AyaVision projectors:
    ``[B, d1, d2, C] -> [B, d1, out_d2, .] -> [B, out_d2, d1, .] -> [B, out_d2, out_d1, .] -> [B, out_d1, out_d2, .]``,
    so channels grow by ``(d1 * d2) / (out_d1 * out_d2)``. Callers own shape validation, grid inference and any
    flattening.

    Args:
        x: Patch grid ``[batch, d1, d2, channels]``.
        out_d1: Output size of axis 1 (e.g. ``int(d1 * ratio)``).
        out_d2: Output size of axis 2.

    Returns:
        ``[batch, out_d1, out_d2, channels * d1 * d2 / (out_d1 * out_d2)]``.
    """
    batch, d1 = x.shape[0], x.shape[1]
    x = x.reshape(batch, d1, out_d2, -1)
    x = jnp.transpose(x, (0, 2, 1, 3))
    x = x.reshape(batch, out_d2, out_d1, -1)
    return jnp.transpose(x, (0, 2, 1, 3))


class VisionEncoderFeature:
    """Select and slice hidden-state features from vision encoder layers."""

    def __init__(
        self,
        vision_feature_layer: int | list[int] = -1,
        vision_feature_select_strategy: str = "default",
    ):
        """Initialize layer index/indices and selection strategy (``default``, ``full``, or ``pooled``)."""
        valid_strategies = {"default", "full", "pooled"}
        if vision_feature_select_strategy not in valid_strategies:
            raise ValueError(
                f"vision_feature_select_strategy must be one of {valid_strategies}, got {vision_feature_select_strategy}"
            )

        self.vision_feature_layer = vision_feature_layer
        self.vision_feature_select_strategy = vision_feature_select_strategy

    def extract_features(
        self,
        hidden_states: tuple[Array, ...],
        feature_layer: int | list[int] | None = None,
        select_strategy: str | None = None,
    ) -> Array:
        """Extract features from ``hidden_states`` for the chosen layer(s) and selection strategy."""
        feature_layer = feature_layer if feature_layer is not None else self.vision_feature_layer
        select_strategy = select_strategy or self.vision_feature_select_strategy

        # Extract features from specified layer(s)
        if isinstance(feature_layer, int):
            selected_feature = hidden_states[feature_layer]
        else:
            # Multi-layer extraction: concatenate along feature dimension
            selected_feature = jnp.concatenate(
                [hidden_states[idx] for idx in feature_layer],
                axis=-1,
            )

        if select_strategy == "default":
            # Skip CLS token (first token)
            return selected_feature[:, 1:]
        elif select_strategy == "full":
            return selected_feature
        elif select_strategy == "pooled":
            return selected_feature[:, 0:1]
        else:
            raise ValueError(f"Unknown selection strategy: {select_strategy}")

    def __repr__(self) -> str:
        """Return string representation."""
        return f"VisionEncoderFeature(layer={self.vision_feature_layer}, strategy={self.vision_feature_select_strategy})"


class MultiModalMergeFeature:
    """Cumsum-based multimodal embedding merge helper for replacing placeholder tokens."""

    def __init__(
        self,
        strategy: str = "placeholder",
        image_token_id: int | None = None,
        video_token_id: int | None = None,
    ):
        """Initialize merge strategy (``placeholder`` or ``mask``) and optional media token IDs."""
        valid_strategies = {"placeholder", "mask"}
        if strategy not in valid_strategies:
            raise ValueError(f"strategy must be one of {valid_strategies}, got {strategy}")

        self.strategy = strategy
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id

    def get_placeholder_token_ids(self) -> list[int]:
        """Return configured image/video placeholder token IDs."""
        tokens = []
        if self.image_token_id is not None:
            tokens.append(self.image_token_id)
        if self.video_token_id is not None:
            tokens.append(self.video_token_id)
        return tokens

    def merge(
        self,
        input_ids: Int[Array, "batch seq_len"],
        inputs_embeds: Float[Array, "batch seq_len hidden"],
        multimodal_embeddings: Float[Array, "num_tokens hidden"],
        placeholder_token_id: int | list[int] | None = None,
    ) -> Float[Array, "batch seq_len hidden"]:
        """Merge ``multimodal_embeddings`` into ``inputs_embeds`` at placeholder positions."""
        if placeholder_token_id is None:
            placeholder_token_id = self.get_placeholder_token_ids()
            if not placeholder_token_id:
                return inputs_embeds
            if len(placeholder_token_id) == 1:
                placeholder_token_id = placeholder_token_id[0]

        if isinstance(placeholder_token_id, list):
            placeholder_token_id = jnp.array(placeholder_token_id)
            is_multimodal = jnp.isin(input_ids, placeholder_token_id)
        else:
            is_multimodal = input_ids == placeholder_token_id

        return self._merge_with_cumsum(inputs_embeds, is_multimodal, multimodal_embeddings)

    def _merge_with_cumsum(
        self,
        inputs_embeds: Float[Array, "batch seq_len hidden"],
        is_multimodal: Array,
        multimodal_embeddings: Float[Array, "num_tokens hidden"],
    ) -> Float[Array, "batch seq_len hidden"]:
        """Scatter ``multimodal_embeddings`` at ``is_multimodal`` positions via padded cumsum gather."""
        batch_size, seq_len, hidden = inputs_embeds.shape
        # Flatten (batch, seq) so the cumsum counts placeholders across the whole batch;
        # a 2-D cumsum would be flattened implicitly and break the (B, S, H) broadcast.
        flat_mask = is_multimodal.reshape(-1)
        flat_embeds = inputs_embeds.reshape(-1, hidden)

        # Explicit (1, hidden) pad row: ``zeros_like(multimodal_embeddings[0:1])`` is empty when
        # no features are provided, which turns the gather below into an out-of-bounds read.
        dummy_row = jnp.zeros((1, hidden), dtype=multimodal_embeddings.dtype)
        flattened_padded = jnp.concatenate([dummy_row, multimodal_embeddings], axis=0)

        gather_indices = jnp.cumsum(flat_mask)
        update_values = flattened_padded[gather_indices]

        merged = jnp.where(flat_mask[:, None], update_values, flat_embeds)
        return merged.reshape(batch_size, seq_len, hidden)

    def create_multimodal_mask(
        self,
        input_ids: Int[Array, "batch seq_len"],
    ) -> Array:
        """Return boolean mask marking configured placeholder token positions."""
        placeholder_ids = self.get_placeholder_token_ids()
        if not placeholder_ids:
            return jnp.zeros_like(input_ids, dtype=bool)

        placeholder_ids = jnp.array(placeholder_ids)
        return jnp.isin(input_ids, placeholder_ids)

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"MultiModalMergeFeature(strategy={self.strategy}, "
            f"image_token={self.image_token_id}, video_token={self.video_token_id})"
        )


class VideoProcessingFeature:
    """Video grid and temporal position helpers for video-capable VLMs."""

    def __init__(
        self,
        temporal_patch_size: int = 2,
        tokens_per_second: float = 1.0,
    ):
        """Initialize temporal patch size (must be > 0) and ``tokens_per_second`` scale."""
        if temporal_patch_size <= 0:
            raise ValueError(f"temporal_patch_size must be positive, got {temporal_patch_size}")

        self.temporal_patch_size = temporal_patch_size
        self.tokens_per_second = tokens_per_second

    @property
    def is_enabled(self) -> bool:
        """Return ``True`` indicating video processing is enabled."""
        return True

    def compute_video_grid(
        self,
        num_frames: int,
        height: int,
        width: int,
        patch_size: int,
        spatial_merge_size: int = 1,
    ) -> tuple[int, int, int]:
        """Compute ``(temporal_grid, height_grid, width_grid)`` token counts for a video."""
        temporal_grid = num_frames // self.temporal_patch_size
        height_grid = (height // patch_size) // spatial_merge_size
        width_grid = (width // patch_size) // spatial_merge_size
        return (temporal_grid, height_grid, width_grid)

    def get_temporal_positions(
        self,
        video_grid_thw: Array,
        second_per_grid_ts: list[float] | None = None,
    ) -> Array:
        """Compute flattened integer temporal position indices for all video tokens."""
        if second_per_grid_ts is None:
            second_per_grid_ts = [1.0] * len(video_grid_thw)

        all_positions = []
        for i, (t, h, w) in enumerate(video_grid_thw):
            t, h, w = int(t), int(h), int(w)
            temporal_scale = second_per_grid_ts[i] * self.tokens_per_second

            t_indices = (
                jnp.broadcast_to(
                    jnp.arange(t).reshape(-1, 1),
                    (t, h * w),
                )
                * temporal_scale
            )
            all_positions.append(t_indices.flatten().astype(jnp.int32))

        return jnp.concatenate(all_positions)

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"VideoProcessingFeature(temporal_patch={self.temporal_patch_size}, "
            f"tokens_per_second={self.tokens_per_second})"
        )


class MultiDimensionalRoPEFeature:
    """3D (temporal, height, width) mRoPE position and section allocation helper."""

    def __init__(
        self,
        spatial_merge_size: int = 2,
        mrope_section: tuple[int, int, int] = (24, 20, 20),
    ):
        """Initialize ``spatial_merge_size`` and ``(T, H, W)`` ``mrope_section`` allocation."""
        if len(mrope_section) != 3 or any(not isinstance(size, int) or size < 0 for size in mrope_section):
            raise ValueError("mrope_section must contain three nonnegative integer sizes for T, H and W.")
        if sum(mrope_section) == 0:
            raise ValueError("mrope_section must allocate at least one frequency component.")
        self.spatial_merge_size = spatial_merge_size
        self.mrope_section = tuple(mrope_section)

    def configure_rotary(self, rotary) -> None:
        """Proportionally scale and apply ``self.mrope_section`` onto a ``MultiModalRotaryEmbedding``."""
        expected = rotary.rotary_dim // 2
        total = sum(self.mrope_section)
        scaled = tuple(divmod(size * expected, total) for size in self.mrope_section)
        if expected <= 0 or any(remainder for _, remainder in scaled):
            raise ValueError(f"mrope_section={self.mrope_section} is incompatible with rotary_dim={rotary.rotary_dim}.")
        rotary.mrope_section = tuple(size for size, _ in scaled)

    @property
    def is_enabled(self) -> bool:
        """Return ``True`` indicating mRoPE is enabled."""
        return True

    def compute_vision_positions(
        self,
        grid_thw: tuple[int, int, int],
        start_position: int = 0,
    ) -> tuple[Array, Array, Array]:
        """Compute flattened ``(t_pos, h_pos, w_pos)`` arrays of length ``t * h * w``."""
        t, h, w = grid_thw

        t_pos = (
            jnp.broadcast_to(
                jnp.arange(t).reshape(t, 1, 1),
                (t, h, w),
            ).flatten()
            + start_position
        )
        h_pos = (
            jnp.broadcast_to(
                jnp.arange(h).reshape(1, h, 1),
                (t, h, w),
            ).flatten()
            + start_position
        )
        w_pos = (
            jnp.broadcast_to(
                jnp.arange(w).reshape(1, 1, w),
                (t, h, w),
            ).flatten()
            + start_position
        )

        return t_pos, h_pos, w_pos

    def get_default_position_ids(
        self,
        sequence_length: int,
        batch_size: int = 1,
    ) -> Array:
        """Return ``(3, batch_size, sequence_length)`` identical sequential positions for text."""
        text_positions = jnp.arange(sequence_length)
        text_positions = jnp.broadcast_to(
            text_positions[jnp.newaxis, :],
            (batch_size, sequence_length),
        )
        return jnp.stack([text_positions, text_positions, text_positions], axis=0)

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"MultiDimensionalRoPEFeature(spatial_merge={self.spatial_merge_size}, mrope_section={self.mrope_section})"
        )


def mrope_position_ids_from_mm_token_types(
    input_ids: jax.Array,
    mm_token_type_ids: jax.Array,
    image_grid_thw: jax.Array | None = None,
    video_grid_thw: jax.Array | None = None,
    attention_mask: jax.Array | None = None,
    spatial_merge_size: int = 1,
    return_jax_arrays: bool = True,
) -> tuple[jax.Array | np.ndarray, jax.Array | np.ndarray]:
    """Compute 3D mRoPE position ids from modality token-type ids.

    Groups consecutive tokens by modality (0 = text, 1 = image, 2 = video)
    and assigns separate temporal/height/width position ids for visual tokens
    according to their spatial grid layout.

    Args:
        input_ids: Input token ids of shape ``(batch, seq_len)``.
        mm_token_type_ids: Per-token modality type ids (0=text, 1=image, 2=video).
        image_grid_thw: Grid dimensions ``(T, H, W)`` for each image.
        video_grid_thw: Grid dimensions ``(T, H, W)`` for each video; each is
            consumed as ``T`` single-frame grids (one per timestamp-separated
            frame group), matching HF ``Qwen3_5Model.get_rope_index``.
        attention_mask: Boolean attention mask of shape ``(batch, seq_len)``.
        spatial_merge_size: Spatial merge factor from the vision config.
        return_jax_arrays: When ``False``, return NumPy arrays without touching
            JAX dispatch. Host-side data collators should use this mode.

    Returns:
        Tuple of ``(position_ids, mrope_position_deltas)`` where ``position_ids``
        has shape ``(3, batch, seq_len)`` and deltas has shape ``(batch, 1)``.
    """
    input_ids_np = np.asarray(input_ids)
    token_types_np = np.asarray(mm_token_type_ids)
    attention_mask_np = np.asarray(attention_mask).astype(bool) if attention_mask is not None else None

    image_iter = iter(np.asarray(image_grid_thw)) if image_grid_thw is not None else None
    video_iter = None
    if video_grid_thw is not None:
        # Qwen3.5 separates video frames with timestamp tokens, so every video grid
        # is split into ``T`` single-frame grids (HF ``repeat_interleave`` + ``[:, 0] = 1``).
        # Idempotent for callers that already split.
        video_grid_np = np.array(video_grid_thw, copy=True).reshape(-1, 3)
        video_grid_np = np.repeat(video_grid_np, video_grid_np[:, 0].astype(np.int64), axis=0)
        video_grid_np[:, 0] = 1
        video_iter = iter(video_grid_np)

    batch_size, seq_len = input_ids_np.shape
    position_ids = np.zeros((3, batch_size, seq_len), dtype=np.int32)
    mrope_position_deltas: list[int] = []

    for batch_idx in range(batch_size):
        current_input_ids = input_ids_np[batch_idx]
        current_types = token_types_np[batch_idx]
        if attention_mask_np is not None:
            valid_mask = attention_mask_np[batch_idx]
            current_input_ids = current_input_ids[valid_mask]
            current_types = current_types[valid_mask]

        groups = []
        for key, group in itertools.groupby(enumerate(current_types.tolist()), lambda x: x[1]):
            group = list(group)
            groups.append((key, group[0][0], group[-1][0] + 1))

        current_pos = 0
        llm_pos_ids_list: list[np.ndarray] = []
        for modality_type, start_idx, end_idx in groups:
            if modality_type == 0:
                text_len = end_idx - start_idx
                llm_pos_ids_list.append(
                    np.arange(text_len, dtype=np.int32).reshape(1, -1).repeat(3, axis=0) + current_pos,
                )
                current_pos += text_len
            else:
                grid_iter = image_iter if modality_type == 1 else video_iter
                if grid_iter is None:
                    continue
                grid_thw = next(grid_iter)
                llm_grid_t = int(grid_thw[0])
                llm_grid_h = int(grid_thw[1]) // spatial_merge_size
                llm_grid_w = int(grid_thw[2]) // spatial_merge_size

                # HF ``get_vision_position_ids``: ``meshgrid(t, h, w, indexing="ij")``
                # flattened row-major, i.e. width varies fastest, then height, then time.
                position_temporal, position_height, position_width = np.meshgrid(
                    np.arange(llm_grid_t, dtype=np.int32) + current_pos,
                    np.arange(llm_grid_h, dtype=np.int32) + current_pos,
                    np.arange(llm_grid_w, dtype=np.int32) + current_pos,
                    indexing="ij",
                )
                llm_pos_ids_list.append(
                    np.stack([position_temporal, position_height, position_width], axis=0).reshape(3, -1)
                )

                current_pos += max(int(grid_thw[1]), int(grid_thw[2])) // spatial_merge_size

        if len(llm_pos_ids_list) == 0:
            llm_positions = np.zeros((3, 0), dtype=np.int32)
        else:
            llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)

        if attention_mask_np is not None:
            position_ids[:, batch_idx, attention_mask_np[batch_idx]] = llm_positions
        else:
            position_ids[:, batch_idx, : llm_positions.shape[1]] = llm_positions
        delta = int(llm_positions.max() + 1 - len(current_input_ids)) if llm_positions.shape[1] > 0 else 0
        mrope_position_deltas.append(delta)

    mrope_position_deltas = np.asarray(mrope_position_deltas, dtype=np.int32).reshape(-1, 1)
    if not return_jax_arrays:
        return position_ids, mrope_position_deltas
    return jnp.asarray(position_ids, dtype=jnp.int32), jnp.asarray(mrope_position_deltas, dtype=jnp.int32)


def flatten_mrope_position_ids_for_text(config: tp.Any, position_ids: jax.Array) -> jax.Array:
    """Flatten 3D mRoPE position ids to 1D when the text config does not enable mRoPE.

    Args:
        config: Text model configuration.
        position_ids: Position ids, either ``(batch, seq)`` or ``(3, batch, seq)``.

    Returns:
        Position ids with shape ``(batch, seq)`` (1D) or unchanged if mRoPE is enabled.
    """
    rope_scaling = getattr(config, "rope_scaling", None)
    uses_mrope = isinstance(rope_scaling, dict) and "mrope_section" in rope_scaling
    if position_ids.ndim == 3 and not uses_mrope:
        return position_ids[0]
    return position_ids
