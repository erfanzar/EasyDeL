"""Non-computation contracts for shared dtype and RoPE configuration helpers."""

from copy import deepcopy

import numpy as np
import pytest
from easydel.layers.rotary import (
    rope_scaling_from_rope_parameters,
    vision_grid_pos_embed_interpolate,
    vision_grid_pos_embed_interpolation_indices_and_weights,
    vision_grid_position_ids,
    vision_grid_rotary_embeddings,
)

pytestmark = pytest.mark.cpu_ok


def test_dtype_promotion_compatibility_paths_share_none_preserving_implementation():
    from easydel.layers.embeddings._embeddings import _promote_dtype
    from easydel.layers.linears._linear import promote_dtype as linear_promote
    from easydel.layers.linears._linear_moe import promote_dtype as moe_promote
    from easydel.layers.norms import promote_dtype

    values = [object(), None]
    for promoter in (promote_dtype, linear_promote, moe_promote, _promote_dtype):
        assert promoter(values, inexact=True) is values
        assert promoter((None,), dtype="float32", inexact=False) == (None,)


def test_explicit_rope_scaling_wins_and_does_not_mutate_inputs():
    parameters = {"rope_type": "linear", "factor": 8.0}
    scaling = {"type": "yarn", "factor": 4.0, "custom_field": "preserved"}
    before = deepcopy((parameters, scaling))
    assert rope_scaling_from_rope_parameters(parameters, scaling) == {
        "type": "yarn",
        "rope_type": "yarn",
        "factor": 4.0,
        "custom_field": "preserved",
    }
    assert (parameters, scaling) == before
    scaling["rope_type"] = "default"
    assert rope_scaling_from_rope_parameters(parameters, scaling)["rope_type"] == "default"
    assert rope_scaling_from_rope_parameters(parameters, {}) == {}


def test_rope_parameter_conversion_keeps_all_scaling_and_multimodal_fields():
    fields = {
        "factor": 8.0,
        "original_max_position_embeddings": 8192,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "short_factor": [1.0, 2.0],
        "long_factor": [8.0, 9.0],
        "beta_fast": 32,
        "beta_slow": 1,
        "extrapolation_factor": 0.5,
        "attn_factor": 1.25,
        "mscale": 1.0,
        "mscale_all_dim": 1.5,
        "mrope_section": [8, 12, 12],
        "mrope_interleaved": True,
    }
    parameters = {"rope_type": "yarn", "rope_theta": 10000, **fields}
    before = deepcopy(parameters)
    assert rope_scaling_from_rope_parameters(parameters, None) == {"rope_type": "yarn", **fields}
    assert parameters == before
    assert rope_scaling_from_rope_parameters({"type": "linear", "factor": 2}, None) == {
        "rope_type": "linear",
        "factor": 2,
    }
    assert rope_scaling_from_rope_parameters({"type": "linear", "rope_type": "default"}, None) == {
        "rope_type": "default"
    }


def test_absent_rope_inputs_keep_text_and_vision_defaults_independent():
    assert rope_scaling_from_rope_parameters(None, None) is None
    preset = {"rope_type": "default", "mrope_section": [8, 12, 12]}
    first = rope_scaling_from_rope_parameters(None, None, preset)
    second = rope_scaling_from_rope_parameters(None, None, preset)
    assert first == second == preset
    first["mrope_section"][0] = 99
    assert second == preset == {"rope_type": "default", "mrope_section": [8, 12, 12]}
    assert rope_scaling_from_rope_parameters({}, None, preset) == {"rope_type": "default"}


@pytest.mark.parametrize("grids,merge", [([], 2), ([(1, 2, 2)], 0), ([(0, 2, 2)], 2), ([(1, 3, 2)], 2)])
def test_vision_helpers_reject_invalid_static_grids_before_array_computation(grids, merge):
    with pytest.raises(ValueError):
        vision_grid_pos_embed_interpolate(None, grids, 2, merge)
    with pytest.raises(ValueError):
        vision_grid_rotary_embeddings(grids, 8, 4, merge)


@pytest.mark.parametrize("extent,head_dim,theta", [(1, 4, 10000), (8, 3, 10000), (8, 4, 0)])
def test_rotary_helper_rejects_invalid_static_frequency_parameters(extent, head_dim, theta):
    with pytest.raises(ValueError):
        vision_grid_rotary_embeddings([(1, 2, 2)], extent, head_dim, 2, theta=theta)


def test_vision_grid_interpolation_padding_mode_and_muse_glimmer_wrappers():
    """Verify padding_mode='zeros' matches float64 zero-padded bilinear sampling and Muse-Glimmer wrappers."""
    from easydel.modules.muse_glimmer.modeling_muse_glimmer import (
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )

    with pytest.raises(ValueError, match="padding_mode"):
        vision_grid_pos_embed_interpolation_indices_and_weights([(1, 4, 4)], 2, padding_mode="reflect")  # type: ignore[arg-type]

    grid_thw = np.asarray([[1, 4, 6], [2, 2, 4]], dtype=np.int64)
    side = 3
    idx_border, w_border = vision_grid_pos_embed_interpolation_indices_and_weights(
        grid_thw, side, spatial_merge_size=1, align_corners=False, padding_mode="border"
    )
    idx_zeros, w_zeros = vision_grid_pos_embed_interpolation_indices_and_weights(
        grid_thw, side, spatial_merge_size=1, align_corners=False, padding_mode="zeros"
    )
    assert idx_border.shape == idx_zeros.shape == (4 * 6 + 2 * 2 * 4, 4)
    assert w_border.dtype == w_zeros.dtype == np.float32
    # Border padding preserves sum(w)==1 at edge pixels; zeros padding drops out-of-range taps (< 1).
    np.testing.assert_allclose(w_border.sum(axis=-1), 1.0, atol=1e-6)
    assert float(w_zeros[0].sum()) < 1.0

    # Independent per-pixel float64 reference matching F.grid_sample(padding_mode="zeros")
    expected_idx = []
    expected_w = []
    for frames, height, width in grid_thw.tolist():
        frame_idx = []
        frame_w = []
        for r in range(height):
            sr = (float(r) + 0.5) * side / height - 0.5
            fr = int(np.floor(sr))
            dr = sr - fr
            for c in range(width):
                sc = (float(c) + 0.5) * side / width - 0.5
                fc = int(np.floor(sc))
                dc = sc - fc
                row_i = []
                row_w = []
                for dr_i, wr in ((0, 1.0 - dr), (1, dr)):
                    tr = fr + dr_i
                    wr_eff = wr if 0 <= tr < side else 0.0
                    for dc_i, wc in ((0, 1.0 - dc), (1, dc)):
                        tc = fc + dc_i
                        wc_eff = wc if 0 <= tc < side else 0.0
                        row_i.append(int(np.clip(tr, 0, side - 1)) * side + int(np.clip(tc, 0, side - 1)))
                        row_w.append(np.float32(wr_eff) * np.float32(wc_eff))
                frame_idx.append(row_i)
                frame_w.append(row_w)
        for _ in range(frames):
            expected_idx.extend(frame_idx)
            expected_w.extend(frame_w)

    np.testing.assert_array_equal(idx_zeros, np.asarray(expected_idx, dtype=np.int64))
    np.testing.assert_allclose(w_zeros, np.asarray(expected_w, dtype=np.float32), atol=0.0, rtol=0.0)

    # Muse-Glimmer thin wrappers preserve exact int32/float32 contract
    mg_idx, mg_w = get_vision_interpolation_indices_and_weights(grid_thw, side, spatial_merge_size=1)
    assert mg_idx.dtype == np.int32 and mg_w.dtype == np.float32
    np.testing.assert_array_equal(mg_idx, idx_zeros.astype(np.int32))
    np.testing.assert_array_equal(mg_w, w_zeros)

    mg_pos = get_vision_position_ids(grid_thw, spatial_merge_size=2)
    shared_pos = vision_grid_position_ids(grid_thw, spatial_merge_size=2)
    assert mg_pos.dtype == np.int32
    np.testing.assert_array_equal(mg_pos, shared_pos.astype(np.int32))
