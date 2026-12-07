"""Regression tests for lazy split streaming and zero-copy host-sharding conversion."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from easydel.utils.parameters_transformation import StateDictConverter, TensorConverter

pytestmark = pytest.mark.cpu_ok


class _NoFloatUpcastProxy:
    """Proxy around a real torch.Tensor that fails if ``.float()`` is called."""

    def __init__(self, tensor):
        self._tensor = tensor

    @property
    def dtype(self):
        return self._tensor.dtype

    @property
    def shape(self):
        return self._tensor.shape

    def detach(self):
        return self

    def cpu(self):
        return self

    def is_contiguous(self):
        return self._tensor.is_contiguous()

    def contiguous(self):
        return _NoFloatUpcastProxy(self._tensor.contiguous())

    def view(self, dtype):
        return self._tensor.view(dtype)

    def float(self):
        raise AssertionError("bf16/fp8 conversion must not upcast to float32")


def test_multi_split_streams_one_shard_at_a_time_to_host_shard_fns(monkeypatch):
    torch = pytest.importorskip("torch")
    bf16_np = np.dtype(jax.numpy.bfloat16)

    num_shards = 6
    rows_per_shard = 4
    cols = 8
    source = (
        torch.arange(num_shards * rows_per_shard * cols, dtype=torch.float32)
        .reshape(num_shards * rows_per_shard, cols)
        .to(torch.bfloat16)
    )

    events: list[tuple[str, int]] = []
    received_types: list[type] = []
    received_dtypes: list[np.dtype] = []

    def _make_splitter(shard_idx: int, start: int, stop: int):
        def _split(tensor):
            events.append(("split", shard_idx))
            return tensor[start:stop]

        return _split

    prefix = "model.language_model.layers.1.ple.ple_embedding"
    rules = {
        f"{prefix}.ngram_embedding.weight$": {
            "splits": [
                {
                    "name": f"{prefix}.shards.{i}",
                    "spliter": _make_splitter(i, i * rows_per_shard, (i + 1) * rows_per_shard),
                }
                for i in range(num_shards)
            ],
            "inverse_spliter": lambda torch_mod, *shards: torch_mod.cat(list(shards), dim=0),
        }
    }

    def _make_shard_fn(shard_idx: int):
        def _shard(arr):
            events.append(("shard", shard_idx))
            received_types.append(type(arr))
            received_dtypes.append(arr.dtype)
            return ("sharded", shard_idx, arr.copy())

        _shard._accepts_host_array = True  # type: ignore[attr-defined]
        return _shard

    shard_fns = {
        ("model", "language_model", "layers", 1, "ple", "ple_embedding", "shards", i): _make_shard_fn(i)
        for i in range(num_shards)
    }

    def _forbid_device0_array(*args, **kwargs):
        pytest.fail("Host-aware shard_fns must not allocate an unsharded device-0 array via jnp.array")

    monkeypatch.setattr(jax, "local_device_count", lambda: 0)
    monkeypatch.setattr(jax.numpy, "array", _forbid_device0_array)

    state_dict = {f"{prefix}.ngram_embedding.weight": source}
    converted = StateDictConverter.huggingface_to_easydel(
        state_dict,
        dtype=jax.numpy.bfloat16,
        shard_fns=shard_fns,
        reform_param=rules,
        remove_state_dict=True,
        verbose=False,
    )

    expected_events = [item for i in range(num_shards) for item in (("split", i), ("shard", i))]
    assert events == expected_events
    assert state_dict == {}
    assert all(t is np.ndarray for t in received_types)
    assert all(dt == bf16_np for dt in received_dtypes)

    shards_tree = converted["model"]["language_model"]["layers"][1]["ple"]["ple_embedding"]["shards"]
    expected_bits = source.view(torch.int16).numpy().view(np.uint16)
    for i in range(num_shards):
        tag, idx, arr = shards_tree[i]
        assert (tag, idx) == ("sharded", i)
        np.testing.assert_array_equal(
            arr.view(np.uint16),
            expected_bits[i * rows_per_shard : (i + 1) * rows_per_shard],
        )


def test_convert_pytorch_to_np_bf16_avoids_float32_upcast_and_handles_noncontiguous():
    torch = pytest.importorskip("torch")
    bf16_np = np.dtype(jax.numpy.bfloat16)

    raw = torch.tensor(
        [[0.0, -1.5, 3.25, 1e-3], [42.0, -0.0625, 1024.0, -7.5]],
        dtype=torch.bfloat16,
    )
    transposed = raw.permute(1, 0)
    assert not transposed.is_contiguous()

    for tensor in (raw, transposed):
        expected_bits = tensor.contiguous().view(torch.int16).numpy().view(np.uint16)

        arr = TensorConverter.convert_pytorch_to_np(_NoFloatUpcastProxy(tensor), jax.numpy.bfloat16)
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == bf16_np
        assert arr.shape == tuple(tensor.shape)
        np.testing.assert_array_equal(arr.view(np.uint16), expected_bits)

        arr_str_dtype = TensorConverter.convert_pytorch_to_np(_NoFloatUpcastProxy(tensor), "bfloat16")
        assert arr_str_dtype.dtype == bf16_np
        np.testing.assert_array_equal(arr_str_dtype.view(np.uint16), expected_bits)

        preserved = TensorConverter.to_np_preserving_dtype(_NoFloatUpcastProxy(tensor))
        assert isinstance(preserved, np.ndarray)
        assert preserved.dtype == bf16_np
        np.testing.assert_array_equal(preserved.view(np.uint16), expected_bits)


def test_preserve_dtype_float8_rule_streams_host_array_without_upcast(monkeypatch):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("PyTorch build does not support float8_e4m3fn")

    fp8_np = np.dtype(jax.numpy.float8_e4m3fn)
    shard_tensor = torch.tensor([[0.5, -1.0, 2.0, 0.25]], dtype=torch.float32).to(torch.float8_e4m3fn)
    expected_bits = shard_tensor.view(torch.uint8).numpy()

    rules = {
        "ple_embedding.ngram_embedding.shard_0.weight$": {
            "splits": [{"name": "ple_embedding.shards.0", "spliter": lambda t: t}],
            "inverse_spliter": lambda shard: shard,
            "preserve_dtype": True,
        }
    }

    captured = {}

    def _shard(arr):
        captured["type"] = type(arr)
        captured["dtype"] = arr.dtype
        captured["bits"] = arr.view(np.uint8).copy()
        return ("sharded_fp8", arr.shape)

    _shard._accepts_host_array = True  # type: ignore[attr-defined]

    def _forbid_jnp(*args, **kwargs):
        pytest.fail("preserve_dtype host-aware shard_fn must not allocate unsharded JAX arrays")

    monkeypatch.setattr(jax, "local_device_count", lambda: 0)
    monkeypatch.setattr(jax.numpy, "array", _forbid_jnp)
    monkeypatch.setattr(jax.numpy, "asarray", _forbid_jnp)

    converted = StateDictConverter.huggingface_to_easydel(
        {"ple_embedding.ngram_embedding.shard_0.weight": shard_tensor},
        dtype=jax.numpy.bfloat16,
        shard_fns={("ple_embedding", "shards", 0): _shard},
        reform_param=rules,
        verbose=False,
    )

    assert converted["ple_embedding"]["shards"][0] == ("sharded_fp8", (1, 4))
    assert captured["type"] is np.ndarray
    assert captured["dtype"] == fp8_np
    np.testing.assert_array_equal(captured["bits"], expected_bits)


def test_host_shard_fns_respects_monkeypatched_converter_hooks(monkeypatch):
    sentinel = object()
    called_with = []

    def _custom_convert(tensor, dtype):
        called_with.append((tensor, dtype))
        return sentinel

    def _shard(arr):
        return ("sharded", arr)

    _shard._accepts_host_array = True  # type: ignore[attr-defined]

    monkeypatch.setattr(jax, "local_device_count", lambda: 0)
    monkeypatch.setattr(TensorConverter, "convert_pytorch_to_jnp", _custom_convert)

    payload = object()
    converted = StateDictConverter.huggingface_to_easydel(
        {"bias": payload},
        dtype=jax.numpy.bfloat16,
        shard_fns={("bias",): _shard},
        verbose=False,
    )
    assert called_with == [(payload, jax.numpy.bfloat16)]
    assert converted["bias"] == ("sharded", sentinel)


def test_non_host_aware_shard_fn_still_uses_jnp_and_streams_splits(monkeypatch):
    torch = pytest.importorskip("torch")
    events: list[str] = []

    def _fake_jnp_array(arr, dtype=None):
        events.append("jnp.array")
        return ("jnp_stub", np.asarray(arr, dtype=np.dtype(jax.numpy.dtype(dtype))))

    rules = {
        "table.weight$": {
            "splits": [
                {"name": "table.shards.0", "spliter": lambda t: (events.append("split0"), t[:2])[1]},
                {"name": "table.shards.1", "spliter": lambda t: (events.append("split1"), t[2:])[1]},
            ],
            "inverse_spliter": lambda torch_mod, *shards: torch_mod.cat(list(shards), dim=0),
        }
    }

    def _custom_shard(arr):
        events.append("shard")
        assert isinstance(arr, tuple) and arr[0] == "jnp_stub"
        return arr

    monkeypatch.setattr(jax, "local_device_count", lambda: 0)
    monkeypatch.setattr(jax.numpy, "array", _fake_jnp_array)

    StateDictConverter.huggingface_to_easydel(
        {"table.weight": torch.ones((4, 2), dtype=torch.bfloat16)},
        dtype=jax.numpy.bfloat16,
        shard_fns={("table", "shards", 0): _custom_shard, ("table", "shards", 1): _custom_shard},
        reform_param=rules,
        verbose=False,
    )
    assert events == ["split0", "jnp.array", "shard", "split1", "jnp.array", "shard"]


def test_remove_state_dict_pops_keys_incrementally_during_conversion(monkeypatch):
    torch = pytest.importorskip("torch")
    observed_remaining: dict[str, set[str]] = {}
    state_dict = {
        "a.bias": torch.ones((2,), dtype=torch.bfloat16),
        "b.bias": torch.zeros((2,), dtype=torch.bfloat16),
    }

    def _make_shard(name: str):
        def _shard(arr):
            observed_remaining[name] = set(state_dict.keys())
            return arr

        _shard._accepts_host_array = True  # type: ignore[attr-defined]
        return _shard

    monkeypatch.setattr(jax, "local_device_count", lambda: 0)
    StateDictConverter.huggingface_to_easydel(
        state_dict,
        dtype=jax.numpy.bfloat16,
        shard_fns={("a", "bias"): _make_shard("a"), ("b", "bias"): _make_shard("b")},
        remove_state_dict=True,
        verbose=False,
    )

    assert observed_remaining["a"] == {"b.bias"}
    assert observed_remaining["b"] == set()
    assert state_dict == {}
