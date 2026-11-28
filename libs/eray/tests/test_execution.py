# Copyright 2026 The EasyDeL/eray Author @erfanzar (Erfan Zare Chavoshi).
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

"""Tests for eray.execution — executor, decorators, remote."""

from eray.execution.decorators import (
    autoscale_execute,
    autoscale_execute_resumable,
    execute,
    execute_resumable,
)
from eray.execution.executor import (
    ENV_CALL_INDEX,
    ENV_CALL_SLICE,
    MEGASCALE_DEFAULT_PORT,
    RayExecutor,
    resolve_maybe_refs,
)
from eray.execution.remote import device_remote


class TestConstants:
    def test_env_vars(self):
        assert ENV_CALL_INDEX == "EXECUTOR_CALL_INDEX"
        assert ENV_CALL_SLICE == "EXECUTOR_CALL_SLICE"

    def test_megascale_port(self):
        assert MEGASCALE_DEFAULT_PORT == 8081


class TestResolveMaybeRefs:
    def test_passthrough_non_refs(self):
        result = resolve_maybe_refs([1, 2, 3])
        assert result == [1, 2, 3]

    def test_passthrough_empty(self):
        result = resolve_maybe_refs([])
        assert result == []


class TestRayExecutor:
    def test_has_execute(self):
        assert hasattr(RayExecutor, "execute")

    def test_has_execute_resumable(self):
        assert hasattr(RayExecutor, "execute_resumable")

    def test_has_autoscale_execute(self):
        assert hasattr(RayExecutor, "autoscale_execute")

    def test_has_autoscale_execute_resumable(self):
        assert hasattr(RayExecutor, "autoscale_execute_resumable")


class TestDecorators:
    def test_execute_is_callable(self):
        assert callable(execute)

    def test_execute_resumable_is_callable(self):
        assert callable(execute_resumable)

    def test_autoscale_execute_is_callable(self):
        assert callable(autoscale_execute)

    def test_autoscale_execute_resumable_is_callable(self):
        assert callable(autoscale_execute_resumable)

    def test_device_remote_is_callable(self):
        assert callable(device_remote)

    def test_decorators_dispatch_and_preserve_metadata(self, monkeypatch):
        from eray.resources.configs import CpuAcceleratorConfig

        cfg = CpuAcceleratorConfig(core_count=2)
        for dec, method_name in (
            (execute, "execute"),
            (execute_resumable, "execute_resumable"),
            (autoscale_execute, "autoscale_execute"),
            (autoscale_execute_resumable, "autoscale_execute_resumable"),
        ):
            recorded = {}

            def _fake_method(*, _name=method_name, _rec=recorded, **kwargs):
                _rec["method"] = _name
                _rec["kwargs"] = kwargs
                return f"ok:{_name}"

            monkeypatch.setattr(RayExecutor, method_name, staticmethod(_fake_method))

            def sample_task():
                """Sample docstring."""

            wrapped = dec(cfg)(sample_task)
            assert wrapped.__name__ == "sample_task"
            assert wrapped.__doc__ == "Sample docstring."
            assert wrapped.__wrapped__ is sample_task
            assert wrapped(extra=42) == f"ok:{method_name}"
            assert recorded["method"] == method_name
            assert recorded["kwargs"] == {"remote_fn": sample_task, "accelerator_config": cfg, "extra": 42}


class TestTpuRemoteManagerDispatch:
    def test_dispatch_to_hosts_sync_and_async_flatten_modes(self, monkeypatch):
        from types import SimpleNamespace

        import eray.execution.remote as remote_module
        from eray.execution.remote import TpuRemoteManager, _BoundRemoteClass, _RemoteFunctionWrapper

        calls = []

        class FakeHost:
            def __init__(self, tag):
                self.tag = tag
                self.run_remote_fn = SimpleNamespace(remote=self._remote)

            def _remote(self, fn, **kwargs):
                calls.append((self.tag, fn, kwargs))
                return f"outer:{self.tag}:{kwargs['env']['EXECUTOR_CALL_INDEX']}"

        mgr = TpuRemoteManager(tpu_version="v4-8", pod_count=2)
        mgr._members = [object(), object()]
        mgr._per_slice_envs = [{"SLICE": "0"}, {"SLICE": "1"}]
        mgr._host_handles_by_slice = [[FakeHost("s0h0"), FakeHost("s0h1")], [FakeHost("s1h0")]]

        def fake_ray_get(refs):
            return [r.replace("outer:", "inner:") if r.startswith("outer:") else f"val:{r}" for r in refs]

        monkeypatch.setattr(remote_module.ray, "get", fake_ray_get)

        def fn(x):
            return x

        assert mgr.run_function(fn, 7, flatten=True, k=1) == [
            "val:inner:s0h0:0",
            "val:inner:s0h1:1",
            "val:inner:s1h0:0",
        ]
        assert mgr.run_function(fn, 7, flatten=False) == [
            ["val:inner:s0h0:0", "val:inner:s0h1:1"],
            ["val:inner:s1h0:0"],
        ]

        wrapped_fn = _RemoteFunctionWrapper(mgr, flatten=False)(fn)
        assert wrapped_fn.remote(7) == [
            ["inner:s0h0:0", "inner:s0h1:1"],
            ["inner:s1h0:0"],
        ]

        class Worker:
            def __init__(self, base):
                self.base = base

            def add(self, delta):
                return self.base + delta

        bound = _BoundRemoteClass(mgr, Worker, (10,), {}, flatten=True)
        assert bound.add.remote(5) == ["inner:s0h0:0", "inner:s0h1:1", "inner:s1h0:0"]
        assert remote_module._class_method_entry(Worker, (10,), {}, "add", (5,), {}) == 15
        assert calls[0][2]["f_args"] == (7,)
        assert calls[0][2]["f_kwargs"] == {"k": 1}
