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

"""Tests for eray.pool — actor pool management classes."""

from types import SimpleNamespace

import eray.pool.base as pool_base
import pytest
import requests
from eray.pool.base import (
    ActorPoolMember,
    InsufficientSlicesError,
    ResourcePoolManager,
    _ActorPoolMixin,
    _is_node_preempted,
)
from eray.pool.device_host import DeviceHostActor
from eray.pool.slice import SliceActor, SlicePoolManager


class TestInsufficientSlicesError:
    def test_is_runtime_error(self):
        assert issubclass(InsufficientSlicesError, RuntimeError)

    def test_can_raise(self):
        with pytest.raises(InsufficientSlicesError, match="no slices"):
            raise InsufficientSlicesError("no slices available")


class TestActorPoolMember:
    pass  # frozen dataclass — construction needs an actor handle, tested in integration


class TestIsNodePreempted:
    def test_returns_true_only_on_200_true(self, monkeypatch):
        monkeypatch.setattr(pool_base.requests, "get", lambda *a, **k: SimpleNamespace(status_code=200, text="TRUE\n"))
        assert _is_node_preempted() is True

        monkeypatch.setattr(pool_base.requests, "get", lambda *a, **k: SimpleNamespace(status_code=200, text="FALSE"))
        assert _is_node_preempted() is False

        monkeypatch.setattr(pool_base.requests, "get", lambda *a, **k: SimpleNamespace(status_code=404, text="TRUE"))
        assert _is_node_preempted() is False

    def test_request_exception_returns_false(self, monkeypatch):
        def boom(*a, **k):
            raise requests.ConnectionError("off-gcp")

        monkeypatch.setattr(pool_base.requests, "get", boom)
        assert _is_node_preempted() is False


class TestActorPoolMixin:
    def test_prunes_unhealthy_timeout_and_exception_members(self, monkeypatch):
        killed = []

        class FakeActor:
            def __init__(self, ref_id):
                self.ref_id = ref_id
                self.healthy = SimpleNamespace(remote=lambda: self.ref_id)
                self.shutdown = SimpleNamespace(remote=lambda: f"shutdown-{self.ref_id}")

        class DummyPool(_ActorPoolMixin[str]):
            def __init__(self, members):
                self._actor_pool = list(members)

            def _add_members_to_actor_pool(self, desired_num_actors: int) -> None:
                pass

        good = ActorPoolMember(FakeActor("ok"), "good")
        bad = ActorPoolMember(FakeActor("bad"), "bad")
        err = ActorPoolMember(FakeActor("err"), "err")
        slow = ActorPoolMember(FakeActor("slow"), "slow")
        pool = DummyPool([good, bad, err, slow])

        def fake_wait(refs, **kwargs):
            return [r for r in refs if r != "slow"], [r for r in refs if r == "slow"]

        def fake_get(ref, **kwargs):
            if ref == "ok":
                return True
            if ref == "bad":
                return False
            raise RuntimeError("dead actor")

        monkeypatch.setattr(pool_base.ray, "wait", fake_wait)
        monkeypatch.setattr(pool_base.ray, "get", fake_get)
        monkeypatch.setattr(pool_base.ray, "kill", lambda actor, **k: killed.append(actor.ref_id))

        pool._remove_unhealthy_members_from_actor_pool()
        assert pool.get_all_pool_members() == [good]
        assert killed == ["bad", "err", "slow"]

        pool.drain_actor_pool()
        assert pool.get_all_pool_members() == []
        assert killed == ["bad", "err", "slow", "ok"]

    def test_slice_actor_inherits_mixin_methods(self):
        for attr in (
            "get_all_actors_in_pool",
            "get_all_pool_members",
            "drain_actor_pool",
            "is_being_preempted",
        ):
            assert hasattr(SliceActor, attr)


class TestResourcePoolManager:
    def test_has_methods(self):
        assert issubclass(ResourcePoolManager, _ActorPoolMixin)
        assert hasattr(ResourcePoolManager, "drain_actor_pool")
        assert hasattr(ResourcePoolManager, "_scale_actor_pool")
        assert hasattr(ResourcePoolManager, "get_all_actors_in_pool")
        assert hasattr(ResourcePoolManager, "get_all_pool_members")


class TestDeviceHostActor:
    def test_has_methods(self):
        assert hasattr(DeviceHostActor, "run_remote_fn")
        assert hasattr(DeviceHostActor, "healthy")
        assert hasattr(DeviceHostActor, "cancel_current")
        assert hasattr(DeviceHostActor, "shutdown")
        assert hasattr(DeviceHostActor, "get_info")


class TestSlicePoolManager:
    def test_has_methods(self):
        assert hasattr(SlicePoolManager, "scale_multislice")
        assert hasattr(SlicePoolManager, "prepare_all_slices")
        assert hasattr(SlicePoolManager, "execute_on_each_slice")
