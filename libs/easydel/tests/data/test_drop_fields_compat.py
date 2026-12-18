"""Regression coverage for the ``_DropFieldsShardedSource`` compatibility wrapper.

The private pipeline wrapper is a constructor adapter over the shared
:meth:`~easydel.data.core.protocols.ShardedDataSource.drop_fields`
implementation. These tests pin its observable behaviour.
"""

from collections.abc import Iterator, Sequence

import pytest
from easydel.data.core.protocols import ShardedDataSource
from easydel.data.execution.pipeline import _DropFieldsShardedSource

pytestmark = pytest.mark.cpu_ok


class _Rows(ShardedDataSource):
    """Minimal in-memory source with two shards."""

    def __init__(self, rows: list[dict]):
        self._rows = rows

    @property
    def shard_names(self) -> Sequence[str]:
        return ["s0", "s1"]

    def num_shards(self) -> int:
        return 2

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        index = int(shard_name[1:])
        yield from self._rows[index::2]

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        yield from list(self.open_shard(shard_name))[row:]

    def __len__(self) -> int:
        return len(self._rows)


def test_compat_wrapper_matches_shared_drop_fields_behaviour():
    rows = [{"id": i, "x": "drop-me", "text": f"row-{i}"} for i in range(6)]
    source = _Rows(rows)
    wrapped = _DropFieldsShardedSource(source, frozenset({"x"}))
    shared = source.drop_fields(["x"])

    assert wrapped.shard_names == shared.shard_names == ["s0", "s1"]
    assert wrapped.num_shards() == shared.num_shards() == 2
    assert len(wrapped) == len(shared) == 6
    for shard in wrapped.shard_names:
        expected = [{"id": row["id"], "text": row["text"]} for row in rows if rows.index(row) % 2 == int(shard[1:])]
        assert list(wrapped.open_shard(shard)) == expected
        assert list(wrapped.open_shard(shard)) == list(shared.open_shard(shard))
        assert list(wrapped.open_shard_at_row(shard, 1)) == expected[1:]


def test_compat_wrapper_never_mutates_caller_rows():
    row = {"id": 1, "x": 2}
    wrapped = _DropFieldsShardedSource(_Rows([row]), ["x", "absent-key"])
    assert list(wrapped.open_shard("s0")) == [{"id": 1}]
    assert row == {"id": 1, "x": 2}


def test_compat_wrapper_forwards_metadata_exactness_flag():
    exact = _Rows([{"id": 1}])
    assert _DropFieldsShardedSource(exact, ["x"]).delivers_all_metadata_rows is True

    class Inexact(_Rows):
        @property
        def delivers_all_metadata_rows(self) -> bool:
            return False

    assert _DropFieldsShardedSource(Inexact([{"id": 1}]), ["x"]).delivers_all_metadata_rows is False


def test_dataclass_transforms_are_hashable_immutable_and_generator_safe():
    import dataclasses
    import pickle

    from easydel.data.transforms.base import ChainedTransform
    from easydel.data.transforms.field_ops import (
        AddField,
        CombineFields,
        DropFields,
        ExtractField,
        RenameFields,
        SelectFields,
    )
    from easydel.data.transforms.filter_ops import FilterByField, FilterNonEmpty, FilterTransform
    from easydel.data.transforms.map_ops import MapField, MapTransform

    sf1 = SelectFields(["a", "b"])
    sf2 = SelectFields(["b", "a"])
    assert sf1 == sf2
    assert hash(sf1) == hash(sf2)
    assert pickle.loads(pickle.dumps(sf1)) == sf1
    with pytest.raises(dataclasses.FrozenInstanceError):
        sf1.fields = ["x"]  # type: ignore[misc]
    assert dataclasses.replace(SelectFields(k for k in ["a", "b"]))({"a": 1, "b": 2, "c": 3}) == {"a": 1, "b": 2}

    df1 = DropFields(["a", "b"])
    df2 = DropFields(["b", "a"])
    assert df1 == df2
    assert hash(df1) == hash(df2)
    assert dataclasses.replace(DropFields(k for k in ["a"]))({"a": 1, "b": 2}) == {"b": 2}

    mf1 = MapField("x", str.upper, None)
    mf2 = MapField("x", str.upper, "x")
    assert mf1 == mf2
    assert hash(mf1) == hash(mf2)
    assert dataclasses.replace(mf1, output_field="y")({"x": "hi"}) == {"x": "hi", "y": "HI"}

    for transform in (
        ChainedTransform([]),
        RenameFields({"a": "b"}),
        ExtractField("a", "b", default=[]),
        CombineFields(["a"], "b"),
        AddField("a", {"k": 1}),
        FilterTransform(bool),
        FilterByField("a", bool),
        FilterNonEmpty(["a"]),
        MapTransform(dict),
    ):
        hash(transform)


def test_delegating_source_blocks_len_and_estimated_length_on_filtering():
    from easydel.data.execution.pipeline import _ParallelTransformedShardedSource
    from easydel.data.transforms.filter_ops import FilterTransform

    class _EstimatedRows(_Rows):
        @property
        def estimated_length(self) -> int:
            return len(self._rows)

    source = _EstimatedRows([{"id": i} for i in range(6)])
    filtered = source.filter(lambda row: row["id"] % 2 == 0)
    assert filtered.estimated_length is None
    with pytest.raises(TypeError):
        len(filtered)

    parallel = _ParallelTransformedShardedSource(source, FilterTransform(lambda row: row["id"] % 2 == 0), num_workers=1)
    assert parallel.estimated_length is None
    with pytest.raises(TypeError):
        len(parallel)

    renamed = source.rename_fields({"id": "k"})
    assert renamed.estimated_length == 6
    assert len(renamed) == 6


def test_json_sharded_source_clamps_negative_open_shard_at_row(tmp_path):
    import json

    from easydel.data.sources.base import JsonShardedSource

    list_path = tmp_path / "list.json"
    obj_path = tmp_path / "obj.json"
    list_path.write_text(json.dumps([{"id": 0}, {"id": 1}, {"id": 2}]))
    obj_path.write_text(json.dumps({"id": 99}))

    assert list(JsonShardedSource(str(list_path), jsonl=False).open_shard_at_row(str(list_path), -1)) == [
        {"id": 0},
        {"id": 1},
        {"id": 2},
    ]
    assert list(JsonShardedSource(str(obj_path), jsonl=False).open_shard_at_row(str(obj_path), -1)) == [{"id": 99}]
