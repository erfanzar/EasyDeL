from __future__ import annotations

import json
from collections.abc import Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from easydel.data.core.protocols import ShardedDataSource
from easydel.data.execution.save import save_dataset


class MemoryShardedSource(ShardedDataSource[dict]):
    def __init__(self, rows: list[dict]):
        self._rows = rows

    @property
    def shard_names(self) -> Sequence[str]:
        return ["memory"]

    def num_shards(self) -> int:
        return 1

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        if shard_name != "memory":
            raise KeyError(shard_name)
        yield from self._rows


def test_parquet_save_json_encodes_tools_with_mixed_nested_scalars(tmp_path):
    rows = [
        {
            "input_ids": [1, 2],
            "attention_mask": [1, 1],
            "tools": [{"function": {"parameters": {"properties": {"limit": {"default": 20}}}}}],
        },
        {
            "input_ids": [3, 4],
            "attention_mask": [1, 1],
            "tools": [{"function": {"parameters": {"properties": {"limit": {"default": "20"}}}}}],
        },
    ]

    stats = save_dataset(
        MemoryShardedSource(rows),
        str(tmp_path),
        format="parquet",
        max_shard_size="10MB",
        compression=None,
    )

    assert stats.num_examples == 2
    table = pq.read_table(stats.output_paths[0])
    assert table.schema.field("input_ids").type.value_type.bit_width == 32
    assert pa.types.is_string(table.schema.field("tools").type)

    tools = table.column("tools").to_pylist()
    assert json.loads(tools[0])[0]["function"]["parameters"]["properties"]["limit"]["default"] == 20
    assert json.loads(tools[1])[0]["function"]["parameters"]["properties"]["limit"]["default"] == "20"


def test_parquet_save_reports_scalar_column_name_on_arrow_conversion_error(tmp_path):
    rows = [
        {"input_ids": [1], "source_id": 20},
        {"input_ids": [2], "source_id": "20"},
    ]

    with pytest.raises(ValueError, match="source_id"):
        save_dataset(
            MemoryShardedSource(rows),
            str(tmp_path),
            format="parquet",
            max_shard_size="10MB",
            compression=None,
        )


def test_push_to_hub_uses_epath_for_local_and_gcs_uris(monkeypatch, tmp_path):
    import contextlib
    import io
    import sys
    import types

    from easydel.data.core.config import SaveStageConfig
    from easydel.data.execution.save import SaveStage, WriteStats

    uploaded: list[tuple[str, str, str]] = []

    class FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def create_repo(self, **kwargs):
            return None

        def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type):
            uploaded.append((path_in_repo, repo_id, repo_type))

    class FakePath:
        def __init__(self, raw):
            self._raw = str(raw)

        @property
        def name(self) -> str:
            return self._raw.rstrip("/").rsplit("/", 1)[-1]

    seen_epath_args: list[str] = []

    def fake_epath(raw):
        seen_epath_args.append(str(raw))
        return FakePath(raw)

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = FakeHfApi
    fake_eformer_paths = types.ModuleType("eformer.paths")
    fake_eformer_paths.ePath = fake_epath
    fake_fsspec = types.ModuleType("fsspec")
    fake_fsspec.open = lambda path, mode="rb": contextlib.nullcontext(io.BytesIO(b"data"))

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "eformer.paths", fake_eformer_paths)
    monkeypatch.setitem(sys.modules, "fsspec", fake_fsspec)

    local_shard = str(tmp_path / "shard-00000.parquet")
    gcs_shard = "gs://my-bucket/exports/shard-00001.parquet"
    stage = SaveStage(SaveStageConfig(output_dir=str(tmp_path), push_to_hub=True, hub_repo_id="org/ds"))
    stage._push_to_hub(str(tmp_path), "train", WriteStats(output_paths=[local_shard, gcs_shard]))

    assert seen_epath_args == [local_shard, gcs_shard]
    assert uploaded == [
        ("train/shard-00000.parquet", "org/ds", "dataset"),
        ("train/shard-00001.parquet", "org/ds", "dataset"),
    ]
