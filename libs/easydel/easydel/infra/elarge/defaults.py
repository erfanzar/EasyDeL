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

"""Default configuration values for ELM (EasyDeL Large Model)."""

from __future__ import annotations

import pathlib

from .types import eLMConfig

DEFAULTS: eLMConfig = {
    "loader": {"dtype": "bf16", "param_dtype": "bf16", "verbose": True},
    "sharding": {
        "axis_dims": (1, 1, 1, 1, -1, 1),
        "axis_names": ("pp", "dp", "fsdp", "ep", "tp", "sp"),
        "auto_shard_model": True,
        "use_ring_of_experts": False,
        "fsdp_is_ep_bound": True,
        "sp_is_ep_bound": False,
    },
    "quantization": {
        "group_size": 128,
        "apply_quantization": False,
        "linear_pattern": None,
        "linear_group_size": None,
        "use_qmm_best_config": False,
        "qmm_platform_override": None,
        "qmm_tpu_path_override": None,
    },
    "base_config": {"values": {}},
    "esurge": {
        "runtime": {
            "min_input_pad": 16,
            "max_num_seqs": 32,
            "enable_window_aware_runtime_cap": False,
            "runner_verbose": False,
        },
        "cache": {
            "hbm_utilization": 0.80,
            "page_size": 128,
            "enable_prefix_caching": True,
        },
        "parsing": {
            "extra_stops": None,
        },
    },
    "mixture": {
        "cache_dir": f"{pathlib.Path.home()}/.cache/easydel",
        "streaming": True,
        "text_target_field": "text",
        "image_target_field": "image",
        "batch_size": 1,
        "shuffle_buffer_size": 1000,
        "seed": 42,
        "use_fast_loader": True,
        "num_workers": 4,
        "prefetch_size": 10,
        "enable_caching": True,
    },
}
