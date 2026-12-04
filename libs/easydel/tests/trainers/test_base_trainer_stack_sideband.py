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

"""Host-only unit tests for heterogeneous sideband preservation in BaseTrainer._stack_per_example_outputs."""

from __future__ import annotations

import numpy as np
import pytest
from easydel.trainers.base_trainer import BaseTrainer
from easydel.trainers.prompt_transforms import GRPOPreprocessTransform
from easydel.trainers.utils import GRPODataCollatorGrain

from .test_preprocessing import TextTokenizer

pytestmark = pytest.mark.cpu_ok


def test_stack_per_example_outputs_unions_heterogeneous_sideband_keys_and_stacks_arrays():
    # Deliberately put a code_judge row FIRST (no `answer` / `verifier_kind` keys on row 0)
    # to prove keys are unioned across ALL examples rather than taking only `per_example[0].keys()`.
    per_example = [
        {
            "input_ids": np.array([[1, 2, 3, 4]], dtype=np.int32),
            "attention_mask": np.array([1, 1, 1, 1], dtype=np.int32),
            "loss_weight": 1.0,
            "pixel_values": np.ones((2, 2), dtype=np.float32),
            "task_id": "code_stdin_0",
            "stdin_tests": [{"input": "2\n", "output": "4\n"}],
            "all_none_sideband": None,
            "tools": None,
        },
        {
            "input_ids": np.array([[5, 6, 7, 8]], dtype=np.int32),
            "attention_mask": np.array([0, 1, 1, 1], dtype=np.int32),
            "loss_weight": 0.5,
            "task_id": "math_sym_1",
            "answer": r"\frac{\sqrt{3}}{2}",
            "verifier_kind": "symbolic_math",
            "all_none_sideband": None,
            "tools": [{"name": "python"}],
        },
        {
            "input_ids": np.array([[9, 10, 11, 12]], dtype=np.int32),
            "attention_mask": np.array([1, 1, 0, 0], dtype=np.int32),
            "loss_weight": 2.0,
            "task_id": "code_pytest_2",
            "test_code": "assert solve(3) == 9",
            "all_none_sideband": None,
            "tools": None,
        },
    ]

    stacked = BaseTrainer._stack_per_example_outputs(per_example)

    # Leading-dim-1 arrays concatenate; 1D arrays and numeric scalars stack cleanly.
    assert stacked["input_ids"].shape == (3, 4)
    np.testing.assert_array_equal(
        np.asarray(stacked["input_ids"]),
        np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=np.int32),
    )
    assert stacked["attention_mask"].shape == (3, 4)
    np.testing.assert_allclose(np.asarray(stacked["loss_weight"]), np.array([1.0, 0.5, 2.0], dtype=np.float32))

    # Partially-missing non-sideband tensor keys and all-None keys are still dropped.
    assert "pixel_values" not in stacked
    assert "all_none_sideband" not in stacked

    # Heterogeneous sideband keys survive across all rows with None preserved for missing rows.
    assert stacked["task_id"] == ["code_stdin_0", "math_sym_1", "code_pytest_2"]
    assert stacked["answer"] == [None, r"\frac{\sqrt{3}}{2}", None]
    assert stacked["verifier_kind"] == [None, "symbolic_math", None]
    assert stacked["stdin_tests"] == [[{"input": "2\n", "output": "4\n"}], None, None]
    assert stacked["test_code"] == [None, None, "assert solve(3) == 9"]
    assert stacked["tools"] == [None, [{"name": "python"}], None]


def test_stack_per_example_outputs_handles_empty_all_none_and_non_dict_inputs():
    assert BaseTrainer._stack_per_example_outputs([]) == {}
    assert BaseTrainer._stack_per_example_outputs([{"a": 1}, "not-a-dict"]) == {}  # type: ignore[list-item]
    assert BaseTrainer._stack_per_example_outputs([{"tools": None}, {"tools": None}]) == {}


def test_grpo_preprocess_and_grain_collator_heterogeneous_batch_survives_stacking():
    transform = GRPOPreprocessTransform(
        tokenizer=TextTokenizer(),
        max_prompt_length=None,
        skip_apply_chat_template=True,
    )
    collator = GRPODataCollatorGrain(max_prompt_length=6, pad_token_id=0)

    raw_rows = [
        {
            "prompt": "solve integral",
            "task_id": "t_math",
            "environment": "python_tir",
            "answer": r"\pi/7",
            "verifier_kind": "symbolic_math",
        },
        {
            "prompt": "read n print 2n",
            "task_id": "t_stdin",
            "environment": "code_judge",
            "stdin_tests": [{"input": "5\n", "output": "10\n"}],
        },
        {
            "prompt": "implement f(x)",
            "task_id": "t_pytest",
            "environment": "code_judge",
            "test_code": "assert f(2) == 4",
        },
    ]

    per_example = [collator(transform(row)) for row in raw_rows]
    batch = BaseTrainer._stack_per_example_outputs(per_example)

    assert batch["input_ids"].shape == (3, 6)
    assert batch["attention_mask"].shape == (3, 6)
    assert batch["task_id"] == ["t_math", "t_stdin", "t_pytest"]
    assert batch["environment"] == ["python_tir", "code_judge", "code_judge"]
    assert batch["answer"] == [r"\pi/7", None, None]
    assert batch["verifier_kind"] == ["symbolic_math", None, None]
    assert batch["stdin_tests"] == [None, [{"input": "5\n", "output": "10\n"}], None]
    assert batch["test_code"] == [None, None, "assert f(2) == 4"]
