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

"""Runner execution-manager lifecycle and pipeline-plan validation."""

from __future__ import annotations

import typing as tp

from eformer.loggings import get_logger

from .execution_manager import ExecutionManager
from .pipeline_plan import PipelineInferencePlan

logger = get_logger("eSurge-PipelineExecutionManager")


class RunnerExecutionManager(ExecutionManager):
    """Execution manager with an idempotent KV-cache allocation boundary."""

    def execute_model(
        self,
        num_tokens: int,
        padded_num_reqs: int,
        inputs: tp.Any,
        use_pipeline_runtime: bool = True,
        decode_only: bool = False,
    ) -> tp.Any:
        """Run the model step and record the executed request bucket."""
        kwargs: dict[str, tp.Any] = dict(
            num_tokens=num_tokens,
            padded_num_reqs=padded_num_reqs,
            inputs=inputs,
            use_pipeline_runtime=use_pipeline_runtime,
        )
        if decode_only:
            kwargs["decode_only"] = True
        output = super().execute_model(**kwargs)
        self._last_model_request_bucket = int(padded_num_reqs)
        return output

    def hidden_state_layout(
        self, hidden_states: tp.Any, *, num_tokens: int, padded_num_reqs: int
    ) -> tp.Literal["tokens", "requests"]:
        """Return ``"tokens"`` or ``"requests"`` for the executed bucket without reading device data."""
        hidden_len = int(hidden_states.shape[0])
        executor = self._model_executor
        if executor._uses_mpmd_mesh():
            model_request_bucket = int(getattr(self, "_last_model_request_bucket", padded_num_reqs))
            fused_key = (int(num_tokens), model_request_bucket, "model_step", executor._compile_mode())
            if hidden_len == model_request_bucket and fused_key in executor._cache:
                return "requests"
            if hidden_len == int(num_tokens):
                return "tokens"
        else:
            token_rows = hidden_len == int(num_tokens)
            request_rows = hidden_len == int(padded_num_reqs)
            if token_rows != request_rows:
                return "tokens" if token_rows else "requests"
            if token_rows:
                return "tokens" if 0 < int(num_tokens) <= self.full_hidden_state_max_tokens else "requests"
        raise ValueError("Hidden output does not match the executed token or request bucket.")

    def initialize_kv_cache(self, *, quantizer: tp.Any, masking_details: tp.Any = None) -> tp.Any:
        """Return existing cache pages or allocate them through bounded retries."""
        if self.kv_pages is None:
            self.kv_pages = self._init_operations_cache_with_retry(quantizer=quantizer, masking_details=masking_details)
        return self.kv_pages


class PipelineExecutionManager(RunnerExecutionManager):
    """:class:`ExecutionManager` specialization requiring an enabled PP plan."""

    def __init__(self, *args: tp.Any, pipeline_plan: PipelineInferencePlan | None = None, **kwargs: tp.Any) -> None:
        """Validate ``pipeline_plan``, log topology, and initialize the base manager.

        Raises:
            ValueError: If ``pipeline_plan`` is ``None`` or not enabled.
        """
        if pipeline_plan is None or not pipeline_plan.is_enabled:
            raise ValueError("PipelineExecutionManager requires an enabled PipelineInferencePlan.")
        logger.info(
            "Using true PP eSurge execution path: mpmd_dim=%s final_stage=%s max_stage_cache_layers=%s",
            pipeline_plan.mpmd_dim,
            pipeline_plan.final_stage,
            pipeline_plan.max_stage_cache_layers,
        )
        super().__init__(*args, pipeline_plan=pipeline_plan, **kwargs)
