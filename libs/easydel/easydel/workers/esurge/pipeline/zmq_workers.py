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

"""ZeroMQ REQ-socket client for the tokenizer worker."""

from __future__ import annotations

from easydel.workers._zmq_rpc import ZmqRpcClient

_BATCH_MAX_PROMPTS = 64
_BATCH_MAX_CHARS = 4_000_000


def _prompt_chunks(prompts: list[str]) -> list[list[str]]:
    """Split ``prompts``, in order, into chunks within ``_BATCH_MAX_PROMPTS`` and ``_BATCH_MAX_CHARS``."""
    chunks: list[list[str]] = []
    current: list[str] = []
    size = 0
    for prompt in prompts:
        if current and (len(current) >= _BATCH_MAX_PROMPTS or size + len(prompt) > _BATCH_MAX_CHARS):
            chunks.append(current)
            current, size = [], 0
        current.append(prompt)
        size += len(prompt)
    if current:
        chunks.append(current)
    return chunks


class TokenizerWorkerClient(ZmqRpcClient):
    """Thread-safe ZMQ client for the bundled HuggingFace ``AutoTokenizer`` worker."""

    def __init__(self, endpoint: str, request_timeout: float = 30.0):
        """Connect to the tokenizer worker with a bounded request deadline in seconds."""
        super().__init__(endpoint, request_timeout=request_timeout, worker_name="Tokenizer worker")

    def tokenize(self, request_id: str, prompt: str) -> list[int]:
        """Encode one text prompt into a flat token-id list."""
        return self._call("tokenize", request_id=request_id, prompt=prompt)["tokens"]

    def tokenize_batch(self, prompts: list[str]) -> list[list[int]]:
        """Encode several prompts, in order, in size-bounded round trips."""
        tokens: list[list[int]] = []
        for chunk in _prompt_chunks(prompts):
            batch = self._call("tokenize_batch", prompts=chunk)["tokens"]
            if len(batch) != len(chunk):
                raise RuntimeError(f"Tokenizer worker returned {len(batch)} encodings for {len(chunk)} prompts")
            tokens.extend(batch)
        return tokens

    def drain(self) -> None:
        """Acknowledge a drain; prompt tokenization is stateless."""
        self._call("drain")
