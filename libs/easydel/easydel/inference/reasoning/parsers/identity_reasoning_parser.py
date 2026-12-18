# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Identity reasoning parser — pass-through that treats all output as content."""

from __future__ import annotations

from collections.abc import Sequence

from ...openai_api_modules import DeltaMessage
from ..abstract_reasoning import ReasoningParser, ReasoningParserManager


@ReasoningParserManager.register_module(["identity", "none", "passthrough"])  # pyright: ignore[reportUntypedClassDecorator]
class IdentityReasoningParser(ReasoningParser):
    """No-op reasoning parser that surfaces every token as visible content."""

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        """Always return ``True`` since no reasoning block exists."""
        del input_ids
        return True

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        """Return a copy of *input_ids* unchanged."""
        return list(input_ids)

    def extract_reasoning(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        """Treat the entire output as visible content."""
        del request
        return None, model_output

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request=None,
    ) -> DeltaMessage | None:
        """Emit each streaming delta verbatim as visible content."""
        del previous_text, current_text, previous_token_ids, current_token_ids, delta_token_ids, request
        return DeltaMessage(content=delta_text) if delta_text else None
