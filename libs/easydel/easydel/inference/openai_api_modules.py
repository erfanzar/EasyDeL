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

"""OpenAI API compatibility Pydantic models for EasyDeL inference servers."""

import time
import typing as tp
import uuid
from collections.abc import Mapping
from enum import StrEnum

from eformer.loggings import get_logger
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

logger = get_logger("OpenAIApiModules")


def _minus_one_means_unlimited(value: tp.Any) -> tp.Any:
    """Map ``-1`` (sent by IDE clients for unlimited) to ``None``."""
    if isinstance(value, int) and not isinstance(value, bool) and value == -1:
        return None
    return value


TokenLimit = tp.Annotated[int | None, BeforeValidator(_minus_one_means_unlimited)]
"""Request token limit: absent or ``-1`` is unlimited (remaining context); otherwise >= 1."""

_FINISH_REASON = tp.Literal["stop", "length", "function_call", "tool_calls", "finished", "abort"]


class OpenAIBaseModel(BaseModel):
    """Base model allowing extra vendor fields and logging undeclared keys at debug level."""

    model_config = ConfigDict(extra="allow")
    field_names: tp.ClassVar[set[str] | None] = None

    @model_validator(mode="wrap")
    @classmethod
    def __log_extra_fields__(cls, data, handler):
        result = handler(data)
        if not isinstance(data, dict):
            return result
        field_names = cls.__dict__.get("field_names")
        if field_names is None:
            field_names = set()
            for field_name, field in cls.model_fields.items():
                field_names.add(field_name)
                if alias := getattr(field, "alias", None):
                    field_names.add(alias)
            cls.field_names = field_names
        if extra_keys := [key for key in data if key not in field_names]:
            logger.debug(f"{cls.__name__}: payload carries undeclared fields {sorted(map(str, extra_keys))}")
        return result


class ChatMessage(OpenAIBaseModel):
    """Single message in a chat conversation."""

    role: str
    content: str | list[Mapping[str, tp.Any]] | None
    name: str | None = None
    function_call: dict[str, tp.Any] | None = None
    tool_calls: list | None = None
    reasoning_content: str | None = None


class DeltaMessage(OpenAIBaseModel):
    """Incremental message delta for streaming responses."""

    role: str | None = None
    content: str | list[Mapping[str, tp.Any]] | None = None
    function_call: dict[str, tp.Any] | None = None
    tool_calls: list | None = None
    reasoning_content: str | None = None


class Function(OpenAIBaseModel):
    """Function definition for OpenAI-compatible function calling."""

    name: str
    description: str | None = None
    parameters: dict[str, tp.Any] = Field(default_factory=dict)


class Tool(OpenAIBaseModel):
    """Tool definition wrapping a function specification."""

    type: str = "function"
    function: Function


class DeltaFunctionCall(OpenAIBaseModel):
    """Incremental function call update for streaming."""

    name: str | None = None
    arguments: str | None = None


class DeltaToolCall(OpenAIBaseModel):
    """Incremental tool call update for streaming."""

    id: str | None = None
    type: tp.Literal["function"] | None = None
    index: int
    function: DeltaFunctionCall | None = None


class UsageInfo(OpenAIBaseModel):
    """Token usage, timing, and prefix-cache metrics."""

    prompt_tokens: int = 0
    completion_tokens: int | None = 0
    total_tokens: int = 0
    tokens_per_second: float = 0
    processing_time: float = 0.0
    cache_hit: bool = False
    cache_read: int = 0
    cache_written: int | None = None
    uncached_input: int = 0

    @staticmethod
    def cache_fields(output_or_outputs) -> dict[str, tp.Any]:
        """Extract prefix-cache usage fields from one output or a sequence of outputs."""
        outputs = output_or_outputs if isinstance(output_or_outputs, list | tuple) else [output_or_outputs]
        metrics = [(getattr(output, "metrics", None) or {}) for output in outputs]
        cache_read = sum(int(m.get("cache_read", 0)) for m in metrics)
        uncached_input = sum(int(m.get("uncached_input", 0)) for m in metrics)
        written_values = [m.get("cache_written") for m in metrics]
        cache_written = None if any(v is None for v in written_values) else sum(written_values)
        return {
            "cache_hit": cache_read > 0,
            "cache_read": cache_read,
            "cache_written": cache_written,
            "uncached_input": uncached_input,
        }


class FunctionDefinition(OpenAIBaseModel):
    """Function definition callable by the model."""

    name: str
    description: str | None = None
    parameters: dict[str, tp.Any] | None = Field(default_factory=dict)
    required: list[str] | None = None


class FunctionCallSelection(OpenAIBaseModel):
    """Legacy function-call selector by name."""

    name: str


class ToolDefinition(OpenAIBaseModel):
    """OpenAI-style function tool wrapper."""

    type: str = "function"
    function: FunctionDefinition


class ToolChoiceFunction(OpenAIBaseModel):
    """Named function target inside :class:`ToolChoiceOption`."""

    name: str


class ToolChoiceOption(OpenAIBaseModel):
    """OpenAI wire-compatible tool-choice object."""

    type: str = "function"
    function: ToolChoiceFunction


class ResponsesToolChoice(OpenAIBaseModel):
    """Flat Responses function selector with a chat-compatible ``function`` property."""

    type: tp.Literal["function"] = "function"
    name: str

    @property
    def function(self) -> ToolChoiceFunction:
        return ToolChoiceFunction(name=self.name)


def _validate_greedy_sample_count(temperature: float | None, n: int | None) -> None:
    """Reject ``n > 1`` when greedy sampling (``temperature < 1e-5``) is selected."""
    if temperature is not None and temperature < 1e-5 and n is not None and n > 1:
        raise ValueError(f"n must be 1 for greedy sampling (temperature={temperature}), got n={n}.")


class ConversationReference(OpenAIBaseModel):
    """Conversation reference for Responses API continuation."""

    id: str | None = None
    conversation_id: str | None = None
    conversation: str | None = None


class ResponseReasoningConfig(OpenAIBaseModel):
    """Reasoning configuration for Responses API requests."""

    summary: bool | str | None = None


class _BaseCompletionRequest(OpenAIBaseModel):
    """Shared sampling and generation fields for chat and text completion requests."""

    model: str
    max_tokens: TokenLimit = Field(default=None, ge=1)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, allow_inf_nan=False)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, allow_inf_nan=False)
    repetition_penalty: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0, allow_inf_nan=False)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0, allow_inf_nan=False)
    top_k: int = Field(default=0, ge=0)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    suppress_tokens: list[int] = Field(default_factory=list)
    n: int | None = Field(default=1, ge=1)
    stream: bool | None = False
    stop: str | list[str] | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None
    ignore_eos: bool = False

    @model_validator(mode="after")
    def _validate_sampling_combinations(self):
        _validate_greedy_sample_count(self.temperature, self.n)
        return self


class ChatCompletionRequest(_BaseCompletionRequest):
    """Request schema for ``POST /v1/chat/completions``."""

    messages: list[ChatMessage]
    max_completion_tokens: TokenLimit = Field(default=None, ge=1)
    functions: list[FunctionDefinition] | None = None
    function_call: str | FunctionCallSelection | None = None
    tools: list[ToolDefinition] | None = None
    tool_choice: str | ToolChoiceOption | ResponsesToolChoice | None = None
    chat_template_kwargs: dict[str, int | float | str | bool] | None = None


class ChatCompletionResponseChoice(OpenAIBaseModel):
    """Single choice in a non-streaming chat completion response."""

    index: int
    message: ChatMessage
    finish_reason: tp.Literal["stop", "length", "function_call", "tool_calls", "abort"] | None = None


class ChatCompletionResponse(OpenAIBaseModel):
    """Non-streaming response for ``POST /v1/chat/completions``."""

    id: str = Field(default_factory=lambda: f"chat-{uuid.uuid4().hex}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionResponseChoice]
    usage: UsageInfo


class ChatCompletionStreamResponseChoice(OpenAIBaseModel):
    """Single choice in a streaming chat completion chunk."""

    index: int
    delta: DeltaMessage
    finish_reason: _FINISH_REASON | None = None


class ChatCompletionStreamResponse(OpenAIBaseModel):
    """Single SSE chunk for streaming ``POST /v1/chat/completions``."""

    id: str = Field(default_factory=lambda: f"chat-{uuid.uuid4().hex}")
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionStreamResponseChoice]
    usage: UsageInfo | None = None


class CompletionRequest(_BaseCompletionRequest):
    """Request schema for ``POST /v1/completions``."""

    prompt: str | list[str]


class ResponsesToolDefinition(FunctionDefinition):
    """Flat Responses tool definition exposing a chat-compatible ``function`` property."""

    type: tp.Literal["function"] = "function"
    strict: bool | None = None

    @property
    def function(self) -> FunctionDefinition:
        return FunctionDefinition.model_validate(self.model_dump(exclude={"type"}, exclude_none=True))


class ResponsesRequest(OpenAIBaseModel):
    """Request schema for ``POST /v1/responses``."""

    model: str
    input: str | list[tp.Any] | None = None
    messages: list[ChatMessage] | None = None
    instructions: str | None = None
    store: bool | None = None
    previous_response_id: str | None = None
    conversation: str | ConversationReference | None = None
    max_output_tokens: TokenLimit = Field(default=None, ge=1)
    max_tokens: TokenLimit = Field(default=None, ge=1)
    max_completion_tokens: TokenLimit = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0, allow_inf_nan=False)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0, allow_inf_nan=False)
    repetition_penalty: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    stop: str | list[str] | None = None
    n: int | None = Field(default=None, ge=1)
    tools: list[ResponsesToolDefinition | ToolDefinition] | None = None
    functions: list[FunctionDefinition] | None = None
    tool_choice: str | ResponsesToolChoice | ToolChoiceOption | None = None
    parallel_tool_calls: bool | None = None
    reasoning: bool | ResponseReasoningConfig | None = None
    stream: bool | None = False
    truncation: str | None = None
    include: list[str] | None = None
    metadata: dict[str, tp.Any] | None = None

    @model_validator(mode="after")
    def _validate_sampling_combinations(self) -> "ResponsesRequest":
        _validate_greedy_sample_count(self.temperature, self.n)
        return self


class CompletionLogprobs(OpenAIBaseModel):
    """Token log probabilities for text completions."""

    tokens: list[str]
    token_logprobs: list[float]
    top_logprobs: list[dict[str, float]] | None = None
    text_offset: list[int] | None = None


class CompletionResponseChoice(OpenAIBaseModel):
    """Single choice in a text completion response."""

    text: str
    index: int
    logprobs: CompletionLogprobs | None = None
    finish_reason: _FINISH_REASON | None = None


class CompletionResponse(OpenAIBaseModel):
    """Non-streaming response for ``POST /v1/completions``."""

    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[CompletionResponseChoice]
    usage: UsageInfo


class CompletionStreamResponseChoice(OpenAIBaseModel):
    """Single choice in a streaming text completion chunk."""

    index: int
    text: str
    logprobs: CompletionLogprobs | None = None
    finish_reason: _FINISH_REASON | None = None


class CompletionStreamResponse(OpenAIBaseModel):
    """Single SSE chunk for streaming ``POST /v1/completions``."""

    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex}")
    object: str = "text_completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[CompletionStreamResponseChoice]
    usage: UsageInfo | None = None


class FunctionCall(OpenAIBaseModel):
    """OpenAI-format function call name and JSON argument string."""

    name: str
    arguments: str


class ToolCall(OpenAIBaseModel):
    """Structured tool call entry in assistant messages."""

    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex}")
    type: str = "function"
    function: FunctionCall


class FunctionCallFormat(StrEnum):
    """Supported model function-calling wire formats."""

    OPENAI = "openai"
    JSON_SCHEMA = "json_schema"
    HERMES = "hermes"
    GORILLA = "gorilla"
    QWEN = "qwen"
    NOUS = "nous"


class ExtractedToolCallInformation(OpenAIBaseModel):
    """Parsed tool calls and remaining assistant content."""

    tools_called: bool
    tool_calls: list[ToolCall]
    content: str | None = None
