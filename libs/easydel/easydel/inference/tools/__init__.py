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

"""EasyDeL inference tool-call parsing infrastructure and parser exports."""

from .abstract_tool import ToolParser, ToolParserManager
from .auto_detect import detect_tool_parser
from .parsers import (
    DeepSeekV3ToolParser,
    DeepSeekV31ToolParser,
    DeepSeekV32ToolParser,
    Ernie45ToolParser,
    FunctionGemmaToolParser,
    Gemma4ToolParser,
    GigaChat3ToolParser,
    Glm4MoeModelToolParser,
    Glm47MoeModelToolParser,
    Granite20bFCToolParser,
    GraniteToolParser,
    HermesToolParser,
    HunyuanA13BToolParser,
    Internlm2ToolParser,
    JambaToolParser,
    KimiK2ToolParser,
    Llama3JsonToolParser,
    Llama4PythonicToolParser,
    LongcatFlashToolParser,
    MinimaxM2ToolParser,
    MinimaxToolParser,
    MistralToolParser,
    Olmo3PythonicToolParser,
    OpenAIToolParser,
    Phi4MiniJsonToolParser,
    PythonicToolParser,
    Qwen3CoderToolParser,
    Qwen3XMLToolParser,
    SeedOssToolParser,
    Step3p5ToolParser,
    Step3ToolParser,
    xLAMToolParser,
)
from .tool_calling_mixin import ToolCallingMixin

__all__ = (
    "DeepSeekV3ToolParser",
    "DeepSeekV31ToolParser",
    "DeepSeekV32ToolParser",
    "Ernie45ToolParser",
    "FunctionGemmaToolParser",
    "Gemma4ToolParser",
    "GigaChat3ToolParser",
    "Glm4MoeModelToolParser",
    "Glm47MoeModelToolParser",
    "Granite20bFCToolParser",
    "GraniteToolParser",
    "HermesToolParser",
    "HunyuanA13BToolParser",
    "Internlm2ToolParser",
    "JambaToolParser",
    "KimiK2ToolParser",
    "Llama3JsonToolParser",
    "Llama4PythonicToolParser",
    "LongcatFlashToolParser",
    "MinimaxM2ToolParser",
    "MinimaxToolParser",
    "MistralToolParser",
    "Olmo3PythonicToolParser",
    "OpenAIToolParser",
    "Phi4MiniJsonToolParser",
    "PythonicToolParser",
    "Qwen3CoderToolParser",
    "Qwen3XMLToolParser",
    "SeedOssToolParser",
    "Step3ToolParser",
    "Step3p5ToolParser",
    "ToolCallingMixin",
    "ToolParser",
    "ToolParserManager",
    "detect_tool_parser",
    "xLAMToolParser",
)
