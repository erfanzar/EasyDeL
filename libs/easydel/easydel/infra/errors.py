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

"""Custom exception classes for the EasyDeL framework."""


class EasyDeLRuntimeError(Exception):
    """General runtime error in EasyDeL operations."""


class EasyDeLSyntaxRuntimeError(Exception):
    """Syntax or configuration error in EasyDeL code."""


class EasyDeLTimerError(Exception):
    """Error related to timing or profiling operations."""


class EasyDeLBreakRequest(Exception):
    """Control-flow signal to break out of a training or generation loop."""


class EasyDeLPreemptionSignal(Exception):
    """Control-flow signal that training stopped after saving a TPU preemption checkpoint."""


class EasyDeLBlockWiseFFNError(Exception):
    """Error in block-wise feed-forward network operations."""


class EasyDeLProcessError(Exception):
    """Error in multi-process or distributed operations."""


class EasyDeLComputeError(Exception):
    """Error during numerical computation or model forward pass."""


class EasyDeLNotImplementedFeatureError(Exception):
    """Requested EasyDeL feature is not yet implemented."""
