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

"""CLI entry point for launching the vWhisper FastAPI server."""

import argparse

from jax import numpy as jnp

from .server import run_server

_DTYPE_MAP = {"float32": jnp.float32, "float16": jnp.float16, "bfloat16": jnp.bfloat16}


def main():
    """Parse CLI arguments and launch the vWhisper FastAPI server."""
    parser = argparse.ArgumentParser(description="Run the EasyDeL Whisper FastAPI server")
    parser.add_argument("--model", type=str, default="openai/whisper-large-v3-turbo", help="Whisper model ID")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind the server")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind the server")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=list(_DTYPE_MAP), help="Model weight dtype")
    args = parser.parse_args()
    run_server(model_name=args.model, host=args.host, port=args.port, dtype=_DTYPE_MAP[args.dtype])


if __name__ == "__main__":
    main()
