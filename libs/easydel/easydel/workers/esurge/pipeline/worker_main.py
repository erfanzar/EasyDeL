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

"""Subprocess entry point for the tokenizer ZMQ worker."""

from __future__ import annotations

import argparse
import json
import os
import typing as tp


def _configure_worker_environment() -> None:
    """Isolate the tokenizer subprocess from the model process's JAX settings."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
    os.environ["ENABLE_DISTRIBUTED_INIT"] = "0"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


if __name__ == "__main__":
    _configure_worker_environment()

# Third-party and EasyDeL imports must follow subprocess environment isolation.
import zmq as zmq  # noqa: E402
from transformers import AutoTokenizer as AutoTokenizer  # noqa: E402

from easydel.workers._zmq_rpc import is_parent_alive as _is_parent_alive  # noqa: E402
from easydel.workers._zmq_rpc import serve_zmq_rpc_worker  # noqa: E402


def _handle_tokenize(tokenizer: tp.Any, message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    encoded = tokenizer(message["prompt"], return_tensors=None)
    token_ids = encoded["input_ids"]
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return {"status": "ok", "tokens": list(token_ids)}


def _handle_tokenize_batch(tokenizer: tp.Any, message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    encoded = tokenizer(list(message["prompts"]), return_tensors=None)
    return {"status": "ok", "tokens": [list(ids) for ids in encoded["input_ids"]]}


_TOKENIZER_HANDLERS: dict[str, tp.Callable[[tp.Any, dict[str, tp.Any]], dict[str, tp.Any]]] = {
    "tokenize": _handle_tokenize,
    "tokenize_batch": _handle_tokenize_batch,
    "drain": lambda _tok, _msg: {"status": "ok"},
    "shutdown": lambda _tok, _msg: {"status": "ok"},
}


def _tokenizer_worker(
    endpoint: str,
    tokenizer_path: str,
    tokenizer_kwargs: dict,
    *,
    parent_pid: int | None = None,
    parent_poll_interval_ms: int = 1000,
) -> None:
    """Serve prompt tokenization until ``shutdown`` arrives or the owning parent exits."""
    if parent_pid is not None and not _is_parent_alive(parent_pid):
        return

    from easydel.utils import flags
    from easydel.utils.tokenizer_utils import load_tokenizer

    if "trust_remote_code" not in tokenizer_kwargs:
        tokenizer_kwargs["trust_remote_code"] = flags.get_bool(flags.ESURGE_WORKER_TRUST_REMOTE_CODE)
    tokenizer = load_tokenizer(tokenizer_path, **tokenizer_kwargs)
    serve_zmq_rpc_worker(
        endpoint,
        _TOKENIZER_HANDLERS,
        tokenizer,
        parent_pid=parent_pid,
        parent_poll_interval_ms=parent_poll_interval_ms,
        unlink_on_exit=parent_pid is not None,
        worker_name="tokenizer",
    )


def main() -> None:
    """Parse worker arguments and run the tokenizer loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["tokenizer"])
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--tokenizer-kwargs", required=True)
    parser.add_argument("--parent-pid", type=int, default=None)
    args = parser.parse_args()

    _configure_worker_environment()
    tokenizer_kwargs = json.loads(args.tokenizer_kwargs) if args.tokenizer_kwargs else {}
    _tokenizer_worker(args.endpoint, args.tokenizer_path, tokenizer_kwargs, parent_pid=args.parent_pid)


if __name__ == "__main__":
    main()
