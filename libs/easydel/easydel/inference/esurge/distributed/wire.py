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

"""msgspec-tagged wire headers and pickle payload codecs for the eSurge control plane."""

from __future__ import annotations

import pickle
import typing

import msgspec

PAYLOAD_CODEC_PICKLE = "pickle.v1"
STEP_MODE_SYNC, STEP_MODE_ASYNC = 0, 1
ACK_PHASE_SYNC_DONE, ACK_PHASE_DRAINED = 0, 1
ROLE_WORKER, ROLE_CLIENT = "worker", "client"


class Hello(msgspec.Struct, tag=True):
    """Peer authentication and identity handshake header."""

    rank: int
    world_size: int
    config_fingerprint: str
    auth: str
    role: str = ROLE_WORKER
    client_id: str = ""


class EngineSpec(msgspec.Struct):
    """Owner-engine metadata handed to request-plane clients in :class:`HelloOk`."""

    esurge_name: str = ""
    max_model_len: int = 0
    max_num_seqs: int = 0
    reserve_tokens: int = 0
    eos_token_ids: list[int] = []
    tokenizer_source: str = ""
    page_size: int = 0


class HelloOk(msgspec.Struct, tag=True):
    """Leader acceptance of a peer's :class:`Hello`."""

    rank: int
    engine_spec: EngineSpec | None = None


class Ready(msgspec.Struct, tag=True):
    """Worker signal that its runner is compiled and KV cache allocated."""

    rank: int


class Step(msgspec.Struct, tag=True):
    """Leader-to-worker step dispatch header."""

    step_id: int
    mode: int
    payload_codec: str = PAYLOAD_CODEC_PICKLE
    want_digest: bool = False


class Drain(msgspec.Struct, tag=True):
    """Leader-to-worker command to materialize an async-dispatched step."""

    step_id: int
    want_digest: bool = False


class StepAck(msgspec.Struct, tag=True):
    """Worker acknowledgement or NACK for a completed or failed step phase."""

    rank: int
    step_id: int
    phase: int
    ok: bool
    num_reqs: int = -1
    digest: str | None = None
    error: str | None = None
    traceback: str | None = None


class Heartbeat(msgspec.Struct, tag=True):
    """Bidirectional liveness beacon."""

    rank: int
    ts: float


class Shutdown(msgspec.Struct, tag=True):
    """Orderly teardown notice."""

    reason: str = ""


class Control(msgspec.Struct, tag=True):
    """Reserved control operation header."""

    kind: str
    args: dict[str, typing.Any] = {}


class Admit(msgspec.Struct, tag=True):
    """Origin-to-owner admission header."""

    request_id: str
    origin_rank: int
    origin_counter: int
    content_hash: str = ""
    coalescable: bool = False
    coalesce_counter: int = 0
    n_samples: int = 1
    payload_codec: str = PAYLOAD_CODEC_PICKLE


class AdmitAck(msgspec.Struct, tag=True):
    """Owner-to-origin admission acknowledgement."""

    request_id: str
    ok: bool
    error: str | None = None
    already_finished: bool = False
    payload_codec: str = PAYLOAD_CODEC_PICKLE


class OutputUpdate(msgspec.Struct, tag=True):
    """Owner-to-origin token delta update header."""

    seq: int
    payload_codec: str = PAYLOAD_CODEC_PICKLE


class AbortReq(msgspec.Struct, tag=True):
    """Origin-to-owner request cancellation notice."""

    request_id: str


class StopHit(msgspec.Struct, tag=True):
    """Origin-to-owner parser-detected stop-string matches."""

    hits: dict[str, str] = {}


class QueueStats(msgspec.Struct, tag=True):
    """Owner-to-client scheduler load snapshot for JSQ routing."""

    num_waiting: int = 0
    num_running: int = 0
    pending_prefill_tokens: int = 0


WireMessage = (
    Hello
    | HelloOk
    | Ready
    | Step
    | Drain
    | StepAck
    | Heartbeat
    | Shutdown
    | Control
    | Admit
    | AdmitAck
    | OutputUpdate
    | AbortReq
    | StopHit
    | QueueStats
)

_encoder = msgspec.msgpack.Encoder()
_decoder = msgspec.msgpack.Decoder(WireMessage)


def encode_message(message: WireMessage) -> bytes:
    """Encode a wire header struct to msgpack bytes."""
    return _encoder.encode(message)


def decode_message(data: bytes) -> WireMessage:
    """Decode msgpack bytes into a tagged :data:`WireMessage`."""
    return _decoder.decode(data)


def encode_payload(obj) -> bytes:
    """Pickle a payload-frame object (scheduler outputs, admits, deltas)."""
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def decode_payload(data: bytes):
    """Unpickle a payload frame from an already-authenticated peer."""
    return pickle.loads(data)
