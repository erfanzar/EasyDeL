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

"""Host-side n-gram hashing for engram layers (pure Python + NumPy, no JAX)."""

from __future__ import annotations

import dataclasses
import functools
import typing as tp

import numpy as np

from easydel.layers.embeddings._primes import next_prime_after

DEAD = -1
_SPACE_SENTINEL = "\ue000"


@functools.lru_cache(maxsize=16)
def engram_bucket_primes(
    num_layers: int, max_ngram_size: int, n_heads: int, vocab_size: int
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Prime bucket moduli ``[layer][ngram_size - 2][head]`` drawn upward from ``vocab_size - 1``."""
    seen: set[int] = set()
    layers = []
    for _ in range(num_layers):
        per_ngram = []
        for _ in range(max_ngram_size - 1):
            sizes, current = [], vocab_size - 1
            for _ in range(n_heads):
                current = next_prime_after(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(tuple(sizes))
        layers.append(tuple(per_ngram))
    return tuple(layers)


def engram_table_rows(config: tp.Any) -> list[int]:
    """Rows of each engram layer's table (sum of its prime buckets) validated against ``engram_num_embeddings``."""
    primes = engram_bucket_primes(
        len(config.engram_layer_ids),
        int(config.engram_max_ngram_size),
        int(config.engram_n_heads),
        int(config.engram_vocab_size),
    )
    derived = [sum(p for per_ngram in layer for p in per_ngram) for layer in primes]
    declared = getattr(config, "engram_num_embeddings", None)
    if declared is not None and list(declared) != derived:
        raise ValueError(f"engram_num_embeddings {list(declared)} disagrees with the prime-bucket layout {derived}.")
    return derived


def _engram_normalizer() -> tp.Any:
    from tokenizers import Regex, normalizers

    return normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), _SPACE_SENTINEL),
            normalizers.Strip(),
            normalizers.Replace(_SPACE_SENTINEL, " "),
        ]
    )


def build_engram_token_map(tokenizer: tp.Any) -> np.ndarray:
    """Map every token id onto the compressed id space used for n-gram hashing."""
    normalizer = _engram_normalizer()
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    vocab = len(tokenizer)
    lookup = np.zeros((vocab,), dtype=np.int64)
    for token_id in range(vocab):
        text = backend.decode([token_id], skip_special_tokens=False)
        key = backend.id_to_token(token_id) if "\ufffd" in text else (normalizer.normalize_str(text) or text)
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup


@dataclasses.dataclass(frozen=True)
class EngramHashState:
    """Incremental-decode state of :class:`EngramHasher`."""

    history: np.ndarray
    position: int | np.ndarray


class EngramHasher:
    """Maps each position to the hash ids of the n-grams ending there."""

    def __init__(
        self,
        token_map: np.ndarray,
        layer_ids: tp.Sequence[int],
        max_ngram_size: int,
        n_heads: int,
        vocab_size: int,
        pad_token_id: int,
        *,
        compressed_vocab_size: int | None = None,
    ):
        token_map = np.asarray(token_map)
        if token_map.ndim != 1 or token_map.size == 0 or not np.issubdtype(token_map.dtype, np.integer):
            raise ValueError("token_map must be a non-empty 1-D integer array.")
        if int(token_map.min()) < 0:
            raise ValueError("token_map must be non-negative.")
        self.token_map = token_map.astype(np.int64)
        self.layer_ids = tuple(int(i) for i in layer_ids)
        if not self.layer_ids:
            raise ValueError("layer_ids must not be empty.")
        if max_ngram_size < 2:
            raise ValueError(f"max_ngram_size must be at least 2; got {max_ngram_size}.")
        if n_heads < 1:
            raise ValueError(f"n_heads must be at least 1; got {n_heads}.")
        if not 0 <= pad_token_id < self.token_map.size:
            raise ValueError(f"pad_token_id {pad_token_id} is outside the token map (size {self.token_map.size}).")
        derived_size = int(self.token_map.max()) + 1
        compressed_vocab_size = derived_size if compressed_vocab_size is None else int(compressed_vocab_size)
        if compressed_vocab_size < derived_size:
            raise ValueError(
                f"compressed_vocab_size {compressed_vocab_size} is below token_map.max() + 1 = {derived_size}."
            )
        self.max_ngram_size = int(max_ngram_size)
        self.n_heads = int(n_heads)
        self.compressed_vocab_size = compressed_vocab_size
        self.pad_id = int(self.token_map[pad_token_id])

        self.primes = engram_bucket_primes(len(self.layer_ids), self.max_ngram_size, self.n_heads, int(vocab_size))
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in self.primes]
        self.table_rows = tuple(sum(sizes) for sizes in flat)
        self.offsets = np.asarray([np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64)
        self._primes = np.asarray(self.primes, dtype=np.int64)

        bound = max(1, (np.iinfo(np.int64).max // self.compressed_vocab_size) // 2)
        self.multipliers = np.stack(
            [
                np.random.default_rng(10007 * lid).integers(0, bound, size=(self.max_ngram_size,), dtype=np.int64) * 2
                + 1
                for lid in self.layer_ids
            ]
        )

    @classmethod
    def from_config(cls, config: tp.Any, token_map: np.ndarray | None = None) -> EngramHasher:
        """Build a hasher from a model config's ``engram_*`` fields and a compressed token map."""
        if token_map is None:
            vocab = int(config.vocab_size)
            if int(config.engram_compressed_vocab_size) != vocab:
                raise ValueError(
                    "This model hashes engram n-grams over the tokenizer's compressed vocabulary "
                    f"(engram_compressed_vocab_size={config.engram_compressed_vocab_size} != vocab_size={vocab}); "
                    "build it with easydel.layers.engram.build_engram_token_map(tokenizer)."
                )
            token_map = np.arange(vocab, dtype=np.int64)
        token_map = np.asarray(token_map)
        size = int(token_map.max()) + 1
        if size != int(config.engram_compressed_vocab_size):
            raise ValueError(
                f"token map has compressed vocab size {size}, config.engram_compressed_vocab_size is "
                f"{config.engram_compressed_vocab_size}."
            )
        engram_table_rows(config)
        return cls(
            token_map,
            config.engram_layer_ids,
            config.engram_max_ngram_size,
            config.engram_n_heads,
            config.engram_vocab_size,
            config.engram_pad_token_id,
            compressed_vocab_size=size,
        )

    @property
    def n_layers(self) -> int:
        return len(self.layer_ids)

    @property
    def n_columns(self) -> int:
        return (self.max_ngram_size - 1) * self.n_heads

    def init_state(self, batch_size: int) -> EngramHashState:
        """Create a fresh all-dead incremental state at position 0."""
        return EngramHashState(
            history=np.full((int(batch_size), self.max_ngram_size - 1), DEAD, dtype=np.int64), position=0
        )

    def step(
        self, input_ids: np.ndarray, state: EngramHashState, dead_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, EngramHashState]:
        """Hash the next chunk of tokens continuing from ``state``."""
        ids = np.asarray(input_ids)
        if ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"input_ids must be an integer [B, L] array; got shape {ids.shape} dtype {ids.dtype}.")
        batch, seqlen = ids.shape
        lookback = self.max_ngram_size - 1
        if state.history.shape != (batch, lookback):
            raise ValueError(f"state history has shape {state.history.shape}; expected {(batch, lookback)}.")
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.token_map.size):
            raise ValueError(f"input_ids must lie in [0, {self.token_map.size}).")

        compressed = self.token_map[ids]
        if dead_mask is not None:
            dead = np.asarray(dead_mask, dtype=bool)
            if dead.shape != ids.shape:
                raise ValueError(f"dead_mask shape {dead.shape} does not match input_ids {ids.shape}.")
            compressed = np.where(dead, DEAD, compressed)

        window = np.concatenate([state.history, compressed], axis=1)
        start = np.asarray(state.position, dtype=np.int64)
        if start.ndim > 1 or (start.ndim == 1 and start.shape != (batch,)):
            raise ValueError(f"state position must be a scalar or [{batch}]; got shape {start.shape}.")
        positions = start.reshape(-1, 1) + np.arange(seqlen)[None, :]
        blocked = np.zeros((batch, seqlen), dtype=bool)
        columns = []
        for shift in range(self.max_ngram_size):
            source = window[:, lookback - shift : lookback - shift + seqlen]
            blocked = blocked | (positions < shift) | (source == DEAD)
            columns.append(np.where(blocked, self.pad_id, source))
        products = np.stack(columns, axis=-1)[:, :, None, :] * self.multipliers[None, None]
        rolling = products[..., 0]
        hashes = []
        for i in range(1, self.max_ngram_size):
            rolling = np.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling[..., None] % self._primes[:, i - 1])
        out = np.concatenate(hashes, axis=-1) + self.offsets

        if out.size:
            assert int(out.min()) >= 0 and int(out.max()) <= np.iinfo(np.int32).max, "engram hash ids exceed int32"
        new_state = EngramHashState(
            history=window[:, window.shape[1] - lookback :].copy(), position=state.position + seqlen
        )
        return out.astype(np.int32), new_state

    def hash(self, input_ids: np.ndarray, dead_mask: np.ndarray | None = None) -> np.ndarray:
        """Hash whole sequences from position 0."""
        ids = np.asarray(input_ids)
        if ids.ndim != 2:
            raise ValueError(f"input_ids must be [B, L]; got shape {ids.shape}.")
        return self.step(ids, self.init_state(ids.shape[0]), dead_mask)[0]

    def __call__(self, input_ids: np.ndarray, dead_mask: np.ndarray | None = None) -> np.ndarray:
        return self.hash(input_ids, dead_mask)


class EngramWindowHasher:
    """Hash ids of scheduled token windows rebuilt statelessly from each request's token history."""

    def __init__(self, hasher: EngramHasher) -> None:
        self.hasher = hasher
        self.lookback = int(hasher.max_ngram_size) - 1

    @classmethod
    def from_config(cls, config: tp.Any, token_map: np.ndarray | None = None) -> EngramWindowHasher:
        return cls(EngramHasher.from_config(config, token_map))

    @property
    def n_layers(self) -> int:
        return int(self.hasher.n_layers)

    @property
    def n_columns(self) -> int:
        return int(self.hasher.n_columns)

    def hash_window(self, token_ids_row: np.ndarray, token_types: np.ndarray | None, start: int, end: int) -> np.ndarray:
        """Hash positions ``[start, end)`` of one request."""
        history, ids, dead = self._window_inputs(token_ids_row, token_types, start, end)
        return self.hasher.step(ids[None], EngramHashState(history=history[None], position=int(start)), dead[None])[0][0]

    def hash_windows(self, windows: tp.Sequence[tuple[np.ndarray, np.ndarray | None, int, int]]) -> list[np.ndarray]:
        """Hash many requests' windows, batching by distinct window length."""
        out: list[np.ndarray | None] = [None] * len(windows)
        groups: dict[int, list[int]] = {}
        prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
        for i, (row, types, start, end) in enumerate(windows):
            n = int(end) - int(start)
            if n <= 0:
                out[i] = np.zeros((0, self.n_layers, self.n_columns), dtype=np.int32)
                prepared.append(None)
            else:
                prepared.append(self._window_inputs(row, types, start, end))
                groups.setdefault(n, []).append(i)
        for members in groups.values():
            if len(members) == 1:
                i = members[0]
                history, ids, dead = prepared[i]  # type: ignore[misc]
                out[i] = self.hasher.step(
                    ids[None], EngramHashState(history=history[None], position=int(windows[i][2])), dead[None]
                )[0][0]
            else:
                state = EngramHashState(
                    history=np.stack([prepared[i][0] for i in members]),  # type: ignore[index]
                    position=np.asarray([int(windows[i][2]) for i in members], dtype=np.int64),
                )
                hashed, _ = self.hasher.step(
                    np.stack([prepared[i][1] for i in members]),  # type: ignore[index]
                    state,
                    np.stack([prepared[i][2] for i in members]),  # type: ignore[index]
                )
                for slot, i in enumerate(members):
                    out[i] = hashed[slot]
        return out  # type: ignore[return-value]

    def _window_inputs(
        self, token_ids_row: np.ndarray, token_types: np.ndarray | None, start: int, end: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo = max(0, int(start) - self.lookback)
        ids = np.maximum(np.asarray(token_ids_row[lo:end], dtype=np.int64), 0)
        dead = np.zeros(ids.shape, dtype=bool)
        if token_types is not None:
            hi = min(int(end), int(token_types.shape[0]))
            if hi > lo:
                dead[: hi - lo] = np.asarray(token_types[lo:hi]) >= 0
        history = np.full((self.lookback,), DEAD, dtype=np.int64)
        n_history = int(start) - lo
        if n_history:
            history[self.lookback - n_history :] = np.where(
                dead[:n_history], DEAD, self.hasher.token_map[ids[:n_history]]
            )
        return history, ids[n_history:], dead[n_history:]


__all__ = [
    "DEAD",
    "EngramHashState",
    "EngramHasher",
    "EngramWindowHasher",
    "build_engram_token_map",
    "engram_bucket_primes",
    "engram_table_rows",
]
