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

"""Standardized OpenAI-compatible async streaming benchmark client for TPU serving engines.

Works identically against EasyDeL (eSurge), SGLang-JAX, and vLLM-TPU over
``POST /v1/completions`` with SSE streaming, ``temperature=0.0``, ``ignore_eos=True``,
and ``stream_options={"include_usage": True}``.

Reports both:
- **Exact step-verified metrics** (``exact_output_tok_s``, ``exact_tpot_ms``,
  ``exact_per_req_decode_tok_s``), computed from wall clock and ``ok * output_len``
  so engines that strip special tokens under ``ignore_eos=True`` are never distorted.
- **Client / SSE-reported metrics** (``output_tok_per_s``, ``mean_ttft_ms``,
  ``p50_ttft_ms``, ``p99_ttft_ms``, ``mean_tpot_ms``, ``p50_tpot_ms``, ``p99_tpot_ms``,
  ``mean_itl_ms``, ``p99_itl_ms``, ``mean_e2e_ms``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
import typing as tp
import urllib.request

DEFAULT_SCENARIOS: dict[str, list[dict[str, tp.Any]]] = {
    "interactive": [
        {
            "name": "512/256 c=1",
            "input_len": 512,
            "output_len": 256,
            "concurrency": 1,
            "num_prompts": 6,
            "shared_prefix_ratio": 0.0,
        },
        {
            "name": "512/256 c=8",
            "input_len": 512,
            "output_len": 256,
            "concurrency": 8,
            "num_prompts": 24,
            "shared_prefix_ratio": 0.0,
        },
        {
            "name": "512/256 c=32",
            "input_len": 512,
            "output_len": 256,
            "concurrency": 32,
            "num_prompts": 64,
            "shared_prefix_ratio": 0.0,
        },
    ],
    "production": [
        {
            "name": "1024/512 c=16",
            "input_len": 1024,
            "output_len": 512,
            "concurrency": 16,
            "num_prompts": 32,
            "shared_prefix_ratio": 0.0,
        },
        {
            "name": "1024/512 c=64",
            "input_len": 1024,
            "output_len": 512,
            "concurrency": 64,
            "num_prompts": 128,
            "shared_prefix_ratio": 0.0,
        },
        {
            "name": "1024/512 c=128",
            "input_len": 1024,
            "output_len": 512,
            "concurrency": 128,
            "num_prompts": 256,
            "shared_prefix_ratio": 0.0,
        },
    ],
    "long_context": [
        {
            "name": "4096/256 c=1",
            "input_len": 4096,
            "output_len": 256,
            "concurrency": 1,
            "num_prompts": 4,
            "shared_prefix_ratio": 0.0,
        },
        {
            "name": "4096/256 c=16",
            "input_len": 4096,
            "output_len": 256,
            "concurrency": 16,
            "num_prompts": 32,
            "shared_prefix_ratio": 0.0,
        },
    ],
    "prefill_burst": [
        {
            "name": "2048/64 c=16",
            "input_len": 2048,
            "output_len": 64,
            "concurrency": 16,
            "num_prompts": 32,
            "shared_prefix_ratio": 0.0,
        },
        {
            "name": "2048/64 c=64",
            "input_len": 2048,
            "output_len": 64,
            "concurrency": 64,
            "num_prompts": 128,
            "shared_prefix_ratio": 0.0,
        },
    ],
    "prefix_cache": [
        {
            "name": "2048/256 p75% c=16",
            "input_len": 2048,
            "output_len": 256,
            "concurrency": 16,
            "num_prompts": 32,
            "shared_prefix_ratio": 0.75,
        },
        {
            "name": "2048/256 p75% c=64",
            "input_len": 2048,
            "output_len": 256,
            "concurrency": 64,
            "num_prompts": 128,
            "shared_prefix_ratio": 0.75,
        },
    ],
}

SANITY_PROMPTS = [
    "Explain in two clear sentences how paged attention reduces memory fragmentation:",
    "Write a Python function `def fib(n):` that returns the n-th Fibonacci number:\n```python\n",
]


def wait_for_server(base_url: str, timeout_s: float = 1200.0, proc: tp.Any = None) -> str:
    """Poll ``/v1/models`` until ready and return the advertised model ID."""
    deadline = time.perf_counter() + timeout_s
    last_err = None
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server process exited prematurely with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode())
                    models = data.get("data") or []
                    if models:
                        return str(models[0]["id"])
        except Exception as exc:
            last_err = exc
        time.sleep(2.0)
    raise TimeoutError(f"Server at {base_url} not ready after {timeout_s}s (last_err={last_err})")


def _build_safe_token_pool(tokenizer: tp.Any) -> list[int]:
    """Build a deterministic pool of normal word-like token IDs (no special tokens)."""
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    pool: list[int] = []
    # Prefer clean ASCII word tokens that survive encode->decode->encode cleanly.
    seed_words = [
        "alpha",
        "bravo",
        "charlie",
        "delta",
        "echo",
        "foxtrot",
        "golf",
        "hotel",
        "india",
        "juliet",
        "kilo",
        "lima",
        "mike",
        "november",
        "oscar",
        "papa",
        "quebec",
        "romeo",
        "sierra",
        "tango",
        "uniform",
        "victor",
        "whiskey",
        "xray",
        "yankee",
        "zulu",
        "matrix",
        "vector",
        "tensor",
        "kernel",
        "memory",
        "cache",
        "server",
        "router",
        "worker",
        "stream",
        "packet",
        "buffer",
        "signal",
        "module",
        "planet",
        "galaxy",
        "nebula",
        "pulsar",
        "quasar",
        "photon",
        "proton",
        "neutron",
        "forest",
        "canyon",
        "valley",
        "island",
        "glacier",
        "desert",
        "harbor",
        "summit",
        "bridge",
        "castle",
        "garden",
        "market",
        "temple",
        "tower",
        "beacon",
        "compass",
    ]
    for word in seed_words:
        toks = tokenizer.encode(f" {word}", add_special_tokens=False)
        if len(toks) == 1 and toks[0] not in special_ids:
            pool.append(int(toks[0]))
    if len(pool) < 32:
        vocab_size = int(getattr(tokenizer, "vocab_size", 32000) or 32000)
        for tid in range(1000, min(vocab_size, 25000)):
            if tid in special_ids:
                continue
            txt = tokenizer.decode([tid], skip_special_tokens=True)
            if txt.strip().isalpha() and len(tokenizer.encode(txt, add_special_tokens=False)) == 1:
                pool.append(tid)
                if len(pool) >= 256:
                    break
    return pool


def make_prompts(
    tokenizer: tp.Any,
    *,
    num_prompts: int,
    input_len: int,
    shared_prefix_ratio: float = 0.0,
    seed: int = 1234,
) -> list[str]:
    """Generate deterministic prompts with exact token length ``input_len``.

    When ``shared_prefix_ratio > 0.0``, the first ``int(input_len * shared_prefix_ratio)``
    tokens are identical across all requests (simulating a shared system prompt /
    multi-turn history for prefix-cache benchmarking) while the remaining suffix tokens
    are unique per request.
    """
    import random

    rng = random.Random(seed + input_len * 31 + int(shared_prefix_ratio * 1000) * 17)
    pool = _build_safe_token_pool(tokenizer)

    shared_len = max(0, min(input_len - 16, round(input_len * shared_prefix_ratio)))
    # Align shared prefix to 128-token page boundaries when caching is tested.
    if shared_len >= 128:
        shared_len = (shared_len // 128) * 128
    shared_ids = [rng.choice(pool) for _ in range(shared_len)] if shared_len > 0 else []

    prompts: list[str] = []
    for i in range(num_prompts):
        prng = random.Random(seed * 997 + input_len * 13 + i * 7919)
        suffix_len = input_len - len(shared_ids)
        # Ensure unique starting tokens per request even with 0 shared prefix.
        ids = list(shared_ids) + [prng.choice(pool) for _ in range(suffix_len)]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        # Re-encode and trim/pad to exact token length.
        enc = tokenizer.encode(text, add_special_tokens=False)
        if len(enc) > input_len:
            text = tokenizer.decode(enc[:input_len], skip_special_tokens=True)
        elif len(enc) < input_len:
            pad_ids = [prng.choice(pool) for _ in range(input_len - len(enc))]
            text = tokenizer.decode(enc + pad_ids, skip_special_tokens=True)
        prompts.append(text)
    return prompts


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round((p / 100.0) * (len(s) - 1))))
    return float(s[idx])


async def _send_streaming_completion(
    client: tp.Any,
    *,
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    ignore_eos: bool,
    tokenizer: tp.Any,
) -> dict[str, tp.Any]:
    payload = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": bool(ignore_eos),
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    itls: list[float] = []
    chunks: list[str] = []
    usage_completion_tokens: int | None = None
    usage_prompt_tokens: int | None = None

    try:
        async with client.stream("POST", f"{base_url}/v1/completions", json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                return {"ok": False, "error": f"HTTP {resp.status_code}: {body}"}
            async for raw_line in resp.aiter_lines():
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    if usage.get("completion_tokens") is not None:
                        usage_completion_tokens = int(usage["completion_tokens"])
                    if usage.get("prompt_tokens") is not None:
                        usage_prompt_tokens = int(usage["prompt_tokens"])
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("text") or ""
                    if delta:
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        elif prev_tok_t is not None:
                            itls.append((now - prev_tok_t) * 1000.0)
                        prev_tok_t = now
                        chunks.append(delta)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    t_end = time.perf_counter()
    full_text = "".join(chunks)
    if usage_completion_tokens is not None and usage_completion_tokens > 0:
        out_tokens = usage_completion_tokens
    else:
        out_tokens = len(tokenizer.encode(full_text, add_special_tokens=False))
    ttft_ms = ((first_tok_t - t_start) * 1000.0) if first_tok_t is not None else ((t_end - t_start) * 1000.0)
    e2e_ms = (t_end - t_start) * 1000.0
    tpot_ms = (e2e_ms - ttft_ms) / max(out_tokens - 1, 1)
    return {
        "ok": True,
        "text": full_text,
        "output_tokens": int(out_tokens),
        "usage_prompt_tokens": usage_prompt_tokens,
        "usage_reported": usage_completion_tokens is not None,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "itls": itls,
    }


async def run_cell_async(
    *,
    base_url: str,
    model_id: str,
    tokenizer: tp.Any,
    scenario: str,
    cell: dict[str, tp.Any],
) -> dict[str, tp.Any]:
    import httpx

    input_len = int(cell["input_len"])
    output_len = int(cell["output_len"])
    concurrency = int(cell["concurrency"])
    num_prompts = int(cell["num_prompts"])
    shared_prefix_ratio = float(cell.get("shared_prefix_ratio", 0.0))

    prompts = make_prompts(
        tokenizer,
        num_prompts=num_prompts,
        input_len=input_len,
        shared_prefix_ratio=shared_prefix_ratio,
    )

    limits = httpx.Limits(max_connections=max(concurrency * 2, 64), max_keepalive_connections=max(concurrency * 2, 64))
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=600.0)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        # For prefix-cache cells, run 1 priming request with the exact shared prefix so all
        # engines populate their prefix/radix cache fairly before measuring steady-state reuse.
        if shared_prefix_ratio > 0.0:
            prime_prompt = make_prompts(
                tokenizer,
                num_prompts=1,
                input_len=input_len,
                shared_prefix_ratio=shared_prefix_ratio,
                seed=1234,
            )[0]
            await _send_streaming_completion(
                client,
                base_url=base_url,
                model_id=model_id,
                prompt=prime_prompt,
                max_tokens=8,
                ignore_eos=True,
                tokenizer=tokenizer,
            )

        sem = asyncio.Semaphore(concurrency)

        async def _worker(p: str) -> dict[str, tp.Any]:
            async with sem:
                return await _send_streaming_completion(
                    client,
                    base_url=base_url,
                    model_id=model_id,
                    prompt=p,
                    max_tokens=output_len,
                    ignore_eos=True,
                    tokenizer=tokenizer,
                )

        t0 = time.perf_counter()
        results = await asyncio.gather(*[_worker(p) for p in prompts])
        wall_s = time.perf_counter() - t0

    ok_rows = [r for r in results if r.get("ok")]
    failed_rows = [r for r in results if not r.get("ok")]
    ok_count = len(ok_rows)
    total_input_tokens = ok_count * input_len
    total_output_tokens = sum(int(r["output_tokens"]) for r in ok_rows)
    exact_total_output_tokens = ok_count * output_len
    usage_reported_pct = 100.0 * sum(1 for r in ok_rows if r.get("usage_reported")) / max(ok_count, 1)

    ttfts = [float(r["ttft_ms"]) for r in ok_rows]
    tpots = [float(r["tpot_ms"]) for r in ok_rows]
    e2es = [float(r["e2e_ms"]) for r in ok_rows]
    all_itls = [v for r in ok_rows for v in r.get("itls", ())]

    mean_ttft = statistics.fmean(ttfts) if ttfts else 0.0
    mean_e2e = statistics.fmean(e2es) if e2es else 0.0
    mean_tpot = statistics.fmean(tpots) if tpots else 0.0
    exact_tpot = (mean_e2e - mean_ttft) / max(output_len - 1, 1) if ok_count else 0.0
    exact_out_tok_s = exact_total_output_tokens / max(wall_s, 1e-9)

    return {
        "scenario": scenario,
        "name": cell.get("name", f"{input_len}/{output_len} c={concurrency}"),
        "input_len": input_len,
        "output_len": output_len,
        "concurrency": concurrency,
        "num_prompts": num_prompts,
        "shared_prefix_ratio": shared_prefix_ratio,
        "ok": ok_count,
        "failed": len(failed_rows),
        "first_error": failed_rows[0].get("error") if failed_rows else None,
        "wall_s": round(wall_s, 4),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "exact_total_output_tokens": exact_total_output_tokens,
        "usage_reported_pct": round(usage_reported_pct, 1),
        "req_per_s": round(ok_count / max(wall_s, 1e-9), 3),
        "input_tok_per_s": round(total_input_tokens / max(wall_s, 1e-9), 2),
        "output_tok_per_s": round(total_output_tokens / max(wall_s, 1e-9), 2),
        "exact_output_tok_s": round(exact_out_tok_s, 2),
        "total_tok_per_s": round((total_input_tokens + exact_total_output_tokens) / max(wall_s, 1e-9), 2),
        "mean_ttft_ms": round(mean_ttft, 2),
        "p50_ttft_ms": round(_percentile(ttfts, 50.0), 2),
        "p99_ttft_ms": round(_percentile(ttfts, 99.0), 2),
        "mean_tpot_ms": round(mean_tpot, 2),
        "p50_tpot_ms": round(_percentile(tpots, 50.0), 2),
        "p99_tpot_ms": round(_percentile(tpots, 99.0), 2),
        "exact_tpot_ms": round(exact_tpot, 2),
        "mean_itl_ms": round(statistics.fmean(all_itls), 2) if all_itls else 0.0,
        "p99_itl_ms": round(_percentile(all_itls, 99.0), 2) if all_itls else 0.0,
        "per_req_decode_tok_s": round(1000.0 / max(exact_tpot, 1e-6), 2) if exact_tpot > 0 else 0.0,
        "mean_e2e_ms": round(mean_e2e, 2),
    }


async def run_sanity_async(
    *,
    base_url: str,
    model_id: str,
    tokenizer: tp.Any,
) -> list[dict[str, tp.Any]]:
    import httpx

    out: list[dict[str, tp.Any]] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
        for prompt in SANITY_PROMPTS:
            res = await _send_streaming_completion(
                client,
                base_url=base_url,
                model_id=model_id,
                prompt=prompt,
                max_tokens=64,
                ignore_eos=False,
                tokenizer=tokenizer,
            )
            out.append(
                {"prompt": prompt, "ok": bool(res.get("ok")), "text": res.get("text", ""), "error": res.get("error")}
            )
    return out


async def run_scenarios_async(
    *,
    base_url: str,
    model_id: str,
    tokenizer: tp.Any,
    scenario_names: list[str],
    run_sanity: bool = True,
) -> dict[str, tp.Any]:
    # Short warmup to ensure HTTP/SSE + tokenizer paths are warm across all engines.
    import httpx

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
        await _send_streaming_completion(
            client,
            base_url=base_url,
            model_id=model_id,
            prompt="Hello TPU serving benchmark.",
            max_tokens=16,
            ignore_eos=True,
            tokenizer=tokenizer,
        )

    sanity = await run_sanity_async(base_url=base_url, model_id=model_id, tokenizer=tokenizer) if run_sanity else []
    cells: list[dict[str, tp.Any]] = []
    for sname in scenario_names:
        if sname not in DEFAULT_SCENARIOS:
            raise ValueError(f"Unknown scenario {sname!r}; valid: {sorted(DEFAULT_SCENARIOS)}")
        for cell in DEFAULT_SCENARIOS[sname]:
            res = await run_cell_async(
                base_url=base_url,
                model_id=model_id,
                tokenizer=tokenizer,
                scenario=sname,
                cell=cell,
            )
            print(
                f"  [{sname:13s}] {res['name']:18s} | ok={res['ok']:3d}/{res['num_prompts']:3d} | "
                f"ex_out={res['exact_output_tok_s']:8.1f} tok/s (rep={res['output_tok_per_s']:8.1f}) | "
                f"ttft={res['mean_ttft_ms']:6.1f}ms | ex_tpot={res['exact_tpot_ms']:5.2f}ms "
                f"({res['per_req_decode_tok_s']:5.1f} t/s/req)",
                flush=True,
            )
            cells.append(res)
    return {"sanity": sanity, "cells": cells}


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardized OpenAI streaming benchmark client.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--model", required=True, help="Local path or HuggingFace model ID for tokenizer")
    parser.add_argument("--engine", default="unknown", help="Engine label recorded in output JSON")
    parser.add_argument("--model-name", default="", help="Short model display name recorded in output JSON")
    parser.add_argument(
        "--scenarios",
        default="interactive,production,long_context,prefill_burst",
        help="Comma-separated scenario names",
    )
    parser.add_argument("--output", required=True, help="Destination JSON file path")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model_id = wait_for_server(args.url, timeout_s=60.0)
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    result = asyncio.run(
        run_scenarios_async(
            base_url=args.url,
            model_id=model_id,
            tokenizer=tokenizer,
            scenario_names=scenarios,
        )
    )
    payload = {
        "engine": args.engine,
        "model": args.model_name or os.path.basename(args.model.rstrip("/")),
        "model_source": args.model,
        **result,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved benchmark results -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
