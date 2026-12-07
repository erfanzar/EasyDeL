# EasyDeL TPU Serving Benchmark Suite

Reproducible OpenAI-compatible HTTP streaming benchmark harness for evaluating **EasyDeL (`eSurge`)**, **SGLang-JAX**, and **vLLM-TPU (`tpu-inference`)** on Google Cloud TPU (`v6e-8` / `v5p-8`), along with a matplotlib plot generator.

## Scenarios Covered

| Scenario | Prompt / Output | Concurrency (`num_prompts`) | Prefix Cache | What It Measures |
|---|---|---|---|---|
| `interactive` | `512 → 256` | `c=1 (6)`, `c=8 (24)`, `c=32 (64)` | OFF (0% overlap) | Real-time interactive chat speed & TTFT |
| `production` | `1024 → 512` | `c=16 (32)`, `c=64 (128)`, `c=128 (256)` | OFF (0% overlap) | High-concurrency production serving throughput |
| `long_context` | `4096 → 256` | `c=1 (4)`, `c=16 (32)` | OFF (0% overlap) | Long-context RAG prefill + decode latency |
| `prefill_burst` | `2048 → 64` | `c=16 (32)`, `c=64 (128)` | OFF (0% overlap) | Prefill-heavy summarization / ingestion burst |
| `prefix_cache` | `2048 → 256` | `c=16 (32)`, `c=64 (128)` | **ON (75% shared 1536-tok prefix)** | Multi-turn / agentic shared system-prompt reuse |

All engines run with matched budgets (`dtype=bfloat16`, `max_model_len=8192`, `max_num_seqs=256`, `max_num_batched_tokens=4096`, `page_size=128`, `hbm_utilization=0.85`), `temperature=0.0`, `ignore_eos=True`, and `stream_options={"include_usage": True}`. Both **exact step-verified metrics** (`ok * output_len / wall_s`, `(mean_e2e_ms - mean_ttft_ms) / (output_len - 1)`) and client SSE-reported metrics are saved to JSON alongside greedy sanity outputs and server cold-start boot time.

## Quick Re-Run Commands (On Any TPU `v6e-8` Host)

```bash
# 1. EasyDeL (eSurge)
env -u XLA_FLAGS ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu,cpu \
  uv run python libs/easydel/benchmarks/tpu_serving/run_benchmark.py \
    --engine easydel \
    --model Qwen/Qwen3-8B \
    --tp 8 \
    --scenarios interactive,production,long_context,prefill_burst,prefix_cache \
    --output results/v6e8_easydel_Qwen3-8B.json

# 2. SGLang-JAX (using an isolated sglang-jax venv)
env -u XLA_FLAGS ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu,cpu \
  uv run python libs/easydel/benchmarks/tpu_serving/run_benchmark.py \
    --engine sglang_jax \
    --sglang-python /path/to/venv_sglang_jax/bin/python \
    --model Qwen/Qwen3-8B \
    --tp 8 \
    --scenarios interactive,production,long_context,prefill_burst,prefix_cache \
    --output results/v6e8_sglang_jax_Qwen3-8B.json

# 3. vLLM-TPU (using an isolated vllm-tpu venv; pass --vllm-disable-ep to use pure TP on MoE models)
env -u XLA_FLAGS ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu,cpu \
  uv run python libs/easydel/benchmarks/tpu_serving/run_benchmark.py \
    --engine vllm_tpu \
    --vllm-bin /path/to/venv_vllm_tpu/bin/vllm \
    --model Qwen/Qwen3-8B \
    --tp 8 \
    --scenarios interactive,production,long_context,prefill_burst,prefix_cache \
    --output results/v6e8_vllm_tpu_Qwen3-8B.json

# 4. Generate per-model and cross-model plots (300 DPI PNGs)
uv run --no-project --with matplotlib python \
  libs/easydel/benchmarks/tpu_serving/plot_results.py \
    --input-dir results/ \
    --output-dir plots/
```

## Standalone Client Mode (Against an Already-Running Server)

```bash
uv run python libs/easydel/benchmarks/tpu_serving/bench_client.py \
  --url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-8B \
  --engine easydel \
  --scenarios interactive,production,long_context,prefill_burst \
  --output results/custom_run.json
```
