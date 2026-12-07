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

"""One-command reproducible TPU serving benchmark runner for EasyDeL, SGLang-JAX, and vLLM-TPU.

Launches the selected engine under matched serving budgets (``max_model_len=8192``,
``max_num_seqs=256``, ``max_num_batched_tokens=4096``, ``page_size=128``,
``hbm_utilization=0.85``, ``dtype=bfloat16``), records server cold-start time,
executes greedy sanity checks and the standardized multi-scenario streaming suite
from :mod:`bench_client`, and writes a self-contained JSON report.

Example:
    python libs/easydel/benchmarks/tpu_serving/run_benchmark.py \\
        --engine easydel \\
        --model Qwen/Qwen3-8B \\
        --tp 8 \\
        --scenarios interactive,production,long_context,prefill_burst,prefix_cache \\
        --output results/v6e8_easydel_Qwen3-8B.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import typing as tp

# Allow running directly via `python run_benchmark.py` from any working directory.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_client import run_scenarios_async, wait_for_server  # noqa: E402


def _stop_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=30)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        try:
            proc.wait(timeout=10)
        except Exception:
            pass


def _hardware_label() -> str:
    try:
        import jax

        devs = jax.devices()
        return f"{devs[0].device_kind} x {len(devs)}"
    except Exception:
        return "tpu"


def _extract_easydel_step_table(log_path: str) -> str:
    if not os.path.exists(log_path):
        return ""
    with open(log_path, encoding="utf-8", errors="replace") as f:
        txt = f.read()
    matches = re.findall(r"Model-step time per token bucket \(ms\):\s*(\{[^\n]+\})", txt)
    return matches[-1] if matches else ""


def _build_easydel_server_script(
    *,
    model_path: str,
    port: int,
    axis_dims: tuple[int, int, int, int, int, int],
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    page_size: int,
    hbm_utilization: float,
    enable_prefix_caching: bool,
) -> str:
    return f"""
import json
import os
import easydel as ed

os.environ.setdefault("ENABLE_DISTRIBUTED_INIT", "0")
os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "0"

model_path = {model_path!r}
axis_dims = {axis_dims!r}
cfg_path = os.path.join(model_path, "config.json")
raw_cfg = {{}}
if os.path.isfile(cfg_path):
    with open(cfg_path, encoding="utf-8") as f:
        raw_cfg = json.load(f)
text_cfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
is_moe = any(
    isinstance(text_cfg.get(a, raw_cfg.get(a)), int) and text_cfg.get(a, raw_cfg.get(a)) > 1
    for a in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
)
is_vlm = bool(raw_cfg.get("vision_config") is not None)
# On pure TP=N meshes (ep=1, tp!=1), enable expert-tensor mode for MoE models.
use_expert_tensor_mode = bool(is_moe and axis_dims[3] == 1 and axis_dims[4] != 1)

esurge_cfg = {{
    "runtime": {{
        "max_model_len": {max_model_len},
        "max_num_seqs": {max_num_seqs},
        "max_num_batched_tokens": {max_num_batched_tokens},
        "compile_runner": True,
        "async_scheduling": True,
        "overlap_execution": True,
        "runner_verbose": True,
    }},
    "cache": {{
        "hbm_utilization": {hbm_utilization},
        "page_size": {page_size},
        "enable_prefix_caching": {enable_prefix_caching!r},
    }},
}}
if is_vlm:
    esurge_cfg["vision"] = {{"compile_vision_encoder": False}}

elarge_cfg = {{
    "model": {{"name_or_path": model_path, "tokenizer": model_path}},
    "loader": {{"dtype": "bf16", "param_dtype": "bf16", "trust_remote_code": True, "verbose": True}},
    "sharding": {{"auto_shard_model": True, "axis_dims": axis_dims}},
    "base_config": {{
        "values": {{
            "attn_mechanism": "ragged_page_attention_v3",
            "use_expert_tensor_mode": use_expert_tensor_mode,
            "use_ring_of_experts": False,
        }},
    }},
    "esurge": esurge_cfg,
}}
elarge = ed.eLargeModel(elarge_cfg)
elarge.validate()
engine = elarge.build_esurge()
server = ed.eSurgeApiServer(
    engine,
    oai_like_processor=True,
    enable_function_calling=False,
    require_api_key=False,
)
server.run(host="127.0.0.1", port={port}, log_level="warning")
"""


def _detect_is_moe(model_path: str) -> bool:
    """Detect whether ``model_path`` is a Mixture-of-Experts checkpoint from its config."""
    cfg_path = os.path.join(model_path, "config.json")
    cfg: dict[str, tp.Any] = {}
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            cfg = {}
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    for attr in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
        val = text_cfg.get(attr, cfg.get(attr))
        if isinstance(val, int) and val > 1:
            return True
    return False


def _launch_engine_phase(
    *,
    engine: str,
    model_path: str,
    port: int,
    tp: int,
    axis_dims: tuple[int, int, int, int, int, int],
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    page_size: int,
    hbm_utilization: float,
    enable_prefix_caching: bool,
    scenarios: list[str],
    run_sanity: bool,
    sglang_python: str,
    vllm_bin: str,
    vllm_model_impl: str,
    vllm_disable_ep: bool = False,
    startup_timeout_s: float,
    tokenizer: tp.Any,
) -> dict[str, tp.Any]:
    log_fd, log_path = tempfile.mkstemp(prefix=f"bench_{engine}_", suffix=".log")
    os.close(log_fd)
    script_path: str | None = None
    proc: subprocess.Popen | None = None

    env = os.environ.copy()
    env.pop("XLA_FLAGS", None)
    env["ENABLE_DISTRIBUTED_INIT"] = "0"
    env["JAX_ENABLE_COMPILATION_CACHE"] = "0"
    is_moe = _detect_is_moe(model_path)

    if engine == "easydel":
        fd, script_path = tempfile.mkstemp(prefix="easydel_serve_", suffix=".py")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(
                _build_easydel_server_script(
                    model_path=model_path,
                    port=port,
                    axis_dims=axis_dims,
                    max_model_len=max_model_len,
                    max_num_seqs=max_num_seqs,
                    max_num_batched_tokens=max_num_batched_tokens,
                    page_size=page_size,
                    hbm_utilization=hbm_utilization,
                    enable_prefix_caching=enable_prefix_caching,
                )
            )
        cmd = [sys.executable, script_path]
    elif engine == "sglang_jax":
        cmd = [
            sglang_python,
            "-m",
            "sgl_jax.launch_server",
            "--model-path",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--device",
            "tpu",
            "--tp-size",
            str(tp),
            "--dtype",
            "bfloat16",
            "--mem-fraction-static",
            str(hbm_utilization),
            "--page-size",
            str(page_size),
            "--context-length",
            str(max_model_len),
            "--max-running-requests",
            str(max_num_seqs),
            "--chunked-prefill-size",
            str(max_num_batched_tokens),
            "--trust-remote-code",
        ]
        if is_moe:
            cmd.extend(["--ep-size", str(tp), "--moe-backend", "epmoe"])
        if not enable_prefix_caching:
            cmd.append("--disable-radix-cache")
    elif engine == "vllm_tpu":
        env["VLLM_USE_V1"] = "1"
        env["TPU_BACKEND_TYPE"] = "jax"
        env["MODEL_IMPL_TYPE"] = vllm_model_impl
        env["USE_BATCHED_RPA_KERNEL"] = "1"
        cmd = [
            vllm_bin,
            "serve",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tensor-parallel-size",
            str(tp),
            "--dtype",
            "bfloat16",
            "--gpu-memory-utilization",
            str(hbm_utilization),
            "--max-num-seqs",
            str(max_num_seqs),
            "--max-num-batched-tokens",
            str(max_num_batched_tokens),
            "--max-model-len",
            str(max_model_len),
            "--trust-remote-code",
        ]
        if is_moe and not vllm_disable_ep:
            cmd.append("--enable-expert-parallel")
        if enable_prefix_caching:
            cmd.append("--enable-prefix-caching")
        else:
            cmd.append("--no-enable-prefix-caching")
    else:
        raise ValueError(f"Unsupported engine: {engine!r}")

    print(
        f"\n[LAUNCH] engine={engine} prefix_cache={enable_prefix_caching} "
        f"scenarios={scenarios} cmd={' '.join(cmd[:6])}...",
        flush=True,
    )
    t0 = time.perf_counter()
    try:
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            base_url = f"http://127.0.0.1:{port}"
            try:
                model_id = wait_for_server(base_url, timeout_s=startup_timeout_s, proc=proc)
            except Exception:
                log_f.flush()
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    raw_log = f.read()
                cut = raw_log.find("--- Logging error ---")
                clean_log = raw_log[:cut] if cut != -1 else raw_log
                print(f"[ERROR] Server failed to start. Tail of {log_path}:\n{clean_log[-6000:]}", flush=True)
                raise
            startup_s = round(time.perf_counter() - t0, 2)
            print(
                f"[READY] engine={engine} prefix_cache={enable_prefix_caching} booted in {startup_s:.1f}s (id={model_id})",
                flush=True,
            )

            run_out = asyncio.run(
                run_scenarios_async(
                    base_url=base_url,
                    model_id=model_id,
                    tokenizer=tokenizer,
                    scenario_names=scenarios,
                    run_sanity=run_sanity,
                )
            )
            step_table = _extract_easydel_step_table(log_path) if engine == "easydel" else ""
            return {
                "startup_s": startup_s,
                "step_time_table_raw": step_table,
                **run_out,
            }
    finally:
        _stop_process(proc)
        if script_path and os.path.exists(script_path):
            os.remove(script_path)
        if os.path.exists(log_path):
            os.remove(log_path)
        # Allow libtpu lock to release cleanly before any subsequent phase.
        time.sleep(5.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible TPU serving benchmark runner.")
    parser.add_argument("--engine", required=True, choices=("easydel", "sglang_jax", "vllm_tpu"))
    parser.add_argument("--engine-label", default="", help="Override engine name stored in output JSON")
    parser.add_argument("--model", required=True, help="Local model directory or HuggingFace repo ID")
    parser.add_argument("--model-name", default="", help="Short model display name for reports/plots")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--axis-dims", default="1,1,1,1,-1,1", help="EasyDeL 6-axis sharding dims (pp,dp,fsdp,ep,tp,sp)")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--page-size", type=int, default=128)
    parser.add_argument("--hbm-utilization", type=float, default=0.85)
    parser.add_argument(
        "--scenarios",
        default="interactive,production,long_context,prefill_burst,prefix_cache",
        help="Comma-separated scenario list",
    )
    parser.add_argument("--sglang-python", default=sys.executable, help="Python executable for sgl_jax.launch_server")
    parser.add_argument("--vllm-bin", default="vllm", help="Path to vllm CLI binary")
    parser.add_argument(
        "--vllm-model-impl", default="auto", help="MODEL_IMPL_TYPE env for vllm-tpu (auto|vllm|flax_nnx)"
    )
    parser.add_argument(
        "--vllm-disable-ep",
        action="store_true",
        help="Disable --enable-expert-parallel for vllm-tpu MoE models (pure TP fallback)",
    )
    parser.add_argument("--startup-timeout-s", type=float, default=1500.0)
    parser.add_argument("--output", required=True, help="Destination JSON file path")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    axis_dims = tuple(int(x.strip()) for x in args.axis_dims.split(","))
    if len(axis_dims) != 6:
        raise ValueError(f"--axis-dims must have 6 comma-separated ints, got {axis_dims}")

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    nocache_scenarios = [s for s in scenarios if s != "prefix_cache"]
    cache_scenarios = [s for s in scenarios if s == "prefix_cache"]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    all_cells: list[dict[str, tp.Any]] = []
    sanity: list[dict[str, tp.Any]] = []
    startup_s: float | None = None
    prefix_cache_startup_s: float | None = None
    step_table = ""

    if nocache_scenarios:
        res_nc = _launch_engine_phase(
            engine=args.engine,
            model_path=args.model,
            port=args.port,
            tp=args.tp,
            axis_dims=axis_dims,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            page_size=args.page_size,
            hbm_utilization=args.hbm_utilization,
            enable_prefix_caching=False,
            scenarios=nocache_scenarios,
            run_sanity=True,
            sglang_python=args.sglang_python,
            vllm_bin=args.vllm_bin,
            vllm_model_impl=args.vllm_model_impl,
            vllm_disable_ep=args.vllm_disable_ep,
            startup_timeout_s=args.startup_timeout_s,
            tokenizer=tokenizer,
        )
        startup_s = res_nc["startup_s"]
        step_table = res_nc["step_time_table_raw"]
        sanity = res_nc["sanity"]
        all_cells.extend(res_nc["cells"])

    if cache_scenarios:
        res_pc = _launch_engine_phase(
            engine=args.engine,
            model_path=args.model,
            port=args.port,
            tp=args.tp,
            axis_dims=axis_dims,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            page_size=args.page_size,
            hbm_utilization=args.hbm_utilization,
            enable_prefix_caching=True,
            scenarios=cache_scenarios,
            run_sanity=not sanity,
            sglang_python=args.sglang_python,
            vllm_bin=args.vllm_bin,
            vllm_model_impl=args.vllm_model_impl,
            vllm_disable_ep=args.vllm_disable_ep,
            startup_timeout_s=args.startup_timeout_s,
            tokenizer=tokenizer,
        )
        prefix_cache_startup_s = res_pc["startup_s"]
        if startup_s is None:
            startup_s = prefix_cache_startup_s
        if not sanity:
            sanity = res_pc["sanity"]
        all_cells.extend(res_pc["cells"])

    payload = {
        "engine": args.engine_label or args.engine,
        "engine_family": args.engine,
        "model": args.model_name or os.path.basename(args.model.rstrip("/")),
        "model_source": args.model,
        "hardware": _hardware_label(),
        "tp": args.tp,
        "axis_dims": list(axis_dims) if args.engine == "easydel" else None,
        "config": {
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "page_size": args.page_size,
            "hbm_utilization": args.hbm_utilization,
            "dtype": "bfloat16",
            "vllm_model_impl": args.vllm_model_impl if args.engine == "vllm_tpu" else None,
        },
        "startup_s": startup_s,
        "prefix_cache_startup_s": prefix_cache_startup_s,
        "step_time_table_raw": step_table,
        "sanity": sanity,
        "cells": all_cells,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[DONE] Saved full benchmark JSON -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
