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

"""Matplotlib plot generator for EasyDeL TPU serving benchmarks.

Generates 4 high-resolution (300 DPI) plots per benchmarked model plus a cross-model
summary figure from JSON artifacts produced by ``run_benchmark.py``:

Per model:
    1. ``<model>_01_throughput_scaling.png`` — Exact output tok/s vs. concurrency
    2. ``<model>_02_pareto_frontier.png``    — Per-user tok/s vs. system tok/s Pareto frontier
    3. ``<model>_03_latency_scenarios.png``  — Multi-scenario TTFT & exact TPOT comparison
    4. ``<model>_04_prefix_cache_and_boot.png`` — Prefix-cache reuse & cold-start boot time

Cross-model summary:
    5. ``summary_01_all_models_overview.png`` — 2x2 multi-model throughput overview

Example:
    uv run --no-project --with matplotlib python libs/easydel/benchmarks/tpu_serving/plot_results.py \\
        --input-dir results/ --output-dir plots/
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import typing as tp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colorblind-friendly palette.
ENGINE_META: dict[str, dict[str, tp.Any]] = {
    "easydel": {
        "label": "EasyDeL (eSurge)",
        "color": "#2563EB",
        "marker": "o",
        "ls": "-",
        "lw": 2.2,
        "zorder": 4,
    },
    "sglang_jax": {
        "label": "SGLang-JAX",
        "color": "#F59E0B",
        "marker": "s",
        "ls": "-",
        "lw": 2.2,
        "zorder": 3,
    },
    "vllm_tpu": {
        "label": "vLLM-TPU",
        "color": "#E11D48",
        "marker": "D",
        "ls": "-",
        "lw": 2.2,
        "zorder": 2,
    },
}

ENGINE_ORDER = ["easydel", "sglang_jax", "vllm_tpu"]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.75,
            "grid.alpha": 0.9,
            "axes.axisbelow": True,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelcolor": "#1E293B",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.95,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.18,
        }
    )


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _normalize_engine_key(raw: dict[str, tp.Any], filename: str) -> str:
    eng = str(raw.get("engine", "") or "").lower()
    fam = str(raw.get("engine_family", "") or "").lower()
    fn = filename.lower()
    if fam in ("easydel", "sglang_jax", "vllm_tpu"):
        return fam
    if "sglang" in eng or "sglang" in fn:
        return "sglang_jax"
    if "vllm" in eng or "vllm" in fn:
        return "vllm_tpu"
    if "easydel" in eng or "easydel" in fn:
        return "easydel"
    return eng or "unknown"


def _hw_label(runs: dict[str, dict[str, tp.Any]]) -> str:
    for payload in runs.values():
        hw = str(payload.get("hardware", "") or "").strip()
        tp_val = payload.get("tp")
        if hw and tp_val:
            return f"{hw}, TP={tp_val}, BF16"
        if hw:
            return f"{hw}, BF16"
    return "TPU, BF16"


def _cell_key(c: dict[str, tp.Any]) -> tuple[int, int, int, float]:
    return (
        int(c["input_len"]),
        int(c["output_len"]),
        int(c["concurrency"]),
        round(float(c.get("shared_prefix_ratio", 0.0)), 2),
    )


def _exact_out_tps(c: dict[str, tp.Any]) -> float:
    if c.get("exact_output_tok_s"):
        return float(c["exact_output_tok_s"])
    wall = float(c.get("wall_s", 0.0) or 0.0)
    ok = int(c.get("ok", 0) or 0)
    out_len = int(c.get("output_len", 0) or 0)
    return (ok * out_len / wall) if wall > 0 else 0.0


def _exact_tpot_ms(c: dict[str, tp.Any]) -> float:
    if c.get("exact_tpot_ms"):
        return float(c["exact_tpot_ms"])
    e2e = float(c.get("mean_e2e_ms", 0.0) or 0.0)
    ttft = float(c.get("mean_ttft_ms", 0.0) or 0.0)
    out_len = max(int(c.get("output_len", 2) or 2) - 1, 1)
    if e2e > ttft:
        return (e2e - ttft) / out_len
    return float(c.get("mean_tpot_ms", 0.0) or 0.0)


def _exact_per_req_tps(c: dict[str, tp.Any]) -> float:
    tpot = _exact_tpot_ms(c)
    return (1000.0 / tpot) if tpot > 0 else 0.0


def load_results(input_dir: str) -> dict[str, dict[str, dict[str, tp.Any]]]:
    """Load all benchmark JSON files grouped as ``{model_name: {engine_key: payload}}``."""
    grouped: dict[str, dict[str, dict[str, tp.Any]]] = {}
    for path in sorted(glob.glob(os.path.join(input_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "cells" not in data:
            continue
        model = str(data.get("model", "")).strip()
        if not model:
            continue
        eng = _normalize_engine_key(data, os.path.basename(path))
        if eng not in ENGINE_META:
            continue
        # Index cells by (input_len, output_len, concurrency, shared_prefix_ratio)
        cell_map = {_cell_key(c): c for c in data.get("cells", [])}
        data["_cell_map"] = cell_map
        grouped.setdefault(model, {})[eng] = data
    return grouped


def _fmt_k(v: float) -> str:
    if v >= 10000:
        return f"{v / 1000:.1f}K"
    if v >= 1000:
        return f"{v:,.0f}"
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}"


def plot_throughput_scaling(model: str, runs: dict[str, dict[str, tp.Any]], out_dir: str) -> str | None:
    """Plot 1: Exact output throughput vs concurrency (Interactive & Production panels)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1))
    panels = [
        (axes[0], "Interactive Chat (512 in -> 256 out)", [(512, 256, 1, 0.0), (512, 256, 8, 0.0), (512, 256, 32, 0.0)]),
        (
            axes[1],
            "Production Serving (1024 in -> 512 out)",
            [(1024, 512, 16, 0.0), (1024, 512, 64, 0.0), (1024, 512, 128, 0.0)],
        ),
    ]
    engines = [e for e in ENGINE_ORDER if e in runs]
    any_data = False

    for ax, title, keys in panels:
        _clean_spines(ax)
        x_pos = np.arange(len(keys))
        n_eng = len(engines)
        width = 0.72 / max(n_eng, 1)

        ymax = 0.0
        for idx, eng in enumerate(engines):
            meta = ENGINE_META[eng]
            cmap = runs[eng]["_cell_map"]
            vals = [_exact_out_tps(cmap[k]) if k in cmap else 0.0 for k in keys]
            if any(v > 0 for v in vals):
                any_data = True
            ymax = max(ymax, max(vals, default=0.0))
            offset = (idx - (n_eng - 1) / 2.0) * width
            bars = ax.bar(
                x_pos + offset,
                vals,
                width=width * 0.92,
                color=meta["color"],
                alpha=0.88,
                label=meta["label"],
                zorder=meta["zorder"],
            )
            for b, v in zip(bars, vals, strict=False):
                if v > 0:
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + ymax * 0.015,
                        _fmt_k(v),
                        ha="center",
                        va="bottom",
                        fontsize=8.2,
                        color="#1E293B",
                    )

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"c={k[2]}" for k in keys], fontweight="bold")
        ax.set_title(title, pad=10, color="#0F172A")
        ax.set_ylabel("Exact Output Throughput (tok/s, higher is better)")
        if ymax > 0:
            ax.set_ylim(0, ymax * 1.18)

    if not any_data:
        plt.close(fig)
        return None

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=len(engines), fontsize=10)
    fig.suptitle(
        f"{model} — Throughput Scaling ({_hw_label(runs)})",
        y=1.08,
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{model}_01_throughput_scaling.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_pareto_frontier(model: str, runs: dict[str, dict[str, tp.Any]], out_dir: str) -> str | None:
    """Plot 2: Per-user decode speed vs aggregate system throughput Pareto frontier."""
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    _clean_spines(ax)

    sweep_keys = [
        (512, 256, 1, 0.0),
        (512, 256, 8, 0.0),
        (1024, 512, 16, 0.0),
        (512, 256, 32, 0.0),
        (1024, 512, 64, 0.0),
        (1024, 512, 128, 0.0),
    ]
    engines = [e for e in ENGINE_ORDER if e in runs]
    any_data = False

    annotated_concurrency = False
    for eng in engines:
        meta = ENGINE_META[eng]
        cmap = runs[eng]["_cell_map"]
        pts: list[tuple[float, float, int]] = []
        for k in sweep_keys:
            if k in cmap and int(cmap[k].get("ok", 0)) > 0:
                pts.append((_exact_per_req_tps(cmap[k]), _exact_out_tps(cmap[k]), k[2]))
        if not pts:
            continue
        any_data = True
        # Sort by concurrency ascending so curve flows from high per-user speed to high throughput.
        pts.sort(key=lambda t: t[2])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(
            xs,
            ys,
            color=meta["color"],
            marker=meta["marker"],
            linestyle=meta["ls"],
            linewidth=meta["lw"],
            markersize=7.0,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.9,
            label=meta["label"],
            zorder=meta["zorder"],
        )
        if not annotated_concurrency:
            annotated_concurrency = True
            for x, y, c in pts:
                xytext = (-32, -14) if c >= 128 else (7, 6)
                ax.annotate(
                    f"c={c}",
                    (x, y),
                    textcoords="offset points",
                    xytext=xytext,
                    fontsize=8.5,
                    color="#334155",
                )

    if not any_data:
        plt.close(fig)
        return None

    ax.set_xlabel("Per-User Decode Speed (tok/s/request — interactive responsiveness, higher is better)")
    ax.set_ylabel("Aggregate System Throughput (exact output tok/s — higher is better)")
    ax.set_title(
        f"{model} — Serving Pareto Frontier ({_hw_label(runs)}; Upper-Right is Better)",
        pad=12,
        color="#0F172A",
    )
    ax.legend(loc="upper right", fontsize=10)
    fig.text(
        0.5,
        -0.015,
        "All engines evaluated with matched serving budgets and BF16 weights on identical hardware.",
        ha="center",
        fontsize=8.5,
        color="#64748B",
        style="italic",
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{model}_02_pareto_frontier.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_latency_scenarios(model: str, runs: dict[str, dict[str, tp.Any]], out_dir: str) -> str | None:
    """Plot 3: Multi-scenario TTFT and Exact TPOT comparison (lower is better)."""
    candidate_cells = [
        ("Chat\n512/256\nc=1", (512, 256, 1, 0.0)),
        ("Batch\n512/256\nc=32", (512, 256, 32, 0.0)),
        ("Prod\n1024/512\nc=64", (1024, 512, 64, 0.0)),
        ("RAG\n4096/256\nc=16", (4096, 256, 16, 0.0)),
        ("Burst\n2048/64\nc=16", (2048, 64, 16, 0.0)),
        ("Prefix 75%\n2048/256\nc=64", (2048, 256, 64, 0.75)),
    ]
    engines = [e for e in ENGINE_ORDER if e in runs]
    active = [(lbl, k) for lbl, k in candidate_cells if any(k in runs[e]["_cell_map"] for e in engines)]
    if not active:
        return None

    fig, (ax_ttft, ax_tpot) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    x_pos = np.arange(len(active))
    n_eng = len(engines)
    width = 0.74 / max(n_eng, 1)

    for ax, metric_name, getter in [
        (ax_ttft, "Mean Time-to-First-Token — TTFT (ms, lower is better)", lambda c: float(c.get("mean_ttft_ms", 0.0))),
        (ax_tpot, "Exact Time-Per-Output-Token — TPOT (ms/tok, lower is better)", _exact_tpot_ms),
    ]:
        _clean_spines(ax)
        ymax = 0.0
        for idx, eng in enumerate(engines):
            meta = ENGINE_META[eng]
            cmap = runs[eng]["_cell_map"]
            vals = [getter(cmap[k]) if k in cmap else 0.0 for _, k in active]
            ymax = max(ymax, max(vals, default=0.0))
            offset = (idx - (n_eng - 1) / 2.0) * width
            bars = ax.bar(
                x_pos + offset,
                vals,
                width=width * 0.9,
                color=meta["color"],
                alpha=0.88,
                label=meta["label"],
                zorder=meta["zorder"],
            )
            for b, v in zip(bars, vals, strict=False):
                if v > 0:
                    lbl = f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v < 15 else f"{v:.0f}")
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + ymax * 0.014,
                        lbl,
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        color="#1E293B",
                    )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([lbl for lbl, _ in active], fontsize=8.8)
        ax.set_ylabel(metric_name)
        ax.set_title(metric_name.split(" — ")[0], pad=10, color="#0F172A")
        if ymax > 0:
            ax.set_ylim(0, ymax * 1.18)

    handles, labels = ax_ttft.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=len(engines), fontsize=10)
    fig.suptitle(
        f"{model} — Latency Profile Across Scenarios ({_hw_label(runs)})",
        y=1.08,
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{model}_03_latency_scenarios.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_prefix_cache_and_boot(model: str, runs: dict[str, dict[str, tp.Any]], out_dir: str) -> str | None:
    """Plot 4: Prefix-cache performance (if available) + Long-Context RAG + Cold-Start Boot Time."""
    engines = [e for e in ENGINE_ORDER if e in runs]
    pc_keys = [(2048, 256, 16, 0.75), (2048, 256, 64, 0.75)]
    has_pc = any(k in runs[e]["_cell_map"] for e in engines for k in pc_keys)
    left_keys = pc_keys if has_pc else [(4096, 256, 1, 0.0), (4096, 256, 16, 0.0)]
    left_title = "75% Shared Prefix Cache (2048 in -> 256 out)" if has_pc else "Long-Context RAG (4096 in -> 256 out)"

    fig, (ax_left, ax_boot) = plt.subplots(1, 2, figsize=(13.0, 4.9), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left panel: Prefix Cache (or Long-Context RAG) exact output throughput
    _clean_spines(ax_left)
    x_pos = np.arange(len(left_keys))
    n_eng = len(engines)
    width = 0.72 / max(n_eng, 1)
    ymax = 0.0
    for idx, eng in enumerate(engines):
        meta = ENGINE_META[eng]
        cmap = runs[eng]["_cell_map"]
        vals = [_exact_out_tps(cmap[k]) if k in cmap else 0.0 for k in left_keys]
        ymax = max(ymax, max(vals, default=0.0))
        offset = (idx - (n_eng - 1) / 2.0) * width
        bars = ax_left.bar(
            x_pos + offset,
            vals,
            width=width * 0.9,
            color=meta["color"],
            alpha=0.88,
            label=meta["label"],
            zorder=meta["zorder"],
        )
        for b, v in zip(bars, vals, strict=False):
            if v > 0:
                ax_left.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + ymax * 0.015,
                    _fmt_k(v),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#1E293B",
                )
    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels([f"c={k[2]}" for k in left_keys], fontweight="bold")
    ax_left.set_ylabel("Exact Output Throughput (tok/s, higher is better)")
    ax_left.set_title(left_title, pad=10, color="#0F172A")
    if ymax > 0:
        ax_left.set_ylim(0, ymax * 1.2)

    # Right panel: Cold-start server boot time (horizontal bars)
    _clean_spines(ax_boot)
    boot_engines = [e for e in engines if runs[e].get("startup_s") is not None]
    y_pos = np.arange(len(boot_engines))
    boot_vals = [float(runs[e]["startup_s"]) for e in boot_engines]
    boot_colors = [ENGINE_META[e]["color"] for e in boot_engines]
    boot_labels = [ENGINE_META[e]["label"] for e in boot_engines]
    bmax = max(boot_vals, default=1.0)
    bars = ax_boot.barh(y_pos, boot_vals, color=boot_colors, alpha=0.88, height=0.55)
    for b, v in zip(bars, boot_vals, strict=False):
        ax_boot.text(
            v + bmax * 0.02, b.get_y() + b.get_height() / 2.0, f"{v:.1f}s", va="center", fontsize=9.5, fontweight="bold"
        )
    ax_boot.set_yticks(y_pos)
    ax_boot.set_yticklabels(boot_labels, fontweight="bold")
    ax_boot.invert_yaxis()
    ax_boot.set_xlabel("Cold-Start Server Boot & Compile Time (s, lower is better)")
    ax_boot.set_title("Cold-Start Time-to-Ready", pad=10, color="#0F172A")
    ax_boot.set_xlim(0, bmax * 1.24)

    handles, labels = ax_left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=len(engines), fontsize=10)
    fig.suptitle(
        f"{model} — Prefix Reuse & Operational Startup ({_hw_label(runs)})",
        y=1.08,
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{model}_04_prefix_cache_and_boot.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _order_models(names: tp.Iterable[str]) -> list[str]:
    preferred = [
        "Llama-3.1-8B-Instruct",
        "Qwen3-8B",
        "Qwen3-32B",
        "Qwen3-30B-A3B",
        "Gemma-4-31B-it",
        "Gemma-4-26B-A4B-it",
    ]
    rank = {m: i for i, m in enumerate(preferred)}
    return sorted(names, key=lambda m: (rank.get(m, 999), m))


def _fmt_compact(v: float) -> str:
    if v >= 10000:
        return f"{v / 1000:.1f}K"
    if v >= 1000:
        return f"{v / 1000:.2f}K"
    if v >= 100:
        return f"{v:.0f}"
    return f"{v:.1f}"


def plot_cross_model_summary(grouped: dict[str, dict[str, dict[str, tp.Any]]], out_dir: str) -> list[str]:
    """Generate cross-model 2x2 throughput overview across benchmarked engines."""
    models = _order_models(grouped.keys())
    if not models:
        return []
    compare_engines = [e for e in ENGINE_ORDER if any(e in grouped[m] for m in models)]
    if not compare_engines:
        return []

    panels = [
        ("Interactive Single-User (512/256 c=1)", (512, 256, 1, 0.0)),
        ("Interactive Production (512/256 c=32)", (512, 256, 32, 0.0)),
        ("High-Concurrency Serving (1024/512 c=64)", (1024, 512, 64, 0.0)),
        ("Long-Context RAG (4096/256 c=16)", (4096, 256, 16, 0.0)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8))
    x_pos = np.arange(len(models))
    n_eng = len(compare_engines)
    width = min(0.28, 0.78 / max(n_eng, 1))

    for ax, (title, key) in zip(axes.flat, panels, strict=False):
        _clean_spines(ax)
        ymax = 0.0
        for idx, eng in enumerate(compare_engines):
            meta = ENGINE_META[eng]
            vals = []
            for m in models:
                r = grouped[m].get(eng)
                vals.append(_exact_out_tps(r["_cell_map"][key]) if (r and key in r["_cell_map"]) else 0.0)
            ymax = max(ymax, max(vals, default=0.0))
            offset = (idx - (n_eng - 1) / 2.0) * width
            bars = ax.bar(
                x_pos + offset,
                vals,
                width=width * 0.88,
                color=meta["color"],
                alpha=0.88,
                label=meta["label"],
                zorder=meta["zorder"],
            )
            for b, v in zip(bars, vals, strict=False):
                if v > 0:
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + ymax * 0.015,
                        _fmt_compact(v),
                        ha="center",
                        va="bottom",
                        fontsize=7.3,
                        color="#1E293B",
                    )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(models, rotation=14, ha="right", fontsize=9.2, fontweight="bold")
        ax.set_ylabel("Exact Output tok/s")
        ax.set_title(title, pad=10, color="#0F172A")
        if ymax > 0:
            ax.set_ylim(0, ymax * 1.2)

    hw_desc = _hw_label({f"{m}:{e}": p for m in models for e, p in grouped[m].items()})
    engine_titles = " / ".join(ENGINE_META[e]["label"] for e in compare_engines)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=n_eng, fontsize=11)
    fig.suptitle(
        f"Multi-Model Serving Throughput Overview — {engine_titles} ({hw_desc})",
        y=1.05,
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.tight_layout()
    p1 = os.path.join(out_dir, "summary_01_all_models_overview.png")
    fig.savefig(p1)
    plt.close(fig)
    return [p1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TPU serving benchmark plots.")
    parser.add_argument("--input-dir", required=True, help="Directory containing benchmark JSON files")
    parser.add_argument("--output-dir", required=True, help="Directory where PNG plots will be saved")
    args = parser.parse_args()

    _configure_style()
    os.makedirs(args.output_dir, exist_ok=True)
    grouped = load_results(args.input_dir)
    if not grouped:
        raise SystemExit(f"No valid benchmark JSON files found in {args.input_dir}")

    generated: list[str] = []
    for model, runs in sorted(grouped.items()):
        for fn in (plot_throughput_scaling, plot_pareto_frontier, plot_latency_scenarios, plot_prefix_cache_and_boot):
            out = fn(model, runs, args.output_dir)
            if out:
                generated.append(out)
    generated.extend(plot_cross_model_summary(grouped, args.output_dir))
    print(f"Generated {len(generated)} plots in {args.output_dir}:")
    for p in generated:
        print(f"  - {os.path.basename(p)}")


if __name__ == "__main__":
    main()
