// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type {
  EasyDeLBenchmarkSpec,
  EasyDeLCatalogResponse,
  EasyDeLRuntimeSpec,
  EasyDeLWorkflowMode,
  WorkflowHardwareTemplate,
  WorkflowTrackingTemplate,
} from "../../types";

export interface YamlParseError {
  message: string;
  line: number;
  column: number;
}

export interface YamlParseResult {
  value: Record<string, unknown> | null;
  error?: YamlParseError;
}

export interface ClientSecretFinding {
  code: string;
  path: string;
  message: string;
}

// ---------------------------------------------------------------------------
// Defaults & Curated Fallback Catalog
// ---------------------------------------------------------------------------

export function createDefaultRuntime(): EasyDeLRuntimeSpec {
  return {
    install_mode: "easydel_setup",
    repo: "erfanzar/EasyDeL",
    ref: "main",
    resolved_commit: null,
    pin_ref: true,
    accelerator: "auto",
    torch_cpu: true,
    extra_dependencies: [],
    extra_packages: [],
    python_imports: [],
    python_hooks: [],
    python_executable: "python",
    config_filename: "easydel-workflow.yaml",
    extra_elarge_args: [],
    custom_setup_script: null,
    setup_timeout_seconds: 1800,
    workspace: null,
  };
}

export function createDefaultHardware(): WorkflowHardwareTemplate {
  return {
    fleet: null,
    shape: null,
    pods: 1,
    zone: null,
    tpu_chips: null,
    priority_band: "interactive",
    estimated_duration_seconds: 28_800,
    max_retries: 10,
    max_failure_retries: 0,
    max_preemption_retries: 10,
    checkpointable: false,
    checkpoint_hook: null,
    checkpoint_output_uri: null,
    checkpoint_grace_seconds: 0,
    reclaim_policy: "requeue",
    named_assets: [],
    cross_region_transfer_policy: null,
  };
}

export function createDefaultTracking(): WorkflowTrackingTemplate {
  return {
    auto_link_eyvan_track: true,
    experiment_id: null,
    run_group: null,
    run_tags: [],
    run_visibility: null,
    report_progress: true,
  };
}

export const BUILTIN_EASYDEL_BENCHMARKS: EasyDeLBenchmarkSpec[] = [
  {
    id: "aime24",
    display_name: "AIME 2024",
    category: "math",
    runner: "api",
    description: "30 American Invitational Mathematics Examination 2024 competition problems with integer answers.",
    dataset: "HuggingFaceH4/aime_2024",
    aliases: ["aime_2024", "aime-2024"],
    num_items: 30,
    default_k: 8,
    default_max_tokens: 32768,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "math_int",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "aime25",
    display_name: "AIME 2025",
    category: "math",
    runner: "api",
    description: "30 AIME 2025 I and II competition problems with integer answers.",
    dataset: "opencompass/AIME2025",
    aliases: ["aime_2025", "aime-2025"],
    num_items: 30,
    default_k: 8,
    default_max_tokens: 32768,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "math_int",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "amc23",
    display_name: "AMC 2023",
    category: "math",
    runner: "api",
    description: "40 American Mathematics Competitions 2023 problems with symbolic and numeric answers.",
    dataset: "math-ai/amc23",
    aliases: ["amc_2023", "amc-23"],
    num_items: 40,
    default_k: 4,
    default_max_tokens: 32768,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "math_expr",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "math500",
    display_name: "MATH-500",
    category: "math",
    runner: "api",
    description: "500 competition mathematics problems spanning seven subjects from the Hendrycks MATH benchmark.",
    dataset: "HuggingFaceH4/MATH-500",
    aliases: ["math_500", "math-500"],
    num_items: 500,
    default_k: 1,
    default_max_tokens: 32768,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "math_expr",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "hmmt_feb25",
    display_name: "HMMT Feb 2025",
    category: "math",
    runner: "api",
    description: "30 Harvard-MIT Mathematics Tournament February 2025 competition problems.",
    dataset: "MathArena/hmmt_feb_2025",
    aliases: ["hmmt_feb_2025", "hmmt25"],
    num_items: 30,
    default_k: 4,
    default_max_tokens: 32768,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "math_expr",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "olympiadbench_math",
    display_name: "OlympiadBench Math (EN)",
    category: "math",
    runner: "api",
    description: "English open-ended text-only competition mathematics problems (OE_TO_maths_en_COMP).",
    dataset: "Hothan/OlympiadBench",
    aliases: ["olympiadbench", "olympiad_bench_math"],
    num_items: null,
    default_k: 1,
    default_max_tokens: 32768,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "math_expr",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "gsm8k_cot",
    display_name: "GSM8K (CoT API)",
    category: "math",
    runner: "api",
    description: "1,319 grade-school math word problems evaluated with chain-of-thought reasoning over chat API.",
    dataset: "openai/gsm8k",
    aliases: ["gsm8k-cot"],
    num_items: 1319,
    default_k: 1,
    default_max_tokens: 8192,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "math_expr",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "gpqa_diamond",
    display_name: "GPQA Diamond",
    category: "science",
    runner: "api",
    description: "198 PhD-level biology, chemistry, and physics multiple-choice questions (gpqa_diamond split).",
    dataset: "Idavidrein/gpqa",
    aliases: ["gpqa-diamond"],
    num_items: 198,
    default_k: 4,
    default_max_tokens: 32768,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "mcqa",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "mmlu_pro",
    display_name: "MMLU-Pro",
    category: "science",
    runner: "api",
    description: "12,032 reasoning-focused 10-way multiple-choice questions across 14 academic disciplines.",
    dataset: "TIGER-Lab/MMLU-Pro",
    aliases: ["mmlu-pro"],
    num_items: 12032,
    default_k: 1,
    default_max_tokens: 16384,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "mcqa",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "supergpqa",
    display_name: "SuperGPQA",
    category: "science",
    runner: "api",
    description: "26,529 graduate-level 10-way multiple-choice questions across 285 disciplines.",
    dataset: "m-a-p/SuperGPQA",
    aliases: ["super_gpqa", "super-gpqa"],
    num_items: 26529,
    default_k: 1,
    default_max_tokens: 16384,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "mcqa",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "hle_text",
    display_name: "Humanity's Last Exam (Text)",
    category: "science",
    runner: "api",
    description: "Text-only subset of Humanity's Last Exam frontier research questions.",
    dataset: "cais/hle",
    aliases: ["hle", "hle-text"],
    num_items: null,
    default_k: 1,
    default_max_tokens: 32768,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "short_answer",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "ifeval",
    display_name: "IFEval",
    category: "science",
    runner: "api",
    description: "541 instruction-following prompts with programmatic verifiable formatting and content constraints.",
    dataset: "google/IFEval",
    aliases: ["if_eval", "if-eval"],
    num_items: 541,
    default_k: 1,
    default_max_tokens: 8192,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "ifeval",
    primary_metric: "avg_at_k",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "lcb_v6",
    display_name: "LiveCodeBench v6",
    category: "coding",
    runner: "api",
    description: "175 competitive programming problems from LiveCodeBench test6.jsonl graded by real execution.",
    dataset: "livecodebench/code_generation_lite",
    aliases: ["livecodebench_v6", "lcb-v6"],
    num_items: 175,
    default_k: 1,
    default_max_tokens: 65536,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "livecodebench",
    primary_metric: "pass_at_k",
    requires_code_execution: true,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "livecodebench",
    display_name: "LiveCodeBench (v5 + v6)",
    category: "coding",
    runner: "api",
    description: "Combined LiveCodeBench test5.jsonl and test6.jsonl competitive programming suite with execution.",
    dataset: "livecodebench/code_generation_lite",
    aliases: ["lcb", "lcb_v5_v6"],
    num_items: null,
    default_k: 1,
    default_max_tokens: 65536,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "livecodebench",
    primary_metric: "pass_at_k",
    requires_code_execution: true,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "humaneval_plus",
    display_name: "HumanEval+",
    category: "coding",
    runner: "api",
    description: "164 Python function synthesis problems with EvalPlus expanded unit test suites.",
    dataset: "evalplus/humanevalplus",
    aliases: ["humaneval+", "humaneval-plus"],
    num_items: 164,
    default_k: 1,
    default_max_tokens: 16384,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "evalplus",
    primary_metric: "pass_at_k",
    requires_code_execution: true,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "mbpp_plus",
    display_name: "MBPP+",
    category: "coding",
    runner: "api",
    description: "378 practical Python programming problems with EvalPlus expanded unit test suites.",
    dataset: "evalplus/mbppplus",
    aliases: ["mbpp+", "mbpp-plus"],
    num_items: 378,
    default_k: 1,
    default_max_tokens: 16384,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "evalplus",
    primary_metric: "pass_at_k",
    requires_code_execution: true,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "deep_swe_1_1",
    display_name: "DeepSWE 1.1",
    category: "agentic",
    runner: "harbor",
    description: "113 multi-language feature software engineering tasks executed in Docker via Harbor.",
    dataset: "datacurve/deep-swe-1-1",
    aliases: ["deep-swe-1-1", "deepswe_1_1", "deepswe"],
    num_items: 113,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "harbor_verifier",
    primary_metric: "pass_rate",
    requires_code_execution: true,
    requires_docker: true,
    default_agent: "claude-code",
  },
  {
    id: "terminal_bench_2_1",
    display_name: "Terminal-Bench 2.1",
    category: "agentic",
    runner: "harbor",
    description: "89 end-to-end Linux terminal, systems, and DevOps tasks executed in Docker via Harbor.",
    dataset: "terminal-bench/terminal-bench-2-1",
    aliases: ["terminal-bench-2-1", "terminal_bench", "tbench_2_1"],
    num_items: 89,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "harbor_verifier",
    primary_metric: "pass_rate",
    requires_code_execution: true,
    requires_docker: true,
    default_agent: "claude-code",
  },
  {
    id: "swe_bench_pro",
    display_name: "SWE-bench Pro",
    category: "agentic",
    runner: "harbor",
    description: "731 multi-language repository-level software engineering tasks executed in Docker via Harbor.",
    dataset: "cais/swebenchpro",
    aliases: ["swe-bench-pro", "swebenchpro", "swebench_pro"],
    num_items: 731,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "harbor_verifier",
    primary_metric: "pass_rate",
    requires_code_execution: true,
    requires_docker: true,
    default_agent: "claude-code",
  },
  {
    id: "swe_bench_verified",
    display_name: "SWE-bench Verified",
    category: "agentic",
    runner: "harbor",
    description: "500 human-verified Python repository bug-fixing tasks executed in Docker via Harbor.",
    dataset: "swebench-verified",
    aliases: ["swe-bench-verified", "swebench_verified", "swebench-verified"],
    num_items: 500,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.6,
    default_top_p: 0.95,
    grader: "harbor_verifier",
    primary_metric: "pass_rate",
    requires_code_execution: true,
    requires_docker: true,
    default_agent: "claude-code",
  },
  {
    id: "mmlu",
    display_name: "MMLU",
    category: "lm_eval",
    runner: "lm_eval",
    description: "Massive Multitask Language Understanding 57-subject multiple-choice benchmark via lm-eval.",
    dataset: "mmlu",
    aliases: [],
    num_items: 14042,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.0,
    default_top_p: 0.95,
    grader: "lm_eval",
    primary_metric: "acc",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "hellaswag",
    display_name: "HellaSwag",
    category: "lm_eval",
    runner: "lm_eval",
    description: "Commonsense natural language inference completion benchmark via lm-eval.",
    dataset: "hellaswag",
    aliases: [],
    num_items: 10042,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.0,
    default_top_p: 0.95,
    grader: "lm_eval",
    primary_metric: "acc_norm",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "arc_challenge",
    display_name: "ARC-Challenge",
    category: "lm_eval",
    runner: "lm_eval",
    description: "AI2 Reasoning Challenge difficult grade-school science multiple-choice benchmark via lm-eval.",
    dataset: "arc_challenge",
    aliases: [],
    num_items: 1172,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.0,
    default_top_p: 0.95,
    grader: "lm_eval",
    primary_metric: "acc_norm",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "winogrande",
    display_name: "WinoGrande",
    category: "lm_eval",
    runner: "lm_eval",
    description: "Large-scale adversarial Winograd schema commonsense coreference benchmark via lm-eval.",
    dataset: "winogrande",
    aliases: [],
    num_items: 1267,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.0,
    default_top_p: 0.95,
    grader: "lm_eval",
    primary_metric: "acc",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "bbh",
    display_name: "BIG-Bench Hard",
    category: "lm_eval",
    runner: "lm_eval",
    description: "23 challenging BIG-Bench reasoning tasks evaluated via lm-evaluation-harness.",
    dataset: "bbh",
    aliases: [],
    num_items: 6511,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.0,
    default_top_p: 0.95,
    grader: "lm_eval",
    primary_metric: "exact_match",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "truthfulqa_mc2",
    display_name: "TruthfulQA MC2",
    category: "lm_eval",
    runner: "lm_eval",
    description: "TruthfulQA multi-true normalized probability truthfulness benchmark via lm-eval.",
    dataset: "truthfulqa_mc2",
    aliases: [],
    num_items: 817,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.0,
    default_top_p: 0.95,
    grader: "lm_eval",
    primary_metric: "acc",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "gsm8k",
    display_name: "GSM8K (lm-eval)",
    category: "lm_eval",
    runner: "lm_eval",
    description: "Grade-school math word problems evaluated via lm-evaluation-harness.",
    dataset: "gsm8k",
    aliases: [],
    num_items: 1319,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.0,
    default_top_p: 0.95,
    grader: "lm_eval",
    primary_metric: "exact_match",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "piqa",
    display_name: "PIQA",
    category: "lm_eval",
    runner: "lm_eval",
    description: "Physical Interaction QA commonsense benchmark via lm-evaluation-harness.",
    dataset: "piqa",
    aliases: [],
    num_items: 1838,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.0,
    default_top_p: 0.95,
    grader: "lm_eval",
    primary_metric: "acc_norm",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
  {
    id: "boolq",
    display_name: "BoolQ",
    category: "lm_eval",
    runner: "lm_eval",
    description: "Yes/no reading comprehension questions from naturally occurring queries via lm-eval.",
    dataset: "boolq",
    aliases: [],
    num_items: 3270,
    default_k: 1,
    default_max_tokens: null,
    default_temperature: 0.0,
    default_top_p: 0.95,
    grader: "lm_eval",
    primary_metric: "acc",
    requires_code_execution: false,
    requires_docker: false,
    default_agent: null,
  },
];

function groupBenchmarksByCategory(items: EasyDeLBenchmarkSpec[]): Record<string, EasyDeLBenchmarkSpec[]> {
  const grouped: Record<string, EasyDeLBenchmarkSpec[]> = {};
  for (const item of items) {
    if (!grouped[item.category]) grouped[item.category] = [];
    grouped[item.category].push(item);
  }
  return grouped;
}

export const BUILTIN_EASYDEL_CATALOG: EasyDeLCatalogResponse = {
  etag: "builtin-fallback",
  catalog_sha256: "builtin-fallback",
  easydel_revision: "workspace",
  schema_revision: "workspace",
  modes: {
    sft: {
      id: "sft",
      label: "SFT",
      description: "Supervised fine-tuning on chat or instruction datasets with sequence packing.",
      default_trainer: "sft",
      trainers: ["sft", "base", "clm"],
      default_actions: ["validate", "train"],
      template: {
        model: { name_or_path: "Qwen/Qwen3-8B", task: "causal-language-model" },
        loader: { dtype: "bf16", param_dtype: "bf16", precision: "default" },
        sharding: {
          axis_dims: [1, 1, -1, 1, 1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
          auto_shard_model: true,
        },
        base_config: {
          values: {
            attn_mechanism: "auto",
            gradient_checkpointing: "nothing_saveable",
            attn_softmax_dtype: "fp32",
          },
        },
        mixture: {
          informs: [
            {
              type: "huggingface",
              data_files: "trl-lib/Capybara",
              split: "train",
              content_field: "messages",
            },
          ],
          pack_tokens: true,
        },
        trainer: {
          trainer_type: "sft",
          learning_rate: 2e-5,
          total_batch_size: 32,
          gradient_accumulation_steps: 1,
          max_length: 4096,
          num_train_epochs: 1,
          optimizer: "adamw",
          scheduler: "cosine",
          warmup_steps: 100,
          save_directory: "EasyDeL-Checkpoints",
          save_steps: 250,
        },
        actions: ["validate", "train"],
      },
    },
    preference: {
      id: "preference",
      label: "Preference",
      description: "Offline & online preference alignment (DPO, ORPO, CPO, KTO, BCO, XPO, Nash-MD).",
      default_trainer: "dpo",
      trainers: ["dpo", "orpo", "cpo", "kto", "bco", "online_dpo", "tpo", "nash-md", "xpo"],
      default_actions: ["validate", "train"],
      template: {
        model: { name_or_path: "Qwen/Qwen3-8B", task: "causal-language-model" },
        loader: { dtype: "bf16", param_dtype: "bf16" },
        sharding: {
          axis_dims: [1, 1, -1, 1, 1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
          auto_shard_model: true,
        },
        base_config: {
          values: { attn_mechanism: "auto", gradient_checkpointing: "nothing_saveable" },
        },
        mixture: {
          informs: [{ type: "huggingface", data_files: "trl-lib/ultrafeedback_binarized", split: "train" }],
        },
        trainer: {
          trainer_type: "dpo",
          beta: 0.1,
          loss_type: "sigmoid",
          learning_rate: 1e-6,
          total_batch_size: 32,
          gradient_accumulation_steps: 1,
          max_length: 2048,
          max_prompt_length: 1024,
          num_train_epochs: 1,
          optimizer: "adamw",
          save_directory: "EasyDeL-Checkpoints",
          save_steps: 250,
        },
        actions: ["validate", "train"],
      },
    },
    online_rl: {
      id: "online_rl",
      label: "Online RL / ORL",
      description: "Rollout-based RL with eSurge generation (GRPO, GSPO, GFPO, GDPO, PPO, RLOO, SAO, RLVR).",
      default_trainer: "grpo",
      trainers: [
        "grpo",
        "gspo",
        "gspo_token",
        "gfpo",
        "gdpo",
        "gmpo",
        "dppo",
        "rloo",
        "reinforce_plus_plus",
        "ppo",
        "vapo",
        "sao",
        "compaction_rl",
        "async_grpo",
        "rlvr",
        "papo",
        "nemo_gym",
        "sdpo",
        "sdft",
        "ssd",
      ],
      default_actions: ["validate", "train"],
      template: {
        model: { name_or_path: "Qwen/Qwen3-8B", task: "causal-language-model" },
        loader: { dtype: "bf16", param_dtype: "bf16" },
        sharding: {
          axis_dims: [1, 1, -1, 1, 1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
          auto_shard_model: true,
        },
        base_config: {
          values: { attn_mechanism: "auto", gradient_checkpointing: "nothing_saveable" },
        },
        esurge: {
          runtime: { max_model_len: 4096, max_num_seqs: 64 },
          cache: { hbm_utilization: 0.85, enable_prefix_caching: true },
        },
        mixture: {
          informs: [{ type: "huggingface", data_files: "openai/gsm8k", split: "train" }],
        },
        trainer: {
          trainer_type: "grpo",
          loss_type: "grpo",
          num_generations: 8,
          beta: 0.04,
          learning_rate: 1e-6,
          total_batch_size: 16,
          gradient_accumulation_steps: 1,
          max_prompt_length: 1024,
          max_completion_length: 1024,
          temperature: 0.7,
          esurge_importance_sampling_mode: "token_icepop",
          environment: "math_verify",
          num_train_epochs: 1,
          optimizer: "adamw",
          save_directory: "EasyDeL-Checkpoints",
          save_steps: 100,
        },
        actions: ["validate", "train"],
      },
    },
    agent_flow: {
      id: "agent_flow",
      label: "AgentFlow",
      description: "Multi-turn agentic RL over local, Kiri, Docker, or PrimeHub environments.",
      default_trainer: "agent_flow",
      trainers: ["agent_flow"],
      default_actions: ["validate", "train"],
      template: {
        model: { name_or_path: "Qwen/Qwen3-8B", task: "causal-language-model" },
        loader: { dtype: "bf16", param_dtype: "bf16" },
        sharding: {
          axis_dims: [1, 1, -1, 1, 1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
          auto_shard_model: true,
        },
        base_config: {
          values: { attn_mechanism: "auto", gradient_checkpointing: "nothing_saveable" },
        },
        esurge: {
          runtime: { max_model_len: 8192, max_num_seqs: 64 },
          cache: { hbm_utilization: 0.85, enable_prefix_caching: true },
          parsing: { tool_parser: "hermes" },
        },
        trainer: {
          trainer_type: "agent_flow",
          base_trainer_type: "gspo",
          environment: "python_tir",
          environment_backend: "local",
          max_turns: 6,
          context_mode: "chat",
          reward_mode: "final",
          per_turn_max_tokens: 1024,
          num_generations: 8,
          learning_rate: 2e-6,
          total_batch_size: 16,
          gradient_accumulation_steps: 1,
          save_directory: "EasyDeL-Checkpoints",
          save_steps: 100,
        },
        actions: ["validate", "train"],
      },
    },
    distillation: {
      id: "distillation",
      label: "Distillation",
      description: "Teacher-to-student knowledge distillation (GKD, On-Policy Distillation, SeqKD, GOLD, MiniLLM).",
      default_trainer: "distillation",
      trainers: [
        "distillation",
        "gkd",
        "on_policy_distillation",
        "seq_kd",
        "sparse_distillation",
        "gold",
        "minillm",
        "speculative_decoding",
      ],
      default_actions: ["validate", "train"],
      template: {
        model: { name_or_path: "Qwen/Qwen3-1.7B", task: "causal-language-model" },
        teacher_model: { name_or_path: "Qwen/Qwen3-8B", task: "causal-language-model" },
        loader: { dtype: "bf16", param_dtype: "bf16" },
        sharding: {
          axis_dims: [1, 1, -1, 1, 1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
          auto_shard_model: true,
        },
        mixture: {
          informs: [{ type: "huggingface", data_files: "trl-lib/Capybara", split: "train", content_field: "messages" }],
        },
        trainer: {
          trainer_type: "distillation",
          temperature: 2.0,
          alpha: 0.9,
          learning_rate: 2e-5,
          total_batch_size: 32,
          gradient_accumulation_steps: 1,
          max_length: 4096,
          num_train_epochs: 1,
          save_directory: "EasyDeL-Checkpoints",
          save_steps: 250,
        },
        actions: ["validate", "train"],
      },
    },
    reward: {
      id: "reward",
      label: "Reward / PRM",
      description: "Scalar reward models, process reward models (PRM), and text embedding models.",
      default_trainer: "reward",
      trainers: ["reward", "prm", "embedding"],
      default_actions: ["validate", "train"],
      template: {
        model: { name_or_path: "Qwen/Qwen3-8B", task: "sequence-classification", extra_kwargs: { num_labels: 1 } },
        loader: { dtype: "bf16", param_dtype: "bf16" },
        sharding: {
          axis_dims: [1, 1, -1, 1, 1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
          auto_shard_model: true,
        },
        mixture: {
          informs: [{ type: "huggingface", data_files: "trl-lib/ultrafeedback_binarized", split: "train" }],
        },
        trainer: {
          trainer_type: "reward",
          learning_rate: 1e-5,
          total_batch_size: 32,
          gradient_accumulation_steps: 1,
          max_length: 2048,
          num_train_epochs: 1,
          save_directory: "EasyDeL-Checkpoints",
          save_steps: 250,
        },
        actions: ["validate", "train"],
      },
    },
    eval: {
      id: "eval",
      label: "Eval",
      description: "Benchmark evaluation with lm-evaluation-harness backed by eSurge.",
      default_trainer: null,
      trainers: [],
      default_actions: ["validate", { eval: { tasks: ["gsm8k"], num_fewshot: 5, output_path: "eval_results.json" } }],
      template: {
        model: { name_or_path: "Qwen/Qwen3-8B", task: "causal-language-model" },
        loader: { dtype: "bf16", param_dtype: "bf16" },
        sharding: {
          axis_dims: [1, 1, 1, 1, -1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
          auto_shard_model: true,
        },
        esurge: {
          runtime: { max_model_len: 8192, max_num_seqs: 64 },
          cache: { hbm_utilization: 0.85, enable_prefix_caching: true },
        },
        eval: { max_new_tokens: 2048, temperature: 0.0, apply_chat_template: true },
        actions: ["validate", { eval: { tasks: ["gsm8k"], num_fewshot: 5, output_path: "eval_results.json" } }],
      },
    },
    serve: {
      id: "serve",
      label: "eSurge Serve",
      description: "OpenAI-compatible eSurge inference server (single-engine, multi-host ZMQ, or DP replicas).",
      default_trainer: null,
      trainers: [],
      default_actions: ["validate", { serve: { host: "0.0.0.0", port: 11556 } }],
      template: {
        model: { name_or_path: "Qwen/Qwen3-8B", task: "causal-language-model" },
        loader: { dtype: "bf16", param_dtype: "bf16" },
        sharding: {
          axis_dims: [1, 1, 1, 1, -1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
          auto_shard_model: true,
        },
        esurge: {
          runtime: { max_model_len: 8192, max_num_seqs: 128, async_scheduling: true, overlap_execution: true },
          cache: { hbm_utilization: 0.85, page_size: 128, enable_prefix_caching: true },
          parsing: { tool_parser: null, reasoning_parser: null },
        },
        actions: ["validate", { serve: { host: "0.0.0.0", port: 11556, enable_function_calling: true } }],
      },
    },
    custom: {
      id: "custom",
      label: "Custom Pipeline",
      description: "Composable multi-stage pipeline combining training, eval, serving, and custom Python steps.",
      default_trainer: "sft",
      trainers: ["sft", "grpo", "gspo", "dpo", "agent_flow"],
      default_actions: ["validate", "train", { eval: { tasks: ["gsm8k"], num_fewshot: 5 } }],
      template: {
        model: { name_or_path: "Qwen/Qwen3-8B", task: "causal-language-model" },
        loader: { dtype: "bf16", param_dtype: "bf16" },
        sharding: {
          axis_dims: [1, 1, -1, 1, 1, 1],
          axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"],
          auto_shard_model: true,
        },
        mixture: {
          informs: [{ type: "huggingface", data_files: "trl-lib/Capybara", split: "train", content_field: "messages" }],
        },
        trainer: {
          trainer_type: "sft",
          learning_rate: 2e-5,
          total_batch_size: 32,
          gradient_accumulation_steps: 1,
          max_length: 4096,
          num_train_epochs: 1,
          optimizer: "adamw",
          save_directory: "EasyDeL-Checkpoints",
          save_steps: 250,
        },
        actions: ["validate", "train", { eval: { tasks: ["gsm8k"], num_fewshot: 5 } }],
      },
    },
  },
  trainers: [
    {
      id: "sft",
      class: "SFTConfig",
      module: "easydel.trainers",
      family: "sft",
      summary: "Supervised Fine-Tuning",
      elarge_trainer_type: "sft",
    },
    {
      id: "dpo",
      class: "DPOConfig",
      module: "easydel.trainers",
      family: "preference",
      summary: "Direct Preference Optimization",
      elarge_trainer_type: "dpo",
    },
    {
      id: "orpo",
      class: "ORPOConfig",
      module: "easydel.trainers",
      family: "preference",
      summary: "Odds Ratio Preference Optimization",
      elarge_trainer_type: "orpo",
    },
    {
      id: "cpo",
      class: "CPOConfig",
      module: "easydel.trainers",
      family: "preference",
      summary: "Contrastive Preference Optimization",
      elarge_trainer_type: "cpo",
    },
    {
      id: "kto",
      class: "KTOConfig",
      module: "easydel.trainers",
      family: "preference",
      summary: "Kahneman-Tversky Optimization",
      elarge_trainer_type: "kto",
    },
    {
      id: "grpo",
      class: "GRPOConfig",
      module: "easydel.trainers",
      family: "online_rl",
      summary: "Group Relative Policy Optimization",
      elarge_trainer_type: "grpo",
    },
    {
      id: "gspo",
      class: "GSPOConfig",
      module: "easydel.trainers",
      family: "online_rl",
      summary: "Group Sequence Policy Optimization",
      elarge_trainer_type: "gspo",
    },
    {
      id: "gfpo",
      class: "GFPOConfig",
      module: "easydel.trainers",
      family: "online_rl",
      summary: "Group Filtered Policy Optimization",
      elarge_trainer_type: "gfpo",
    },
    {
      id: "gdpo",
      class: "GDPOConfig",
      module: "easydel.trainers",
      family: "online_rl",
      summary: "Group Decoupled Policy Optimization",
      elarge_trainer_type: "gdpo",
    },
    {
      id: "rloo",
      class: "RLOOConfig",
      module: "easydel.trainers",
      family: "online_rl",
      summary: "REINFORCE Leave-One-Out",
      elarge_trainer_type: "rloo",
    },
    {
      id: "ppo",
      class: "PPOConfig",
      module: "easydel.trainers",
      family: "online_rl",
      summary: "Proximal Policy Optimization",
      elarge_trainer_type: "ppo",
    },
    {
      id: "sao",
      class: "SAOConfig",
      module: "easydel.trainers",
      family: "online_rl",
      summary: "Self-Alignment Optimization",
      elarge_trainer_type: "sao",
    },
    {
      id: "agent_flow",
      class: "AgentFlowConfig",
      module: "easydel.trainers",
      family: "agent_flow",
      summary: "Multi-turn Agentic RL",
      elarge_trainer_type: "agent_flow",
    },
    {
      id: "distillation",
      class: "DistillationConfig",
      module: "easydel.trainers",
      family: "distillation",
      summary: "Knowledge Distillation",
      elarge_trainer_type: "distillation",
    },
    {
      id: "gkd",
      class: "GKDConfig",
      module: "easydel.trainers",
      family: "distillation",
      summary: "Generalized Knowledge Distillation",
      elarge_trainer_type: "gkd",
    },
    {
      id: "on_policy_distillation",
      class: "OnPolicyDistillationConfig",
      module: "easydel.trainers",
      family: "distillation",
      summary: "On-Policy Distillation",
      elarge_trainer_type: "on_policy_distillation",
    },
    {
      id: "reward",
      class: "RewardConfig",
      module: "easydel.trainers",
      family: "reward",
      summary: "Scalar Reward Model Training",
      elarge_trainer_type: "reward",
    },
    {
      id: "prm",
      class: "PRMConfig",
      module: "easydel.trainers",
      family: "reward",
      summary: "Process Reward Model Training",
      elarge_trainer_type: "prm",
    },
    {
      id: "embedding",
      class: "EmbeddingConfig",
      module: "easydel.trainers",
      family: "reward",
      summary: "Contrastive Embedding Training",
      elarge_trainer_type: "embedding",
    },
  ],
  trainers_by_family: {},
  benchmarks: BUILTIN_EASYDEL_BENCHMARKS,
  benchmarks_by_category: groupBenchmarksByCategory(BUILTIN_EASYDEL_BENCHMARKS),
  elarge_schema: {
    root_keys: {},
    sections: {},
    auxiliary_roles: {},
    enums: {},
    elarge_only_trainer_keys: [],
    elarge_environment_trainer_keys: [],
  },
  environments: {
    registered: ["math_verify", "python_tir", "code_judge", "swe_repo", "terminal"],
    harnesses: ["local", "kiri", "docker", "primehub"],
  },
  tool_parsers: ["hermes", "qwen3_xml", "llama3_json", "mistral", "deepseek_v3", "openai"],
  reasoning_parsers: ["deepseek_r1", "qwen3", "qwq", "granite"],
  actions: {
    validate: { aliases: [], params: {} },
    train: { aliases: [], params: {} },
    eval: { aliases: [], params: { tasks: {}, num_fewshot: { default: 0 }, output_path: {} } },
    serve: { aliases: ["server"], params: { host: { default: "0.0.0.0" }, port: { default: 11556 } } },
    serve_replica: { aliases: [], params: {} },
    to_yaml: { aliases: [], params: {} },
    to_json: { aliases: [], params: {} },
  },
};

export function catalogEntryId(entry: string | { id?: string; name?: string }): string {
  if (typeof entry === "string") return entry;
  return entry.id ?? entry.name ?? "";
}

export function catalogEntrySummary(entry: string | { summary?: string }): string | undefined {
  return typeof entry === "string" ? undefined : entry.summary;
}

export function templateForMode(
  mode: EasyDeLWorkflowMode,
  catalog: EasyDeLCatalogResponse | null | undefined,
): Record<string, unknown> {
  const fromCatalog = catalog?.modes?.[mode]?.template;
  const fallback = BUILTIN_EASYDEL_CATALOG.modes[mode]?.template ?? BUILTIN_EASYDEL_CATALOG.modes.sft.template;
  return structuredClone(fromCatalog ?? fallback);
}

// ---------------------------------------------------------------------------
// Path Helpers for Plain Objects
// ---------------------------------------------------------------------------

export function getAtPath(obj: unknown, path: ReadonlyArray<string | number>): unknown {
  let cursor: unknown = obj;
  for (const segment of path) {
    if (cursor === null || cursor === undefined) return undefined;
    if (typeof segment === "number" && Array.isArray(cursor)) {
      cursor = cursor[segment];
    } else if (typeof cursor === "object" && !Array.isArray(cursor)) {
      cursor = (cursor as Record<string, unknown>)[String(segment)];
    } else {
      return undefined;
    }
  }
  return cursor;
}

export function setAtPath(
  obj: Record<string, unknown>,
  path: ReadonlyArray<string | number>,
  value: unknown,
): Record<string, unknown> {
  const clone = structuredClone(obj);
  if (path.length === 0) return clone;
  let cursor: Record<string, unknown> | unknown[] = clone;
  for (let i = 0; i < path.length - 1; i += 1) {
    const key = path[i];
    const nextKey = path[i + 1];
    if (Array.isArray(cursor) && typeof key === "number") {
      if (cursor[key] === null || typeof cursor[key] !== "object") {
        cursor[key] = typeof nextKey === "number" ? [] : {};
      }
      cursor = cursor[key] as Record<string, unknown> | unknown[];
    } else {
      const map = cursor as Record<string, unknown>;
      const k = String(key);
      if (map[k] === null || typeof map[k] !== "object") {
        map[k] = typeof nextKey === "number" ? [] : {};
      }
      cursor = map[k] as Record<string, unknown> | unknown[];
    }
  }
  const last = path[path.length - 1];
  if (Array.isArray(cursor) && typeof last === "number") {
    cursor[last] = value;
  } else {
    (cursor as Record<string, unknown>)[String(last)] = value;
  }
  return clone;
}

export function deleteAtPath(
  obj: Record<string, unknown>,
  path: ReadonlyArray<string | number>,
): Record<string, unknown> {
  const clone = structuredClone(obj);
  if (path.length === 0) return clone;
  let cursor: unknown = clone;
  for (let i = 0; i < path.length - 1; i += 1) {
    const key = path[i];
    if (cursor === null || typeof cursor !== "object") return clone;
    cursor = Array.isArray(cursor) ? cursor[Number(key)] : (cursor as Record<string, unknown>)[String(key)];
  }
  if (cursor === null || typeof cursor !== "object") return clone;
  const last = path[path.length - 1];
  if (Array.isArray(cursor) && typeof last === "number") {
    cursor.splice(last, 1);
  } else {
    delete (cursor as Record<string, unknown>)[String(last)];
  }
  return clone;
}

// ---------------------------------------------------------------------------
// Pure-TS CSP-Safe YAML 1.2 Parser (Block + Flow + Multiline + JSON)
// ---------------------------------------------------------------------------

interface RawLine {
  lineNo: number;
  raw: string;
  indent: number;
  trimmed: string;
}

function stripInlineComment(text: string): string {
  let quote: '"' | "'" | null = null;
  let escaped = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      if (quote === '"' && escaped) {
        escaped = false;
      } else if (quote === '"' && ch === "\\") {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "#" && (i === 0 || /\s/.test(text[i - 1]))) {
      return text.slice(0, i).trimEnd();
    }
  }
  return text.trimEnd();
}

function extractInlineComment(text: string): string {
  let quote: '"' | "'" | null = null;
  let escaped = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      if (quote === '"' && escaped) {
        escaped = false;
      } else if (quote === '"' && ch === "\\") {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "#" && (i === 0 || /\s/.test(text[i - 1]))) {
      return text.slice(i);
    }
  }
  return "";
}

function findUnquotedColon(text: string, allowCompact = false): number {
  let quote: '"' | "'" | null = null;
  let escaped = false;
  let depth = 0;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      if (quote === '"' && escaped) {
        escaped = false;
      } else if (quote === '"' && ch === "\\") {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "[" || ch === "{") {
      depth += 1;
    } else if (ch === "]" || ch === "}") {
      depth = Math.max(0, depth - 1);
    } else if (ch === ":" && depth === 0) {
      const next = text[i + 1];
      if (allowCompact || next === undefined || next === " " || next === "\t") {
        return i;
      }
    }
  }
  return -1;
}

function flowBalance(text: string): number {
  let quote: '"' | "'" | null = null;
  let escaped = false;
  let depth = 0;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      if (quote === '"' && escaped) {
        escaped = false;
      } else if (quote === '"' && ch === "\\") {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "[" || ch === "{") {
      depth += 1;
    } else if (ch === "]" || ch === "}") {
      depth -= 1;
    }
  }
  return depth;
}

function splitTopLevelCommas(text: string): string[] {
  const parts: string[] = [];
  let current = "";
  let quote: '"' | "'" | null = null;
  let escaped = false;
  let depth = 0;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      current += ch;
      if (quote === '"' && escaped) {
        escaped = false;
      } else if (quote === '"' && ch === "\\") {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      current += ch;
    } else if (ch === "[" || ch === "{") {
      depth += 1;
      current += ch;
    } else if (ch === "]" || ch === "}") {
      depth -= 1;
      current += ch;
    } else if (ch === "," && depth === 0) {
      parts.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  if (current.trim() !== "") parts.push(current.trim());
  return parts;
}

function unquoteKey(rawKey: string): string {
  const trimmed = rawKey.trim();
  if (trimmed.length >= 2 && trimmed.startsWith('"') && trimmed.endsWith('"')) {
    try {
      return JSON.parse(trimmed) as string;
    } catch {
      return trimmed.slice(1, -1);
    }
  }
  if (trimmed.length >= 2 && trimmed.startsWith("'") && trimmed.endsWith("'")) {
    return trimmed.slice(1, -1).replace(/''/g, "'");
  }
  return trimmed;
}

function parseScalarOrFlow(raw: string, lineNo: number): unknown {
  const text = raw.trim();
  if (text === "" || text === "null" || text === "Null" || text === "NULL" || text === "~") return null;
  if (text === "true" || text === "True" || text === "TRUE") return true;
  if (text === "false" || text === "False" || text === "FALSE") return false;

  if (text.startsWith('"')) {
    if (!text.endsWith('"') || text.length < 2) {
      throw { message: "Unterminated double-quoted string", line: lineNo, column: 1 } satisfies YamlParseError;
    }
    try {
      return JSON.parse(text);
    } catch {
      throw { message: "Invalid double-quoted escape sequence", line: lineNo, column: 1 } satisfies YamlParseError;
    }
  }

  if (text.startsWith("'")) {
    if (!text.endsWith("'") || text.length < 2) {
      throw { message: "Unterminated single-quoted string", line: lineNo, column: 1 } satisfies YamlParseError;
    }
    return text.slice(1, -1).replace(/''/g, "'");
  }

  if (text.startsWith("[")) {
    if (!text.endsWith("]")) {
      throw { message: "Unclosed flow sequence '['", line: lineNo, column: 1 } satisfies YamlParseError;
    }
    const inner = text.slice(1, -1).trim();
    if (!inner) return [];
    return splitTopLevelCommas(inner).map((item) => parseScalarOrFlow(item, lineNo));
  }

  if (text.startsWith("{")) {
    if (!text.endsWith("}")) {
      throw { message: "Unclosed flow mapping '{'", line: lineNo, column: 1 } satisfies YamlParseError;
    }
    const inner = text.slice(1, -1).trim();
    if (!inner) return {};
    const out: Record<string, unknown> = {};
    for (const pair of splitTopLevelCommas(inner)) {
      const colonIdx = findUnquotedColon(pair, true);
      if (colonIdx < 0) {
        throw {
          message: `Expected ':' in flow mapping entry '${pair}'`,
          line: lineNo,
          column: 1,
        } satisfies YamlParseError;
      }
      const k = unquoteKey(pair.slice(0, colonIdx));
      const v = pair.slice(colonIdx + 1).trim();
      out[k] = parseScalarOrFlow(v, lineNo);
    }
    return out;
  }

  if (/^-?(?:0|[1-9]\d*)$/.test(text)) {
    const parsed = Number(text);
    if (Number.isSafeInteger(parsed)) return parsed;
  }
  if (/^-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$/.test(text) && !/^0\d/.test(text)) {
    const parsed = Number(text);
    if (Number.isFinite(parsed)) return parsed;
  }

  return text;
}

function parseYamlLines(allLines: string[]): unknown {
  const meaningful: RawLine[] = [];
  for (let i = 0; i < allLines.length; i += 1) {
    const raw = allLines[i].replace(/\r$/, "");
    if (raw.includes("\t") && /^\s*\t/.test(raw)) {
      throw { message: "Tabs are not allowed for YAML indentation", line: i + 1, column: 1 } satisfies YamlParseError;
    }
    const noComment = stripInlineComment(raw);
    const trimmed = noComment.trim();
    if (!trimmed || trimmed === "---" || trimmed === "...") continue;
    const indent = raw.length - raw.trimStart().length;
    meaningful.push({ lineNo: i + 1, raw, indent, trimmed });
  }

  if (meaningful.length === 0) return {};

  let idx = 0;

  function parseBlockScalar(parentIndent: number, style: string, startLineNo: number): string {
    const folded = style.startsWith(">");
    const chomp = style.endsWith("-") ? "strip" : style.endsWith("+") ? "keep" : "clip";
    const collected: string[] = [];
    let blockIndent: number | null = null;
    for (let rawIdx = startLineNo; rawIdx < allLines.length; rawIdx += 1) {
      const line = allLines[rawIdx].replace(/\r$/, "");
      if (line.trim() === "") {
        collected.push("");
        continue;
      }
      const lineIndent = line.length - line.trimStart().length;
      if (lineIndent <= parentIndent) break;
      if (blockIndent === null) blockIndent = lineIndent;
      collected.push(line.slice(Math.min(blockIndent, lineIndent)));
      // Advance meaningful index past consumed lines
      while (idx < meaningful.length && meaningful[idx].lineNo <= rawIdx + 1) {
        idx += 1;
      }
    }
    while (collected.length > 0 && collected[collected.length - 1] === "" && chomp !== "keep") {
      collected.pop();
    }
    const joined = folded ? collected.join(" ") : collected.join("\n");
    return chomp === "strip" ? joined : `${joined}\n`;
  }

  function collectFlowValue(initialText: string): string {
    let combined = initialText;
    if (!combined.startsWith("[") && !combined.startsWith("{")) {
      return combined;
    }
    let balance = flowBalance(combined);
    while (balance > 0 && idx < meaningful.length) {
      const nextLine = meaningful[idx];
      idx += 1;
      combined = `${combined} ${nextLine.trimmed}`;
      balance = flowBalance(combined);
    }
    return combined;
  }

  function parseNode(minIndent: number): unknown {
    if (idx >= meaningful.length) return null;
    const first = meaningful[idx];
    if (first.indent < minIndent) return null;
    if (first.trimmed.startsWith("[") || first.trimmed.startsWith("{")) {
      idx += 1;
      return parseScalarOrFlow(collectFlowValue(first.trimmed), first.lineNo);
    }
    if (first.trimmed === "-" || first.trimmed.startsWith("- ")) {
      return parseSequence(first.indent);
    }
    return parseMapping(first.indent);
  }

  function parseSequence(seqIndent: number): unknown[] {
    const items: unknown[] = [];
    while (idx < meaningful.length) {
      const line = meaningful[idx];
      if (line.indent < seqIndent) break;
      if (line.indent > seqIndent) {
        throw {
          message: `Unexpected indentation inside sequence (expected ${seqIndent} spaces, got ${line.indent})`,
          line: line.lineNo,
          column: line.indent + 1,
        } satisfies YamlParseError;
      }
      if (line.trimmed !== "-" && !line.trimmed.startsWith("- ")) break;
      const rest = line.trimmed.slice(1).trim();
      idx += 1;
      if (!rest) {
        if (idx < meaningful.length && meaningful[idx].indent > seqIndent) {
          items.push(parseNode(meaningful[idx].indent));
        } else {
          items.push(null);
        }
        continue;
      }
      const colonIdx = findUnquotedColon(rest);
      if (colonIdx > 0 && !rest.startsWith("{") && !rest.startsWith("[")) {
        const key = unquoteKey(rest.slice(0, colonIdx));
        const valPart = rest.slice(colonIdx + 1).trim();
        const obj: Record<string, unknown> = {};
        const itemIndent = seqIndent + 2;
        if (!valPart) {
          if (idx < meaningful.length && meaningful[idx].indent > itemIndent - 1) {
            obj[key] = parseNode(meaningful[idx].indent);
          } else {
            obj[key] = null;
          }
        } else if (/^[|>][+-]?$/.test(valPart)) {
          obj[key] = parseBlockScalar(itemIndent, valPart, line.lineNo);
        } else {
          obj[key] = parseScalarOrFlow(collectFlowValue(valPart), line.lineNo);
        }
        if (idx < meaningful.length && meaningful[idx].indent >= itemIndent) {
          const more = parseMapping(meaningful[idx].indent);
          Object.assign(obj, more);
        }
        items.push(obj);
      } else {
        items.push(parseScalarOrFlow(collectFlowValue(rest), line.lineNo));
      }
    }
    return items;
  }

  function parseMapping(mapIndent: number): Record<string, unknown> {
    const result: Record<string, unknown> = {};
    while (idx < meaningful.length) {
      const line = meaningful[idx];
      if (line.indent < mapIndent) break;
      if (line.indent > mapIndent) {
        throw {
          message: `Unexpected indentation (expected ${mapIndent} spaces, got ${line.indent})`,
          line: line.lineNo,
          column: line.indent + 1,
        } satisfies YamlParseError;
      }
      if (line.trimmed === "-" || line.trimmed.startsWith("- ")) break;
      const colonIdx = findUnquotedColon(line.trimmed);
      if (colonIdx < 0) {
        throw {
          message: `Expected 'key: value' mapping entry, found '${line.trimmed}'`,
          line: line.lineNo,
          column: line.indent + 1,
        } satisfies YamlParseError;
      }
      const key = unquoteKey(line.trimmed.slice(0, colonIdx));
      const valPart = line.trimmed.slice(colonIdx + 1).trim();
      idx += 1;
      if (!valPart) {
        if (idx < meaningful.length && meaningful[idx].indent > mapIndent) {
          result[key] = parseNode(meaningful[idx].indent);
        } else if (
          idx < meaningful.length &&
          meaningful[idx].indent === mapIndent &&
          (meaningful[idx].trimmed === "-" || meaningful[idx].trimmed.startsWith("- "))
        ) {
          result[key] = parseSequence(mapIndent);
        } else {
          result[key] = null;
        }
      } else if (/^[|>][+-]?$/.test(valPart)) {
        result[key] = parseBlockScalar(mapIndent, valPart, line.lineNo);
      } else {
        result[key] = parseScalarOrFlow(collectFlowValue(valPart), line.lineNo);
      }
    }
    return result;
  }

  return parseNode(meaningful[0].indent);
}

export function parseYamlDocument(text: string): YamlParseResult {
  const trimmed = text.trim();
  if (!trimmed) return { value: {} };
  if (trimmed.startsWith("{")) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return { value: parsed as Record<string, unknown> };
      }
      return { value: null, error: { message: "Root eLarge document must be a mapping/object.", line: 1, column: 1 } };
    } catch {
      // Fall through to YAML flow-mapping parser (supports unquoted keys & comments)
    }
  }
  try {
    const parsed = parseYamlLines(text.split("\n"));
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { value: null, error: { message: "Root eLarge YAML document must be a mapping.", line: 1, column: 1 } };
    }
    return { value: parsed as Record<string, unknown> };
  } catch (err) {
    if (err && typeof err === "object" && "message" in err && "line" in err && "column" in err) {
      return { value: null, error: err as YamlParseError };
    }
    return {
      value: null,
      error: { message: err instanceof Error ? err.message : "Failed to parse YAML", line: 1, column: 1 },
    };
  }
}

// ---------------------------------------------------------------------------
// Deterministic YAML Serializer & Lossless Comment-Preserving Patcher
// ---------------------------------------------------------------------------

const NEEDS_QUOTING_RE =
  /^(?:true|false|yes|no|on|off|null|~|-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$|^[\s"'[\]{}&*!|>%@`?,:#-]|[:]|#\s|\s#|\s$|\n|\r/i;

export function formatYamlScalar(value: unknown): string {
  if (value === null || value === undefined) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "null";
  if (typeof value === "string") {
    if (value === "") return '""';
    if (NEEDS_QUOTING_RE.test(value)) return JSON.stringify(value);
    return value;
  }
  return JSON.stringify(value);
}

function isSimplePrimitiveArray(arr: unknown[]): boolean {
  if (arr.length === 0) return true;
  if (arr.length > 8) return false;
  return arr.every(
    (item) =>
      item === null ||
      typeof item === "boolean" ||
      typeof item === "number" ||
      (typeof item === "string" && item.length <= 28 && !item.includes("\n")),
  );
}

function formatKey(key: string): string {
  return /^[A-Za-z0-9_.-]+$/.test(key) && !NEEDS_QUOTING_RE.test(key) ? key : JSON.stringify(key);
}

export function serializeYaml(value: unknown, indent = 0): string {
  const pad = " ".repeat(indent);
  if (value === null || value === undefined || typeof value !== "object") {
    return formatYamlScalar(value);
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return "[]";
    if (isSimplePrimitiveArray(value)) {
      return `[${value.map((item) => formatYamlScalar(item)).join(", ")}]`;
    }
    const lines: string[] = [];
    for (const item of value) {
      if (item !== null && typeof item === "object" && !Array.isArray(item)) {
        const entries = Object.entries(item as Record<string, unknown>).filter(([, v]) => v !== undefined);
        if (entries.length === 0) {
          lines.push(`${pad}- {}`);
        } else {
          const [firstKey, firstVal] = entries[0];
          const firstRendered = renderEntry(`${pad}- `, indent + 2, firstKey, firstVal);
          lines.push(firstRendered);
          for (let i = 1; i < entries.length; i += 1) {
            const [k, v] = entries[i];
            lines.push(renderEntry(" ".repeat(indent + 2), indent + 2, k, v));
          }
        }
      } else if (Array.isArray(item)) {
        if (isSimplePrimitiveArray(item)) {
          lines.push(`${pad}- [${item.map((x) => formatYamlScalar(x)).join(", ")}]`);
        } else {
          lines.push(`${pad}-`);
          lines.push(serializeYaml(item, indent + 2));
        }
      } else {
        lines.push(`${pad}- ${formatYamlScalar(item)}`);
      }
    }
    return lines.join("\n");
  }

  const entries = Object.entries(value as Record<string, unknown>).filter(([, v]) => v !== undefined);
  if (entries.length === 0) return "{}";
  return entries.map(([k, v]) => renderEntry(pad, indent, k, v)).join("\n");
}

function renderEntry(prefix: string, indent: number, key: string, value: unknown): string {
  const fk = formatKey(key);
  if (value === null || value === undefined || typeof value !== "object") {
    return `${prefix}${fk}: ${formatYamlScalar(value)}`;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return `${prefix}${fk}: []`;
    if (isSimplePrimitiveArray(value)) {
      return `${prefix}${fk}: [${value.map((x) => formatYamlScalar(x)).join(", ")}]`;
    }
    return `${prefix}${fk}:\n${serializeYaml(value, indent + 2)}`;
  }
  const childEntries = Object.entries(value as Record<string, unknown>).filter(([, v]) => v !== undefined);
  if (childEntries.length === 0) return `${prefix}${fk}: {}`;
  return `${prefix}${fk}:\n${serializeYaml(value, indent + 2)}`;
}

interface MappingSpan {
  keyLine: number;
  endLine: number; // exclusive
  indent: number;
  isScalarOnSameLine: boolean;
}

function findMappingSpan(
  lines: string[],
  startLine: number,
  endLine: number,
  expectedIndent: number,
  targetKey: string,
): MappingSpan | null {
  for (let i = startLine; i < endLine; i += 1) {
    const raw = lines[i];
    const noComment = stripInlineComment(raw);
    const trimmed = noComment.trim();
    if (!trimmed) continue;
    const indent = raw.length - raw.trimStart().length;
    if (indent < expectedIndent) break;
    if (indent !== expectedIndent) continue;
    if (trimmed === "-" || trimmed.startsWith("- ")) continue;
    const colonIdx = findUnquotedColon(trimmed);
    if (colonIdx < 0) continue;
    const key = unquoteKey(trimmed.slice(0, colonIdx));
    if (key !== targetKey) continue;
    const valPart = trimmed.slice(colonIdx + 1).trim();
    let blockEnd = i + 1;
    if (valPart.startsWith("{") || valPart.startsWith("[")) {
      let balance = flowBalance(valPart);
      while (balance > 0 && blockEnd < endLine) {
        const nextTrimmed = stripInlineComment(lines[blockEnd]).trim();
        if (nextTrimmed) {
          balance += flowBalance(nextTrimmed);
        }
        blockEnd += 1;
      }
    } else {
      while (blockEnd < endLine) {
        const nextRaw = lines[blockEnd];
        const nextTrimmed = stripInlineComment(nextRaw).trim();
        if (!nextTrimmed) {
          blockEnd += 1;
          continue;
        }
        const nextIndent = nextRaw.length - nextRaw.trimStart().length;
        if (nextIndent <= expectedIndent) {
          // Sequence directly under key at same indent (rare, e.g. `actions:\n- train`)
          if (nextIndent === expectedIndent && !valPart && (nextTrimmed === "-" || nextTrimmed.startsWith("- "))) {
            blockEnd += 1;
            continue;
          }
          break;
        }
        blockEnd += 1;
      }
    }
    // Trim trailing blank lines and standalone comments from the span so sibling comments survive!
    while (blockEnd > i + 1) {
      const prev = lines[blockEnd - 1].trim();
      if (prev === "" || prev.startsWith("#")) {
        blockEnd -= 1;
      } else {
        break;
      }
    }
    return {
      keyLine: i,
      endLine: blockEnd,
      indent: expectedIndent,
      isScalarOnSameLine: Boolean(valPart) && blockEnd === i + 1,
    };
  }
  return null;
}

function buildNestedBlock(keys: string[], value: unknown, baseIndent: number): string[] {
  let nested: unknown = value;
  for (let i = keys.length - 1; i >= 1; i -= 1) {
    nested = { [keys[i]]: nested };
  }
  const rendered = renderEntry(" ".repeat(baseIndent), baseIndent, keys[0], nested);
  return rendered.split("\n");
}

/**
 * Surgically update a nested key in raw YAML text while preserving all comments,
 * blank lines, key ordering, and unknown keys elsewhere in the document.
 */
export function setYamlPath(yamlText: string, path: ReadonlyArray<string | number>, value: unknown): string {
  if (path.length === 0) return yamlText;
  const trimmed = yamlText.trim();
  if (trimmed.startsWith("{")) {
    const parsed = parseYamlDocument(yamlText);
    if (!parsed.value) return yamlText;
    return `${JSON.stringify(setAtPath(parsed.value, path, value), null, 2)}\n`;
  }
  // If path navigates through an array index, mutate that parent array cleanly.
  const firstArrayIdx = path.findIndex((segment) => typeof segment === "number");
  if (firstArrayIdx >= 0) {
    const parsed = parseYamlDocument(yamlText);
    if (!parsed.value) return yamlText;
    const updated = setAtPath(parsed.value, path, value);
    if (firstArrayIdx === 0) {
      return `${serializeYaml(updated)}\n`;
    }
    const parentPath = path.slice(0, firstArrayIdx) as string[];
    return setYamlPath(yamlText, parentPath, getAtPath(updated, parentPath));
  }

  const strPath = path.map(String);
  const hadTrailingNewline = yamlText.endsWith("\n") || yamlText.trim() === "";
  const lines = yamlText.trim() === "" ? [] : yamlText.replace(/\r\n/g, "\n").replace(/\n$/, "").split("\n");

  let rangeStart = 0;
  let rangeEnd = lines.length;
  let currentIndent = 0;

  for (let depth = 0; depth < strPath.length; depth += 1) {
    const segment = strPath[depth];
    const span = findMappingSpan(lines, rangeStart, rangeEnd, currentIndent, segment);
    const isLeaf = depth === strPath.length - 1;

    if (!span) {
      const remaining = strPath.slice(depth);
      const inserted = buildNestedBlock(remaining, value, currentIndent);
      // Insert right before trailing blank lines of the enclosing range.
      let insertAt = rangeEnd;
      while (insertAt > rangeStart && lines[insertAt - 1].trim() === "") {
        insertAt -= 1;
      }
      lines.splice(insertAt, 0, ...inserted);
      return `${lines.join("\n")}${hadTrailingNewline ? "\n" : ""}`;
    }

    if (isLeaf) {
      const inlineComment = span.isScalarOnSameLine ? extractInlineComment(lines[span.keyLine]) : "";
      const rendered = renderEntry(" ".repeat(currentIndent), currentIndent, segment, value).split("\n");
      if (inlineComment && rendered.length === 1) {
        rendered[0] = `${rendered[0]} ${inlineComment}`;
      }
      lines.splice(span.keyLine, span.endLine - span.keyLine, ...rendered);
      return `${lines.join("\n")}${hadTrailingNewline ? "\n" : ""}`;
    }

    // Descend into child mapping block; if existing value was a flow mapping, parse and preserve all sibling keys!
    const existingInline = stripInlineComment(lines[span.keyLine]).trim();
    const colonIdx = findUnquotedColon(existingInline);
    const valPart = colonIdx >= 0 ? existingInline.slice(colonIdx + 1).trim() : "";
    if (valPart) {
      const remaining = strPath.slice(depth + 1);
      const headerComment = extractInlineComment(lines[span.keyLine]);
      const header = `${" ".repeat(currentIndent)}${formatKey(segment)}:${headerComment ? ` ${headerComment}` : ""}`;
      if (valPart.startsWith("{")) {
        const flowText = [
          valPart,
          ...lines.slice(span.keyLine + 1, span.endLine).map((l) => stripInlineComment(l).trim()),
        ]
          .filter(Boolean)
          .join(" ");
        try {
          const existing = parseScalarOrFlow(flowText, span.keyLine + 1);
          if (existing && typeof existing === "object" && !Array.isArray(existing)) {
            const updatedObj = setAtPath(existing as Record<string, unknown>, remaining, value);
            const childLines = serializeYaml(updatedObj, currentIndent + 2).split("\n");
            lines.splice(span.keyLine, span.endLine - span.keyLine, header, ...childLines);
            return `${lines.join("\n")}${hadTrailingNewline ? "\n" : ""}`;
          }
        } catch {
          // Fall back to replacing malformed flow mapping.
        }
      }
      // Replace inline scalar/empty `{}` with block mapping containing remaining keys.
      const childLines = buildNestedBlock(remaining, value, currentIndent + 2);
      lines.splice(span.keyLine, span.endLine - span.keyLine, header, ...childLines);
      return `${lines.join("\n")}${hadTrailingNewline ? "\n" : ""}`;
    }

    // Determine actual child indent if children exist, else default +2.
    let childIndent = currentIndent + 2;
    for (let k = span.keyLine + 1; k < span.endLine; k += 1) {
      const t = stripInlineComment(lines[k]).trim();
      if (!t) continue;
      childIndent = lines[k].length - lines[k].trimStart().length;
      break;
    }
    rangeStart = span.keyLine + 1;
    rangeEnd = span.endLine;
    currentIndent = childIndent;
  }

  return `${lines.join("\n")}${hadTrailingNewline ? "\n" : ""}`;
}

/**
 * Surgically delete a nested key in raw YAML text while preserving all sibling
 * comments, blank lines, and unknown keys.
 */
export function deleteYamlPath(yamlText: string, path: ReadonlyArray<string | number>): string {
  if (path.length === 0) return yamlText;
  const trimmed = yamlText.trim();
  if (trimmed.startsWith("{")) {
    const parsed = parseYamlDocument(yamlText);
    if (!parsed.value) return yamlText;
    return `${JSON.stringify(deleteAtPath(parsed.value, path), null, 2)}\n`;
  }
  const firstArrayIdx = path.findIndex((segment) => typeof segment === "number");
  if (firstArrayIdx >= 0) {
    const parsed = parseYamlDocument(yamlText);
    if (!parsed.value) return yamlText;
    const updated = deleteAtPath(parsed.value, path);
    if (firstArrayIdx === 0) return `${serializeYaml(updated)}\n`;
    const parentPath = path.slice(0, firstArrayIdx) as string[];
    return setYamlPath(yamlText, parentPath, getAtPath(updated, parentPath));
  }

  const strPath = path.map(String);
  const hadTrailingNewline = yamlText.endsWith("\n");
  const lines = yamlText.replace(/\r\n/g, "\n").replace(/\n$/, "").split("\n");

  let rangeStart = 0;
  let rangeEnd = lines.length;
  let currentIndent = 0;

  for (let depth = 0; depth < strPath.length; depth += 1) {
    const segment = strPath[depth];
    const span = findMappingSpan(lines, rangeStart, rangeEnd, currentIndent, segment);
    if (!span) return yamlText;
    if (depth === strPath.length - 1) {
      lines.splice(span.keyLine, span.endLine - span.keyLine);
      return `${lines.join("\n")}${hadTrailingNewline ? "\n" : ""}`;
    }
    const existingInline = stripInlineComment(lines[span.keyLine]).trim();
    const colonIdx = findUnquotedColon(existingInline);
    const valPart = colonIdx >= 0 ? existingInline.slice(colonIdx + 1).trim() : "";
    if (valPart) {
      if (valPart.startsWith("{")) {
        const flowText = [
          valPart,
          ...lines.slice(span.keyLine + 1, span.endLine).map((l) => stripInlineComment(l).trim()),
        ]
          .filter(Boolean)
          .join(" ");
        try {
          const existing = parseScalarOrFlow(flowText, span.keyLine + 1);
          if (existing && typeof existing === "object" && !Array.isArray(existing)) {
            const remaining = strPath.slice(depth + 1);
            const before = JSON.stringify(existing);
            const updatedObj = deleteAtPath(existing as Record<string, unknown>, remaining);
            if (JSON.stringify(updatedObj) === before) {
              return yamlText;
            }
            const headerComment = extractInlineComment(lines[span.keyLine]);
            const rendered = renderEntry(" ".repeat(currentIndent), currentIndent, segment, updatedObj).split("\n");
            if (headerComment) {
              rendered[0] = `${rendered[0]} ${headerComment}`;
            }
            lines.splice(span.keyLine, span.endLine - span.keyLine, ...rendered);
            return `${lines.join("\n")}${hadTrailingNewline ? "\n" : ""}`;
          }
        } catch {
          return yamlText;
        }
      }
      return yamlText;
    }
    let childIndent = currentIndent + 2;
    for (let k = span.keyLine + 1; k < span.endLine; k += 1) {
      const t = stripInlineComment(lines[k]).trim();
      if (!t) continue;
      childIndent = lines[k].length - lines[k].trimStart().length;
      break;
    }
    rangeStart = span.keyLine + 1;
    rangeEnd = span.endLine;
    currentIndent = childIndent;
  }
  return yamlText;
}

// ---------------------------------------------------------------------------
// Instant Client-Side Secret Literal Guard (mirrors backend security.py)
// ---------------------------------------------------------------------------

const SENSITIVE_ENV_NAMES = new Set([
  "ANTHROPIC_API_KEY",
  "AWS_ACCESS_KEY_ID",
  "AWS_SECRET_ACCESS_KEY",
  "AWS_SESSION_TOKEN",
  "EYVAN_API_KEY",
  "EYVAN_API_TOKEN",
  "EYVAN_TOKEN",
  "EYVAN_TRACK_TOKEN",
  "GEMINI_API_KEY",
  "GH_TOKEN",
  "GITHUB_TOKEN",
  "GITLAB_TOKEN",
  "GOOGLE_API_KEY",
  "HF_TOKEN",
  "HUGGING_FACE_HUB_TOKEN",
  "OPENAI_API_KEY",
  "PRIME_API_KEY",
  "WANDB_API_KEY",
]);

const SENSITIVE_ENV_SUFFIX_RE = /(?:_TOKEN|_API_KEY|_SECRET|_SECRET_KEY|_PASSWORD|_PRIVATE_KEY|_ACCESS_KEY)$/i;

const SECRET_PREFIXES = [
  "hf_",
  "ghp_",
  "gho_",
  "ghu_",
  "ghs_",
  "ghr_",
  "github_pat_",
  "sk-",
  "AIza",
  "wandb_",
  "eyv_",
  "glpat-",
  "AKIA",
  "xoxb-",
  "xoxp-",
  "-----BEGIN ",
];

const BLOCKED_YAML_KEYS = new Set([
  "esurge.distributed.distributed_auth_token",
  "mixture.save.hub_token",
  "serve.admin_key",
  "serve.replicas.auth_token",
  "serve_replica.auth_token",
]);

const SENSITIVE_YAML_EXACT_KEYS = new Set([
  "access_token",
  "admin_key",
  "api_key",
  "auth_token",
  "bearer_token",
  "hub_token",
  "password",
  "private_key",
  "refresh_token",
  "secret",
  "secret_key",
  "token",
]);

const SENSITIVE_YAML_SUFFIX_RE = /(?:_token|_api_key|_secret|_secret_key|_password|_private_key)$/i;

/** NLP special-token configuration keys ending in `_token` that are NOT credentials (mirrors backend security.py). */
const NON_SECRET_TOKEN_KEYS = new Set([
  "audio_token",
  "bos_token",
  "cls_token",
  "eos_token",
  "image_token",
  "mask_token",
  "pad_token",
  "reasoning_end_token",
  "reasoning_start_token",
  "sep_token",
  "stop_token",
  "think_end_token",
  "think_start_token",
  "tool_call_end_token",
  "tool_call_start_token",
  "unk_token",
  "video_token",
]);

const ENV_PLACEHOLDER_RE = /^\$\{[A-Za-z_][A-Za-z0-9_]*\}$/;
const EMBEDDED_URL_CREDS_RE = /(?:git\+)?https?:\/\/[^/\s@]+@/i;

function isSensitiveYamlKey(key: string): boolean {
  const lower = key.trim().toLowerCase();
  if (NON_SECRET_TOKEN_KEYS.has(lower)) return false;
  if (SENSITIVE_YAML_EXACT_KEYS.has(lower)) return true;
  return SENSITIVE_YAML_SUFFIX_RE.test(lower);
}

function normalizeYamlPathForBlocklist(path: string): string {
  const cleaned = path
    .split(".")
    .map((part) => part.replace(/\[\d+\]/g, ""))
    .filter(Boolean);
  if (cleaned[0] === "config" || cleaned[0] === "elarge_model" || cleaned[0] === "elm") {
    cleaned.shift();
  }
  if (cleaned[0] === "actions") {
    cleaned.shift();
  }
  return cleaned.join(".");
}

function looksLikeSecretValue(val: string): boolean {
  let trimmed = val.trim();
  if (!trimmed || ENV_PLACEHOLDER_RE.test(trimmed)) return false;
  if (trimmed.toLowerCase().startsWith("bearer ")) {
    trimmed = trimmed.slice(7).trim();
  }
  return SECRET_PREFIXES.some((prefix) => trimmed.startsWith(prefix));
}

function hasEmbeddedUrlCredentials(val: string): boolean {
  return EMBEDDED_URL_CREDS_RE.test(val);
}

function findSecretPrefixInText(text: string): string | null {
  if (text.includes("-----BEGIN ")) return "-----BEGIN ";
  const tokens = text.split(/[\s"'=;,()]+/).filter(Boolean);
  for (const token of tokens) {
    if (ENV_PLACEHOLDER_RE.test(token)) continue;
    for (const prefix of SECRET_PREFIXES) {
      if (token.startsWith(prefix)) return prefix;
    }
  }
  return null;
}

function scanObjectForSecrets(obj: unknown, prefix: string, findings: ClientSecretFinding[]): void {
  if (!obj || typeof obj !== "object") return;
  if (Array.isArray(obj)) {
    obj.forEach((item, idx) => {
      const itemPath = `${prefix}[${idx}]`;
      if (typeof item === "string") {
        const trimmed = item.trim();
        if (trimmed && !ENV_PLACEHOLDER_RE.test(trimmed)) {
          if (hasEmbeddedUrlCredentials(trimmed)) {
            findings.push({
              code: "embedded_url_credentials",
              path: itemPath,
              message: `URL at '${itemPath}' must not embed credentials. Bind credentials via Secret Mounts instead.`,
            });
          } else if (looksLikeSecretValue(trimmed)) {
            findings.push({
              code: "secret_prefix_in_yaml",
              path: itemPath,
              message: `Value at '${itemPath}' looks like a plaintext API token. Move it to Secret Mounts.`,
            });
          }
        }
      } else if (item && typeof item === "object") {
        scanObjectForSecrets(item, itemPath, findings);
      }
    });
    return;
  }
  for (const [key, val] of Object.entries(obj as Record<string, unknown>)) {
    const path = prefix ? `${prefix}.${key}` : key;
    if (typeof val === "string") {
      const trimmed = val.trim();
      if (trimmed && !ENV_PLACEHOLDER_RE.test(trimmed)) {
        const normPath = normalizeYamlPathForBlocklist(path);
        if (BLOCKED_YAML_KEYS.has(normPath) || isSensitiveYamlKey(key)) {
          findings.push({
            code: "secret_literal_in_yaml",
            path,
            message: `Plaintext secret in '${path}' is blocked. Use a \${ENV_VAR} placeholder and bind it in Secret Mounts instead.`,
          });
        } else if (hasEmbeddedUrlCredentials(trimmed)) {
          findings.push({
            code: "embedded_url_credentials",
            path,
            message: `URL at '${path}' must not embed credentials. Bind credentials via Secret Mounts instead.`,
          });
        } else if (looksLikeSecretValue(trimmed)) {
          findings.push({
            code: "secret_prefix_in_yaml",
            path,
            message: `Value at '${path}' looks like a plaintext API token. Move it to Secret Mounts.`,
          });
        }
      }
    } else if (val && typeof val === "object") {
      scanObjectForSecrets(val, path, findings);
    }
  }
}

export function scanClientSecrets(
  elargeConfig: Record<string, unknown> | null,
  environment: Record<string, string>,
  runtime: Partial<EasyDeLRuntimeSpec>,
): ClientSecretFinding[] {
  const findings: ClientSecretFinding[] = [];
  if (elargeConfig) {
    scanObjectForSecrets(elargeConfig, "", findings);
  }
  for (const [envKey, envVal] of Object.entries(environment)) {
    const upper = envKey.toUpperCase();
    if (SENSITIVE_ENV_NAMES.has(upper) || SENSITIVE_ENV_SUFFIX_RE.test(envKey)) {
      findings.push({
        code: "sensitive_env_var",
        path: `environment.${envKey}`,
        message: `'${envKey}' must be bound in Secret Mounts (secret://...), never in plaintext Environment.`,
      });
    } else if (looksLikeSecretValue(envVal)) {
      findings.push({
        code: "secret_prefix_in_env",
        path: `environment.${envKey}`,
        message: `Value for '${envKey}' looks like a plaintext token. Bind it via Secret Mounts instead.`,
      });
    } else if (hasEmbeddedUrlCredentials(envVal)) {
      findings.push({
        code: "embedded_url_credentials",
        path: `environment.${envKey}`,
        message: `Value for '${envKey}' must not embed URL credentials. Bind it via Secret Mounts instead.`,
      });
    }
  }
  const checkRepo = (repo: string | null | undefined, path: string) => {
    if (!repo || !repo.trim()) return;
    if (hasEmbeddedUrlCredentials(repo)) {
      findings.push({
        code: "embedded_git_credentials",
        path,
        message: "Git repository URL must not embed credentials. Use an Auth Secret Mount (e.g. GH_TOKEN) instead.",
      });
    } else if (looksLikeSecretValue(repo)) {
      findings.push({
        code: "secret_prefix_in_repo",
        path,
        message: `Value at '${path}' looks like a plaintext API token. Use an Auth Secret Mount instead.`,
      });
    }
  };
  checkRepo(runtime.repo, "runtime.repo");
  (runtime.extra_packages ?? []).forEach((pkg, idx) => {
    checkRepo(pkg.repo, `runtime.extra_packages[${idx}].repo`);
    if (pkg.package_spec && pkg.package_spec.trim()) {
      const specPath = `runtime.extra_packages[${idx}].package_spec`;
      if (hasEmbeddedUrlCredentials(pkg.package_spec)) {
        findings.push({
          code: "embedded_url_credentials",
          path: specPath,
          message: `Package spec at '${specPath}' must not embed URL credentials.`,
        });
      } else if (findSecretPrefixInText(pkg.package_spec)) {
        findings.push({
          code: "secret_prefix_in_package_spec",
          path: specPath,
          message: `Package spec at '${specPath}' looks like a plaintext API token. Move it to Secret Mounts.`,
        });
      }
    }
  });
  (runtime.python_hooks ?? []).forEach((hook, idx) => {
    if (hook.inputs && typeof hook.inputs === "object") {
      scanObjectForSecrets(hook.inputs, `runtime.python_hooks[${idx}].inputs`, findings);
    }
    (hook.input_schema ?? []).forEach((field, fIdx) => {
      const defaultPath = `runtime.python_hooks[${idx}].input_schema[${fIdx}].default`;
      if (typeof field.default === "string") {
        const trimmed = field.default.trim();
        if (trimmed && !ENV_PLACEHOLDER_RE.test(trimmed)) {
          if (isSensitiveYamlKey(field.name)) {
            findings.push({
              code: "secret_literal_in_hook",
              path: defaultPath,
              message: `Default value for sensitive hook input '${field.name}' is blocked. Use a \${ENV_VAR} placeholder backed by Secret Mounts.`,
            });
          } else if (hasEmbeddedUrlCredentials(trimmed)) {
            findings.push({
              code: "embedded_url_credentials",
              path: defaultPath,
              message: `Default value at '${defaultPath}' must not embed URL credentials.`,
            });
          } else if (looksLikeSecretValue(trimmed)) {
            findings.push({
              code: "secret_prefix_in_hook",
              path: defaultPath,
              message: `Default value at '${defaultPath}' looks like a plaintext API token. Move it to Secret Mounts.`,
            });
          }
        }
      } else if (field.default && typeof field.default === "object") {
        scanObjectForSecrets(field.default, defaultPath, findings);
      }
    });
  });
  if (typeof runtime.custom_setup_script === "string" && runtime.custom_setup_script.trim()) {
    const script = runtime.custom_setup_script;
    if (hasEmbeddedUrlCredentials(script)) {
      findings.push({
        code: "embedded_url_credentials",
        path: "runtime.custom_setup_script",
        message:
          "Custom setup script must not embed URL credentials. Reference Secret Mounts via environment variables.",
      });
    } else if (findSecretPrefixInText(script)) {
      findings.push({
        code: "secret_prefix_in_setup_script",
        path: "runtime.custom_setup_script",
        message: "Custom setup script appears to contain a plaintext API token. Inject it via Secret Mounts instead.",
      });
    }
  }
  (runtime.extra_dependencies ?? []).forEach((dep, idx) => {
    if (typeof dep !== "string" || !dep.trim()) return;
    const depPath = `runtime.extra_dependencies[${idx}]`;
    if (hasEmbeddedUrlCredentials(dep)) {
      findings.push({
        code: "embedded_url_credentials",
        path: depPath,
        message: `Extra dependency at '${depPath}' must not embed URL credentials.`,
      });
    } else if (findSecretPrefixInText(dep)) {
      findings.push({
        code: "secret_prefix_in_dependency",
        path: depPath,
        message: `Extra dependency at '${depPath}' looks like a plaintext API token. Move it to Secret Mounts.`,
      });
    }
  });
  return findings;
}

/** Estimate total chips for a shape like `v5p-128`, `v6e-8`, `h100-8`, `a100-4`. */
export function inferShapeChips(shape: string | null | undefined, pods = 1): number | null {
  if (!shape) return null;
  const match = /-(\d+)$/.exec(shape.trim());
  if (!match) return null;
  const perSlice = Number(match[1]);
  if (!Number.isFinite(perSlice) || perSlice <= 0) return null;
  // TPU v4/v5p names count TensorCores (2 per chip); v5e/v6e and GPUs count chips directly.
  const chipsPerSlice = /^(?:v4|v5p)-/i.test(shape.trim()) ? Math.max(1, Math.floor(perSlice / 2)) : perSlice;
  return chipsPerSlice * Math.max(1, pods);
}
