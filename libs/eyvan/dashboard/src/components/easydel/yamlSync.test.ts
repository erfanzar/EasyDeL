// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { describe, expect, it } from "vitest";

import {
  deleteYamlPath,
  formatYamlScalar,
  inferShapeChips,
  parseYamlDocument,
  scanClientSecrets,
  serializeYaml,
  setYamlPath,
} from "./yamlSync";

describe("yamlSync lossless roundtrip", () => {
  it("preserves user comments, inline comments, and unknown keys when updating nested values", () => {
    const original = [
      "# Top-level experiment header comment",
      "model:",
      "  name_or_path: Qwen/Qwen3-8B # baseline checkpoint",
      "  custom_forward_compat_flag: true",
      "trainer:",
      "  # Tuned specifically for TPU v5p-128",
      "  trainer_type: grpo",
      "  learning_rate: 1e-6 # tuned lr",
      "  custom_unregistered_knob: 42",
      "actions: [validate, train]",
      "",
    ].join("\n");

    const updated = setYamlPath(original, ["trainer", "learning_rate"], 2e-6);

    expect(updated).toContain("# Top-level experiment header comment");
    expect(updated).toContain("# baseline checkpoint");
    expect(updated).toContain("# Tuned specifically for TPU v5p-128");
    expect(updated).toContain("learning_rate: 0.000002 # tuned lr");
    expect(updated).toContain("custom_forward_compat_flag: true");
    expect(updated).toContain("custom_unregistered_knob: 42");

    const parsed = parseYamlDocument(updated);
    expect(parsed.error).toBeUndefined();
    expect((parsed.value?.trainer as Record<string, unknown>).learning_rate).toBeCloseTo(2e-6);
    expect((parsed.value?.trainer as Record<string, unknown>).custom_unregistered_knob).toBe(42);
    expect((parsed.value?.model as Record<string, unknown>).custom_forward_compat_flag).toBe(true);
  });

  it("inserts missing nested sections cleanly without disturbing existing comments", () => {
    const original = ["# Keep this comment", "model:", "  name_or_path: Qwen/Qwen3-8B", ""].join("\n");

    const updated = setYamlPath(original, ["quantization", "kv_cache", "quant_type"], "turboquant");
    expect(updated).toContain("# Keep this comment");
    const parsed = parseYamlDocument(updated);
    expect(parsed.error).toBeUndefined();
    expect(
      ((parsed.value?.quantization as Record<string, unknown>).kv_cache as Record<string, unknown>).quant_type,
    ).toBe("turboquant");
  });

  it("deletes targeted nested keys while preserving sibling keys and comments", () => {
    const original = [
      "trainer:",
      "  # Keep optimizer note",
      "  optimizer: adamw",
      "  warmup_steps: 100",
      "  save_steps: 250",
      "",
    ].join("\n");

    const updated = deleteYamlPath(original, ["trainer", "warmup_steps"]);
    expect(updated).toContain("# Keep optimizer note");
    expect(updated).toContain("optimizer: adamw");
    expect(updated).toContain("save_steps: 250");
    expect(updated).not.toContain("warmup_steps");
  });

  it("parses JSON input, flow sequences, scientific notation, and reports line/column on syntax errors", () => {
    const jsonInput = JSON.stringify({
      model: { name_or_path: "Qwen/Qwen3-8B" },
      sharding: { axis_dims: [1, 1, -1, 1, 1, 1] },
    });
    const fromJson = parseYamlDocument(jsonInput);
    expect(fromJson.error).toBeUndefined();
    expect((fromJson.value?.sharding as Record<string, unknown>).axis_dims).toEqual([1, 1, -1, 1, 1, 1]);

    const yamlText = `${serializeYaml(fromJson.value)}\n`;
    expect(yamlText).toContain("axis_dims: [1, 1, -1, 1, 1, 1]");

    const bad = parseYamlDocument("model:\n\tname_or_path: bad\n");
    expect(bad.value).toBeNull();
    expect(bad.error?.line).toBe(2);
  });

  it("preserves sibling keys when expanding flow mappings in setYamlPath and deleteYamlPath", () => {
    const original = [
      "# Keep loader comment",
      "loader: { dtype: bf16, param_dtype: bf16, precision: default }",
      "model:",
      "  name_or_path: Qwen/Qwen3-8B",
      "",
    ].join("\n");

    const updated = setYamlPath(original, ["loader", "dtype"], "fp16");
    expect(updated).toContain("# Keep loader comment");
    const parsedUpdated = parseYamlDocument(updated);
    expect(parsedUpdated.error).toBeUndefined();
    expect(parsedUpdated.value?.loader).toEqual({
      dtype: "fp16",
      param_dtype: "bf16",
      precision: "default",
    });

    const deleted = deleteYamlPath(original, ["loader", "dtype"]);
    const parsedDeleted = parseYamlDocument(deleted);
    expect(parsedDeleted.error).toBeUndefined();
    expect(parsedDeleted.value?.loader).toEqual({
      param_dtype: "bf16",
      precision: "default",
    });

    const multilineFlow = [
      "loader: {",
      "  dtype: bf16,",
      "  param_dtype: fp32,",
      "}",
      "model:",
      "  name_or_path: Qwen/Qwen3-8B",
      "",
    ].join("\n");
    const updatedMultiline = setYamlPath(multilineFlow, ["loader", "dtype"], "fp16");
    const parsedMultiline = parseYamlDocument(updatedMultiline);
    expect(parsedMultiline.error).toBeUndefined();
    expect(parsedMultiline.value?.loader).toEqual({ dtype: "fp16", param_dtype: "fp32" });
    expect((parsedMultiline.value?.model as Record<string, unknown>).name_or_path).toBe("Qwen/Qwen3-8B");
  });

  it("quotes case-insensitive booleans/nulls, leading '#', and strings containing or ending with ':'", () => {
    expect(formatYamlScalar("True")).toBe('"True"');
    expect(formatYamlScalar("False")).toBe('"False"');
    expect(formatYamlScalar("NULL")).toBe('"NULL"');
    expect(formatYamlScalar("#heading")).toBe('"#heading"');
    expect(formatYamlScalar("label:")).toBe('"label:"');
    expect(formatYamlScalar("foo:bar")).toBe('"foo:bar"');

    const yamlText = `${serializeYaml({
      flag_str: "True",
      false_str: "False",
      null_str: "NULL",
      comment_like: "#not-a-comment",
      trailing_colon: "step:",
      inline_colon: "gs://bucket/path",
    })}\n`;
    const parsed = parseYamlDocument(yamlText);
    expect(parsed.error).toBeUndefined();
    expect(parsed.value).toEqual({
      flag_str: "True",
      false_str: "False",
      null_str: "NULL",
      comment_like: "#not-a-comment",
      trailing_colon: "step:",
      inline_colon: "gs://bucket/path",
    });
  });

  it("parses compact flow mappings without trailing space after ':' and multi-line flow collections", () => {
    const compactYaml = 'actions: [validate, {eval:{tasks:["gsm8k"],num_fewshot:5}}]\n';
    const parsedCompact = parseYamlDocument(compactYaml);
    expect(parsedCompact.error).toBeUndefined();
    expect(parsedCompact.value?.actions).toEqual(["validate", { eval: { tasks: ["gsm8k"], num_fewshot: 5 } }]);

    const multilineYaml = [
      "sharding:",
      "  axis_dims: [",
      "    1, 1, -1,",
      "    1, 1, 1",
      "  ]",
      "loader: {",
      "  dtype: bf16,",
      "  param_dtype: bf16,",
      "}",
      "actions:",
      "  - validate",
      "  - {",
      '      eval: { tasks: ["gsm8k", "math"] }',
      "    }",
      "",
    ].join("\n");
    const parsedMulti = parseYamlDocument(multilineYaml);
    expect(parsedMulti.error).toBeUndefined();
    expect((parsedMulti.value?.sharding as Record<string, unknown>).axis_dims).toEqual([1, 1, -1, 1, 1, 1]);
    expect(parsedMulti.value?.loader).toEqual({ dtype: "bf16", param_dtype: "bf16" });
    expect(parsedMulti.value?.actions).toEqual(["validate", { eval: { tasks: ["gsm8k", "math"] } }]);
  });
});

describe("client-side secret scanner and chip inference", () => {
  it("allows NLP special-token keys while flagging secrets in hooks, setup scripts, and extra dependencies", () => {
    const safeFindings = scanClientSecrets(
      {
        model: {
          name_or_path: "Qwen/Qwen3-8B",
          eos_token: "<|endoftext|>",
          pad_token: "<|pad|>",
          bos_token: "<|bos|>",
          think_start_token: "<think>",
          think_end_token: "</think>",
          tool_call_start_token: "<tool_call>",
          tool_call_end_token: "</tool_call>",
        },
      },
      {},
      {},
    );
    expect(safeFindings).toEqual([]);

    const unsafeFindings = scanClientSecrets(
      {},
      {},
      {
        python_hooks: [
          {
            id: "hook_1",
            label: "Reward",
            target: "reward_func",
            entrypoint: "my_mod.rewards:score",
            invoke_mode: "call",
            inputs: { endpoint_key: "hf_hook_secret_123", api_key: "plain-literal" },
            input_schema: [
              {
                name: "judge_token",
                value_type: "str",
                default: "sk-default-secret-999",
                required: false,
                description: "",
              },
            ],
            enabled: true,
          },
        ],
        custom_setup_script: "export MY_VAR=ghp_script_secret_456\nuv pip install easydel\n",
        extra_dependencies: ["my-pkg @ git+https://alice:secretpass@github.com/alice/private-pkg.git"],
      },
    );

    const paths = unsafeFindings.map((f) => f.path);
    expect(paths).toContain("runtime.python_hooks[0].inputs.endpoint_key");
    expect(paths).toContain("runtime.python_hooks[0].inputs.api_key");
    expect(paths).toContain("runtime.python_hooks[0].input_schema[0].default");
    expect(paths).toContain("runtime.custom_setup_script");
    expect(paths).toContain("runtime.extra_dependencies[0]");
  });
  it("flags plaintext tokens in YAML, environment, and git URLs while allowing ${ENV_VAR} placeholders", () => {
    const findings = scanClientSecrets(
      {
        serve: { admin_key: "super-secret-value" },
        mixture: { save: { hub_token: "${HF_TOKEN}" } },
      },
      {
        HF_TOKEN: "hf_123456789",
        SAFE_VAR: "ok",
      },
      {
        extra_packages: [
          {
            id: "pkg_1",
            kind: "git",
            label: "private-opt",
            repo: "https://alice:ghp_secret@github.com/alice/opt",
            ref: "main",
            extras: [],
            no_deps: true,
            editable: false,
          },
        ],
      },
    );

    const paths = findings.map((f) => f.path);
    expect(paths).toContain("serve.admin_key");
    expect(paths).not.toContain("mixture.save.hub_token");
    expect(paths).toContain("environment.HF_TOKEN");
    expect(paths).not.toContain("environment.SAFE_VAR");
    expect(paths).toContain("runtime.extra_packages[0].repo");
  });

  it("infers total chips correctly for v5p vs v6e and GPU shapes", () => {
    expect(inferShapeChips("v5p-128", 1)).toBe(64);
    expect(inferShapeChips("v5p-128", 2)).toBe(128);
    expect(inferShapeChips("v6e-8", 2)).toBe(16);
    expect(inferShapeChips("h100-8", 1)).toBe(8);
  });
});
