// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type {
  AvailableShape,
  EasyDeLCatalogResponse,
  EasyDeLValidateRequest,
  EasyDeLValidateResponse,
  WorkloadDetail,
} from "../../types";
import { SubmitWorkloadModal, type EasyDeLSubmitBridge } from "../SubmitWorkloadModal";
import type { EasyDeLWorkflowEditorProps } from "./EasyDeLWorkflowEditor";
import {
  BUILTIN_EASYDEL_CATALOG,
  EasyDeLWorkflowEditor,
  createDefaultHardware,
  createDefaultRuntime,
  createDefaultTracking,
  serializeYaml,
  templateForMode,
  type EasyDeLWorkflowDraft,
} from "./index";
import { parseYamlDocument } from "./yamlSync";

afterEach(cleanup);

function makeDraft(): EasyDeLWorkflowDraft {
  const cfg = templateForMode("sft", BUILTIN_EASYDEL_CATALOG);
  return {
    mode: "sft",
    elargeConfig: cfg,
    elargeYaml: `${serializeYaml(cfg)}\n`,
    runtime: createDefaultRuntime(),
    hardware: createDefaultHardware(),
    tracking: createDefaultTracking(),
    environment: {},
    secretMounts: {},
    labels: {},
  };
}

function makeLaunchableDraft(): EasyDeLWorkflowDraft {
  return { ...makeDraft(), hardware: { ...createDefaultHardware(), fleet: "research", shape: "v6e-8" } };
}

function StatefulEditor({
  initial = makeDraft(),
  catalog = BUILTIN_EASYDEL_CATALOG,
  validateWorkflow,
  onValidationChange,
  onDraftChange,
}: Pick<EasyDeLWorkflowEditorProps, "validateWorkflow" | "onValidationChange"> & {
  initial?: EasyDeLWorkflowDraft;
  catalog?: EasyDeLCatalogResponse;
  onDraftChange?: (next: EasyDeLWorkflowDraft) => void;
}) {
  const [draft, setDraft] = useState(initial);
  return (
    <EasyDeLWorkflowEditor
      draft={draft}
      onChangeDraft={(next) => {
        setDraft(next);
        onDraftChange?.(next);
      }}
      catalog={catalog}
      validateWorkflow={validateWorkflow}
      onValidationChange={onValidationChange}
    />
  );
}

describe("EasyDeLWorkflowEditor visual pipeline & extensions GUI", () => {
  it("round-trips model enablement, KV simulation and training presets without stale controls", () => {
    let draft = makeDraft();
    render(<StatefulEditor initial={draft} onDraftChange={(next) => (draft = next)} />);
    fireEvent.click(screen.getByTestId("wf-node-model"));
    const change = (name: string, value: string) => {
      fireEvent.change(screen.getByLabelText(name), { target: { value } });
      expect(parseYamlDocument(draft.elargeYaml).value).toEqual(draft.elargeConfig);
      return draft.elargeConfig.quantization;
    };
    const model = "Model weight quantization";
    const kv = "KV cache quantization";
    const training = "Quantized training preset";
    expect(change(model, "nf4")).toEqual({ model: { dtype: "nf4" }, apply_quantization: true });
    expect(change(model, "")).toBeUndefined();
    expect(within(screen.getByLabelText(kv)).queryByRole("option", { name: /^(turboquant|fp8)$/i })).toBeNull();
    expect(change(kv, "int8")).toEqual({ kv_cache: { dtype: "int8", simulate: true } });
    expect(change(training, "w4a16")).toEqual({ kv_cache: { dtype: "int8", simulate: true }, training: "w4a16" });
    expect(change(kv, "")).toEqual({ training: "w4a16" });
    expect(change(training, "")).toBeUndefined();
  });

  it("does not race manual YAML with preset changes or bypass catalog restrictions", () => {
    let draft = makeDraft();
    const catalog = {
      ...BUILTIN_EASYDEL_CATALOG,
      elarge_schema: {
        ...BUILTIN_EASYDEL_CATALOG.elarge_schema,
        sections: { quantization: { model_quantization_fields: { dtype: { choices: ["int8", "nf4", "binary"] } } } },
      },
    };
    render(<StatefulEditor initial={draft} catalog={catalog} onDraftChange={(next) => (draft = next)} />);
    fireEvent.click(screen.getByTestId("wf-node-model"));
    fireEvent.click(screen.getByRole("button", { name: "Split" }));
    const text =
      "config:\n  model: {name_or_path: org/model}\n  quantization:\n    training: int8 # manual\nactions: [serve]\n";
    fireEvent.change(screen.getByLabelText("eLarge YAML editor"), { target: { value: text } });
    const model = screen.getByLabelText("Model weight quantization");
    expect(within(model).queryByRole("option", { name: /^(mxfp4|binary)$/i })).toBeNull();
    expect(screen.getByLabelText("KV cache quantization").hasAttribute("disabled")).toBe(true);
    fireEvent.change(model, { target: { value: "nf4" } });
    expect(draft.elargeYaml).toContain("training: int8 # manual");
    expect(draft.elargeConfig).toMatchObject({
      config: { quantization: { model: { dtype: "nf4" }, training: "int8" } },
    });
    expect(parseYamlDocument(draft.elargeYaml).value).toEqual(draft.elargeConfig);
  });

  it("preserves legacy precision YAML and manual notes while editing another control", () => {
    let draft = makeDraft();
    const manual = "  model:\n    quant_type: nf4 # legacy\n    group_size: 64 # manual\n";
    draft.elargeYaml += `quantization:\n${manual}`;
    draft.elargeConfig = { ...draft.elargeConfig, quantization: { model: { quant_type: "nf4", group_size: 64 } } };
    render(<StatefulEditor initial={draft} onDraftChange={(next) => (draft = next)} />);
    fireEvent.click(screen.getByTestId("wf-node-model"));
    expect(screen.getByLabelText("Model weight quantization").hasAttribute("disabled")).toBe(true);
    expect(screen.getByLabelText("Validation findings").textContent).toContain("quantization.model.quant_type");
    fireEvent.change(screen.getByLabelText("KV cache quantization"), { target: { value: "int8" } });
    expect(draft.elargeYaml).toContain(manual);
    expect(parseYamlDocument(draft.elargeYaml).value).toEqual(draft.elargeConfig);
  });

  it("flags unsupported manual dtypes and presets before server validation", () => {
    const draft = makeDraft();
    const quantization = { model: { dtype: "fp8" }, apply_quantization: true, training: "unknown" };
    draft.elargeConfig = { ...draft.elargeConfig, loader: { dtype: "float16" }, quantization };
    draft.elargeYaml = serializeYaml(draft.elargeConfig);
    render(<StatefulEditor initial={draft} />);
    fireEvent.click(screen.getByTestId("wf-node-model"));
    const findings = screen.getByLabelText("Validation findings").textContent;
    expect(findings).toContain("quantization.model.dtype");
    expect(findings).toContain("quantization.training");
    expect(screen.getByLabelText<HTMLSelectElement>("Compute dtype").value).toBe("float16");
  });

  it("authors a custom Git repo@hash, side-effect import, and Python callable hook with typed inputs via GUI", () => {
    render(<StatefulEditor />);

    // 1. Visual pipeline graph renders all core nodes
    expect(screen.getByTestId("easydel-pipeline-graph")).toBeTruthy();
    expect(screen.getByTestId("wf-node-code")).toBeTruthy();
    expect(screen.getByTestId("wf-node-hooks")).toBeTruthy();
    expect(screen.getByTestId("wf-node-train")).toBeTruthy();

    // 2. Click "+ Add Repo / Library" right on the canvas
    fireEvent.click(screen.getByRole("button", { name: /Add Repo \/ Library/i }));
    const pkgForm = screen.getByTestId("add-package-form");
    fireEvent.change(within(pkgForm).getByLabelText("Package Git repo"), {
      target: { value: "alice/muon-opt" },
    });
    fireEvent.change(within(pkgForm).getByLabelText("Package Git ref"), {
      target: { value: "9f2a1b4c" },
    });
    fireEvent.change(within(pkgForm).getByLabelText("Package label"), {
      target: { value: "my-muon-opt" },
    });
    fireEvent.click(within(pkgForm).getByRole("button", { name: "Add to workflow" }));

    // Graph node immediately reflects the custom library @ commit hash!
    expect(screen.getByTestId("wf-node-code").textContent).toContain("my-muon-opt");
    expect(screen.getByTestId("wf-node-code").textContent).toContain("@9f2a1b4c");

    // 3. Click "+ Add Python Import or Function" right on the canvas
    fireEvent.click(screen.getByRole("button", { name: /Add Python Import or Function/i }));
    fireEvent.change(screen.getByLabelText("Python import module"), {
      target: { value: "muon_opt.register" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Add import" }));

    const hookForm = screen.getByTestId("add-hook-form");
    fireEvent.change(within(hookForm).getByLabelText("Hook label"), {
      target: { value: "Muon Optimizer" },
    });
    fireEvent.change(within(hookForm).getByLabelText("Hook entrypoint"), {
      target: { value: "muon_opt.register:make_muon" },
    });
    fireEvent.click(within(hookForm).getByRole("button", { name: "Add input" }));
    fireEvent.change(within(hookForm).getByLabelText("Input 1 name"), { target: { value: "ns_steps" } });
    fireEvent.change(within(hookForm).getByLabelText("Input 1 type"), { target: { value: "int" } });
    fireEvent.change(within(hookForm).getByLabelText("Input 1 value"), { target: { value: "5" } });
    fireEvent.click(within(hookForm).getByRole("button", { name: "Add Python hook" }));

    // Hooks node shows the hook + input summary + launcher indicator
    expect(screen.getByTestId("wf-node-hooks").textContent).toContain("Muon Optimizer");
    expect(screen.getByTestId("wf-node-hooks").textContent).toContain("ns_steps=5");
    expect(screen.getByTestId("wf-node-hooks").textContent).toContain("run_easydel_workflow.py");

    // 4. Switching to the YAML view shows the auto-generated launcher preview tab
    fireEvent.click(screen.getByRole("button", { name: "YAML" }));
    fireEvent.click(screen.getByRole("button", { name: "run_easydel_workflow.py" }));
    expect(screen.getByTestId("wf-raw-pane").textContent).toContain("muon_opt.register");
  });

  it("switches mode presets cleanly and blocks plaintext secrets with inline health alert", () => {
    render(<StatefulEditor />);

    // Switch to the AgentFlow template
    fireEvent.change(screen.getByRole("combobox", { name: "Workflow preset" }), { target: { value: "agent_flow" } });
    expect(screen.getByTestId("wf-node-train").textContent).toContain("agent_flow");

    // Open Hardware & Telemetry node and try entering a plaintext HF_TOKEN in Environment
    fireEvent.click(screen.getByTestId("wf-node-infra"));
    fireEvent.change(screen.getByLabelText("New env name"), { target: { value: "HF_TOKEN" } });
    fireEvent.change(screen.getByLabelText("New env value"), { target: { value: "hf_secret_123" } });
    fireEvent.click(screen.getByRole("button", { name: "Add" }));

    expect(screen.getByTestId("wf-health-pill").textContent).toContain("1 error");
    expect(screen.getByText(/'HF_TOKEN' must be bound in Secret Mounts/i)).toBeTruthy();
  });

  it("asks before a template replaces edited settings, and keeps them when declined", () => {
    let draft = makeDraft();
    render(<StatefulEditor initial={draft} onDraftChange={(next) => (draft = next)} />);
    fireEvent.click(screen.getByTestId("wf-node-model"));
    fireEvent.change(screen.getByLabelText("Model name_or_path"), { target: { value: "org/my-model" } });
    const preset = screen.getByRole<HTMLSelectElement>("combobox", { name: "Workflow preset" });

    fireEvent.change(preset, { target: { value: "agent_flow" } });
    expect(draft.elargeConfig.model).toMatchObject({ name_or_path: "org/my-model" });
    const prompt = screen.getByRole("alertdialog", { name: "Replace your changes with the AgentFlow template?" });
    fireEvent.click(within(prompt).getByRole("button", { name: "Keep my changes" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(preset.value).toBe("sft");
    expect(draft.elargeConfig.model).toMatchObject({ name_or_path: "org/my-model" });

    fireEvent.change(preset, { target: { value: "agent_flow" } });
    fireEvent.click(screen.getByRole("button", { name: "Replace my changes" }));
    expect(draft.mode).toBe("agent_flow");
    expect(draft.elargeConfig.model).not.toMatchObject({ name_or_path: "org/my-model" });
  });

  it("switches between untouched templates without asking", () => {
    let draft = makeDraft();
    render(<StatefulEditor initial={draft} onDraftChange={(next) => (draft = next)} />);
    const preset = screen.getByRole("combobox", { name: "Workflow preset" });
    for (const mode of ["agent_flow", "serve", "sft"]) {
      fireEvent.change(preset, { target: { value: mode } });
      expect(screen.queryByRole("alertdialog")).toBeNull();
      expect(draft.mode).toBe(mode);
    }
  });

  it("renders live-shaped catalog parser and environment objects without crashing React", () => {
    const liveCatalog: EasyDeLCatalogResponse = {
      ...BUILTIN_EASYDEL_CATALOG,
      tool_parsers: [
        {
          id: "hermes",
          aliases: ["hermes2"],
          class: "HermesToolParser",
          module: "easydel.inference.tools.parsers.hermes_tool_parser",
          summary: "Hermes XML tool-call parser.",
        },
        {
          id: "deepseek_v3",
          aliases: [],
          class: "DeepSeekV3ToolParser",
          module: "easydel.inference.tools.parsers.deepseekv3_tool_parser",
          summary: "Tool parser for DeepSeek V3 models.",
        },
      ],
      reasoning_parsers: [
        {
          id: "deepseek_r1",
          aliases: ["deepseek-r1"],
          class: "DeepSeekR1ReasoningParser",
          module: "easydel.inference.reasoning.parsers.deepseek_r1_reasoning_parser",
          summary: "Reasoning parser for DeepSeek-R1 chain-of-thought outputs.",
        },
      ],
      environments: {
        registered: [
          {
            id: "code_judge",
            aliases: ["code"],
            class: "CodeJudgeEnvironment",
            module: "easydel.environments.code_judge",
            summary: "Competitive-coding and unit-test RL environment.",
          },
          {
            id: "python_tir",
            summary: "Python tool-integrated reasoning environment.",
          },
        ],
        harnesses: [
          {
            id: "codex",
            protocol: "openai_responses",
            requires_git: true,
          },
        ],
      },
    };

    render(<StatefulEditor catalog={liveCatalog} />);

    // Open Stage 2 Eval/eSurge node and verify parser selects render string IDs (never raw objects)
    fireEvent.click(screen.getByTestId("wf-node-stage2"));
    const toolSelect = screen.getByLabelText("eSurge tool_parser") as HTMLSelectElement;
    const toolValues = Array.from(toolSelect.options).map((o) => o.value);
    expect(toolValues).toContain("hermes");
    expect(toolValues).toContain("deepseek_v3");
    fireEvent.change(toolSelect, { target: { value: "hermes" } });
    expect(toolSelect.value).toBe("hermes");

    const reasoningSelect = screen.getByLabelText("eSurge reasoning_parser") as HTMLSelectElement;
    expect(Array.from(reasoningSelect.options).map((o) => o.value)).toContain("deepseek_r1");

    // Open Data & Environments node and verify datalist options use `.id`
    fireEvent.click(screen.getByTestId("wf-node-data"));
    const envList = document.getElementById("wf-env-presets");
    expect(envList).toBeTruthy();
    const envOptions = Array.from(envList!.querySelectorAll("option")).map((o) => o.getAttribute("value"));
    expect(envOptions).toEqual(["code_judge", "python_tir"]);
  });

  it("clears stale resolved_commit when editing runtime or extra_packages repo/ref", () => {
    let latestDraft = makeDraft();
    latestDraft.runtime.resolved_commit = "aaaa1111bbbb2222cccc3333dddd4444eeee5555";
    latestDraft.runtime.extra_packages = [
      {
        id: "pkg_1",
        kind: "git",
        label: "muon-opt",
        repo: "alice/muon-opt",
        ref: "main",
        resolved_commit: "9f2a1b4c00000000000000000000000000000000",
        extras: [],
        no_deps: true,
        editable: false,
      },
    ];

    render(
      <StatefulEditor
        initial={latestDraft}
        onDraftChange={(next) => {
          latestDraft = next;
        }}
      />,
    );

    fireEvent.change(screen.getByLabelText("EasyDeL ref"), { target: { value: "v0.2.0" } });
    expect(latestDraft.runtime.resolved_commit).toBeNull();

    fireEvent.change(screen.getByLabelText("Package muon-opt ref"), { target: { value: "feature-branch" } });
    expect(latestDraft.runtime.extra_packages[0].resolved_commit).toBeNull();

    // Also verify editing repo clears resolved_commit for both base runtime and extra_packages
    const repoDraft = makeDraft();
    repoDraft.runtime.resolved_commit = "cccc3333dddd4444eeee5555ffff6666aaaa1111";
    repoDraft.runtime.extra_packages = [
      {
        id: "pkg_2",
        kind: "git",
        label: "reward-lib",
        repo: "alice/reward-lib",
        ref: "main",
        resolved_commit: "1111222233334444555566667777888899990000",
        extras: [],
        no_deps: true,
        editable: false,
      },
    ];
    let latestRepoDraft = repoDraft;
    cleanup();
    render(
      <StatefulEditor
        initial={repoDraft}
        onDraftChange={(next) => {
          latestRepoDraft = next;
        }}
      />,
    );
    fireEvent.change(screen.getByLabelText("EasyDeL repo"), { target: { value: "bob/EasyDeL" } });
    expect(latestRepoDraft.runtime.resolved_commit).toBeNull();
    fireEvent.change(screen.getByLabelText("Package reward-lib repo"), { target: { value: "bob/reward-lib" } });
    expect(latestRepoDraft.runtime.extra_packages[0].resolved_commit).toBeNull();
  });

  it("says Ready only when the config is valid and hardware is chosen, and links to the hardware step", async () => {
    const ok: EasyDeLValidateResponse = {
      valid: true,
      normalized_config: {},
      canonical_yaml: "",
      errors: [],
      warnings: [],
      sizing: null,
    };
    const { unmount } = render(<StatefulEditor validateWorkflow={async () => ok} />);
    expect(screen.queryByText(/^Ready/)).toBeNull();
    expect(screen.getByTestId("wf-node-infra").textContent).toContain("Choose hardware");
    fireEvent.click(screen.getByRole("button", { name: "YAML" }));
    fireEvent.click(screen.getByRole("button", { name: "Choose hardware to launch" }));
    expect(screen.getByTestId("wf-node-infra").getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByLabelText("Workflow hardware shape")).toBeTruthy();
    unmount();

    const checked = render(<StatefulEditor initial={makeLaunchableDraft()} validateWorkflow={async () => ok} />);
    expect(screen.queryByRole("button", { name: "Choose hardware to launch" })).toBeNull();
    expect(screen.getByTestId("wf-health-pill").textContent).toContain("Checking the config");
    await waitFor(() => expect(screen.getByTestId("wf-health-pill").textContent).toContain("Ready"), { timeout: 2000 });
    checked.unmount();

    const offline = async (): Promise<EasyDeLValidateResponse> => {
      throw new Error("offline");
    };
    render(<StatefulEditor initial={makeLaunchableDraft()} validateWorkflow={offline} />);
    await screen.findByText("Couldn't check this config", undefined, { timeout: 2000 });
  });

  it("drops old server findings when corrected YAML cannot be checked offline", async () => {
    const initial = makeLaunchableDraft();
    initial.elargeConfig = { model: { name_or_path: "bad" } };
    initial.elargeYaml = serializeYaml(initial.elargeConfig);
    const validate = vi
      .fn<(input: EasyDeLValidateRequest) => Promise<EasyDeLValidateResponse>>()
      .mockResolvedValueOnce({
        valid: false,
        normalized_config: null,
        canonical_yaml: null,
        errors: [{ code: "model", path: "model.name_or_path", message: "Unknown model" }],
        warnings: [{ code: "size", path: "model", message: "Unknown size" }],
        sizing: null,
      })
      .mockRejectedValueOnce(new Error("offline"));
    const onValidationChange = vi.fn();
    render(<StatefulEditor initial={initial} validateWorkflow={validate} onValidationChange={onValidationChange} />);
    await screen.findByText("Unknown model", undefined, { timeout: 2000 });
    expect(onValidationChange).toHaveBeenLastCalledWith({ valid: false, errorCount: 1, warningCount: 1 });

    fireEvent.click(screen.getByRole("button", { name: "YAML" }));
    const editor = screen.getByLabelText("eLarge YAML editor");
    const corrected = "model:\n  name_or_path: org/model\n";
    fireEvent.change(editor, { target: { value: corrected } });
    expect(screen.getByTestId("wf-health-pill").textContent).toBe("Checking the config");
    await screen.findByText("Couldn't check this config", undefined, { timeout: 2000 });
    expect(validate.mock.calls[1][0].elarge_yaml).toBe(corrected);
    expect(screen.queryByLabelText("Validation findings")).toBeNull();
    expect(onValidationChange).toHaveBeenLastCalledWith({ valid: true, errorCount: 0, warningCount: 0 });

    fireEvent.change(editor, { target: { value: "model: [" } });
    expect(screen.getByLabelText("Validation findings").textContent).toContain("YAML syntax error");
    expect(onValidationChange).toHaveBeenLastCalledWith({ valid: false, errorCount: 1, warningCount: 0 });
  });

  it("describes a mesh that uses every chip instead of calling it a single device", () => {
    render(<StatefulEditor />);
    fireEvent.change(screen.getByRole("combobox", { name: "Workflow preset" }), { target: { value: "serve" } });
    expect(screen.getByTestId("wf-node-model").textContent).toContain("Tensor parallel across all chips");
  });

  it("shows required checkpoint hook/URI fields when Spot checkpointing is enabled and validates them", () => {
    let latestDraft = makeLaunchableDraft();
    render(
      <StatefulEditor
        initial={latestDraft}
        onDraftChange={(next) => {
          latestDraft = next;
        }}
      />,
    );

    fireEvent.click(screen.getByTestId("wf-node-infra"));
    const checkbox = screen.getByRole("checkbox", { name: /Spot checkpointing enabled/i });
    fireEvent.click(checkbox);

    expect(screen.getByLabelText("Workflow checkpoint hook")).toBeTruthy();
    expect(screen.getByLabelText("Workflow checkpoint output URI")).toBeTruthy();
    expect(screen.getByLabelText("Workflow checkpoint grace seconds")).toBeTruthy();
    expect(screen.getByTestId("wf-health-pill").textContent).toContain("2 errors");

    fireEvent.change(screen.getByLabelText("Workflow checkpoint hook"), {
      target: { value: "python scripts/save_ckpt.py" },
    });
    fireEvent.change(screen.getByLabelText("Workflow checkpoint output URI"), {
      target: { value: "gs://research-ckpts/run-1" },
    });
    fireEvent.change(screen.getByLabelText("Workflow checkpoint grace seconds"), {
      target: { value: "90" },
    });

    expect(screen.getByTestId("wf-health-pill").textContent).toContain("Ready");
    expect(latestDraft.hardware.checkpoint_hook).toBe("python scripts/save_ckpt.py");
    expect(latestDraft.hardware.checkpoint_output_uri).toBe("gs://research-ckpts/run-1");
    expect(latestDraft.hardware.checkpoint_grace_seconds).toBe(90);
  });

  it("displays backend sizing selected_hardware chips, HBM usage, and OOM risk on the live health pill", async () => {
    const validateFits = vi.fn(
      async (): Promise<EasyDeLValidateResponse> => ({
        valid: true,
        normalized_config: {},
        canonical_yaml: "",
        errors: [],
        warnings: [],
        sizing: {
          inferred_parameters: 8_000_000_000,
          estimate: { total_gib: 101.7 },
          selected_hardware: {
            shape: "v6e-8",
            pods: 1,
            chips: 8,
            total_hbm_gib: 256,
            per_chip_gib: 12.71,
            utilization: 0.397,
            fits: true,
          },
        },
      }),
    );

    const { unmount } = render(<StatefulEditor initial={makeLaunchableDraft()} validateWorkflow={validateFits} />);
    await waitFor(() => expect(screen.getByTestId("wf-health-pill").textContent).toContain("102 / 256 GiB HBM"), {
      timeout: 2000,
    });
    expect(screen.getByTestId("wf-health-pill").textContent).toContain("8 chips");
    expect(screen.getByTestId("wf-health-pill").className).toContain("wf-health-pill-ok");
    unmount();

    const validateTooTight = vi.fn(
      async (): Promise<EasyDeLValidateResponse> => ({
        valid: true,
        normalized_config: {},
        canonical_yaml: "",
        errors: [],
        warnings: [],
        sizing: {
          inferred_parameters: 32_000_000_000,
          estimate: { total_gib: 180.4 },
          selected_hardware: {
            shape: "v6e-4",
            pods: 1,
            chips: 4,
            total_hbm_gib: 128,
            per_chip_gib: 45.1,
            utilization: 1.409,
            fits: false,
          },
        },
      }),
    );
    render(<StatefulEditor initial={makeLaunchableDraft()} validateWorkflow={validateTooTight} />);
    await waitFor(() => expect(screen.getByTestId("wf-health-pill").textContent).toContain("180 / 128 GiB HBM"), {
      timeout: 2000,
    });
    expect(screen.getByTestId("wf-health-pill").textContent).toContain("exceeds HBM");
    expect(screen.getByTestId("wf-health-pill").className).toContain("wf-health-pill-warn");
  });
});

describe("SubmitWorkloadModal EasyDeL tab", () => {
  it("gives train epochs and max training steps their own labels", () => {
    const onDraftChange = vi.fn();
    render(<StatefulEditor onDraftChange={onDraftChange} />);
    fireEvent.click(screen.getByTestId("wf-node-train"));
    const epochs = screen.getByLabelText("Train epochs") as HTMLInputElement;
    const steps = screen.getByLabelText("Max training steps (optional)") as HTMLInputElement;
    expect(epochs.closest("label")).not.toBe(steps.closest("label"));
    expect(epochs.closest("label")?.textContent).toContain("Passes over the dataset.");
    expect(steps.placeholder).toBe("Auto from epochs");
    expect(steps.min).toBe("1");
    fireEvent.change(steps, { target: { value: "500" } });
    const last = onDraftChange.mock.calls.at(-1)?.[0] as EasyDeLWorkflowDraft;
    expect((last.elargeConfig.trainer as Record<string, unknown>).max_training_steps).toBe(500);
  });

  it("flags invalid json hook inputs and reports the workflow as invalid", () => {
    const base = makeDraft();
    const draft: EasyDeLWorkflowDraft = {
      ...base,
      runtime: {
        ...base.runtime,
        python_hooks: [
          {
            id: "hook_json",
            label: "Sched",
            target: "pre_init",
            entrypoint: "sched:setup",
            invoke_mode: "call",
            inputs: { cfg: { lr: 0.001 } },
            input_schema: [{ name: "cfg", value_type: "json", default: null, required: false, description: "" }],
            enabled: true,
          },
        ],
      },
    };
    const onValidationChange = vi.fn();
    render(
      <EasyDeLWorkflowEditor
        draft={draft}
        onChangeDraft={() => {}}
        catalog={BUILTIN_EASYDEL_CATALOG}
        onValidationChange={onValidationChange}
      />,
    );
    fireEvent.click(screen.getByTestId("wf-node-hooks"));
    const area = screen.getByLabelText("Sched cfg") as HTMLTextAreaElement;
    expect(area.value).toBe(JSON.stringify({ lr: 0.001 }, null, 2));
    fireEvent.change(area, { target: { value: "{lr: 1}" } });
    expect(area.getAttribute("aria-invalid")).toBe("true");
    expect(screen.getByText(/^Not valid JSON: .+Use double quotes for keys and strings/)).toBeTruthy();
    expect(onValidationChange).toHaveBeenLastCalledWith(expect.objectContaining({ valid: false }));
    fireEvent.change(area, { target: { value: '{"lr": 1}' } });
    expect(onValidationChange).toHaveBeenLastCalledWith(expect.objectContaining({ valid: true }));
  });

  const SHAPES: AvailableShape[] = [
    {
      fleet: "research",
      pool: "research-v6e-8-us-east5-a",
      shape: "v6e-8",
      capacityClass: "spot",
      region: "us-east5",
      zone: "us-east5-a",
    },
  ];

  it("switches to EasyDeL tab and renders visual graph plus footer actions", () => {
    const onSubmit = vi.fn(async () => ({ id: "wl-1" }) as WorkloadDetail);
    render(<SubmitWorkloadModal open project="research" shapes={SHAPES} onClose={() => {}} onSubmit={onSubmit} />);

    fireEvent.click(screen.getByRole("tab", { name: "EasyDeL" }));
    expect(screen.getByTestId("easydel-pipeline-graph")).toBeTruthy();
    expect(screen.getByRole("button", { name: /Preview Generated Files/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Launch without saving" })).toBeTruthy();
  });

  it("passes resolve_refs=false on preview, resolve_refs=true on Launch without saving, and forwards setup and hardware fields", async () => {
    const onSubmit = vi.fn(async () => ({ id: "wl-1" }) as WorkloadDetail);
    const renderMock = vi.fn(async () => ({
      yaml: "actions: [validate, train]\n",
      launcher_python: null,
      command: "python -m easydel.scripts.elarge --config easydel-workflow.yaml",
      setup: { script: "#!/usr/bin/env bash\necho setup\n", timeout_seconds: 1800 },
      setup_summary: { install_mode: "easydel_setup" },
      dependencies: ["optax>=0.2.4"],
      tracking_env: { EYVAN_TRACK_ENABLED: "1" },
      warnings: [],
    }));
    const bridge: EasyDeLSubmitBridge = {
      getCatalog: vi.fn(async () => BUILTIN_EASYDEL_CATALOG),
      getTrainerSchema: vi.fn(),
      validate: vi.fn(async () => ({
        valid: true,
        normalized_config: {},
        canonical_yaml: "",
        errors: [],
        warnings: [],
        sizing: null,
      })),
      render: renderMock,
      listWorkflows: vi.fn(async () => ({ items: [], total: 0 })),
      getWorkflow: vi.fn(),
      createWorkflow: vi.fn(),
      updateWorkflow: vi.fn(),
      launchWorkflow: vi.fn(),
    };

    const editingWorkflow = {
      workflow: {
        id: "wf_1",
        org_id: "acme",
        project_id: "research",
        owner: "alice",
        name: "spot-run",
        description: "",
        kind: "easydel_elarge" as const,
        mode: "sft" as const,
        actions: ["validate", "train"],
        tags: [],
        visibility: "team" as const,
        shared_with: [],
        latest_version: 1,
        launch_count: 0,
        fork_count: 0,
        archived: false,
        created_at: "2026-12-01T00:00:00Z",
        updated_at: "2026-12-01T00:00:00Z",
      },
      revision: {
        workflow_id: "wf_1",
        version: 1,
        author: "alice",
        change_note: "init",
        elarge_config: templateForMode("sft", BUILTIN_EASYDEL_CATALOG),
        elarge_yaml_raw: `${serializeYaml(templateForMode("sft", BUILTIN_EASYDEL_CATALOG))}\n`,
        runtime: { ...createDefaultRuntime(), workspace: { uri: "gs://ws/archive.tar.gz", sha256: "abc" } },
        hardware: {
          ...createDefaultHardware(),
          fleet: "research",
          shape: "v6e-8",
          pods: 1,
          tpu_chips: { count: 4 },
          max_retries: 5,
          max_failure_retries: 2,
          max_preemption_retries: 3,
          checkpointable: true,
          checkpoint_hook: "python save.py",
          checkpoint_output_uri: "gs://bucket/ckpts",
          checkpoint_grace_seconds: 120,
          reclaim_policy: "stop" as const,
          named_assets: ["qwen3-8b-weights"],
          cross_region_transfer_policy: "allow",
        },
        tracking: createDefaultTracking(),
        environment: { JAX_PLATFORMS: "tpu" },
        secret_mounts: { HF_TOKEN: "secret://hf_token" },
        labels: { team: "ml" },
        content_sha256: "0".repeat(64),
        created_at: "2026-12-01T00:00:00Z",
      },
    };

    render(
      <SubmitWorkloadModal
        open
        project="research"
        shapes={SHAPES}
        initialTab="easydel"
        editingWorkflow={editingWorkflow}
        easydelBridge={bridge}
        onClose={() => {}}
        onSubmit={onSubmit}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /Preview Generated Files/i }));
    await waitFor(() => expect(renderMock).toHaveBeenCalledTimes(1));
    expect(renderMock).toHaveBeenLastCalledWith(expect.objectContaining({ resolve_refs: false }));

    expect(screen.getByRole("button", { name: "Save and launch" }).className).toContain("button-primary");
    expect(screen.getByRole("button", { name: "Save" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "More launch options" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Launch without saving" }));
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(renderMock).toHaveBeenLastCalledWith(expect.objectContaining({ resolve_refs: true }));
    expect(onSubmit).toHaveBeenCalledWith(
      expect.objectContaining({
        fleet: "research",
        shape: "v6e-8",
        setup: { script: "#!/usr/bin/env bash\necho setup\n", timeout_seconds: 1800 },
        dependencies: ["optax>=0.2.4"],
        secretMounts: { HF_TOKEN: "secret://hf_token" },
        tpuChips: { count: 4 },
        maxRetries: 5,
        maxFailureRetries: 2,
        maxPreemptionRetries: 3,
        checkpointable: true,
        checkpointHook: "python save.py",
        checkpointUri: "gs://bucket/ckpts",
        checkpointGraceSeconds: 120,
        reclaimPolicy: "stop",
        namedAssets: ["qwen3-8b-weights"],
        crossRegionTransferPolicy: "allow",
        workspace: { uri: "gs://ws/archive.tar.gz", sha256: "abc" },
      }),
    );

    // Loading a saved workflow replaces the whole draft, so it asks only once something was edited.
    cleanup();
    const getWorkflow = vi.fn(async () => ({
      workflow: { ...editingWorkflow.workflow, id: "wf_2", name: "other-run" },
      latest_revision: editingWorkflow.revision,
      can_manage: true,
      fork_parent: null,
      forks: [],
      recent_launches: [],
    }));
    const items = [{ ...editingWorkflow.workflow, id: "wf_2", name: "other-run" }];
    render(
      <SubmitWorkloadModal
        open
        project="research"
        shapes={SHAPES}
        initialTab="easydel"
        easydelBridge={{ ...bridge, getWorkflow, listWorkflows: async () => ({ items, total: 1 }) }}
        onClose={() => {}}
        onSubmit={onSubmit}
      />,
    );
    const load = await screen.findByLabelText("Load a saved workflow");
    fireEvent.change(load, { target: { value: "wf_2" } });
    expect(screen.queryByRole("alertdialog")).toBeNull();
    await waitFor(() => expect(screen.getByLabelText<HTMLInputElement>("EasyDeL ref").value).toBe("main"));
    expect(getWorkflow).toHaveBeenCalledTimes(1);

    fireEvent.change(screen.getByLabelText("EasyDeL ref"), { target: { value: "my-branch" } });
    fireEvent.change(load, { target: { value: "wf_2" } });
    fireEvent.keyDown(screen.getByRole("alertdialog", { name: "Replace your changes with other-run?" }), {
      key: "Escape",
    });
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(screen.getByLabelText<HTMLInputElement>("EasyDeL ref").value).toBe("my-branch");
    expect(getWorkflow).toHaveBeenCalledTimes(1);
    fireEvent.change(load, { target: { value: "wf_2" } });
    fireEvent.click(screen.getByRole("button", { name: "Replace my changes" }));
    await waitFor(() => expect(screen.getByLabelText<HTMLInputElement>("EasyDeL ref").value).toBe("main"));
  });
});
