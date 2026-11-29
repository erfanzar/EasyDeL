// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { describe, expect, it } from "vitest";
import { extractPromptHeadline, parseCompletionPrompt, parseCompletionResponse } from "./completionParser";

describe("parseCompletionPrompt", () => {
  it("parses tokenizer-decoded Qwen/ChatML transcripts with embedded OpenAI <tools> and trailing <think>", () => {
    const raw = [
      "system",
      "Reasoning effort is set to xhigh. Validate assumptions carefully.",
      "",
      "# Tools",
      "",
      "You have access to the following functions:",
      "",
      "<tools>",
      JSON.stringify({
        type: "function",
        function: {
          name: "bash",
          description: "Execute a shell command inside the workspace.",
          parameters: {
            type: "object",
            properties: { command: { type: "string", description: "Shell command" } },
            required: ["command"],
          },
        },
      }),
      JSON.stringify({
        type: "function",
        function: {
          name: "read_file",
          description: "Read a slice of a file.",
          parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
        },
      }),
      "</tools>",
      "",
      "user",
      "Optimize `engine/range_engine.py:RangeEngine` so that `range_add(l, r, delta)` runs in O((N + Q) log N).",
      "assistant",
      "<think>",
    ].join("\n");

    const parsed = parseCompletionPrompt(raw);
    expect(parsed.format).toBe("role_transcript");
    expect(parsed.opensThinking).toBe(true);
    expect(parsed.tools.map((t) => t.name)).toEqual(["bash", "read_file"]);
    expect(parsed.tools[0].required).toEqual(["command"]);
    expect(parsed.systemPrompt).toContain("Reasoning effort is set to xhigh.");
    expect(parsed.systemPrompt).not.toContain('"type": "function"');
    expect(parsed.problemText).toBe(
      "Optimize `engine/range_engine.py:RangeEngine` so that `range_add(l, r, delta)` runs in O((N + Q) log N).",
    );
    expect(parsed.headline).toContain("Optimize `engine/range_engine.py:RangeEngine`");
    expect(parsed.contextMessages).toHaveLength(0);
  });

  it("parses OpenAI JSON message arrays with multimodal text blocks and tool envelopes", () => {
    const raw = JSON.stringify({
      tools: [
        {
          type: "function",
          function: { name: "search", description: "Search docs", parameters: { type: "object", required: ["q"] } },
        },
      ],
      messages: [
        { role: "system", content: "You are a concise math tutor." },
        { role: "user", content: "What is 2 + 2?" },
        { role: "assistant", content: "4" },
        { role: "user", content: [{ type: "text", text: "Now compute 17 * 23." }] },
      ],
    });

    const parsed = parseCompletionPrompt(raw);
    expect(parsed.format).toBe("openai_json");
    expect(parsed.systemPrompt).toBe("You are a concise math tutor.");
    expect(parsed.tools).toHaveLength(1);
    expect(parsed.tools[0].name).toBe("search");
    expect(parsed.problemText).toBe("Now compute 17 * 23.");
    expect(parsed.contextMessages).toHaveLength(2);
    expect(parsed.contextMessages[0].role).toBe("user");
    expect(parsed.contextMessages[1].role).toBe("assistant");
  });

  it("parses ChatML and Llama 3 special-token prompts", () => {
    const chatml = parseCompletionPrompt(
      "<|im_start|>system\nBe accurate.<|im_end|>\n<|im_start|>user\nSolve x^2 = 9.<|im_end|>\n<|im_start|>assistant\n<think>",
    );
    expect(chatml.format).toBe("chatml");
    expect(chatml.systemPrompt).toBe("Be accurate.");
    expect(chatml.problemText).toBe("Solve x^2 = 9.");
    expect(chatml.opensThinking).toBe(true);

    const llama = parseCompletionPrompt(
      "<|start_header_id|>system<|end_header_id|>\n\nSys<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nProve Fermat.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    );
    expect(llama.format).toBe("llama3");
    expect(llama.systemPrompt).toBe("Sys");
    expect(llama.problemText).toBe("Prove Fermat.");
  });

  it("keeps plain prompts clean without mis-splitting prose", () => {
    const raw = "Investigate and fix `billing/reconcile.py`.\nRequirements:\n1. Ingest JSONL.\n2. Write invoices.";
    const parsed = parseCompletionPrompt(raw);
    expect(parsed.format).toBe("plain");
    expect(parsed.systemPrompt).toBeNull();
    expect(parsed.problemText).toBe(raw);
  });

  it("prefers backend prompt_preview in extractPromptHeadline and cleans legacy truncated system prompts", () => {
    expect(extractPromptHeadline("system\nReasoning...", "Optimize `range_engine.py`")).toBe(
      "Optimize `range_engine.py`",
    );
    const legacyTruncated = 'system\nReasoning effort is high.\n\n# Tools\n<tools>\n{"type": "function"';
    expect(extractPromptHeadline(legacyTruncated)).toBe("Reasoning effort is high.");
  });
});

describe("parseCompletionResponse", () => {
  it("parses multi-turn AgentFlow trajectories with implicit thinking, XML tool calls, and tool responses", () => {
    const raw = [
      "[Turn 0 | r=0]",
      "Action: First inspect the workspace.",
      "</think>",
      "",
      "<tool_call>",
      "<function=bash>",
      "<parameter=command>",
      "ls -la",
      "</parameter>",
      "</function>",
      "</tool_call>",
      "Observation: user",
      "<tool_response>",
      "exit_code=0",
      "--- stdout ---",
      "bench.py",
      "engine.py",
      "--- stderr ---",
      "",
      "</tool_response>",
      "",
      "[Turn 1 | r=1]",
      "Action: Everything passes.",
      "</think>",
      "",
      "Implemented the Fenwick tree in `engine.py` and verified all tests pass.",
    ].join("\n");

    const parsed = parseCompletionResponse(raw, { promptOpensThink: true });
    expect(parsed.format).toBe("agent_turns");
    expect(parsed.turns).toHaveLength(2);
    expect(parsed.stats.turnCount).toBe(2);
    expect(parsed.stats.toolCallCount).toBe(1);
    expect(parsed.stats.toolResponseCount).toBe(1);
    expect(parsed.stats.thinkingCount).toBe(2);
    expect(parsed.stats.hasFinalText).toBe(true);

    const t0 = parsed.turns[0];
    expect(t0.turnIndex).toBe(0);
    expect(t0.reward).toBe("0");
    expect(t0.actionBlocks[0]).toEqual({ kind: "thinking", text: "First inspect the workspace." });
    expect(t0.actionBlocks[1]).toMatchObject({
      kind: "tool_call",
      name: "bash",
      params: [{ key: "command", value: "ls -la" }],
    });
    expect(t0.observationBlocks[0]).toMatchObject({
      kind: "tool_response",
      exitCode: 0,
      stdout: "bench.py\nengine.py",
    });

    const t1 = parsed.turns[1];
    expect(t1.reward).toBe("1");
    expect(t1.actionBlocks[0]).toEqual({ kind: "thinking", text: "Everything passes." });
    expect(t1.actionBlocks[1]).toEqual({
      kind: "text",
      text: "Implemented the Fenwick tree in `engine.py` and verified all tests pass.",
    });
  });

  it("parses JSON tool calls, OpenAI assistant messages, unclosed truncated thinking, and error sentinels", () => {
    const jsonCall = parseCompletionResponse(
      '<think>Need to query.</think>\n<tool_call>{"name": "calc", "arguments": {"expr": "6*7"}}</tool_call>',
    );
    expect(jsonCall.format).toBe("structured_blocks");
    expect(jsonCall.blocks[0]).toEqual({ kind: "thinking", text: "Need to query." });
    expect(jsonCall.blocks[1]).toMatchObject({
      kind: "tool_call",
      name: "calc",
      params: [{ key: "expr", value: "6*7" }],
    });

    const openAiResp = parseCompletionResponse(
      JSON.stringify({
        role: "assistant",
        reasoning_content: "Step by step",
        content: "Final result is 42.",
        tool_calls: [{ id: "c1", type: "function", function: { name: "verify", arguments: '{"x":42}' } }],
      }),
    );
    expect(openAiResp.format).toBe("openai_json");
    expect(openAiResp.blocks[0]).toEqual({ kind: "thinking", text: "Step by step" });
    expect(openAiResp.blocks[1]).toEqual({ kind: "text", text: "Final result is 42." });
    expect(openAiResp.blocks[2]).toMatchObject({ kind: "tool_call", name: "verify", callId: "c1" });

    const truncatedThink = parseCompletionResponse("<think>Still reasoning when budget ran out...", {
      truncated: true,
    });
    expect(truncatedThink.blocks[0]).toEqual({
      kind: "thinking",
      text: "Still reasoning when budget ran out...",
      truncated: true,
    });

    const errSentinel = parseCompletionResponse("[env_error: no turns]");
    expect(errSentinel.format).toBe("sentinel");
    expect(errSentinel.stats.hasErrorSentinel).toBe(true);
    expect(errSentinel.blocks[0]).toEqual({ kind: "sentinel", label: "env_error: no turns", tone: "error" });
  });

  it("preserves arbitrary HTML-looking tags as literal text blocks", () => {
    const parsed = parseCompletionResponse("Use <b>x</b> as the variable.");
    expect(parsed.format).toBe("plain");
    expect(parsed.blocks).toEqual([{ kind: "text", text: "Use <b>x</b> as the variable." }]);
  });
});
