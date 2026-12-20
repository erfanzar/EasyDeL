// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { TeamToken } from "../types";
import { ConnectAgentPanel } from "./ConnectAgentPanel";

const RECORD: TeamToken = {
  id: "tok_9",
  name: "agent-codex",
  prefix: "eyv_abcd",
  created_at: "2026-10-27T10:00:00+00:00",
  expires_at: null,
  last_used_at: null,
  revoked_at: null,
};

afterEach(cleanup);

describe("ConnectAgentPanel", () => {
  it("ignores a mint reply after its authority-bound panel unmounts", async () => {
    const onMinted = vi.fn();
    const client = { createTeamToken: async () => ({ token: "dummy-config", record: RECORD }) };
    const { unmount } = render(<ConnectAgentPanel client={client} onMinted={onMinted} />);
    fireEvent.click(screen.getByRole("button", { name: /Create token and show config/ }));
    unmount();
    await act(async () => {});
    expect(onMinted).not.toHaveBeenCalled();
  });

  it("offers the CLI check and matching install lifetime before creating any token", () => {
    const client = { createTeamToken: vi.fn() };
    render(<ConnectAgentPanel client={client} />);
    expect(screen.getByText("eyvan mcp doctor")).toBeTruthy();
    expect(screen.getByText("eyvan mcp install --client xerxes")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Agent"), { target: { value: "cursor" } });
    fireEvent.change(screen.getByLabelText("Expires"), { target: { value: "30" } });
    expect(screen.getByText("eyvan mcp install --client cursor --expires-in-days 30")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Expires"), { target: { value: "never" } });
    expect(screen.getByText("eyvan mcp install --client cursor --no-expiry")).toBeTruthy();
    expect(client.createTeamToken).not.toHaveBeenCalled();
  });

  it("mints a named token for the chosen client and shows its config once", async () => {
    const client = { createTeamToken: vi.fn(async () => ({ token: "eyv_minted", record: RECORD })) };
    const onMinted = vi.fn();
    render(<ConnectAgentPanel client={client} onMinted={onMinted} origin="https://plane.example.com" />);

    expect(screen.queryByTestId("secret-once")).toBeNull();
    fireEvent.change(screen.getByLabelText("Agent"), { target: { value: "codex" } });
    fireEvent.click(screen.getByRole("button", { name: /Create token and show config/ }));

    await waitFor(() => expect(screen.getByTestId("secret-once").textContent).toContain("[mcp_servers.eyvan]"));
    expect(client.createTeamToken).toHaveBeenCalledWith(expect.stringMatching(/^agent-codex-\d{8}-\d{4}$/), 90);
    expect(screen.getByText(/Token expires: in 90 days/)).toBeTruthy();
    const text = screen.getByTestId("secret-once").textContent ?? "";
    expect(text).toContain("https://plane.example.com/api/v1/mcp");
    expect(text).toContain("Bearer eyv_minted");
    expect(screen.getByText(/eyvan tokens revoke tok_9/)).toBeTruthy();
    expect(screen.queryByText("eyvan mcp install --client codex")).toBeNull();
    expect(onMinted).toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /Dismiss config/ }));
    expect(document.body.textContent).not.toContain("eyv_minted");
    expect(client.createTeamToken).toHaveBeenCalledTimes(1);
  });

  it("passes null for a token that never expires", async () => {
    const client = { createTeamToken: vi.fn(async () => ({ token: "eyv_minted", record: RECORD })) };
    render(<ConnectAgentPanel client={client} origin="https://plane.example.com" />);
    fireEvent.change(screen.getByLabelText("Expires"), { target: { value: "never" } });
    fireEvent.click(screen.getByRole("button", { name: /Create token and show config/ }));
    await waitFor(() => expect(client.createTeamToken).toHaveBeenCalledWith(expect.any(String), null));
    await screen.findByText(/Token expires: never/);
    fireEvent.change(screen.getByLabelText("Agent"), { target: { value: "cursor" } });
    expect(document.body.textContent).not.toContain("eyv_minted");
  });

  it("never turns untrusted response data into a shell command", async () => {
    const record = { ...RECORD, id: "tok_9; echo unsafe" };
    const client = { createTeamToken: vi.fn(async () => ({ token: "eyv_minted", record })) };
    render(<ConnectAgentPanel client={client} />);
    fireEvent.click(screen.getByRole("button", { name: /Create token and show config/ }));
    await screen.findByTestId("secret-once");
    expect(document.body.textContent).not.toContain("unsafe");
  });

  it("shows an error and no config when minting fails", async () => {
    const client = {
      createTeamToken: vi.fn(async () => {
        throw new Error("https://user:dummy@example.test/?token=eyv_minted");
      }),
    };
    render(<ConnectAgentPanel client={client} origin="https://plane.example.com" />);
    fireEvent.click(screen.getByRole("button", { name: /Create token and show config/ }));
    await screen.findByRole("alert");
    expect(document.body.textContent).not.toMatch(/dummy|eyv_minted/);
    expect(screen.queryByTestId("secret-once")).toBeNull();
  });
});
