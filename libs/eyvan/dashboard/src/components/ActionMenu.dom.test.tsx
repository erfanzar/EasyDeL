// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ActionMenu } from "./ActionMenu";

afterEach(cleanup);

function setup() {
  const edit = vi.fn();
  const outerKey = vi.fn();
  render(
    <div onKeyDown={(event) => outerKey(event.key)}>
      <ActionMenu
        label="More actions"
        items={[
          { label: "Edit", onSelect: edit },
          { label: "Fork", onSelect: vi.fn(), disabled: true },
          { label: "Archive", onSelect: vi.fn() },
        ]}
      />
    </div>,
  );
  const trigger = screen.getByRole("button", { name: "More actions" });
  const key = (name: string) => fireEvent.keyDown(document.activeElement ?? document.body, { key: name });
  return { edit, outerKey, trigger, key };
}

const item = (name: string) => screen.getByRole("menuitem", { name });

describe("ActionMenu", () => {
  it("moves through enabled items with the arrow, Home and End keys", () => {
    const { trigger, key } = setup();
    trigger.focus();
    key("ArrowDown");
    expect(trigger.getAttribute("aria-expanded")).toBe("true");
    expect(document.activeElement).toBe(item("Edit"));
    key("ArrowDown");
    expect(document.activeElement).toBe(item("Archive"));
    key("ArrowDown");
    expect(document.activeElement).toBe(item("Edit"));
    key("ArrowUp");
    expect(document.activeElement).toBe(item("Archive"));
    key("Home");
    expect(document.activeElement).toBe(item("Edit"));
    key("End");
    expect(document.activeElement).toBe(item("Archive"));
  });

  it("closes on Escape without passing the key on to a surrounding dialog", () => {
    const { trigger, key, outerKey } = setup();
    fireEvent.click(trigger);
    key("Escape");
    expect(screen.queryByRole("menu")).toBeNull();
    expect(document.activeElement).toBe(trigger);
    expect(outerKey).not.toHaveBeenCalled();
  });

  it("closes on Tab and on a press outside, and runs a chosen item once", () => {
    const { trigger, key, edit } = setup();
    fireEvent.click(trigger);
    key("Tab");
    expect(screen.queryByRole("menu")).toBeNull();

    fireEvent.click(trigger);
    fireEvent.pointerDown(document.body);
    expect(screen.queryByRole("menu")).toBeNull();

    fireEvent.click(trigger);
    fireEvent.click(item("Edit"));
    expect(edit).toHaveBeenCalledOnce();
    expect(screen.queryByRole("menu")).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });
});
