// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { StepPicker } from "./StepPicker";

afterEach(cleanup);

describe("StepPicker", () => {
  const steps = [16, 32, 48, 64, 80, 96];

  it("opens a custom newest-first grid popover, filters by typing, and selects a step", () => {
    const onChange = vi.fn();
    render(<StepPicker steps={steps} value="" onChange={onChange} ariaLabel="Completion step" emptyLabel="All" />);

    fireEvent.click(screen.getByRole("button", { name: "Choose step from list" }));
    const options = screen.getAllByRole("option");
    expect(options.map((o) => o.textContent)).toEqual(["96", "80", "64", "48", "32", "16"]);

    fireEvent.change(screen.getByPlaceholderText("Jump to step…"), { target: { value: "64" } });
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual(["64"]);

    fireEvent.click(screen.getByRole("option", { name: "64" }));
    expect(onChange).toHaveBeenCalledWith("64");
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("supports prev/next stepping, All reset, and direct combobox input", () => {
    const onChange = vi.fn();
    const { rerender } = render(
      <StepPicker steps={steps} value="64" onChange={onChange} ariaLabel="Completion step" emptyLabel="All" />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Previous logged step" }));
    expect(onChange).toHaveBeenCalledWith("48");

    fireEvent.click(screen.getByRole("button", { name: "Next logged step" }));
    expect(onChange).toHaveBeenCalledWith("80");

    fireEvent.click(screen.getByRole("button", { name: "All" }));
    expect(onChange).toHaveBeenCalledWith("");

    rerender(<StepPicker steps={steps} value="" onChange={onChange} ariaLabel="Completion step" emptyLabel="All" />);
    fireEvent.change(screen.getByRole("combobox", { name: "Completion step" }), { target: { value: "32" } });
    expect(onChange).toHaveBeenCalledWith("32");
  });

  it("commits scrubber range value on release without spamming intermediate changes", () => {
    const onChange = vi.fn();
    render(<StepPicker steps={steps} value="96" onChange={onChange} ariaLabel="Completion step" emptyLabel="All" />);

    const slider = screen.getByRole("slider", { name: "Completion step scrubber" });
    fireEvent.change(slider, { target: { value: "2" } });
    expect(onChange).not.toHaveBeenCalled();

    fireEvent.pointerUp(slider);
    expect(onChange).toHaveBeenCalledWith("48");
  });
});
