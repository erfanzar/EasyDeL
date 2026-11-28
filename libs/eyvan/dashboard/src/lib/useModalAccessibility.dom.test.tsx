// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useModalAccessibility } from "./useModalAccessibility";

afterEach(cleanup);

function Harness({ open, busy = false, onClose }: { open: boolean; busy?: boolean; onClose: () => void }) {
  const dialogRef = useModalAccessibility(open, onClose, busy);
  if (!open) return null;
  return (
    <div role="dialog" aria-modal="true" ref={dialogRef}>
      <select aria-label="Shape">
        <option value="v6e-8">v6e-8</option>
      </select>
      <textarea aria-label="Command" />
      <a href="#docs">Docs</a>
    </div>
  );
}

describe("useModalAccessibility", () => {
  it("traps Tab and Shift+Tab across select, textarea, and anchor controls and restores focus on close", async () => {
    const trigger = document.createElement("button");
    document.body.append(trigger);
    trigger.focus();
    const onClose = vi.fn();

    const view = render(<Harness open onClose={onClose} />);
    try {
      const select = screen.getByRole("combobox", { name: "Shape" });
      const link = screen.getByRole("link", { name: "Docs" });
      await waitFor(() => expect(document.activeElement).toBe(select));
      expect(document.body.classList.contains("modal-open")).toBe(true);

      // Shift+Tab from first control (select) wraps to last control (a[href]).
      const backwards = new KeyboardEvent("keydown", { key: "Tab", shiftKey: true, cancelable: true });
      window.dispatchEvent(backwards);
      expect(backwards.defaultPrevented).toBe(true);
      expect(document.activeElement).toBe(link);

      // Tab from last control (a[href]) wraps back to first control (select).
      const forwards = new KeyboardEvent("keydown", { key: "Tab", cancelable: true });
      window.dispatchEvent(forwards);
      expect(forwards.defaultPrevented).toBe(true);
      expect(document.activeElement).toBe(select);

      view.rerender(<Harness open={false} onClose={onClose} />);
      expect(document.activeElement).toBe(trigger);
      expect(document.body.classList.contains("modal-open")).toBe(false);
    } finally {
      view.unmount();
      trigger.remove();
    }
  });

  it("blocks Escape while busy and invokes the latest onClose once idle", () => {
    const onClose = vi.fn();
    const view = render(<Harness open busy onClose={onClose} />);

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).not.toHaveBeenCalled();

    view.rerender(<Harness open busy={false} onClose={onClose} />);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
