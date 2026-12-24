// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { MoreHorizontal, type LucideIcon } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";

import * as U from "./ui";

export interface ActionMenuItem {
  label: string;
  onSelect: () => void;
  icon?: LucideIcon;
  danger?: boolean;
  disabled?: boolean;
}

export interface ActionMenuProps {
  /** Accessible name of the trigger and of the menu. */
  label: string;
  items: readonly ActionMenuItem[];
  /** Visible trigger text. Without it the trigger is an icon button. */
  text?: string;
  icon?: LucideIcon;
  triggerClass?: string;
  disabled?: boolean;
}

const EDGE = 8;

/** A button that opens a menu: arrows, Home and End move, Escape and Tab close and return focus to the button. */
export function ActionMenu({
  label,
  items,
  text,
  icon: Icon = MoreHorizontal,
  triggerClass,
  disabled = false,
}: ActionMenuProps) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const options = () =>
    Array.from(menu.current?.querySelectorAll<HTMLButtonElement>('[role="menuitem"]:not([disabled])') ?? []);

  // Keep the menu inside the viewport and its dialog: slide it sideways, and open upwards near the bottom edge.
  useLayoutEffect(() => {
    if (!open || !menu.current || !trigger.current) return;
    const box = menu.current.getBoundingClientRect();
    const dialog = trigger.current.closest('[role="dialog"]')?.getBoundingClientRect();
    const bottom = Math.min(innerHeight, dialog?.bottom ?? innerHeight);
    const shift = Math.max(EDGE - box.left, Math.min(0, innerWidth - EDGE - box.right));
    if (box.width && shift) menu.current.style.translate = `${shift}px 0`;
    if (box.bottom > bottom - EDGE && trigger.current.getBoundingClientRect().top > box.height + EDGE)
      menu.current.dataset.side = "top";
    options()[0]?.focus();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const dismiss = (event: PointerEvent) => {
      if (event.target instanceof Node && !root.current?.contains(event.target)) setOpen(false);
    };
    document.addEventListener("pointerdown", dismiss);
    return () => document.removeEventListener("pointerdown", dismiss);
  }, [open]);

  const close = () => {
    setOpen(false);
    trigger.current?.focus();
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (!open) {
      if (event.key !== "ArrowDown") return;
      event.preventDefault();
      return setOpen(true);
    }
    // Focus returns to the trigger first, so the browser's own Tab continues from there.
    if (event.key === "Tab") return close();
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      return close();
    }
    const all = options();
    const index = all.findIndex((el) => el === document.activeElement);
    const next = { ArrowDown: index + 1, ArrowUp: Math.max(index, 0) - 1, Home: 0, End: all.length - 1 }[event.key];
    if (next === undefined || !all.length) return;
    event.preventDefault();
    all[(next + all.length) % all.length].focus();
  };

  return (
    <div
      className="action-menu"
      ref={root}
      onKeyDown={onKeyDown}
      onBlur={(event) => {
        if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) setOpen(false);
      }}
    >
      <button
        ref={trigger}
        type="button"
        className={triggerClass ?? (text ? "button button-secondary" : "icon-button icon-button-bordered")}
        aria-label={label}
        aria-haspopup="menu"
        aria-expanded={open}
        disabled={disabled}
        onClick={() => setOpen((v) => !v)}
      >
        {U.ico(Icon, 14)}
        {text}
      </button>
      {open && (
        <div className="action-menu-list" role="menu" aria-label={label} ref={menu}>
          {items.map((item) => (
            <button
              key={item.label}
              type="button"
              role="menuitem"
              tabIndex={-1}
              className={item.danger ? "action-menu-danger" : undefined}
              disabled={item.disabled}
              onClick={() => {
                close();
                item.onSelect();
              }}
            >
              {item.icon && U.ico(item.icon, 14)}
              {item.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
