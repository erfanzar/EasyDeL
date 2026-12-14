// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ChevronDown, ChevronLeft, ChevronRight, Search, X } from "lucide-react";
import { useEffect, useId, useMemo, useRef } from "react";

import * as U from "./ui";

export interface StepMeta {
  title?: string;
  tone?: "ok" | "warn" | "bad";
}

export interface StepPickerProps {
  steps: number[];
  value: string;
  onChange: (next: string) => void;
  ariaLabel: string;
  emptyLabel?: string;
  stepMeta?: ReadonlyMap<number, StepMeta>;
}

export function StepPicker({ steps, value, onChange, ariaLabel, emptyLabel = "All", stepMeta }: StepPickerProps) {
  const sortedAsc = useMemo(() => [...new Set(steps)].sort((a, b) => a - b), [steps]);
  const sortedDesc = useMemo(() => [...sortedAsc].reverse(), [sortedAsc]);
  const [st, patch] = U.usePatch({
    open: false,
    query: "",
    draft: null as string | null,
    scrubIndex: null as number | null,
  });
  const rootRef = useRef<HTMLDivElement | null>(null),
    searchRef = useRef<HTMLInputElement | null>(null),
    listboxId = useId();

  const currentNum = value === "" ? null : Number(value);
  const currentIdx = currentNum !== null && Number.isFinite(currentNum) ? sortedAsc.indexOf(currentNum) : -1;

  useEffect(() => {
    if (!st.open) return;
    const popover = rootRef.current?.querySelector<HTMLElement>(".step-picker-popover");
    const place = () => {
      if (!popover) return;
      popover.style.left = "0px";
      const rect = popover.getBoundingClientRect();
      popover.style.left = `${Math.max(12 - rect.left, Math.min(0, window.innerWidth - 12 - rect.right))}px`;
    };
    place();
    window.addEventListener("resize", place);
    searchRef.current?.focus();
    const close = () => patch({ open: false, query: "" });
    const onPointerDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) close();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("resize", place);
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [st.open, patch]);

  const filteredDesc = useMemo(() => {
    const q = st.query.trim();
    return q ? sortedDesc.filter((s) => String(s).includes(q)) : sortedDesc;
  }, [st.query, sortedDesc]);

  const selectStep = (next: string) => {
    patch({ draft: null, scrubIndex: null, open: false, query: "" });
    if (next !== value) onChange(next);
  };
  const stepBy = (delta: -1 | 1) => {
    if (!sortedAsc.length) return;
    const nextIdx = currentIdx === -1 ? (delta < 0 ? sortedAsc.length - 1 : 0) : currentIdx + delta;
    if (nextIdx >= 0 && nextIdx < sortedAsc.length) selectStep(String(sortedAsc[nextIdx]));
  };
  const commitTyped = (raw: string) => {
    const trimmed = raw.trim();
    patch({ draft: null });
    if (!trimmed || trimmed.toLowerCase() === emptyLabel.toLowerCase() || trimmed.toLowerCase() === "all") {
      if (value !== "") onChange("");
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return;
    if (!sortedAsc.length) return onChange(String(Math.round(parsed)));
    const nearest = sortedAsc.reduce((best, c) => (Math.abs(c - parsed) < Math.abs(best - parsed) ? c : best));
    onChange(String(nearest));
  };
  const commitScrub = () => {
    if (st.scrubIndex !== null && sortedAsc[st.scrubIndex] !== undefined) selectStep(String(sortedAsc[st.scrubIndex]));
  };

  const displayValue = st.draft ?? (st.scrubIndex !== null ? String(sortedAsc[st.scrubIndex] ?? value) : value);
  const sliderIndex = st.scrubIndex ?? (currentIdx >= 0 ? currentIdx : Math.max(0, sortedAsc.length - 1));
  const arrow = (delta: -1 | 1) => {
    const prev = delta < 0;
    const ok =
      sortedAsc.length > 0 && (currentIdx === -1 || (prev ? currentIdx > 0 : currentIdx < sortedAsc.length - 1));
    const target = sortedAsc[currentIdx === -1 ? (prev ? sortedAsc.length - 1 : 0) : currentIdx + delta];
    return U.rb(null, () => stepBy(delta), "step-picker-arrow", {
      icon: prev ? ChevronLeft : ChevronRight,
      size: 13,
      dis: !ok,
      aria: prev ? "Previous logged step" : "Next logged step",
      title: ok ? `Step ${target}` : prev ? "At earliest step" : "At latest step",
    });
  };

  return (
    <div className="step-picker" ref={rootRef}>
      <span className="step-picker-label">Step</span>
      {U.rb(emptyLabel, () => selectStep(""), `step-picker-mode${value === "" ? " step-picker-mode-active" : ""}`, {
        pressed: value === "",
        title: `Show ${emptyLabel.toLowerCase()} steps`,
      })}

      <div className="step-picker-stepper">
        {arrow(-1)}

        <div className={`step-picker-combo${st.open ? " step-picker-combo-open" : ""}`}>
          <input
            type="text"
            inputMode="numeric"
            role="combobox"
            aria-label={ariaLabel}
            aria-expanded={st.open}
            aria-controls={listboxId}
            aria-autocomplete="list"
            className="step-picker-input monospace"
            placeholder={emptyLabel}
            value={displayValue}
            onFocus={(e) => e.currentTarget.select()}
            onChange={(e) => {
              const raw = e.target.value,
                trimmed = raw.trim();
              if (trimmed === "") {
                onChange("");
                patch({ draft: null });
              } else if (/^\d+$/.test(trimmed) && (sortedAsc.length === 0 || sortedAsc.includes(Number(trimmed)))) {
                onChange(trimmed);
                patch({ draft: null });
              } else patch({ draft: raw });
            }}
            onBlur={() => st.draft !== null && commitTyped(st.draft)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                commitTyped(st.draft ?? value);
                patch({ open: false });
              } else if ((e.key === "ArrowDown" || e.key === "ArrowUp") && !st.open) {
                e.preventDefault();
                stepBy(e.key === "ArrowDown" ? -1 : 1);
              }
            }}
          />
          {U.rb(null, () => patch((p) => ({ open: !p.open, query: "" })), "step-picker-toggle", {
            icon: ChevronDown,
            aria: st.open ? "Close step picker" : "Choose step from list",
            expanded: st.open,
            dis: sortedAsc.length === 0,
          })}
        </div>

        {arrow(1)}
      </div>

      {sortedAsc.length >= 2 && (
        <div
          className="step-picker-scrubber"
          title={`Scrub across ${sortedAsc.length} logged steps (${sortedAsc[0]}–${sortedAsc[sortedAsc.length - 1]})`}
        >
          <span className="step-picker-bound monospace">{sortedAsc[0]}</span>
          <input
            type="range"
            className="step-picker-range"
            aria-label={`${ariaLabel} scrubber`}
            min={0}
            max={sortedAsc.length - 1}
            step={1}
            value={sliderIndex}
            onChange={(e) => patch({ scrubIndex: Number(e.target.value) })}
            onPointerUp={commitScrub}
            onKeyUp={commitScrub}
            onBlur={commitScrub}
          />
          <span className="step-picker-bound monospace">{sortedAsc[sortedAsc.length - 1]}</span>
        </div>
      )}

      {st.open && sortedAsc.length > 0 && (
        <div className="step-picker-popover" id={listboxId} role="listbox" aria-label={`${ariaLabel} options`}>
          <div className="step-picker-popover-head">
            <label className="step-picker-search">
              <Search size={12} aria-hidden="true" />
              <input
                ref={searchRef}
                type="search"
                placeholder="Jump to step…"
                value={st.query}
                onChange={(e) => patch({ query: e.target.value })}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && filteredDesc.length > 0) {
                    e.preventDefault();
                    selectStep(String(filteredDesc[0]));
                  }
                }}
              />
              {st.query &&
                U.rb(null, () => patch({ query: "" }), "search-clear", {
                  icon: X,
                  size: 11,
                  aria: "Clear step search",
                })}
            </label>
            <div className="step-picker-quick-row">
              {(
                [
                  ["", emptyLabel],
                  [String(sortedDesc[0]), `Latest (${sortedDesc[0]})`],
                  ...(sortedAsc.length > 1 ? [[String(sortedAsc[0]), `First (${sortedAsc[0]})`]] : []),
                ] as Array<[string, string]>
              ).map(([val, lbl]) =>
                U.rb(
                  lbl,
                  () => selectStep(val),
                  U.cx("step-picker-quick", value === val && "step-picker-quick-active"),
                  {
                    key: lbl,
                  },
                ),
              )}
              <span className="step-picker-count">{sortedAsc.length} steps</span>
            </div>
          </div>

          <div className="step-picker-grid">
            {filteredDesc.length > 0 ? (
              filteredDesc.map((stepNum) => {
                const selected = value === String(stepNum),
                  meta = stepMeta?.get(stepNum);
                return (
                  <button
                    key={stepNum}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    className={`step-picker-chip monospace${selected ? " step-picker-chip-active" : ""}`}
                    title={meta?.title ?? `Step ${stepNum}`}
                    onClick={() => selectStep(String(stepNum))}
                  >
                    {meta?.tone && (
                      <span className={`step-picker-dot step-picker-dot-${meta.tone}`} aria-hidden="true" />
                    )}
                    <span>{stepNum}</span>
                  </button>
                );
              })
            ) : (
              <p className="step-picker-empty">No logged step matches &ldquo;{st.query}&rdquo;.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
