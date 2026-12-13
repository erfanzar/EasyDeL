// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ChevronDown, ChevronLeft, ChevronRight, Search, X } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";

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
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [draft, setDraft] = useState<string | null>(null);
  const [scrubIndex, setScrubIndex] = useState<number | null>(null);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const listboxId = useId();

  const currentNum = value === "" ? null : Number(value);
  const currentIdx = currentNum !== null && Number.isFinite(currentNum) ? sortedAsc.indexOf(currentNum) : -1;

  useEffect(() => {
    if (!open) return;
    searchRef.current?.focus();
    const close = () => {
      setOpen(false);
      setQuery("");
    };
    const onPointerDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) close();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const filteredDesc = useMemo(() => {
    const q = query.trim();
    return q ? sortedDesc.filter((s) => String(s).includes(q)) : sortedDesc;
  }, [query, sortedDesc]);

  const selectStep = (next: string) => {
    setDraft(null);
    setScrubIndex(null);
    setOpen(false);
    setQuery("");
    if (next !== value) onChange(next);
  };

  const stepBy = (delta: -1 | 1) => {
    if (!sortedAsc.length) return;
    const nextIdx = currentIdx === -1 ? (delta < 0 ? sortedAsc.length - 1 : 0) : currentIdx + delta;
    if (nextIdx >= 0 && nextIdx < sortedAsc.length) selectStep(String(sortedAsc[nextIdx]));
  };

  const commitTyped = (raw: string) => {
    const trimmed = raw.trim();
    setDraft(null);
    if (!trimmed || trimmed.toLowerCase() === emptyLabel.toLowerCase() || trimmed.toLowerCase() === "all") {
      if (value !== "") onChange("");
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return;
    if (!sortedAsc.length) return onChange(String(Math.round(parsed)));
    let nearest = sortedAsc[0];
    let bestDist = Math.abs(nearest - parsed);
    for (const candidate of sortedAsc) {
      const dist = Math.abs(candidate - parsed);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = candidate;
      }
    }
    onChange(String(nearest));
  };

  const commitScrub = () => {
    if (scrubIndex !== null && sortedAsc[scrubIndex] !== undefined) selectStep(String(sortedAsc[scrubIndex]));
  };

  const displayValue = draft ?? (scrubIndex !== null ? String(sortedAsc[scrubIndex] ?? value) : value);
  const sliderIndex = scrubIndex ?? (currentIdx >= 0 ? currentIdx : Math.max(0, sortedAsc.length - 1));
  const canStepPrev = sortedAsc.length > 0 && (currentIdx === -1 || currentIdx > 0);
  const canStepNext = sortedAsc.length > 0 && (currentIdx === -1 || currentIdx < sortedAsc.length - 1);

  return (
    <div className="step-picker" ref={rootRef}>
      <span className="step-picker-label">Step</span>
      <button
        type="button"
        className={`step-picker-mode${value === "" ? " step-picker-mode-active" : ""}`}
        aria-pressed={value === ""}
        onClick={() => selectStep("")}
        title={`Show ${emptyLabel.toLowerCase()} steps`}
      >
        {emptyLabel}
      </button>

      <div className="step-picker-stepper">
        <button
          type="button"
          className="step-picker-arrow"
          disabled={!canStepPrev}
          aria-label="Previous logged step"
          title={
            canStepPrev
              ? `Step ${sortedAsc[currentIdx === -1 ? sortedAsc.length - 1 : currentIdx - 1]}`
              : "At earliest step"
          }
          onClick={() => stepBy(-1)}
        >
          <ChevronLeft size={13} aria-hidden="true" />
        </button>

        <div className={`step-picker-combo${open ? " step-picker-combo-open" : ""}`}>
          <input
            type="text"
            inputMode="numeric"
            role="combobox"
            aria-label={ariaLabel}
            aria-expanded={open}
            aria-controls={listboxId}
            aria-autocomplete="list"
            className="step-picker-input monospace"
            placeholder={emptyLabel}
            value={displayValue}
            onFocus={(e) => e.currentTarget.select()}
            onChange={(e) => {
              const raw = e.target.value;
              setDraft(raw);
              const trimmed = raw.trim();
              if (trimmed === "") {
                onChange("");
                setDraft(null);
              } else if (/^\d+$/.test(trimmed) && (sortedAsc.length === 0 || sortedAsc.includes(Number(trimmed)))) {
                onChange(trimmed);
                setDraft(null);
              }
            }}
            onBlur={() => draft !== null && commitTyped(draft)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                commitTyped(draft ?? value);
                setOpen(false);
              } else if (e.key === "ArrowDown" && !open) {
                e.preventDefault();
                stepBy(-1);
              } else if (e.key === "ArrowUp" && !open) {
                e.preventDefault();
                stepBy(1);
              }
            }}
          />
          <button
            type="button"
            className="step-picker-toggle"
            aria-label={open ? "Close step picker" : "Choose step from list"}
            aria-expanded={open}
            disabled={sortedAsc.length === 0}
            onClick={() => {
              setOpen((v) => !v);
              setQuery("");
            }}
          >
            <ChevronDown size={12} aria-hidden="true" />
          </button>
        </div>

        <button
          type="button"
          className="step-picker-arrow"
          disabled={!canStepNext}
          aria-label="Next logged step"
          title={canStepNext ? `Step ${sortedAsc[currentIdx === -1 ? 0 : currentIdx + 1]}` : "At latest step"}
          onClick={() => stepBy(1)}
        >
          <ChevronRight size={13} aria-hidden="true" />
        </button>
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
            onChange={(e) => setScrubIndex(Number(e.target.value))}
            onPointerUp={commitScrub}
            onKeyUp={commitScrub}
            onBlur={commitScrub}
          />
          <span className="step-picker-bound monospace">{sortedAsc[sortedAsc.length - 1]}</span>
        </div>
      )}

      {open && sortedAsc.length > 0 && (
        <div className="step-picker-popover" id={listboxId} role="listbox" aria-label={`${ariaLabel} options`}>
          <div className="step-picker-popover-head">
            <label className="step-picker-search">
              <Search size={12} aria-hidden="true" />
              <input
                ref={searchRef}
                type="search"
                placeholder="Jump to step…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && filteredDesc.length > 0) {
                    e.preventDefault();
                    selectStep(String(filteredDesc[0]));
                  }
                }}
              />
              {query && (
                <button
                  type="button"
                  className="search-clear"
                  aria-label="Clear step search"
                  onClick={() => setQuery("")}
                >
                  <X size={11} aria-hidden="true" />
                </button>
              )}
            </label>
            <div className="step-picker-quick-row">
              {[
                { val: "", label: emptyLabel },
                { val: String(sortedDesc[0]), label: `Latest (${sortedDesc[0]})` },
                ...(sortedAsc.length > 1 ? [{ val: String(sortedAsc[0]), label: `First (${sortedAsc[0]})` }] : []),
              ].map((q) => (
                <button
                  key={q.label}
                  type="button"
                  className={`step-picker-quick${value === q.val ? " step-picker-quick-active" : ""}`}
                  onClick={() => selectStep(q.val)}
                >
                  {q.label}
                </button>
              ))}
              <span className="step-picker-count">{sortedAsc.length} steps</span>
            </div>
          </div>

          <div className="step-picker-grid">
            {filteredDesc.length > 0 ? (
              filteredDesc.map((stepNum) => {
                const selected = value === String(stepNum);
                const meta = stepMeta?.get(stepNum);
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
              <p className="step-picker-empty">No logged step matches &ldquo;{query}&rdquo;.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
