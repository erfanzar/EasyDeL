// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ChevronDown, ChevronLeft, ChevronRight, Search, X } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";

export interface StepMeta {
  /** Optional tooltip shown on hover for this step chip (e.g. mean reward / tokens). */
  title?: string;
  /** Optional semantic dot tone ("ok" | "warn" | "bad"). */
  tone?: "ok" | "warn" | "bad";
}

export interface StepPickerProps {
  /** Sorted list of available logged steps (ascending or descending; normalized internally). */
  steps: number[];
  /** Currently selected step as string (`""` = emptyLabel, e.g. All steps / Latest). */
  value: string;
  /** Called with `""` or a step string like `"368"`. */
  onChange: (next: string) => void;
  /** Accessible label for the combobox input (e.g. `"Completion step"`, `"Table step"`). */
  ariaLabel: string;
  /** Label for the `""` unselected state (e.g. `"All"` or `"Latest"`). */
  emptyLabel?: string;
  /** Optional per-step metadata for popover chips (reward dot + tooltip). */
  stepMeta?: ReadonlyMap<number, StepMeta>;
}

/**
 * Compact step scrubber + searchable popover grid that replaces tall native
 * `<select>` menus when a run has dozens or hundreds of logged steps.
 *
 * Keeps a `role="combobox"` input with `aria-label={ariaLabel}` so both manual
 * type-to-jump and keyboard/DOM interactions work seamlessly.
 */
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

  // Close popover on outside click or Escape.
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) {
        setOpen(false);
        setQuery("");
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        setQuery("");
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  // Focus filter box when popover opens.
  useEffect(() => {
    if (open) searchRef.current?.focus();
  }, [open]);

  const filteredDesc = useMemo(() => {
    const q = query.trim();
    if (!q) return sortedDesc;
    return sortedDesc.filter((s) => String(s).includes(q));
  }, [query, sortedDesc]);

  const selectStep = (next: string) => {
    setDraft(null);
    setScrubIndex(null);
    setOpen(false);
    setQuery("");
    if (next !== value) onChange(next);
  };

  const stepPrev = () => {
    if (!sortedAsc.length) return;
    if (currentIdx === -1) {
      // From "All" / "Latest", step back into the most recent logged step.
      selectStep(String(sortedAsc[sortedAsc.length - 1]));
    } else if (currentIdx > 0) {
      selectStep(String(sortedAsc[currentIdx - 1]));
    }
  };

  const stepNext = () => {
    if (!sortedAsc.length) return;
    if (currentIdx === -1) {
      selectStep(String(sortedAsc[0]));
    } else if (currentIdx < sortedAsc.length - 1) {
      selectStep(String(sortedAsc[currentIdx + 1]));
    }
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
    if (!sortedAsc.length) {
      onChange(String(Math.round(parsed)));
      return;
    }
    // Snap to exact step if present, otherwise nearest logged step.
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

  const displayValue = draft !== null ? draft : scrubIndex !== null ? String(sortedAsc[scrubIndex] ?? value) : value;
  const sliderIndex =
    scrubIndex !== null ? scrubIndex : currentIdx >= 0 ? currentIdx : Math.max(0, sortedAsc.length - 1);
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
          onClick={stepPrev}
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
            onFocus={(event) => {
              event.currentTarget.select();
            }}
            onChange={(event) => {
              const raw = event.target.value;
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
            onBlur={() => {
              if (draft !== null) commitTyped(draft);
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                commitTyped(draft ?? value);
                setOpen(false);
              } else if (event.key === "ArrowDown" && !open) {
                event.preventDefault();
                stepPrev();
              } else if (event.key === "ArrowUp" && !open) {
                event.preventDefault();
                stepNext();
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
          onClick={stepNext}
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
            onChange={(event) => {
              const idx = Number(event.target.value);
              setScrubIndex(idx);
            }}
            onPointerUp={() => {
              if (scrubIndex !== null && sortedAsc[scrubIndex] !== undefined) {
                selectStep(String(sortedAsc[scrubIndex]));
              }
            }}
            onKeyUp={() => {
              if (scrubIndex !== null && sortedAsc[scrubIndex] !== undefined) {
                selectStep(String(sortedAsc[scrubIndex]));
              }
            }}
            onBlur={() => {
              if (scrubIndex !== null && sortedAsc[scrubIndex] !== undefined) {
                selectStep(String(sortedAsc[scrubIndex]));
              }
            }}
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
                onChange={(event) => setQuery(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && filteredDesc.length > 0) {
                    event.preventDefault();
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
              <button
                type="button"
                className={`step-picker-quick${value === "" ? " step-picker-quick-active" : ""}`}
                onClick={() => selectStep("")}
              >
                {emptyLabel}
              </button>
              <button
                type="button"
                className={`step-picker-quick${value === String(sortedDesc[0]) ? " step-picker-quick-active" : ""}`}
                onClick={() => selectStep(String(sortedDesc[0]))}
              >
                Latest ({sortedDesc[0]})
              </button>
              {sortedAsc.length > 1 && (
                <button
                  type="button"
                  className={`step-picker-quick${value === String(sortedAsc[0]) ? " step-picker-quick-active" : ""}`}
                  onClick={() => selectStep(String(sortedAsc[0]))}
                >
                  First ({sortedAsc[0]})
                </button>
              )}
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
