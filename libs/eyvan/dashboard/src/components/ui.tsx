// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertCircle, ArrowDown, ArrowUp, ArrowUpDown, Search, X } from "lucide-react";
import { useCallback, useId, useMemo, useState, type FormEvent, type ReactNode } from "react";

import { useModalAccessibility } from "../lib/useModalAccessibility";
import { EmptyState } from "./EmptyState";
import { MetricCard } from "./MetricCard";

export interface PanelProps {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  className?: string;
  id?: string;
  children: ReactNode;
}

export function Panel({ title, subtitle, actions, className, id, children }: PanelProps) {
  return (
    <section id={id} className={className ? `panel ${className}` : "panel"}>
      {(title || subtitle || actions) && (
        <div className="panel-header">
          <div>
            {title && (typeof title === "string" ? <h2>{title}</h2> : title)}
            {subtitle && (typeof subtitle === "string" ? <p>{subtitle}</p> : subtitle)}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

export interface StatItem {
  label: string;
  value: string;
  detail: string;
  delta?: string;
  deltaTone?: "neutral" | "positive" | "warning" | "critical" | "accent";
  tone?: "neutral" | "positive" | "warning" | "critical" | "accent";
}

export function StatGrid({ items, className = "metric-grid" }: { items: StatItem[]; className?: string }) {
  return (
    <section className={className}>
      {items.map((item) => (
        <MetricCard key={item.label} {...item} />
      ))}
    </section>
  );
}

export interface SearchInputProps {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  ariaLabel?: string;
  className?: string;
}

export function SearchInput({
  value,
  onChange,
  placeholder = "Filter...",
  ariaLabel,
  className = "search-field",
}: SearchInputProps) {
  return (
    <label className={className}>
      <Search size={15} aria-hidden="true" />
      <input
        type="search"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        aria-label={ariaLabel ?? placeholder}
      />
    </label>
  );
}

export interface FilterBarProps {
  className?: string;
  children: ReactNode;
}

export function FilterBar({ className = "table-toolbar", children }: FilterBarProps) {
  return <div className={className}>{children}</div>;
}

export type SortDirection = "asc" | "desc";

export interface TableSortState<K extends string = string> {
  key: K;
  dir: SortDirection;
  toggle: (key: K, defaultDir?: SortDirection) => void;
}

export function useTableSort<K extends string>(initialKey: K, initialDir: SortDirection = "desc"): TableSortState<K> {
  const [key, setKey] = useState<K>(initialKey);
  const [dir, setDir] = useState<SortDirection>(initialDir);
  const toggle = useCallback(
    (nextKey: K, defaultDir: SortDirection = "desc") => {
      if (nextKey === key) setDir((d) => (d === "asc" ? "desc" : "asc"));
      else {
        setKey(nextKey);
        setDir(defaultDir);
      }
    },
    [key],
  );
  return useMemo(() => ({ key, dir, toggle }), [key, dir, toggle]);
}

export function SortHeader({
  label,
  active,
  dir,
  onClick,
  align,
}: {
  label: string;
  active: boolean;
  dir: SortDirection;
  onClick: () => void;
  align?: "left" | "right";
}) {
  return (
    <th
      aria-sort={active ? (dir === "asc" ? "ascending" : "descending") : "none"}
      className={align === "right" ? "align-right" : undefined}
    >
      <button type="button" className={`sort-button${active ? " sort-button-active" : ""}`} onClick={onClick}>
        <span>{label}</span>
        {active ? (
          dir === "asc" ? (
            <ArrowUp size={12} aria-hidden="true" />
          ) : (
            <ArrowDown size={12} aria-hidden="true" />
          )
        ) : (
          <ArrowUpDown size={12} aria-hidden="true" />
        )}
      </button>
    </th>
  );
}

export interface DataColumn<T> {
  key: string;
  label: ReactNode;
  align?: "left" | "right";
  className?: string;
  headerClassName?: string;
  sortKey?: string;
  defaultSortDir?: SortDirection;
  render: (row: T, index: number) => ReactNode;
}

export interface DataTableProps<T> {
  rows: readonly T[];
  columns: readonly DataColumn<T>[];
  rowKey: (row: T, index: number) => string;
  onRowClick?: (row: T) => void;
  rowClassName?: (row: T) => string | undefined;
  sort?: TableSortState<string>;
  emptyTitle?: string;
  emptyDetail?: string;
  className?: string;
  wrapClassName?: string;
  caption?: string;
}

export function DataTable<T>({
  rows,
  columns,
  rowKey,
  onRowClick,
  rowClassName,
  sort,
  emptyTitle,
  emptyDetail,
  className = "data-table",
  wrapClassName = "table-wrap",
  caption,
}: DataTableProps<T>) {
  if (rows.length === 0 && emptyTitle) {
    return <EmptyState title={emptyTitle} detail={emptyDetail ?? ""} />;
  }
  return (
    <div className={wrapClassName}>
      <table className={className}>
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead>
          <tr>
            {columns.map((col) =>
              col.sortKey && sort && typeof col.label === "string" ? (
                <SortHeader
                  key={col.key}
                  label={col.label}
                  active={sort.key === col.sortKey}
                  dir={sort.dir}
                  align={col.align}
                  onClick={() => sort.toggle(col.sortKey!, col.defaultSortDir)}
                />
              ) : (
                <th
                  key={col.key}
                  className={
                    [col.align === "right" ? "align-right" : "", col.headerClassName ?? ""].filter(Boolean).join(" ") ||
                    undefined
                  }
                >
                  {col.label}
                </th>
              ),
            )}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => {
            const cls = [onRowClick ? "clickable-row" : "", rowClassName?.(row) ?? ""].filter(Boolean).join(" ");
            return (
              <tr
                key={rowKey(row, index)}
                className={cls || undefined}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
              >
                {columns.map((col) => (
                  <td
                    key={col.key}
                    className={
                      [col.align === "right" ? "align-right" : "", col.className ?? ""].filter(Boolean).join(" ") ||
                      undefined
                    }
                  >
                    {col.render(row, index)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export interface TabItem<T extends string> {
  id: T;
  label: ReactNode;
  badge?: ReactNode;
  disabled?: boolean;
}

export function TabBar<T extends string>({
  tabs,
  active,
  onChange,
  ariaLabel,
  className = "detail-tabs",
  tabClassName = "tab-button",
  activeClassName = "tab-active",
}: {
  tabs: readonly TabItem<T>[];
  active: T;
  onChange: (id: T) => void;
  ariaLabel: string;
  className?: string;
  tabClassName?: string;
  activeClassName?: string;
}) {
  return (
    <div className={className} role="tablist" aria-label={ariaLabel}>
      {tabs.map((tab) => (
        <button
          key={tab.id}
          type="button"
          role="tab"
          aria-selected={active === tab.id}
          disabled={tab.disabled}
          className={active === tab.id ? `${tabClassName} ${activeClassName}` : tabClassName}
          onClick={() => onChange(tab.id)}
        >
          {tab.label}
          {tab.badge !== undefined && tab.badge}
        </button>
      ))}
    </div>
  );
}

export interface FieldProps {
  label: ReactNode;
  hint?: ReactNode;
  className?: string;
  children: ReactNode;
}

export function Field({ label, hint, className = "field", children }: FieldProps) {
  if (hint) {
    return (
      <div className={className}>
        <label>
          <span>{label}</span>
          {children}
        </label>
        <small className="field-hint">{hint}</small>
      </div>
    );
  }
  return (
    <label className={className}>
      <span>{label}</span>
      {children}
    </label>
  );
}

export function FormError({ error }: { error: string | null | undefined }) {
  if (!error) return null;
  return (
    <div className="form-error" role="alert">
      <AlertCircle size={16} aria-hidden="true" />
      <span>{error}</span>
    </div>
  );
}

export interface ModalShellProps {
  open: boolean;
  title: ReactNode;
  subtitle?: ReactNode;
  onClose: () => void;
  busy?: boolean;
  className?: string;
  bodyClassName?: string;
  footerClassName?: string;
  headerExtra?: ReactNode;
  headerAfter?: ReactNode;
  footer?: ReactNode;
  closeLabel?: string;
  scrimLabel?: string;
  ariaLabel?: string;
  testId?: string;
  onSubmit?: (event: FormEvent) => void;
  rawBody?: boolean;
  children: ReactNode;
}

export function ModalShell({
  open,
  title,
  subtitle,
  onClose,
  busy = false,
  className = "modal",
  bodyClassName = "modal-body",
  footerClassName = "modal-footer",
  headerExtra,
  headerAfter,
  footer,
  closeLabel,
  scrimLabel,
  ariaLabel,
  testId,
  onSubmit,
  rawBody = false,
  children,
}: ModalShellProps) {
  const dialogRef = useModalAccessibility(open, onClose, busy);
  const titleId = useId();
  if (!open) return null;
  const fallbackLabel = typeof title === "string" ? `Close ${title}` : "Close dialog";
  const body = rawBody ? children : <div className={bodyClassName}>{children}</div>;
  const content = (
    <>
      {body}
      {footer && <div className={footerClassName}>{footer}</div>}
    </>
  );
  return (
    <div className="modal-layer" role="presentation">
      <button
        className="modal-scrim"
        type="button"
        tabIndex={-1}
        onClick={onClose}
        disabled={busy}
        aria-label={scrimLabel ?? closeLabel ?? fallbackLabel}
      />
      <div
        className={className}
        role="dialog"
        aria-modal="true"
        aria-label={ariaLabel}
        aria-labelledby={ariaLabel ? undefined : titleId}
        data-testid={testId}
        ref={dialogRef}
      >
        <div className="modal-header">
          <div>
            <h2 id={titleId}>{title}</h2>
            {subtitle && (typeof subtitle === "string" ? <p>{subtitle}</p> : subtitle)}
          </div>
          {headerExtra}
          <button
            className="icon-button"
            type="button"
            onClick={onClose}
            disabled={busy}
            aria-label={closeLabel ?? fallbackLabel}
          >
            <X size={18} />
          </button>
        </div>
        {headerAfter}
        {onSubmit ? <form onSubmit={onSubmit}>{content}</form> : content}
      </div>
    </div>
  );
}
