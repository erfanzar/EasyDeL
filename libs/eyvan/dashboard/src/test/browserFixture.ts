// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { chromium, type Browser, type Page } from "playwright";
import { build, transformWithEsbuild } from "vite";
import { expect, type TestContext } from "vitest";

// Keep Node-only process inspection dynamic without adding Node typings to the
// dashboard's browser-only TypeScript configuration.
const processModule = "node:process";
const { platform }: { platform: string } = await import(/* @vite-ignore */ processModule);

export interface BrowserFixtureOptions {
  /** Unique Vite plugin and virtual module prefix. */
  name: string;
  /** Virtual entry identifier bundled as Rollup input. */
  entryId: string;
  /** TSX source of the test harness. */
  source: string;
  /** Fixture module aliases resolved in addition to `react` and `react-dom`. */
  aliases: Record<string, string>;
}

export interface FixturePageOptions {
  html: string;
  url: string;
  viewport: { width: number; height: number };
  /** Restrict navigation fulfillment to URLs matching this prefix when set. */
  originPrefix?: string;
  defaultTimeoutMs?: number;
  initScript?: () => void;
}

/** Launch headless Chromium, using system Chrome on macOS when Playwright's binary is absent. */
export async function launchTestBrowser(args?: string[]): Promise<Browser> {
  return chromium.launch({
    headless: true,
    ...(platform === "darwin" ? { channel: "chrome" } : {}),
    ...(args?.length ? { args } : {}),
  });
}

/** Launch a headless browser or skip the current Vitest test when none is installed. */
export async function launchTestBrowserOrSkip(context: TestContext, args?: string[]): Promise<Browser | undefined> {
  try {
    return await launchTestBrowser(args);
  } catch (error) {
    context.skip(`Real browser unavailable: ${String(error)}`);
    return undefined;
  }
}

/**
 * Compile a self-contained in-memory TSX + CSS HTML document via Vite so
 * Playwright tests run against real components and the full stylesheet without
 * starting a dev server or touching the network.
 */
export async function buildBrowserFixture({ name, entryId, source, aliases }: BrowserFixtureOptions): Promise<string> {
  const virtualId = `\0${name}-entry`;
  const bundle = await build({
    configFile: false,
    envFile: false,
    logLevel: "silent",
    root: new URL("../..", import.meta.url).pathname,
    resolve: {
      alias: {
        react: new URL("../../node_modules/react", import.meta.url).pathname,
        "react-dom": new URL("../../node_modules/react-dom", import.meta.url).pathname,
        ...aliases,
      },
    },
    plugins: [
      {
        name,
        resolveId(id) {
          if (id === entryId) return virtualId;
        },
        load(id) {
          if (id === virtualId) {
            return transformWithEsbuild(source, `${name}.tsx`, { loader: "tsx", jsx: "automatic" });
          }
        },
      },
    ],
    build: {
      write: false,
      minify: false,
      rollupOptions: { input: entryId, output: { inlineDynamicImports: true } },
    },
  });
  if (Array.isArray(bundle) || !("output" in bundle)) {
    throw new Error(`Expected an in-memory fixture bundle for ${name}`);
  }
  const script = bundle.output.find((file) => file.type === "chunk");
  const css = bundle.output.find((file) => file.type === "asset" && file.fileName.endsWith(".css"));
  if (!script || script.type !== "chunk" || !css || css.type !== "asset") {
    throw new Error(`Fixture ${name} must include real components and the full stylesheet`);
  }
  return `<!doctype html><html><head><style>${String(css.source)}</style></head><body><div id="root"></div><script type="module">${script.code}</script></body></html>`;
}

/**
 * Open an isolated Playwright context serving an in-memory HTML fixture,
 * intercepting all non-navigation requests, and asserting zero uncaught page errors.
 */
export async function withFixturePage(
  browser: Browser,
  options: FixturePageOptions,
  check: (page: Page, errors: string[]) => Promise<void>,
): Promise<void> {
  const session = await browser.newContext({ viewport: options.viewport });
  const page = await session.newPage();
  if (options.defaultTimeoutMs !== undefined) page.setDefaultTimeout(options.defaultTimeoutMs);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.route("**/*", (route) => {
    const allowed =
      route.request().isNavigationRequest() &&
      (!options.originPrefix || route.request().url().startsWith(options.originPrefix));
    return allowed ? route.fulfill({ contentType: "text/html", body: options.html }) : route.abort();
  });
  if (options.initScript) {
    await page.addInitScript(options.initScript);
  }
  try {
    await page.goto(options.url);
    await check(page, errors);
    expect(errors).toEqual([]);
  } finally {
    await session.close();
  }
}
