// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// Canvas qualification uses the installed Chrome, never jsdom's drawing stubs.
import { expect, it } from "vitest";

import { buildBrowserFixture, launchTestBrowserOrSkip, withFixturePage } from "./test/browserFixture";

const dashboardFixture = () =>
  buildBrowserFixture({
    name: "tracking-fixture",
    entryId: "tracking:entry",
    aliases: {
      "tracking:app": new URL("./App.tsx", import.meta.url).pathname,
      "tracking:client": new URL("./api/client.ts", import.meta.url).pathname,
      "tracking:workflows": new URL("./styles/workflows.css", import.meta.url).pathname,
      "tracking:styles": new URL("./styles.css", import.meta.url).pathname,
    },
    source: `
        import { createRoot } from "react-dom/client";
        import App from "tracking:app";
        import { EyvanApiClient } from "tracking:client";
        import "tracking:styles";
        import "tracking:workflows";
        createRoot(document.getElementById("root")).render(<App client={new EyvanApiClient("/api/v1", true)} />);
      `,
  });

it("renders real tracking canvases, switches axes/themes, and retains sidebar navigation", async (context) => {
  const browser = await launchTestBrowserOrSkip(context);
  if (!browser) return;
  try {
    const html = await dashboardFixture();
    await withFixturePage(
      browser,
      {
        html,
        url: "http://tracking.test/#/runs/pong-seed-3",
        viewport: { width: 1440, height: 1000 },
      },
      async (page) => {
        await page.getByRole("img", { name: "loss/policy chart" }).waitFor();
        expect(await page.locator(".uplot canvas").count()).toBe(4);
        const nav = await page.getByRole("complementary", { name: "Primary navigation" }).boundingBox();
        expect(nav?.height).toBe(1000);
        expect(nav?.width).toBe(238);
        const topbar = await page.locator("header.topbar").boundingBox();
        const meta = await page.locator(".tracking-meta").boundingBox();
        const heading = await page.locator(".run-heading").boundingBox();
        expect(topbar?.x).toBe(nav?.width);
        expect(topbar?.y).toBe(0);
        expect(topbar?.height).toBe(60);
        expect(meta && topbar ? meta.y >= topbar.y + topbar.height : false).toBe(true);
        expect(heading && meta ? heading.y >= meta.y + meta.height : false).toBe(true);
        const overflowX = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
        expect(overflowX).toBeLessThanOrEqual(0);
        const style = await page.locator("body").evaluate((element) => ({
          bg: getComputedStyle(element).backgroundColor,
          grid: getComputedStyle(element).backgroundImage,
          font: getComputedStyle(element).fontFamily,
        }));
        // Oxide page background (--bg: #181c22).
        expect(style.bg).toBe("rgb(24, 28, 34)");
        expect(style.grid).toBe("none");
        expect(style.font).toContain("sans-serif");
        await page.getByRole("combobox", { name: "X axis" }).selectOption("env_steps");
        await page.getByRole("img", { name: "loss/policy chart" }).waitFor();
        await page.getByRole("slider", { name: "EMA smoothing" }).fill("0.7");
        await page.getByRole("button", { name: "Toggle theme" }).click();
        await expect.poll(() => page.locator("html").getAttribute("data-theme")).toBe("light");
        await page.getByRole("tab", { name: "Rollouts", exact: true }).click();
        const tracks = page.getByRole("img", { name: /Per-step tracks/ });
        await tracks.waitFor();
        expect(
          await tracks.evaluate((element) => {
            const canvas = element as HTMLCanvasElement;
            return (
              canvas.width > 200 &&
              canvas
                .getContext("2d")!
                .getImageData(0, 0, canvas.width, canvas.height)
                .data.some((value) => value > 0)
            );
          }),
        ).toBe(true);
        await page.getByRole("slider", { name: "Rollout step" }).fill("30");
        await tracks.focus();
        await page.keyboard.press("ArrowRight");
        expect(await page.getByTestId("rollout-position").textContent()).toContain("Step 31");
        await page.evaluate(() => {
          location.hash = "#/runs/grpo-math/completions";
        });
        await page.getByText(/Finite rewards have near-zero variance/).waitFor();
        await expect.poll(() => page.locator(".uplot canvas").count()).toBe(3);
        await page.getByRole("button", { name: "Expand response 1", exact: true }).click();
        expect(await page.locator(".completion-detail-row .completion-response").first().textContent()).toContain(
          "<b>x</b>",
        );
        expect(await page.locator(".completion-response b").count()).toBe(0);
        await page.getByRole("tab", { name: "Media", exact: true }).click();
        await page.getByRole("button", { name: /Open media Demo frame/ }).click();
        const image = page.getByRole("img", { name: /Demo frame/ });
        await image.waitFor();
        await image.evaluate((element) => (element as HTMLImageElement).decode());
        expect(await image.getAttribute("src")).toMatch(/^blob:/);
        await page.getByRole("button", { name: "Close viewer" }).click();
        await page.getByRole("button", { name: /Open blob/ }).click();
        await page.getByRole("dialog", { name: "Media viewer" }).waitFor();
        await page.getByRole("button", { name: "Close viewer" }).click();
        await page.getByRole("button", { name: "Runs", exact: true }).click();
        await page.getByRole("button", { name: "offline-eval", exact: true }).waitFor();
        expect(await page.locator(".uplot").count()).toBe(0);
        await page.setViewportSize({ width: 1024, height: 900 });
        const toolbar = page.locator(".table-toolbar").first();
        expect(await toolbar.evaluate((bar) => bar.scrollHeight <= bar.clientHeight)).toBe(true);
        // An opaque background on the scroll container painted bands through the outer cells.
        expect(
          await page.locator(".table-scroll:has(.runs-table)").evaluate((el) => getComputedStyle(el).backgroundImage),
        ).toBe("none");
        await page.getByRole("button", { name: /^Workloads/ }).click();
        await page.locator(".workloads-table tbody tr").first().waitFor();
        await page.setViewportSize({ width: 390, height: 844 });
        const list = page.locator(".workload-results .table-scroll");
        expect(await list.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
        await page.getByLabel("Sort workloads by").selectOption("name");
        expect(await page.getByLabel("Sort workloads by").inputValue()).toBe("name");
        await page.setViewportSize({ width: 1440, height: 900 });
        expect(await page.getByRole("columnheader", { name: "Workload", exact: true }).getAttribute("aria-sort")).toBe(
          "ascending",
        );
      },
    );
  } finally {
    await browser.close();
  }
}, 30000);

it("keeps mobile dialogs above navigation and closes the stage menu before the editor", async (context) => {
  const browser = await launchTestBrowserOrSkip(context);
  if (!browser) return;
  try {
    await withFixturePage(
      browser,
      {
        html: await dashboardFixture(),
        url: "http://tracking.test/#/audit",
        viewport: { width: 390, height: 844 },
      },
      async (page) => {
        await page
          .getByRole("group", { name: "Filter by actor" })
          .getByRole("button", { name: "All", exact: true })
          .click();
        await page
          .getByRole("button", { name: /^Expand / })
          .first()
          .click();
        const expanded = page.locator(".event-detail-row");
        await expanded.waitFor();
        expect(
          await expanded.evaluate((row) => {
            const next = row.nextElementSibling;
            const detail = row.querySelector(".event-detail");
            return next && detail && detail.getBoundingClientRect().bottom <= next.getBoundingClientRect().top;
          }),
        ).toBe(true);
        await page.evaluate(() => {
          location.hash = "#/experiments";
        });
        await page.getByRole("button", { name: "New experiment", exact: true }).click();
        const dialog = page.getByRole("dialog");
        const close = dialog.locator(".modal-header .icon-button").first();
        expect(
          await close.evaluate((button) => {
            const { x, y, width, height } = button.getBoundingClientRect();
            return button.contains(document.elementFromPoint(x + width / 2, y + height / 2));
          }),
        ).toBe(true);
        await page.keyboard.press("Escape");
        await dialog.waitFor({ state: "hidden" });
        await page.evaluate(() => {
          location.hash = "#/workflows";
        });
        await page.getByRole("button", { name: "New workflow", exact: true }).first().click();
        await dialog.getByRole("combobox", { name: "Workflow preset" }).waitFor();
        const add = dialog.getByRole("button", { name: "Add Stage", exact: true });
        await add.click();
        const menu = dialog.getByRole("menu");
        await menu.waitFor();
        await page.keyboard.press("ArrowUp");
        expect(
          await menu
            .getByRole("menuitem")
            .last()
            .evaluate((item) => document.activeElement === item),
        ).toBe(true);
        await page.keyboard.press("Escape");
        await menu.waitFor({ state: "hidden" });
        expect(await add.evaluate((button) => document.activeElement === button)).toBe(true);
        await dialog.getByRole("button", { name: "Preview Generated Files" }).click();
        const preview = page.getByTestId("wf-generated-preview");
        await preview.waitFor();
        await expect
          .poll(() =>
            preview.evaluate((element) => {
              const rect = element.getBoundingClientRect();
              return rect.top >= 0 && rect.top < innerHeight && rect.right <= innerWidth;
            }),
          )
          .toBe(true);
      },
    );
  } finally {
    await browser.close();
  }
}, 30000);
