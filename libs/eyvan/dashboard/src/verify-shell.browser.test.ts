// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { expect, it } from "vitest";

import { buildBrowserFixture, launchTestBrowserOrSkip, withFixturePage } from "./test/browserFixture";

it("38/44: mobile drawer focuses visible close, tabs into scope, and scope has a visible focus outline", async (context) => {
  const browser = await launchTestBrowserOrSkip(context);
  if (!browser) return;
  try {
    const html = await buildBrowserFixture({
      name: "verify-shell",
      entryId: "verify:entry",
      aliases: {
        "verify:shell": new URL("./components/Shell.tsx", import.meta.url).pathname,
        "verify:styles": new URL("./styles.css", import.meta.url).pathname,
      },
      source: `
        import {createRoot} from "react-dom/client";
        import {useState} from "react";
        import {Shell} from "verify:shell";
        import "verify:styles";
        function Fixture() {
          const [open, setOpen] = useState(false);
          const scopes = ["a", "b"].map(projectId => ({orgId:"org",projectId,enabled:true}));
          return <Shell route={{section:"runs"}} mobileNavigationOpen={open} onMobileNavigationChange={setOpen}
            onNavigate={()=>{}} onSubmit={()=>{}} sectionAvailability={{}} scopes={scopes} selectedScope={scopes[0]}
            onScopeChange={()=>{}}><button>Background content</button></Shell>;
        }
        createRoot(document.getElementById("root")).render(<Fixture/>);
      `,
    });
    await withFixturePage(
      browser,
      { html, url: "http://verify.test/", viewport: { width: 800, height: 1000 }, defaultTimeoutMs: 5000 },
      async (page, errors) => {
        const opener = page.getByRole("button", { name: "Open navigation", exact: true });
        await opener.waitFor({ state: "visible" }).catch((error) => {
          throw new Error(`${String(error)}; browser errors: ${errors.join("; ")}`);
        });
        await opener.focus();
        await page.keyboard.press("Enter");
        const close = page.locator(".sidebar-close");
        await close.waitFor({ state: "visible" });
        expect.soft(await close.evaluate((element) => document.activeElement === element)).toBe(true);
        // Explicit focus also lets the indicator assertion reproduce independently of finding 38.
        await close.focus();
        await page.keyboard.press("Tab");
        const scope = page.getByRole("combobox", { name: "Project scope" });
        expect(await scope.evaluate((element) => document.activeElement === element)).toBe(true);
        const outline = await scope.evaluate((element) => ({
          width: getComputedStyle(element).outlineWidth,
          style: getComputedStyle(element).outlineStyle,
        }));
        expect.soft(outline.width).not.toBe("0px");
        expect.soft(outline.style).not.toBe("none");
        await page.keyboard.press("Escape");
      },
    );
  } finally {
    await browser.close();
  }
}, 30000);
