// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { expect, it } from "vitest";

import { buildBrowserFixture, launchTestBrowserOrSkip, withFixturePage } from "../test/browserFixture";

it("keeps capacity and the queue visible through a burst of per-rank activity", async (context) => {
  const browser = await launchTestBrowserOrSkip(context);
  if (!browser) return;
  try {
    const html = await buildBrowserFixture({
      name: "overview-fixture",
      entryId: "overview:entry",
      aliases: {
        "overview:page": new URL("./OverviewPage.tsx", import.meta.url).pathname,
        "overview:data": new URL("../api/mockData.ts", import.meta.url).pathname,
        "overview:styles": new URL("../styles.css", import.meta.url).pathname,
      },
      source: `
        import {createRoot} from "react-dom/client";
        import "overview:styles";
        import {OverviewPage} from "overview:page";
        import {mockDashboardData} from "overview:data";
        const events=Array.from({length:8},(_,rank)=>({
          ...mockDashboardData.auditEvents[0],id:"log-"+rank,action:"artifact.upload_reserved",
          detail:"new -> pending_upload",target:"eyvan://logs/wl_123456789012345678901234567890-a"+(rank<7?2:1)+"-r"+rank
        }));
        const queued={...mockDashboardData.workloads[0],id:"queued-job",status:"queued",priority:"interactive",progress:undefined,cell:undefined};
        const overview={...mockDashboardData.overview,running:0,queued:1,alerts:[],priorityQueue:[
          {priority:"interactive",count:1,oldestMinutes:1483}
        ],queueTrend:[{label:"08:00",submitted:0,admitted:0}]};
        createRoot(document.getElementById("root")).render(
          <main className="page-content"><OverviewPage fleetAvailable overview={overview} workloads={[queued]}
          auditEvents={events} onShowWorkloads={()=>{}} onOpenWorkload={id=>document.title=id} /></main>
        );
      `,
    });
    await withFixturePage(
      browser,
      { html, url: "http://overview.test/", viewport: { width: 1200, height: 800 } },
      async (page) => {
        const capacity = page.getByRole("heading", { name: "Fleet capacity" });
        const queue = page.getByRole("heading", { name: "Queue by priority" });
        const summary = page.locator("summary").filter({ hasText: "7 uploads" });
        await summary.waitFor();
        const capacityBox = await capacity.boundingBox(),
          queueBox = await queue.boundingBox();
        expect(capacityBox && queueBox && Math.abs(capacityBox.y - queueBox.y) < 10).toBe(true);
        const active = page.getByRole("region", { name: "Active workloads" });
        expect((await active.boundingBox())!.y).toBeLessThan(600);
        const job = active.getByRole("button").filter({ hasText: "Queued" });
        await job.click();
        expect(await page.title()).toBe("queued-job");
        expect(await page.getByText(/-a2-r6$/).isVisible()).toBe(false);
        await summary.click();
        expect(await page.getByText(/-a2-r[0-6]$/).count()).toBe(7);
        expect(await page.getByText(/-a1-r7$/).isVisible()).toBe(true);
        expect(await capacity.boundingBox()).toEqual(capacityBox);
        await page.setViewportSize({ width: 320, height: 780 });
        expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
        expect((await capacity.boundingBox())!.y).toBeLessThan((await queue.boundingBox())!.y);
        expect(await page.getByText(/-a2-r6$/).isVisible()).toBe(true);
      },
    );
  } finally {
    await browser.close();
  }
}, 30000);
