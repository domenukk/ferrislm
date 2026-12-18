import * as fs from "fs";
import * as path from "path";
import { expect, test } from "@playwright/test";

const ARTIFACT_DIR = path.resolve(__dirname, "../test-results");
fs.mkdirSync(ARTIFACT_DIR, { recursive: true });

test.describe("ferrisLM Landing Page Verification", () => {
  test("renders clean desktop & mobile landing page, showcase tabs, and interactive Ferris mascot with zero errors", async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    const failedRequests: string[] = [];

    page.on("pageerror", (err) => {
      pageErrors.push(err.message);
    });
    page.on("response", (res) => {
      if (res.status() >= 400 && !res.url().includes("favicon")) {
        failedRequests.push(`${res.status()} ${res.url()}`);
      }
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/landing/index.html", { waitUntil: "networkidle" });

    await expect(page.locator(".brand-wordmark").first()).toHaveText("ferrisLM");
    await expect(page.locator(".hero-heading")).toHaveText("Run AI models locally.");
    await expect(page.locator(".hero-platforms")).toContainText(
      "macOS · Linux · Windows · Android · iOS · Web",
    );
    await expect(page.locator(".cli-cmd")).toHaveText("cargo install flm-cli && flm chat");
    await expect(page.locator(".feature")).toHaveCount(3);

    // Verify dynamic web launch links resolved to ../index.html when hosted under /landing/
    for (const id of ["#launchWebBtn", "#footerWebBtn"]) {
      await expect(page.locator(id)).toHaveAttribute("href", "../index.html");
    }

    // Verify showcase screenshot tabs switch cleanly and load each image
    const showcaseImage = page.locator("#showcaseImage");
    for (const [tabId, expectedSrc] of [
      ["#tab-models", "assets/screenshots/model_setup.png"],
      ["#tab-tools", "assets/screenshots/settings.png"],
      ["#tab-security", "assets/screenshots/permissions.png"],
      ["#tab-chat", "assets/screenshots/chat_workbench.png"],
    ] as const) {
      await page.locator(tabId).click();
      await expect(page.locator(tabId)).toHaveAttribute("aria-selected", "true");
      await expect(showcaseImage).toHaveAttribute("src", expectedSrc);
      await expect
        .poll(() =>
          showcaseImage.evaluate(
            (img) => img instanceof HTMLImageElement && img.complete && img.naturalWidth > 0,
          ),
        )
        .toBe(true);
    }

    // Capture Desktop screenshot
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, "landing_01_desktop.png"),
      fullPage: true,
    });

    // Test interactive Ferris mascot click greeting toasts
    await page.locator("#ferrisStage").click();
    await expect(page.locator("#specimenToast")).toContainText("Ready to chat");
    await page.locator("#ferrisStage").click();
    await expect(page.locator("#specimenToast")).toContainText("Local & private");

    // Test Mobile responsive layout with zero horizontal overflow
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(200);
    const hasOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
    );
    expect(hasOverflow).toBe(false);
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, "landing_03_mobile.png"),
      fullPage: true,
    });

    expect(pageErrors).toEqual([]);
    expect(failedRequests).toEqual([]);
  });
});
