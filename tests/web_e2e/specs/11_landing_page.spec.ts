import * as fs from "fs";
import * as path from "path";
import { expect, test } from "@playwright/test";

const ARTIFACT_DIR = path.resolve(__dirname, "../test-results");
fs.mkdirSync(ARTIFACT_DIR, { recursive: true });

test.describe("ferrisLM Landing Page Verification", () => {
  test("renders desktop & mobile landing page, model specs, binary targets, and interactive Ferris mascot with zero errors", async ({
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
    await expect(page.locator(".hero-heading")).toContainText("Run AI models locally");
    await expect(
      page.locator(".pill-v", { hasText: "0.8B–145B MoE · Qwen · Gemma 4" }),
    ).toBeVisible();
    await expect(page.locator(".pill-v", { hasText: "Desktop · Mobile · Web" })).toBeVisible();
    await expect(page.locator(".pill-v", { hasText: "Vulkan · Metal · WebGPU" })).toBeVisible();

    // Verify precompiled binary chips
    for (const label of [
      "Windows x64 (.exe)",
      "macOS Apple Silicon",
      "Linux x64",
      "Android (.apk)",
      "iOS",
      "Web (Browser)",
    ]) {
      await expect(page.locator(".binary-chip", { hasText: label })).toBeVisible();
    }

    // Verify dynamic web launch links resolved to ../index.html when hosted under /landing/
    for (const id of ["#launchWebBtn", "#launchWasmChip", "#footerWebBtn"]) {
      await expect(page.locator(id)).toHaveAttribute("href", "../index.html");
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
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, "landing_02_desktop_routed.png"),
      fullPage: false,
    });

    // Test Mobile responsive layout
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(200);
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, "landing_03_mobile.png"),
      fullPage: true,
    });

    expect(pageErrors).toEqual([]);
    expect(failedRequests).toEqual([]);
  });
});
