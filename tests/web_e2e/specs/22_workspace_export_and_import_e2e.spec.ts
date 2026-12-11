import * as fs from "node:fs";
import * as path from "node:path";
import { expect, Page, test } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

const APP_URL = "/?demo=true&ttft_ms=50&hf_base_url=origin";
const BROWSER_WORKSPACE_KEY = "flm_browser_workspace_v1";
const WORKER_WORKSPACE_KEY = "flm_webgpu_workspace_files_v1";

interface BrowserErrorMonitor {
  readonly pageErrors: string[];
  readonly consoleErrors: string[];
}

function attachBrowserErrorMonitor(page: Page): BrowserErrorMonitor {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];
  page.on("pageerror", (err) => {
    pageErrors.push(err.message);
  });
  page.on("console", (msg) => {
    if (msg.type() === "error" && !/favicon\.ico/i.test(msg.text())) {
      consoleErrors.push(msg.text());
    }
  });
  return { pageErrors, consoleErrors };
}

async function openExportImportFromWorkspaceMenu(page: Page): Promise<void> {
  const addMenuBtn = page.getByRole("button", { name: /Add to workspace/i }).first();
  await expect(addMenuBtn).toBeVisible({ timeout: 15_000 });
  await addMenuBtn.click();
  await page.waitForTimeout(250);

  const exportImportItem = page
    .getByRole("menuitem", { name: /Export \/ Import Workspace/i })
    .first();
  await expect(exportImportItem).toBeVisible({ timeout: 10_000 });
  await exportImportItem.click();
  await expect(page.getByRole("tab", { name: /Export State/i }).first()).toBeVisible({
    timeout: 10_000,
  });
}

test.describe("Live Browser Workspace Export & Import E2E", () => {
  test("creates workspace file/folder, exports real .flmstate download with secret scrubbing, clears workspace, imports via file upload, verifies live UI + reload persistence + post-import edit safety", async ({
    page,
  }, testInfo) => {
    test.setTimeout(120_000);
    const monitor = attachBrowserErrorMonitor(page);
    await page.setViewportSize({ width: 1280, height: 800 });

    const app = new FlutterAppPage(page);
    await app.gotoApp(APP_URL);

    // 1. Seed a nested script, empty nested dir, and secret .env in real localStorage + reload so WorkspaceBrowser hydrates cleanly.
    await page.evaluate(
      ({ browserKey, workerKey }) => {
        window.localStorage.setItem(
          browserKey,
          JSON.stringify({
            files: {
              "alpha_notes.md": "# Alpha Research Notes\nVerified roundtrip payload.\n",
              "tools/check_metrics.py": "print('metrics ok')\n",
              ".env": "API_KEY=super_secret_should_be_scrubbed\n",
            },
            dirs: ["drafts", "archive/2026/empty"],
          }),
        );
        window.localStorage.setItem(
          workerKey,
          JSON.stringify({
            "alpha_notes.md": "# STALE WORKER COPY MUST NOT WIN\n",
          }),
        );
      },
      { browserKey: BROWSER_WORKSPACE_KEY, workerKey: WORKER_WORKSPACE_KEY },
    );
    await app.gotoApp(APP_URL);

    await expect(page.getByRole("button", { name: /alpha_notes\.md/i }).first()).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByRole("button", { name: /\bdrafts\b/i }).first()).toBeVisible({
      timeout: 10_000,
    });

    // 2. Open Export / Import modal directly from WorkspaceBrowser '+' menu.
    await openExportImportFromWorkspaceMenu(page);

    // 3. Click Export State (.flmstate) and capture the actual downloaded browser file on disk!
    const exportBtn = page.getByRole("button", { name: /Export State \(\.flmstate\)/i }).first();
    await expect(exportBtn).toBeVisible({ timeout: 10_000 });
    const [download] = await Promise.all([
      page.waitForEvent("download", { timeout: 20_000 }),
      exportBtn.click(),
    ]);
    expect(download.suggestedFilename()).toBe("ferrislm-backup.flmstate");

    const downloadedPath = testInfo.outputPath("exported-workspace.flmstate");
    await download.saveAs(downloadedPath);
    const rawArchive = fs.readFileSync(downloadedPath, "utf8");
    const parsedArchive = JSON.parse(rawArchive) as {
      format: string;
      workspace_files: { files: Record<string, string>; dirs: string[] };
    };
    expect(parsedArchive.format).toBe("flmstate-web-v1");
    expect(parsedArchive.workspace_files.files["alpha_notes.md"]).toContain(
      "Verified roundtrip payload.",
    );
    expect(parsedArchive.workspace_files.files["tools/check_metrics.py"]).toContain(
      "metrics ok",
    );
    expect(parsedArchive.workspace_files.files[".env"]).toBeUndefined();
    expect(rawArchive).not.toContain("super_secret_should_be_scrubbed");
    expect(rawArchive).not.toContain("STALE WORKER COPY MUST NOT WIN");
    expect(parsedArchive.workspace_files.dirs).toEqual(
      expect.arrayContaining(["drafts", "archive/2026/empty"]),
    );

    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      fs.mkdirSync(screenshotDir, { recursive: true });
      await page.screenshot({
        path: path.join(screenshotDir, "01_workspace_export_success.png"),
      });
    }

    // 4. Wipe browser workspace to a completely different state and reload to prove old workspace is gone.
    await page.evaluate(
      ({ browserKey, workerKey }) => {
        window.localStorage.setItem(
          browserKey,
          JSON.stringify({
            files: { "temporary_before_import.md": "stale content\n" },
            dirs: ["stale_folder"],
          }),
        );
        window.localStorage.setItem(
          workerKey,
          JSON.stringify({ "temporary_before_import.md": "stale content\n" }),
        );
      },
      { browserKey: BROWSER_WORKSPACE_KEY, workerKey: WORKER_WORKSPACE_KEY },
    );
    await app.gotoApp(APP_URL);

    await expect(
      page.getByRole("button", { name: /temporary_before_import\.md/i }).first(),
    ).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole("button", { name: /alpha_notes\.md/i })).toHaveCount(0);

    // 5. Open Export / Import modal via Workspaces selector modal, upload the downloaded .flmstate file via real filechooser, and import with Replace All!
    const rootSelector = page.getByRole("button", { name: /Project Files/i }).first();
    await expect(rootSelector).toBeVisible({ timeout: 10_000 });
    await rootSelector.click();
    await page.waitForTimeout(250);
    const selectorExportImportBtn = page
      .getByRole("button", { name: /Export \/ Import \(\.flmstate\)/i })
      .first();
    await expect(selectorExportImportBtn).toBeVisible({ timeout: 10_000 });
    await selectorExportImportBtn.click();

    const importTab = page.getByRole("tab", { name: /Import/i }).first();
    await expect(importTab).toBeVisible({ timeout: 10_000 });
    await importTab.click();
    await page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);

    const replaceRadio = page
      .getByRole("radio", { name: /Replace All Existing State/i })
      .first();
    await expect(replaceRadio).toBeVisible({ timeout: 10_000 });
    await replaceRadio.click();

    const pickArchiveBtn = page
      .getByRole("button", { name: /Select \.flmstate Archive/i })
      .first();
    await expect(pickArchiveBtn).toBeVisible({ timeout: 10_000 });
    const [fileChooser] = await Promise.all([
      page.waitForEvent("filechooser", { timeout: 15_000 }),
      pickArchiveBtn.click(),
    ]);
    await fileChooser.setFiles(downloadedPath);

    const importBtn = page.getByRole("button", { name: /Import State \(\.flmstate\)/i }).first();
    await expect(importBtn).toBeEnabled({ timeout: 10_000 });
    await importBtn.click();

    await expect(page.getByText(/Import Succeeded/i).first()).toBeVisible({ timeout: 10_000 });
    await expect(page.getByText(/Workspace files restored: 2/i).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByText(/Scheduled scripts restored: 1/i).first()).toBeVisible({
      timeout: 10_000,
    });

    if (screenshotDir) {
      await page.screenshot({
        path: path.join(screenshotDir, "02_workspace_import_summary.png"),
      });
    }

    // Close modal -> verify restored files appear IMMEDIATELY in live WorkspaceBrowser without reload!
    await page.keyboard.press("Escape");
    await page.waitForTimeout(350);

    await expect(page.getByRole("button", { name: /alpha_notes\.md/i }).first()).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByRole("button", { name: /\bdrafts\b/i }).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByRole("button", { name: /\barchive\b/i }).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByRole("button", { name: /temporary_before_import\.md/i })).toHaveCount(0);

    // 6. Verify creating a new file right after import does NOT overwrite localStorage with stale pre-import state!
    const addMenuBtn = page.getByRole("button", { name: /Add to workspace/i }).first();
    await addMenuBtn.click();
    await page.waitForTimeout(250);
    await page.getByRole("menuitem", { name: /New File|Add File/i }).first().click();
    await page.waitForTimeout(250);
    const fileNameInput = page.getByRole("textbox").last();
    await fileNameInput.fill("post_import_new.md");
    await page.keyboard.press("Enter");
    await page.waitForTimeout(400);

    // 7. Full browser reload -> verify BOTH imported files AND post-import file persist!
    await app.gotoApp(APP_URL);

    await expect(page.getByRole("button", { name: /alpha_notes\.md/i }).first()).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByRole("button", { name: /post_import_new\.md/i }).first()).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByRole("button", { name: /temporary_before_import\.md/i })).toHaveCount(0);

    if (screenshotDir) {
      await page.screenshot({
        path: path.join(screenshotDir, "03_workspace_after_reload.png"),
      });
    }

    expect(monitor.pageErrors).toEqual([]);
    expect(monitor.consoleErrors).toEqual([]);
  });
});
