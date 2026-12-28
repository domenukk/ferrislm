import * as fs from "node:fs";
import * as path from "node:path";
import { expect, Page, test } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

const LIVE_WEBGPU_URL = "/?hf_base_url=origin";
const DEMO_URL = "/?demo=true&ttft_ms=50&hf_base_url=origin";
const BROWSER_WORKSPACE_KEY = "flm_browser_workspace_v1";
const WORKER_WORKSPACE_KEY = "flm_webgpu_workspace_files_v1";

const THEME_CSS = [
  "body { font-family: system-ui, sans-serif; background: rgb(18, 24, 38); color: rgb(248, 250, 252); padding: 20px; }",
  ".hero { color: rgb(234, 88, 12); font-size: 24px; font-weight: 700; }",
  "#inc-btn { background: rgb(234, 88, 12); color: white; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; }",
].join("\n");

const COUNTER_JS = [
  "window.addEventListener('DOMContentLoaded', () => {",
  "  let count = 0;",
  "  const btn = document.getElementById('inc-btn');",
  "  const out = document.getElementById('count');",
  "  if (btn && out) {",
  "    btn.addEventListener('click', () => {",
  "      count += 1;",
  "      out.textContent = String(count);",
  "    });",
  "  }",
  "});",
].join("\n");

const ABOUT_HTML = [
  "<!doctype html>",
  "<html><head><meta charset='utf-8'><title>About Page</title></head>",
  "<body><h1>About This Workspace Site</h1><p>Sibling HTML page resolved cleanly.</p></body></html>",
].join("\n");

const INDEX_HTML = [
  "<!doctype html>",
  "<html>",
  "<head>",
  "  <meta charset='utf-8'>",
  "  <title>Live ferrisLM Webpage</title>",
  "  <link href='styles/theme.css' rel='stylesheet'>",
  "  <script src='scripts/counter.js'></script>",
  "</head>",
  "<body>",
  "  <h1 class='hero'>Live ferrisLM Webpage</h1>",
  "  <p>Clicks: <span id='count'>0</span></p>",
  "  <button id='inc-btn' type='button'>Increment Counter</button>",
  "  <p><a id='about-link' href='about.html'>Open About Page</a></p>",
  "</body>",
  "</html>",
].join("\n");

const SAMPLE_FETCHED_HTML = [
  "<!doctype html>",
  "<html><head><meta charset='utf-8'><title>Rust WASM Reader Test</title></head>",
  "<body><article><h1>Rust WASM Reader Test</h1>",
  "<p>Fetched via WebHttpTransport and converted to Markdown in-browser.</p>",
  "</article></body></html>",
].join("\n");

interface ErrorMonitor {
  readonly pageErrors: string[];
  readonly consoleErrors: string[];
}

function attachErrorMonitor(page: Page): ErrorMonitor {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];
  page.on("pageerror", (err) => pageErrors.push(err.message));
  page.on("console", (msg) => {
    if (msg.type() !== "error") return;
    const text = msg.text();
    if (/favicon\.(ico|png)|Failed to load resource: the server responded with a status of 404/i.test(text)) {
      return;
    }
    consoleErrors.push(text);
  });
  return { pageErrors, consoleErrors };
}

async function saveShot(page: Page, name: string): Promise<void> {
  const dir = process.env.SCREENSHOT_DIR;
  if (!dir) return;
  fs.mkdirSync(dir, { recursive: true });
  await page.screenshot({ path: path.join(dir, name) });
}

test.describe("Live Web Full Workflow: Model Downloads, Webpages, Reader Fetch, Python & Workspace Sync", () => {
  test("downloads recommended model from Home UI, runs real WebGPU inference, downloads custom HF repo (test-org/tiny-flm) from Models screen into OPFS, and verifies persistence across reload", async ({
    page,
  }) => {
    test.setTimeout(150_000);
    const monitor = attachErrorMonitor(page);
    await page.setViewportSize({ width: 1280, height: 800 });

    const downloadedUrls: string[] = [];
    page.on("response", (res) => {
      if (res.url().includes("/resolve/main/") && res.status() >= 200 && res.status() < 300) {
        downloadedUrls.push(res.url());
      }
    });

    const app = new FlutterAppPage(page);
    await app.gotoApp(LIVE_WEBGPU_URL);

    // 1. Click real Home screen Download CTA to download the default model into OPFS.
    const homeDownloadBtn = page.getByRole("button", { name: /^Download qwen\s*3\.5[\s-]4b/i }).first();
    await expect(homeDownloadBtn).toBeVisible({ timeout: 20_000 });
    await homeDownloadBtn.click();

    // Status bar reflects active WebGPU engine with the downloaded model.
    const statusModelBtn = page
      .getByRole("button", { name: /Engine: WebGPU \(qwen3\.5-4b\)/i })
      .first();
    await expect(statusModelBtn).toBeVisible({ timeout: 60_000 });
    expect(downloadedUrls.some((u) => u.includes("model.safetensors"))).toBe(true);

    // 2. Submit a real prompt via keyboard Enter and verify an assistant reply renders.
    await app.typeComposer("Hello WebGPU!");
    await page.keyboard.press("Enter");

    const assistantAvatar = page.getByRole("button", { name: /Ferris Mascot Avatar/i }).first();
    await expect(assistantAvatar).toBeVisible({ timeout: 60_000 });
    await expect(page.getByRole("heading", { name: /Hello WebGPU!/i }).first()).toBeVisible({
      timeout: 15_000,
    });
    await saveShot(page, "01_home_model_downloaded_and_chat_reply.png");

    // 3. Open the Models screen via the status bar button and download custom repo `test-org/tiny-flm` into real OPFS.
    await statusModelBtn.click();
    await expect(page.getByRole("heading", { name: /^Models$/i }).first()).toBeVisible({
      timeout: 15_000,
    });

    // Persistent storage refusal must never block downloads or show a false permission error.
    await expect(
      page.getByRole("button", { name: /Use Best-Effort Browser Cache/i }),
    ).toHaveCount(0);

    // Switch to Browse Hugging Face and search `test-org/tiny-flm` to trigger direct-repo download.
    const browseHubTab = page.getByRole("button", { name: /Browse Hugging Face/i }).first();
    if (await browseHubTab.isVisible()) {
      await browseHubTab.click();
      await page.waitForTimeout(500);
    }
    const hubSearchInput = page
      .getByRole("textbox", { name: /Search Hugging Face|Search models/i })
      .first();
    if (await hubSearchInput.isVisible()) {
      await hubSearchInput.click();
      await page.waitForTimeout(200);
      await hubSearchInput.fill("test-org/tiny-flm");
      await page.waitForTimeout(600);
      const directDownloadBtn = page.getByRole("button", { name: /^Download$/i }).first();
      await expect(directDownloadBtn).toBeVisible({ timeout: 15_000 });
      await expect(directDownloadBtn).toBeEnabled({ timeout: 10_000 });
      await directDownloadBtn.click();
    } else {
      const repoInput = page.getByRole("textbox", { name: /HuggingFace Repository ID/i }).first();
      if (!(await repoInput.isVisible())) {
        const customToggle = page
          .getByRole("button", { name: /Custom Hugging Face repo/i })
          .first();
        await customToggle.scrollIntoViewIfNeeded();
        await customToggle.click();
        await page.waitForTimeout(400);
      }
      await expect(repoInput).toBeVisible({ timeout: 10_000 });
      await repoInput.scrollIntoViewIfNeeded();
      await repoInput.click();
      await repoInput.fill("test-org/tiny-flm");
      await page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
      const downloadToBrowserBtn = page
        .getByRole("button", { name: /Download to Browser|Download Model/i })
        .first();
      await downloadToBrowserBtn.scrollIntoViewIfNeeded();
      await expect(downloadToBrowserBtn).toBeEnabled({ timeout: 10_000 });
      await downloadToBrowserBtn.click();
    }

    // Wait for real OPFS file `test-org__tiny-flm__model.safetensors` (54,589 bytes) to finish writing.
    await expect
      .poll(
        async () =>
          await page.evaluate(async () => {
            const root = await navigator.storage.getDirectory();
            try {
              const fh = await root.getFileHandle("test-org__tiny-flm__model.safetensors", {
                create: false,
              });
              const f = await fh.getFile();
              return f.size;
            } catch {
              return -1;
            }
          }),
        { timeout: 60_000 },
      )
      .toBe(54589);

    await saveShot(page, "02_models_hub_custom_download_opfs.png");

    // 4. Reload browser and confirm OPFS weights persist cleanly across reloads!
    await app.gotoApp(LIVE_WEBGPU_URL);
    const opfsSizesAfterReload = await page.evaluate(async () => {
      const root = await navigator.storage.getDirectory();
      const names: string[] = [];
      for await (const [name] of (
        root as unknown as { entries: () => AsyncIterable<[string, FileSystemHandle]> }
      ).entries()) {
        names.push(name);
      }
      const fh = await root.getFileHandle("test-org__tiny-flm__model.safetensors", {
        create: false,
      });
      const f = await fh.getFile();
      return { tinySize: f.size, count: names.length };
    });
    expect(opfsSizesAfterReload.tinySize).toBe(54589);
    expect(opfsSizesAfterReload.count).toBeGreaterThanOrEqual(4);

    expect(monitor.pageErrors).toEqual([]);
    expect(monitor.consoleErrors).toEqual([]);
  });

  test("writes multi-file webpage with CSS/JS in subdirs, previews & interacts inside live sandboxed iframe (inline + Studio), fetches webpage via reader mode, executes Python script, and round-trips .flmstate", async ({
    page,
  }, testInfo) => {
    test.setTimeout(150_000);
    const monitor = attachErrorMonitor(page);
    await page.setViewportSize({ width: 1280, height: 800 });

    // Serve a real same-origin HTML article for the Workspace Browser 'Fetch webpage' action.
    await page.route("**/__e2e_sample_article.html", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "text/html; charset=utf-8",
        body: SAMPLE_FETCHED_HTML,
      });
    });

    const app = new FlutterAppPage(page);
    await app.gotoApp(DEMO_URL);

    // 1. Seed companion CSS, JS, sibling HTML, and Python verification script, then create index.html through the real UI!
    await page.evaluate(
      ({ browserKey, workerKey, css, js, about }) => {
        const files = {
          "styles/theme.css": css,
          "scripts/counter.js": js,
          "scripts/verify_pipeline.py":
            "print('[verify_pipeline] Tier router + Python sandbox check: OK')\n",
          "about.html": about,
        };
        window.localStorage.setItem(browserKey, JSON.stringify({ files, dirs: ["styles", "scripts"] }));
        window.localStorage.setItem(workerKey, JSON.stringify(files));
      },
      {
        browserKey: BROWSER_WORKSPACE_KEY,
        workerKey: WORKER_WORKSPACE_KEY,
        css: THEME_CSS,
        js: COUNTER_JS,
        about: ABOUT_HTML,
      },
    );
    await app.gotoApp(DEMO_URL);

    // Create index.html via the real '+' -> New File UI dialog.
    const addMenuBtn = page.getByRole("button", { name: /Add to workspace/i }).first();
    await expect(addMenuBtn).toBeVisible({ timeout: 15_000 });
    await addMenuBtn.click();
    await page.waitForTimeout(250);
    await page.getByRole("menuitem", { name: /New File|Add File/i }).first().click();
    await page.waitForTimeout(250);
    const newFileInput = page.getByRole("textbox").last();
    await newFileInput.fill("index.html");
    await page.keyboard.press("Enter");
    await page.waitForTimeout(450);

    // Type full HTML source (with reversed <link href=... rel='stylesheet'> and relative JS) into the live editor and save!
    const editorInput = page
      .locator("textarea, input[type='text']")
      .filter({ hasNot: page.locator("[aria-label*='Message']") })
      .last();
    await expect(editorInput).toBeVisible({ timeout: 10_000 });
    await editorInput.click();
    await editorInput.fill(INDEX_HTML);
    await page.waitForTimeout(300);

    const saveBtn = page.getByRole("button", { name: /^Save\b/i }).first();
    if (await saveBtn.isVisible({ timeout: 2_000 }).catch(() => false)) {
      await saveBtn.click();
      await page.waitForTimeout(350);
    }

    // Switch to Preview tab and verify live sandboxed <iframe> renders HTML + inlined subdir CSS + interactive JS!
    const previewTab = page.getByRole("button", { name: /^Preview$/i }).first();
    await expect(previewTab).toBeVisible({ timeout: 10_000 });
    await previewTab.click();
    await page.waitForTimeout(600);

    const iframe = page.locator("iframe").first();
    await expect(iframe).toBeVisible({ timeout: 15_000 });
    const sandboxAttr = await iframe.getAttribute("sandbox");
    expect(sandboxAttr).toContain("allow-scripts");
    expect(sandboxAttr).not.toContain("allow-same-origin");

    const frame = page.frameLocator("iframe").first();
    const heroHeading = frame.locator("h1.hero");
    await expect(heroHeading).toHaveText("Live ferrisLM Webpage", { timeout: 10_000 });
    const heroColor = await heroHeading.evaluate((el) => window.getComputedStyle(el).color);
    expect(heroColor).toBe("rgb(234, 88, 12)");

    const counterOut = frame.locator("#count");
    const incBtn = frame.locator("#inc-btn");
    await expect(counterOut).toHaveText("0");
    await incBtn.click();
    await incBtn.click();
    await expect(counterOut).toHaveText("2");

    await saveShot(page, "03_webpage_inline_iframe_preview.png");

    // 2. Open index.html in Studio (InteractiveWebAppView) via toolbar CTA and verify relative CSS/JS STILL work + Mobile viewport toggle!
    const liveStudioBtn = page.getByRole("button", { name: /Live Preview in Studio/i }).first();
    await expect(liveStudioBtn).toBeVisible({ timeout: 10_000 });
    await liveStudioBtn.click();
    await page.waitForTimeout(700);

    const studioFrame = page.frameLocator("iframe").last();
    await expect(studioFrame.locator("h1.hero")).toHaveText("Live ferrisLM Webpage", {
      timeout: 15_000,
    });
    const studioHeroColor = await studioFrame
      .locator("h1.hero")
      .evaluate((el) => window.getComputedStyle(el).color);
    expect(studioHeroColor).toBe("rgb(234, 88, 12)");
    await studioFrame.locator("#inc-btn").click();
    await expect(studioFrame.locator("#count")).toHaveText("1");

    const mobileViewportBtn = page
      .getByRole("button", { name: /Mobile viewport \(390px\)/i })
      .first();
    if (await mobileViewportBtn.isVisible({ timeout: 3_000 }).catch(() => false)) {
      await mobileViewportBtn.click();
      await page.waitForTimeout(300);
    }
    await saveShot(page, "04_webpage_studio_mobile_preview.png");

    // 3. Switch back to Files tab -> return to file list -> test 'Fetch webpage' (wget reader-mode extraction via WebHttpTransport + Rust WASM).
    const filesInspectorTab = page
      .getByRole("button", { name: /Workspace Files & Context Pins/i })
      .first();
    await filesInspectorTab.click();
    await page.waitForTimeout(350);

    await page.mouse.move(40, 40);
    await page.waitForTimeout(150);
    const backToFilesBtn = page.getByRole("button", { name: /^Files$/i }).last();
    if (await backToFilesBtn.isVisible()) {
      await backToFilesBtn.click();
      await page.waitForTimeout(300);
    }

    await page.getByRole("button", { name: /Add to workspace/i }).first().click();
    await page.waitForTimeout(250);
    await page.getByRole("menuitem", { name: /Import URL/i }).first().click();
    await page.waitForTimeout(250);

    const urlInput = page.getByRole("textbox").last();
    await urlInput.fill("http://127.0.0.1:8085/__e2e_sample_article.html");
    const fetchConfirmBtn = page.getByRole("button", { name: /^Fetch\b/i }).first();
    if (await fetchConfirmBtn.isVisible({ timeout: 2_000 }).catch(() => false)) {
      await fetchConfirmBtn.click();
    } else {
      await page.keyboard.press("Enter");
    }

    await expect
      .poll(
        async () =>
          await page.evaluate((key) => window.localStorage.getItem(key) ?? "", BROWSER_WORKSPACE_KEY),
        { timeout: 15_000 },
      )
      .toContain("Rust WASM Reader Test");
    await saveShot(page, "05_fetched_webpage_markdown.png");

    // Return from the fetched Markdown preview to the workspace file list.
    await page.mouse.move(40, 40);
    await page.waitForTimeout(150);
    const backAfterFetchBtn = page.getByRole("button", { name: /^Files$/i }).last();
    if (await backAfterFetchBtn.isVisible()) {
      await backAfterFetchBtn.click();
      await page.waitForTimeout(300);
    }

    // 4. Execute Python script via real Browser Monty Console / Workspace Terminal!
    const scriptsFolderBtn = page.getByRole("button", { name: /\bscripts\b/i }).first();
    await expect(scriptsFolderBtn).toBeVisible({ timeout: 10_000 });
    await scriptsFolderBtn.click();
    await page.waitForTimeout(350);
    const pyScriptBtn = page.getByRole("button", { name: /verify_pipeline\.py/i }).first();
    await expect(pyScriptBtn).toBeVisible({ timeout: 10_000 });
    await pyScriptBtn.click({ position: { x: 40, y: 14 } });
    await page.waitForTimeout(350);

    const runBtn = page.getByRole("button", { name: /^Run\b/i }).first();
    await expect(runBtn).toBeVisible({ timeout: 10_000 });
    await runBtn.click();
    await expect(
      page.getByText(/\[verify_pipeline\] Tier router \+ Python sandbox check: OK/i).first(),
    ).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText(/EXIT 0/i).first()).toBeVisible({ timeout: 10_000 });
    await saveShot(page, "06_python_console_output.png");

    // 5. Return to file list, export the full workspace (.flmstate), clear storage, re-import via file upload, reload, and verify index.html still renders & executes JS!
    await page.mouse.move(40, 40);
    await page.waitForTimeout(150);
    const backBeforeExportBtn = page.getByRole("button", { name: /^Files$/i }).last();
    if (await backBeforeExportBtn.isVisible()) {
      await backBeforeExportBtn.click();
      await page.waitForTimeout(300);
    }
    await page.getByRole("button", { name: /Add to workspace/i }).first().click();
    await page.waitForTimeout(250);
    await page.getByRole("menuitem", { name: /Export \/ Import Workspace/i }).first().click();
    await expect(page.getByRole("tab", { name: /Export State/i }).first()).toBeVisible({
      timeout: 10_000,
    });

    const [download] = await Promise.all([
      page.waitForEvent("download", { timeout: 20_000 }),
      page.getByRole("button", { name: /Export State \(\.flmstate\)/i }).first().click(),
    ]);
    const archivePath = testInfo.outputPath("full-web-site.flmstate");
    await download.saveAs(archivePath);
    const exportedJson = JSON.parse(fs.readFileSync(archivePath, "utf8")) as {
      workspace_files: { files: Record<string, string> };
    };
    expect(exportedJson.workspace_files.files["index.html"]).toContain("Live ferrisLM Webpage");
    expect(exportedJson.workspace_files.files["styles/theme.css"]).toContain("rgb(234, 88, 12)");
    expect(exportedJson.workspace_files.files["scripts/counter.js"]).toContain("inc-btn");
    expect(exportedJson.workspace_files.files["about.html"]).toContain("About This Workspace Site");

    // Wipe storage and reload cleanly
    await page.evaluate(
      ({ browserKey, workerKey }) => {
        window.localStorage.setItem(
          browserKey,
          JSON.stringify({ files: { "wiped.txt": "gone" }, dirs: [] }),
        );
        window.localStorage.setItem(workerKey, JSON.stringify({ "wiped.txt": "gone" }));
      },
      { browserKey: BROWSER_WORKSPACE_KEY, workerKey: WORKER_WORKSPACE_KEY },
    );
    await app.gotoApp(DEMO_URL);
    await expect(page.getByRole("button", { name: /wiped\.txt/i }).first()).toBeVisible({
      timeout: 15_000,
    });

    // Re-import via real file upload
    await page.getByRole("button", { name: /Add to workspace/i }).first().click();
    await page.waitForTimeout(250);
    await page.getByRole("menuitem", { name: /Export \/ Import Workspace/i }).first().click();
    await page.getByRole("tab", { name: /Import State/i }).first().click();
    await page.getByRole("radio", { name: /Replace All Existing State/i }).first().click();
    const [chooser] = await Promise.all([
      page.waitForEvent("filechooser", { timeout: 15_000 }),
      page.getByRole("button", { name: /Select \.flmstate Archive/i }).first().click(),
    ]);
    await chooser.setFiles(archivePath);
    await page.getByRole("button", { name: /Import State \(\.flmstate\)/i }).first().click();
    await expect(page.getByText(/Import Succeeded/i).first()).toBeVisible({ timeout: 10_000 });

    // Full reload -> open index.html -> verify interactive iframe works again!
    await app.gotoApp(DEMO_URL);
    const restoredIndexBtn = page.getByRole("button", { name: /index\.html/i }).first();
    await expect(restoredIndexBtn).toBeVisible({ timeout: 15_000 });
    await restoredIndexBtn.click({ position: { x: 40, y: 14 } });
    await page.waitForTimeout(350);
    await page.getByRole("button", { name: /^Preview$/i }).first().click();
    await page.waitForTimeout(500);
    const postReloadFrame = page.frameLocator("iframe").first();
    await expect(postReloadFrame.locator("h1.hero")).toHaveText("Live ferrisLM Webpage", {
      timeout: 15_000,
    });
    const postReloadHeroColor = await postReloadFrame
      .locator("h1.hero")
      .evaluate((el) => window.getComputedStyle(el).color);
    expect(postReloadHeroColor).toBe("rgb(234, 88, 12)");
    await postReloadFrame.locator("#inc-btn").click();
    await expect(postReloadFrame.locator("#count")).toHaveText("1");
    await saveShot(page, "07_post_import_webpage_reloaded.png");

    expect(monitor.pageErrors).toEqual([]);
    expect(monitor.consoleErrors).toEqual([]);
  });
});
