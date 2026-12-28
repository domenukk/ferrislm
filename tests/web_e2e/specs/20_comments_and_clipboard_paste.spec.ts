import { expect, Page, test } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

const DEMO_URL = "/?demo=true&ttft_ms=50&hf_base_url=origin";

const STRUCTURED_CLIPBOARD_PAYLOAD = [
  "<code_review_comments>",
  "- file: `crates/flm-engine/src/slots.rs`, line: 42",
  "  code: ``+let tag = `slot_${id}`;``",
  "  comment: Guard slot index bounds.",
  "    Return SlotError::OutOfBounds when invalid.",
  "</code_review_comments>",
  "[“Pre-allocated decode scratch buffers”](trajectory://msg-42?text=Pre-allocated%20decode%20scratch%20buffers&turn=3&role=Assistant)",
  "Please verify both review items.",
].join("\n");

const TINY_PNG_BYTES: readonly number[] = [
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
  0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4,
  0x89, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x00, 0x01, 0x00, 0x00,
  0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
  0x42, 0x60, 0x82,
];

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

test.describe("Live Browser Comments, Quotes & Clipboard Copy/Paste E2E", () => {
  test("pastes structured comments + trajectory quotes, reopens & copies diff modal, comments from FilePreviewWorkbench, handles long-paste attachment, and pastes PNG from browser clipboard", async ({
    context,
    page,
  }) => {
    test.setTimeout(120_000);
    await context.grantPermissions(["clipboard-read", "clipboard-write"]);
    const monitor = attachBrowserErrorMonitor(page);

    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp(DEMO_URL);

    // 1. Write structured <code_review_comments> + trajectory:// quote link + prose to real browser clipboard and Ctrl+V
    await page.evaluate(async (payload: string) => {
      await navigator.clipboard.writeText(payload);
    }, STRUCTURED_CLIPBOARD_PAYLOAD);

    await app.composerTextarea.click();
    await page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
    await page.keyboard.press("Control+v");

    await expect
      .poll(async () => (await app.composerTextarea.inputValue()).trim(), {
        timeout: 10_000,
      })
      .toBe("Please verify both review items.");

    const commentChipGroup = page.getByRole("group", { name: /slots\.rs:42/ }).first();
    const quoteChipGroup = page
      .getByRole("button", { name: /Turn #3 · Assistant/ })
      .or(page.getByText(/Turn #3 · Assistant/))
      .first();
    await expect(commentChipGroup).toBeVisible({ timeout: 10_000 });
    await expect(quoteChipGroup).toBeVisible({ timeout: 10_000 });

    // 2. Click the left side of the slots.rs:42 pill group -> verify InteractiveFileDiffModal opens, Copy Code works, and inline modal comment editing links back to composer!
    await commentChipGroup.click({ position: { x: 24, y: 12 } });

    const modalCopyBtn = page.getByRole("button", { name: /^Copy Code$/i }).first();
    const closeDiffModalBtn = page
      .getByRole("button", { name: /Close File & Diff Viewer/i })
      .first();
    const inspectedLineBtn = page.getByRole("button", { name: /42 \+ let tag/ }).first();
    await expect(modalCopyBtn).toBeVisible({ timeout: 10_000 });
    await expect(closeDiffModalBtn).toBeVisible();
    await expect(inspectedLineBtn).toBeVisible();

    await modalCopyBtn.click();
    await page.waitForTimeout(300);

    const copiedFromModal = await page.evaluate(async () => await navigator.clipboard.readText());
    expect(copiedFromModal).toContain("slot_${id}");

    // Submit an additional line comment directly from InteractiveFileDiffModal
    const linkToReplyBtn = page.getByRole("button", { name: /Link to Reply/i }).first();
    await expect(linkToReplyBtn).toBeVisible({ timeout: 10_000 });
    const linkBox = await linkToReplyBtn.boundingBox();
    expect(linkBox).not.toBeNull();
    if (linkBox) {
      await page.mouse.click(linkBox.x - 140, linkBox.y + linkBox.height / 2);
    }
    await page.waitForTimeout(200);
    await page.keyboard.type("Bounds check verified in live diff viewer.", { delay: 10 });
    await linkToReplyBtn.click();
    await page.waitForTimeout(300);

    await closeDiffModalBtn.click();
    await expect(closeDiffModalBtn).toBeHidden({ timeout: 10_000 });
    await expect(
      page
        .getByRole("group", { name: /Bounds check verified in live diff viewer\./ })
        .first(),
    ).toBeVisible({ timeout: 10_000 });

    // 3. Open model_config.json in the right-hand Project Files pane -> switch to Preview -> click Copy JSON -> verify browser clipboard receives full JSON!
    const jsonFileBtn = page.getByRole("button", { name: /model_config\.json/i }).first();
    await expect(jsonFileBtn).toBeVisible();
    await jsonFileBtn.click({ position: { x: 40, y: 14 } });
    const previewTabBtn = page.getByRole("button", { name: /^Preview$/i }).first();
    await expect(previewTabBtn).toBeVisible({ timeout: 10_000 });
    await previewTabBtn.click();
    const copyJsonBtn = page.getByRole("button", { name: /^Copy JSON$/i }).first();
    await expect(copyJsonBtn).toBeVisible({ timeout: 10_000 });
    await copyJsonBtn.click();
    await page.waitForTimeout(300);
    const copiedJson = await page.evaluate(async () => await navigator.clipboard.readText());
    expect(copiedJson).toContain("{");

    // 4. Long paste (> 60 lines) via Ctrl+V -> LongPastePromptDialog -> Attach as Sandboxed File
    const longPasteLines = Array.from({ length: 72 }, (_, idx) => `Trace step ${idx + 1}: ok`).join(
      "\n",
    );
    await page.evaluate(async (longText: string) => {
      await navigator.clipboard.writeText(longText);
    }, longPasteLines);

    await app.composerTextarea.click();
    await page.waitForTimeout(200);
    await page.keyboard.press("Control+v");

    const attachSandboxedBtn = page.getByRole("button", { name: /Attach.*File/i }).first();
    await expect(attachSandboxedBtn).toBeVisible({ timeout: 10_000 });
    await attachSandboxedBtn.click();
    await expect(page.getByRole("button", { name: /^4 context$/i }).first()).toBeVisible({
      timeout: 10_000,
    });

    // 5. Write a real PNG image to browser navigator.clipboard.write() and paste via Ctrl+V
    await page.evaluate(async (pngArray: readonly number[]) => {
      const bytes = new Uint8Array(pngArray);
      const blob = new Blob([bytes], { type: "image/png" });
      await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
    }, TINY_PNG_BYTES);

    await app.composerTextarea.click();
    await page.waitForTimeout(200);
    await page.keyboard.press("Control+v");

    const fiveContextBtn = page.getByRole("button", { name: /^5 context$/i }).first();
    await expect(fiveContextBtn).toBeVisible({ timeout: 10_000 });
    // Expand the unified context tray so all 5 items (2 comments, 1 quote, 1 pasted_.txt, 1 clipboard_.png) are visible and verified
    await fiveContextBtn.click();
    await page.waitForTimeout(300);
    await expect(
      page
        .getByRole("group", { name: /pasted_.*\.txt/i })
        .or(page.getByRole("button", { name: /pasted_.*\.txt/i }))
        .or(page.locator('[aria-label*="pasted_"]'))
        .first(),
    ).toBeAttached({ timeout: 10_000 });
    await expect(
      page
        .getByRole("group", { name: /clipboard_.*\.png/i })
        .or(page.getByRole("button", { name: /clipboard_.*\.png/i }))
        .or(page.locator('[aria-label*="clipboard_"]'))
        .first(),
    ).toBeAttached({ timeout: 10_000 });

    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/web_e2e_comments_quotes_clipboard_verified.png`,
        fullPage: false,
      });
    }

    expect(monitor.pageErrors).toEqual([]);
    expect(monitor.consoleErrors).toEqual([]);
  });
});
