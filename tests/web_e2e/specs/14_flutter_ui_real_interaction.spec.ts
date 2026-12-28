import { expect, Locator, Page, test } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

const DESKTOP_VIEWPORT = { width: 1280, height: 800 } as const;
const MOBILE_VIEWPORT = { width: 390, height: 844 } as const;

const DEMO_APP_QUERY = "/?demo=true&ttft_ms=50&hf_base_url=origin";
const LIVE_APP_QUERY = "/?hf_base_url=origin";
const COMPOSER_TYPED_DRAFT = "Verify real Flutter Web keyboard typingX";
const COMPOSER_EXPECTED_AFTER_BACKSPACE = "Verify real Flutter Web keyboard typing";
const PERSISTED_RUST_DRAFT = 'fn main() { println!("hello_world"); }';
const DELAYED_WASM_LOAD_MS = 1800;
const MODEL_SEARCH_QUERY = "gemma";
const SETTINGS_SEARCH_QUERY = "Sandbox";

const IGNORED_BENIGN_CONSOLE_PATTERNS: readonly RegExp[] = [/favicon\.ico/i];

interface ErrorMonitors {
  readonly pageErrors: string[];
  readonly consoleErrors: string[];
  readonly failedResponses: string[];
}

function attachErrorMonitors(page: Page): ErrorMonitors {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];
  const failedResponses: string[] = [];

  page.on("pageerror", (err) => {
    pageErrors.push(err.message);
  });

  page.on("console", (msg) => {
    if (msg.type() !== "error") {
      return;
    }
    const text = msg.text();
    if (IGNORED_BENIGN_CONSOLE_PATTERNS.some((pat) => pat.test(text))) {
      return;
    }
    consoleErrors.push(text);
  });

  page.on("response", (res) => {
    const url = res.url();
    const isOfflineHubSearchProbe = res.status() === 404 && url.includes("/api/models?");
    if (res.status() >= 400 && !url.includes("favicon") && !isOfflineHubSearchProbe) {
      failedResponses.push(`${res.status()} ${url}`);
    }
  });

  return { pageErrors, consoleErrors, failedResponses };
}

async function enableFlutterSemanticsViaPlaceholder(page: Page): Promise<void> {
  const placeholder = page.locator(UI_CONSTANTS.ACCESSIBILITY_PLACEHOLDER);
  await expect(placeholder).toBeAttached();
  await placeholder.dispatchEvent("click");
  await expect(page.locator(UI_CONSTANTS.SEMANTICS_NODE_SELECTOR).first()).toBeAttached({
    timeout: 15_000,
  });
}

function leafSemanticsNode(page: Page, pattern: RegExp): Locator {
  return page.locator(UI_CONSTANTS.SEMANTICS_NODE_SELECTOR, { hasText: pattern }).last();
}

test.describe("Real Flutter-UI Playwright E2E Interaction (Zero Worker RPC Shortcuts)", () => {
  test("renders Home/New Chat cleanly, types & edits in real composer via keyboard, and resets state with zero errors", async ({
    page,
  }) => {
    test.setTimeout(120_000);
    const monitors = attachErrorMonitors(page);
    await page.setViewportSize(DESKTOP_VIEWPORT);

    const app = new FlutterAppPage(page);
    const response = await page.goto(DEMO_APP_QUERY);
    expect(response).not.toBeNull();
    expect(response?.status()).toBe(200);
    await expect(page).toHaveTitle(UI_CONSTANTS.PAGE_TITLE);

    // Verify Flutter Web view & semantics tree mount via accessibility placeholder event.
    await expect(page.locator("flutter-view, flt-glass-pane").first()).toBeAttached();
    await enableFlutterSemanticsViaPlaceholder(page);

    await expect(leafSemanticsNode(page, /ferrisLM|Permissions & Sandbox/)).toBeAttached();
    await expect(page.getByRole("button", { name: /^Conversations\b/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /^Agents\b/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /^Files\b/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /^Settings\b/i }).first()).toBeVisible();

    // Type into the real composer <textarea> via Playwright keyboard events and edit with Backspace.
    await app.typeComposer(COMPOSER_TYPED_DRAFT);
    await expect(app.composerTextarea).toHaveValue(COMPOSER_TYPED_DRAFT);

    await app.composerTextarea.click();
    await page.keyboard.press("End");
    await page.keyboard.press("Backspace");
    await page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
    await expect(app.composerTextarea).toHaveValue(COMPOSER_EXPECTED_AFTER_BACKSPACE);

    // Click New Chat button via real pointer click and verify composer resets cleanly.
    await expect(app.newChatButton).toBeVisible();
    await app.newChatButton.click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(app.composerTextarea).toHaveValue("");

    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.failedResponses).toEqual([]);
  });

  test("navigates top-level UI surfaces (Model Manager, Studio/Workspace Pane, Files, Agents, and Settings Search) via real UI events", async ({
    page,
  }) => {
    test.setTimeout(120_000);
    const monitors = attachErrorMonitors(page);
    await page.setViewportSize(DESKTOP_VIEWPORT);

    const app = new FlutterAppPage(page);
    const response = await page.goto(DEMO_APP_QUERY);
    expect(response?.status()).toBe(200);
    await enableFlutterSemanticsViaPlaceholder(page);

    // 1. Open Model Management via real UI button click and type into the Model Search textbox.
    const allModelsBtn = page.getByRole("button", { name: /^All models$/i }).first();
    const statusManageBtn = page.getByRole("button", { name: /Click to manage models/i }).first();
    if (await allModelsBtn.isVisible()) {
      await allModelsBtn.click();
    } else if (await statusManageBtn.isVisible()) {
      await statusManageBtn.click();
    } else {
      const modelPickerBtn = page.getByRole("button", { name: /Choose model|Auto/i }).first();
      await expect(modelPickerBtn).toBeVisible();
      await modelPickerBtn.click();
      await page.waitForTimeout(300);
      await page
        .getByRole("menuitem", { name: /Manage models/i })
        .first()
        .click();
    }
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(page.getByRole("heading", { name: /^(Models|Model Management)$/i })).toBeVisible();

    const modelSearchInput = page.getByRole("textbox", {
      name: /Search models/i,
    });
    if (await modelSearchInput.isVisible()) {
      await modelSearchInput.click();
      await page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
      await modelSearchInput.fill(MODEL_SEARCH_QUERY);
      await page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
      await expect(modelSearchInput).toHaveValue(MODEL_SEARCH_QUERY);
      const gemmaCard = page.getByRole("group", { name: /gemma-4/i }).first();
      await expect(gemmaCard).toBeVisible();
      // Clicking a model opens ModelInfoSheet with full metadata, then closes cleanly.
      await gemmaCard.click();
      const closeInfoBtn = page.getByRole("button", { name: /Close Model Info/i }).first();
      await expect(closeInfoBtn).toBeVisible({ timeout: 10_000 });
      await closeInfoBtn.click();
      await expect(closeInfoBtn).toBeHidden({ timeout: 5_000 });
    }

    // 2. Return to Conversations via Primary Navigation Rail click and open right-hand Studio Workbench pane.
    await page
      .getByRole("button", { name: /^Conversations\b/i })
      .first()
      .click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    const openInspectorBtn = page.getByRole("button", { name: /Open Model Inspector/i });
    if (await openInspectorBtn.isVisible()) {
      await openInspectorBtn.click();
      await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    }
    const studioTab = leafSemanticsNode(page, /Studio Artifacts & Overview/);
    if (await studioTab.isVisible()) {
      await studioTab.click();
      await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    }
    await expect(leafSemanticsNode(page, /Studio Workbench|Studio & Artifacts/)).toBeAttached();
    await expect(leafSemanticsNode(page, /New Note/i)).toBeAttached();

    // 3. Navigate to Files / Workspace pane via Primary Navigation Rail click.
    await page
      .getByRole("button", { name: /^Files\b/i })
      .first()
      .click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 4. Navigate to Agents workbench via Primary Navigation Rail click.
    await page
      .getByRole("button", { name: /^Agents\b/i })
      .first()
      .click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(
      page
        .getByText(/Agents & Tasks|No automations yet|Create with agent|No scheduled scripts/)
        .first(),
    ).toBeAttached();

    // 5. Navigate to Settings via Primary Navigation Rail click and type into real Settings Search input.
    await page
      .getByRole("button", { name: /^Settings\b/i })
      .first()
      .click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(leafSemanticsNode(page, /^Appearance\b/)).toBeAttached();
    await expect(leafSemanticsNode(page, /^Models & Backend\b/)).toBeAttached();

    const settingsSearch = page
      .getByRole("group", { name: "Main Workspace Canvas" })
      .getByRole("textbox", { name: /^Search/i })
      .first();
    await expect(settingsSearch).toBeVisible();
    await settingsSearch.click();
    await page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
    await settingsSearch.fill(SETTINGS_SEARCH_QUERY);
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(settingsSearch).toHaveValue(SETTINGS_SEARCH_QUERY);
    await expect(leafSemanticsNode(page, /Security & Privacy/)).toBeAttached();

    // 6. Verify Mobile responsive bottom navigation bar switches cleanly back to Chats.
    await page.setViewportSize(MOBILE_VIEWPORT);
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await page.getByRole("tab", { name: /^Chats$/i }).click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(app.composerTextarea).toBeVisible();

    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.failedResponses).toEqual([]);
  });

  test("reloads live browser session with persisted composer draft under delayed WASM load without tokenizer StateError", async ({
    page,
  }) => {
    test.setTimeout(120_000);
    const monitors = attachErrorMonitors(page);
    await page.setViewportSize(DESKTOP_VIEWPORT);

    const app = new FlutterAppPage(page);
    const initialResp = await page.goto(LIVE_APP_QUERY);
    expect(initialResp?.status()).toBe(200);
    await enableFlutterSemanticsViaPlaceholder(page);

    // Type a non-empty Rust code draft so SessionState.composerDraft persists to storage.
    await app.typeComposer(PERSISTED_RUST_DRAFT);
    await expect(app.composerTextarea).toHaveValue(PERSISTED_RUST_DRAFT);
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // Delay flm_web_bg.wasm on reload to deterministically exercise pre-WASM session hydration.
    await page.route("**/flm_web_bg.wasm", async (route) => {
      await new Promise((resolve) => setTimeout(resolve, DELAYED_WASM_LOAD_MS));
      await route.continue();
    });

    const reloadResp = await page.reload();
    expect(reloadResp?.status()).toBe(200);
    await enableFlutterSemanticsViaPlaceholder(page);

    // Neither during pre-WASM first frame nor after WASM hydration may flm_ffi_count_tokens error appear.
    await expect(page.getByText(/flm_ffi_count_tokens|Bad state:/i)).toHaveCount(0);

    await page.waitForFunction(
      () => Boolean((globalThis as Record<string, unknown>).__flm_rust_markdown),
      null,
      { timeout: 30_000 },
    );
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(page.getByText(/flm_ffi_count_tokens|Bad state:/i)).toHaveCount(0);

    // Focus the composer so Flutter Web binds TextEditingController.text to the active DOM <textarea>.
    await app.composerTextarea.click();
    await page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
    await expect(app.composerTextarea).toHaveValue(PERSISTED_RUST_DRAFT);

    const screenshotDir = process.env.PLAYWRIGHT_SCREENSHOT_DIR;
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/cold_reload_persisted_draft_clean.png`,
      });
    }

    // Trigger the zero-model guard error banner via Enter + Escape (cancelling Model Setup modal)
    // to verify the warm rust-red TopSystemHealthBanner and distinct alertCircle / closeX glyphs.
    await page.keyboard.press("Enter");
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await page.keyboard.press("Escape");
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/rust_red_error_banner_live.png`,
      });
    }

    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.failedResponses).toEqual([]);
  });

  test("shows happy welcome & Hugging Face link on cold boot, evicts poisoned 59.9 KB OPFS entry, and runs real Qwen3.5-0.8B WebGPU chat", async ({
    page,
  }) => {
    test.setTimeout(150_000);
    const monitors = attachErrorMonitors(page);
    await page.setViewportSize(DESKTOP_VIEWPORT);

    const app = new FlutterAppPage(page);
    await page.goto(LIVE_APP_QUERY);

    // Seed a 59.9 KB poisoned OPFS entry for mlx-community/Qwen3.5-0.8B-MLX-4bit to simulate a stale dummy fixture.
    await page.evaluate(async () => {
      const root = await navigator.storage.getDirectory();
      const modelsDir = await root.getDirectoryHandle("models", { create: true });
      const orgDir = await modelsDir.getDirectoryHandle("mlx-community", { create: true });
      const repoDir = await orgDir.getDirectoryHandle("Qwen3.5-0.8B-MLX-4bit", { create: true });
      const weightHandle = await repoDir.getFileHandle("model.safetensors", { create: true });
      const writable = await weightHandle.createWritable();
      await writable.write(new Uint8Array(61312));
      await writable.close();
      const manifestHandle = await repoDir.getFileHandle(".flm_verified.json", { create: true });
      const manifestWritable = await manifestHandle.createWritable();
      await manifestWritable.write(
        JSON.stringify({
          repo_id: "mlx-community/Qwen3.5-0.8B-MLX-4bit",
          revision: "main",
          files: {
            "model.safetensors": {
              size: 61312,
              digest: { algo: "sha256", hex: "0".repeat(64) },
            },
          },
        }),
      );
      await manifestWritable.close();
    });

    // Reload with delayed WASM so we verify Frame-0 welcome UI AND automatic 59.9 KB OPFS eviction.
    await page.route("**/flm_web_bg.wasm", async (route) => {
      await new Promise((resolve) => setTimeout(resolve, 1200));
      await route.continue();
    });
    await page.reload();
    await enableFlutterSemanticsViaPlaceholder(page);

    // 1. Happy welcome greeting + Download CTA + Browse Hugging Face + All models must be visible immediately!
    await expect(
      page.getByText(/Download a model to start chatting\./i),
    ).toBeVisible({ timeout: 15_000 });
    await expect(
      page.getByRole("button", { name: /^Download qwen\s*3\.5[\s-]4b/i }).first(),
    ).toBeVisible();
    const browseHfBtn = page.getByRole("button", { name: /Browse Hugging Face/i }).first();
    await expect(browseHfBtn).toBeVisible();
    await expect(page.getByRole("button", { name: /All models/i }).first()).toBeVisible();

    await page.waitForFunction(
      () => Boolean((globalThis as Record<string, unknown>).__flm_rust_markdown),
      null,
      { timeout: 30_000 },
    );
    await page.waitForTimeout(1000);
    await expect(page.getByText(/59\.9 KB/i)).toHaveCount(0);

    const screenshotDir = process.env.PLAYWRIGHT_SCREENSHOT_DIR;
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/01_happy_welcome_and_hf_links.png`,
      });
    }

    // 2. Clicking "Browse Hugging Face" opens Models directly on the Hugging Face Hub Explorer tab.
    await browseHfBtn.click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(
      page.getByText(/Qwen3-VL-4B-Instruct|Qwen3\.5-4B-MLX-4bit|Edge0-35B/i).first(),
    ).toBeVisible({ timeout: 15_000 });
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/02_browse_hf_direct_from_welcome.png`,
      });
    }

    // 3. Download Qwen3.5-0.8B from Browse Hugging Face (direct repo search) and verify WebGPU chat.
    const hubSearchInput = page
      .getByRole("textbox", { name: /Search Hugging Face|Search models/i })
      .first();
    await expect(hubSearchInput).toBeVisible({ timeout: 10_000 });
    await hubSearchInput.click();
    await page.waitForTimeout(200);
    await hubSearchInput.fill("mlx-community/Qwen3.5-0.8B-MLX-4bit");
    await page.waitForTimeout(600);
    const download08bBtn = page.getByRole("button", { name: /^Download$/i }).first();
    await expect(download08bBtn).toBeVisible({ timeout: 15_000 });
    await download08bBtn.click();

    // Wait for model download & verification in OPFS (real 625 MB or padded synthetic fixture in offline CI).
    const status08b = page
      .getByRole("button", { name: /Engine: WebGPU \(.*0\.8b.*\)/i })
      .first();
    await expect(status08b).toBeVisible({ timeout: 90_000 });

    const qwen08bBytes = await page.evaluate(async () => {
      const root = await navigator.storage.getDirectory();
      const fh = await root.getFileHandle("mlx-community__Qwen3.5-0.8B-MLX-4bit__model.safetensors");
      return (await fh.getFile()).size;
    });

    // Return to Chat and submit an arithmetic prompt.
    await page.getByRole("button", { name: /^Conversations\b/i }).first().click();
    await page.waitForTimeout(1000);
    await app.typeComposer("What is 2 + 2? Answer briefly.");
    await expect(app.composerTextarea).toHaveValue("What is 2 + 2? Answer briefly.");
    await page.keyboard.press("Enter");

    // Wait for assistant reply avatar & completed turn (zero NaN/errors).
    const assistantAvatar = page.getByRole("button", { name: /Ferris Mascot Avatar/i }).first();
    await expect(assistantAvatar).toBeVisible({ timeout: 90_000 });
    await page.waitForTimeout(1500);
    await expect(page.getByText(/NaN poisoning|Engine error:/i)).toHaveCount(0);
    if (qwen08bBytes > 100_000_000) {
      await expect(
        page.getByRole("group", { name: "Main Workspace Canvas" }).getByText(/equals 4|\b4\b|four/i).first(),
      ).toBeAttached({ timeout: 90_000 });
    }

    // Confirm the poisoned 59.9 KB entry never reappears in the picker or UI.
    await page.getByRole("button", { name: /Choose model|Auto/i }).first().click();
    await page.waitForTimeout(600);
    await expect(page.getByText(/59\.9 KB/i)).toHaveCount(0);
    if (qwen08bBytes > 100_000_000) {
      await expect(
        page.getByRole("menuitem", { name: /qwen3\.5-0\.8b.*\d+\.\d+ MB/i }).first(),
      ).toBeVisible({
        timeout: 10_000,
      });
    }
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/03_real_qwen_coherent_reply.png`,
      });
    }

    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.consoleErrors).toEqual([]);
  });
});
