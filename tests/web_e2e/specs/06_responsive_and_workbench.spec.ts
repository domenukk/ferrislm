import { test, expect } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

const DESKTOP_VIEWPORT = { width: 1280, height: 800 };
const MOBILE_VIEWPORT = { width: 390, height: 844 };

const EXPECTED_QUICK_LAUNCH_HEADER = "Studio Workbench";
const EXPECTED_MARKDOWN_NOTE_BUTTON = "New Note";
const EXPECTED_CODE_SNIPPET_BUTTON = "New Script";
const EXPECTED_COMMAND_PALETTE_BUTTON = "Command Palette (⌘K)";
const SETTINGS_NAV_PATTERN = /^Settings\b/;
const CONVERSATIONS_NAV_PATTERN = /^Conversations\b/;
const APPEARANCE_SECTION_TITLE = "Appearance & Theme";
const LEGACY_THEME_TOGGLE_PATTERN = /Switch to .* Theme/;
const DARK_THEME_DESCRIPTION = "Warm dark theme (default)";
const LIGHTS_OUT_THEME_DESCRIPTION = "True black for OLED screens";

test.describe("Responsive Viewports, Studio Workbench, and Theme Switching", () => {
  let app: FlutterAppPage;

  test.beforeEach(async ({ page }) => {
    app = new FlutterAppPage(page);
  });

  test("verifies 3-pane desktop workbench quick launch tools", async ({ page }) => {
    await page.setViewportSize(DESKTOP_VIEWPORT);
    await app.gotoApp("/");

    // Expand the right-hand Inspector & Workbench pane if collapsed by default
    const openInspectorBtn = app.page.getByRole("button", { name: /Open Model Inspector/i });
    if (await openInspectorBtn.isVisible()) {
      await openInspectorBtn.click();
      await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    }

    // Select the Studio tab in the right-hand Inspector & Workbench pane
    const studioTab = app.semanticsNode(/Studio Artifacts & Overview/);
    if (await studioTab.isVisible()) {
      await studioTab.click();
      await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    }

    // 1. Verify Studio Workbench pane header is rendered
    const hasQuickLaunch =
      (await app.containsSemanticsText(EXPECTED_QUICK_LAUNCH_HEADER)) ||
      (await app.containsSemanticsText("Studio & Artifacts"));
    expect(hasQuickLaunch, "Desktop 3-pane view must display Studio Workbench").toBe(true);

    // 2. Verify individual workbench action buttons
    const hasNoteBtn =
      (await app.containsSemanticsText(EXPECTED_MARKDOWN_NOTE_BUTTON)) ||
      (await app.containsSemanticsText("New note"));
    const hasSnippetBtn =
      (await app.containsSemanticsText(EXPECTED_CODE_SNIPPET_BUTTON)) ||
      (await app.containsSemanticsText("New script"));
    const hasPaletteBtn =
      (await app.containsSemanticsText(EXPECTED_COMMAND_PALETTE_BUTTON)) ||
      (await app.containsSemanticsText("Ctrl+K"));

    expect(hasNoteBtn, "New Note button must be present").toBe(true);
    expect(hasSnippetBtn, "New Script button must be present").toBe(true);
    expect(hasPaletteBtn, "Command Palette button must be present").toBe(true);

    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      await page.mouse.move(640, 400);
      await app.page.waitForTimeout(200);
      await page.screenshot({ path: `${screenshotDir}/workbench_01_studio.png`, fullPage: false });
      for (const [slug, pattern] of [
        ["02_diffs", /Agent Code Diffs & Turn Review/],
        ["03_timeline", /Conversation Branch Tree & Checkpoints/],
        ["04_agents", /Multi-Agent Swarm & Run Supervisor/],
        ["05_telemetry", /MoE Routing Heatmap, GPU Stats & MCP Traffic/],
      ] as const) {
        const tab = app.semanticsNode(pattern);
        if (await tab.isVisible()) {
          await tab.click();
          await page.mouse.move(640, 400);
          await app.page.waitForTimeout(600);
          await page.screenshot({
            path: `${screenshotDir}/workbench_${slug}.png`,
            fullPage: false,
          });
        }
      }
    }
  });

  test("adapts responsive layout on mobile viewport", async ({ page }) => {
    await page.setViewportSize(MOBILE_VIEWPORT);
    await app.gotoApp("/");

    // 1. On compact mobile view, the 3-pane desktop quick launch is hidden
    const hasQuickLaunchOnMobile = await app.containsSemanticsText(EXPECTED_QUICK_LAUNCH_HEADER);
    expect(hasQuickLaunchOnMobile, "Desktop workbench should be collapsed on mobile").toBe(false);

    // 2. Mobile 5-tab bottom navigation bar destinations are accessible
    const hasChatsTab =
      (await app.containsSemanticsText("Chats")) ||
      (await app.containsSemanticsText("Conversations"));
    const hasAgentsTab = await app.containsSemanticsText("Agents");
    const hasFilesTab = await app.containsSemanticsText("Files");
    const hasHistoryTab = await app.containsSemanticsText("History");
    const hasSettingsTab = await app.containsSemanticsText("Settings");

    expect(hasChatsTab, "Mobile navigation must provide Chats tab").toBe(true);
    expect(hasAgentsTab, "Mobile navigation must provide Agents tab").toBe(true);
    expect(hasFilesTab, "Mobile navigation must provide Files tab").toBe(true);
    expect(hasHistoryTab, "Mobile navigation must provide History tab").toBe(true);
    expect(hasSettingsTab, "Mobile navigation must provide Settings tab").toBe(true);
  });

  test("switches to Lights Out theme from Settings › Appearance", async ({ page }) => {
    await page.setViewportSize(DESKTOP_VIEWPORT);
    await app.gotoApp("/");

    // Theme has exactly one home: Settings › Appearance. There is no AppBar toggle.
    const semanticsBefore = await app.getSemanticsTextList();
    expect(
      semanticsBefore.some((text) => LEGACY_THEME_TOGGLE_PATTERN.test(text)),
      "AppBar must not carry a theme toggle",
    ).toBe(false);

    await app.semanticsNode(SETTINGS_NAV_PATTERN).click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    expect(
      await app.containsSemanticsText(APPEARANCE_SECTION_TITLE),
      "Settings must expose the Appearance section",
    ).toBe(true);
    expect(
      await app.containsSemanticsText(DARK_THEME_DESCRIPTION),
      "Default Dark theme must be described before switching",
    ).toBe(true);
    expect(
      await app.containsSemanticsText(LIGHTS_OUT_THEME_DESCRIPTION),
      "Lights Out description must not be shown while Dark is active",
    ).toBe(false);

    await page.getByRole("checkbox", { name: "Lights Out", exact: true }).click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    expect(
      await app.containsSemanticsText(LIGHTS_OUT_THEME_DESCRIPTION),
      "Appearance subtitle must describe Lights Out once selected",
    ).toBe(true);
    expect(
      await app.containsSemanticsText(DARK_THEME_DESCRIPTION),
      "Dark description must disappear once Lights Out is selected",
    ).toBe(false);

    // App remains functional after the theme change.
    await app.semanticsNode(CONVERSATIONS_NAV_PATTERN).click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    expect(
      await app.composerTextarea.isVisible(),
      "Composer must be visible after theme switch",
    ).toBe(true);
  });
});
