import { test, expect } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

const DESKTOP_VIEWPORT = { width: 1280, height: 800 };
const SETTINGS_NAV_PATTERN = /^Settings\b/;
const APPEARANCE_SECTION_TITLE = "Appearance & Theme";
const LIGHTS_OUT_THEME_DESCRIPTION = "Pitch black (#000000) for OLED panels";
const DARK_THEME_DESCRIPTION = "Oxblood dark surfaces \u2014 the ferrisLM default";

test.describe("Configuration and Theme Persistence (L69.C.2)", () => {
  let app: FlutterAppPage;

  test.beforeEach(async ({ page }) => {
    app = new FlutterAppPage(page);
  });

  test("toggles Lights Out, reloads, and asserts Appearance subtitle reads Lights Out", async ({
    page,
  }) => {
    await page.setViewportSize(DESKTOP_VIEWPORT);
    await app.gotoApp("/");

    // 1. Navigate to Settings › Appearance
    await app.semanticsNode(SETTINGS_NAV_PATTERN).click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    expect(
      await app.containsSemanticsText(APPEARANCE_SECTION_TITLE),
      "Settings must expose the Appearance section",
    ).toBe(true);

    // Initial state: Dark theme default
    expect(
      await app.containsSemanticsText(DARK_THEME_DESCRIPTION),
      "Dark theme description should be visible before toggling",
    ).toBe(true);

    // 2. Select Lights Out theme
    await page.getByRole("checkbox", { name: "Lights Out", exact: true }).click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // Verify Lights Out description is now active
    expect(
      await app.containsSemanticsText(LIGHTS_OUT_THEME_DESCRIPTION),
      "Appearance subtitle must describe Lights Out once selected",
    ).toBe(true);

    // 3. Reload page to test persistence across restarts
    await page.reload();
    await app.activateSemanticsTree();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 4. Navigate back to Settings › Appearance if on default landing view
    const inSettings = await app.containsSemanticsText(APPEARANCE_SECTION_TITLE);
    if (!inSettings) {
      await app.semanticsNode(SETTINGS_NAV_PATTERN).click();
      await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    }

    // 5. Assert the Appearance subtitle still reads Lights Out after reload
    expect(
      await app.containsSemanticsText(LIGHTS_OUT_THEME_DESCRIPTION),
      "Appearance subtitle must still read Lights Out after reload",
    ).toBe(true);
    expect(
      await app.containsSemanticsText(DARK_THEME_DESCRIPTION),
      "Dark theme description must not reappear after reload",
    ).toBe(false);
  });
});
