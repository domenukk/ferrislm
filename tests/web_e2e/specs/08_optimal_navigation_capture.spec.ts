import fs from 'node:fs';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FlutterAppPage } from '../fixtures/flutter_page.js';

const SCREENSHOT_DIR =
  process.env.SCREENSHOT_DIR ||
  path.resolve(process.cwd(), 'test-results/screenshots');
if (!fs.existsSync(SCREENSHOT_DIR)) {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
}

test.describe('Optimal Navigation, Tablet Compact Rail, Files/Scripts, and Onboarding Screenshots', () => {
  test('captures tablet, files, history, and onboarding screenshots', async ({ page }) => {
    const app = new FlutterAppPage(page);

    // 1. Tablet Empty State (768x1024) - Proving the 56dp compact rail + 93% chat canvas (NO double-sidebar wall!)
    await page.setViewportSize({ width: 768, height: 1024 });
    await app.gotoApp('/');
    await page.waitForTimeout(1500);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/optimal_01_tablet_768x1024_clean_rail.png`, fullPage: false });
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/top_03_tablet_empty_crop.png`,
      clip: { x: 0, y: 0, width: 768, height: 220 },
    });

    // 2. Click Files & Scripts destination on the 56dp rail -> Project Files
    await app.semanticsNode(/^Files\b/).click();
    await page.waitForTimeout(1200);
    expect(await app.containsSemanticsText('Project Files')).toBe(true);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/optimal_02_tablet_files_and_python_scripts.png`, fullPage: false });

    // 3. Open Turn Timeline & Snapshots -> Conversations + jj VCS Checkpoints
    const timelineBtn = page.getByRole('button', { name: /Turn Timeline & Snapshots/i });
    if (await timelineBtn.isVisible()) {
      await timelineBtn.click();
      await page.waitForTimeout(1200);
    }
    await page.screenshot({ path: `${SCREENSHOT_DIR}/optimal_03_tablet_history_and_checkpoints.png`, fullPage: false });

    // 4. Click Settings destination on the 56dp rail -> Launch consolidated EmptyChatView Setup & Permissions Onboarding Sheet (L147.B.1)
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.waitForTimeout(500);
    await app.semanticsNode(/^Settings\b/).click();
    await page.waitForTimeout(1200);
    await app.semanticsButton(/Setup/i).click();
    await page.waitForTimeout(1000);
    expect(
      (await app.containsSemanticsText('Model Setup')) ||
        (await app.containsSemanticsText('Recommended')) ||
        (await app.containsSemanticsText('Permissions & Sandbox')),
    ).toBe(true);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/optimal_04_onboarding_step1_theme.png`, fullPage: false });

    // Open Permissions & Sandbox Onboarding Sheet from EmptyChatView or Model Setup dialog
    const permsBtn = page.getByRole('button', { name: /Permissions/i }).first();
    if (await permsBtn.isVisible()) {
      await permsBtn.click({ force: true });
    } else {
      await app.semanticsNode(/Permissions/).click({ force: true });
    }
    await page.waitForTimeout(800);
    expect(
      (await app.containsSemanticsText('Permissions & Sandbox Setup')) ||
        (await app.containsSemanticsText('Permissions & Sandbox Onboarding')) ||
        (await app.containsSemanticsText('Permissions & Sandbox')) ||
        (await app.containsSemanticsText('Permissions')),
    ).toBe(true);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/optimal_04b_onboarding_step2_engine.png`, fullPage: false });

    // Select Recommended posture and capture execution/privacy mode posture
    const recommendedBtn = page.getByRole('button', { name: /Recommended/i }).first();
    if (await recommendedBtn.isVisible()) {
      await recommendedBtn.click();
      await page.waitForTimeout(500);
    }
    await page.screenshot({ path: `${SCREENSHOT_DIR}/optimal_04c_onboarding_step3_execution_mode.png`, fullPage: false });

    // Apply & Finish onboarding -> close Permissions modal + any underlying Setup dialog BEFORE capturing Desktop & Mobile
    const applyBtn = page.getByRole('button', { name: /Apply & Finish/i }).first();
    if (await applyBtn.isVisible()) {
      await applyBtn.dispatchEvent('click');
      await page.waitForTimeout(700);
    }
    for (let attempt = 0; attempt < 3; attempt++) {
      const stillOpen =
        (await app.containsSemanticsText('Permissions & Sandbox Setup')) ||
        (await app.containsSemanticsText('Apply & Finish')) ||
        (await app.containsSemanticsText('Start Chatting'));
      if (!stillOpen) {
        break;
      }
      const closeBtn = page.getByRole('button', { name: /^Close$/i }).first();
      if (await closeBtn.isVisible()) {
        await closeBtn.dispatchEvent('click');
      } else {
        await page.keyboard.press('Escape');
      }
      await page.waitForTimeout(500);
    }
    const convRailBtn = page
      .getByRole('button', { name: /Conversations Tab 1 of 4|^Conversations\b/i })
      .first();
    if (await convRailBtn.isVisible()) {
      await convRailBtn.click({ force: true });
      await page.waitForTimeout(700);
    } else {
      const chatsNav = app.semanticsNode(/^Chats\b|^Conversations\b/i);
      if (await chatsNav.isVisible()) {
        await chatsNav.click({ force: true });
        await page.waitForTimeout(700);
      }
    }
    expect(await app.containsSemanticsText('Apply & Finish')).toBe(false);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/optimal_05_desktop_1280x800_workbench.png`, fullPage: false });
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/top_01_desktop_empty_crop.png`,
      clip: { x: 0, y: 0, width: 1280, height: 180 },
    });

    // 6. Mobile Clean Header & 5-Tab Bottom Navigation Bar (390x844)
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(1000);
    if (await app.containsSemanticsText('Apply & Finish')) {
      await page.keyboard.press('Escape');
      await page.waitForTimeout(500);
    }
    await page.screenshot({ path: `${SCREENSHOT_DIR}/optimal_06_mobile_390x844_5tab_nav.png`, fullPage: false });
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/top_05_mobile_empty_crop.png`,
      clip: { x: 0, y: 0, width: 390, height: 180 },
    });
  });
});
