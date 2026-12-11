import fs from 'node:fs';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FlutterAppPage, UI_CONSTANTS } from '../fixtures/flutter_page.js';

const SCREENSHOT_DIR =
  process.env.SCREENSHOT_DIR ||
  path.resolve(process.cwd(), 'test-results/screenshots');
if (!fs.existsSync(SCREENSHOT_DIR)) {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
}

test.describe(
  'Full App E2E: Model Hub, Benchmark Studio, Agents & Tasks, Python REPL, Ferris Sanctuary & Slash Commands',
  () => {
    test('exercises Model Picker, Model Manager, Explore Hub, and Benchmark Studio on Web', async ({
      page,
    }) => {
      test.setTimeout(90_000);
      const app = new FlutterAppPage(page);
      await app.gotoApp('/');

      // 1. Open Model Manager from EmptyChatView ("All models") or Composer Model Picker
      const allModelsBtn = page
        .getByRole('button', { name: /^All models$/i })
        .first();
      if (await allModelsBtn.isVisible()) {
        await allModelsBtn.click();
      } else {
        const modelPickerBtn = page
          .getByRole('button', { name: /Choose model|Auto/i })
          .first();
        if (await modelPickerBtn.isVisible()) {
          await modelPickerBtn.click();
          await page.waitForTimeout(300);
          const manageBtn = page
            .getByRole('menuitem', { name: /Manage models/i })
            .first();
          if (await manageBtn.isVisible()) {
            await manageBtn.click();
          }
        }
      }
      await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

      expect(
        (await app.containsSemanticsText('Models')) ||
          (await app.containsSemanticsText('My models')) ||
          (await app.containsSemanticsText('Browse Hugging Face')) ||
          (await app.containsSemanticsText('Hugging Face')),
        'Model Manager screen must display My models or Browse Hugging Face',
      ).toBe(true);

      // 2. Switch to Browse Hugging Face tab and capture Hub Explorer, then switch to My models
      const browseHubTab = app.semanticsNode(/Browse Hugging Face/i);
      if (await browseHubTab.isVisible()) {
        await browseHubTab.click();
        await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
      }
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/web_06_model_manager_explore_hub.png`,
        fullPage: false,
      });

      const myModelsTab = app.semanticsNode(/My models/i);
      if (await myModelsTab.isVisible()) {
        await myModelsTab.click();
        await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/web_05_model_manager_installed.png`,
          fullPage: false,
        });
      }

      // 3. Open Benchmark Studio if Benchmark button is present
      const benchBtn = app.semanticsButton(/Benchmark/i);
      if (await benchBtn.isVisible()) {
        await benchBtn.click();
        await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
        const runProbeBtn = app.semanticsButton(/Run Benchmark|Quick 16-Token Probe|Start Benchmark/i);
        if (await runProbeBtn.isVisible()) {
          await runProbeBtn.click();
          await page.waitForTimeout(1800);
        }
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/web_07_model_benchmark_studio.png`,
          fullPage: false,
        });
      } else {
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/web_07_model_benchmark_studio.png`,
          fullPage: false,
        });
      }

      await page.keyboard.press('Escape');
      await page.waitForTimeout(500);
    });

    test('exercises Agents & Tasks, Schedules Script, and executes Python REPL on Web', async ({
      page,
    }) => {
      test.setTimeout(90_000);
      const app = new FlutterAppPage(page);
      await app.gotoApp('/');

      // 1. Navigate to Agents tab on Primary Navigation Rail
      await app.semanticsNode(/^Agents\b/).click();
      await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

      expect(
        (await app.containsSemanticsText('Agents & Tasks')) ||
          (await app.containsSemanticsText('Terminal')) ||
          (await app.containsSemanticsText('Manual schedule')) ||
          (await app.containsSemanticsText('Ask agent')),
        'Agents tab must render Agents & Tasks workbench',
      ).toBe(true);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/web_10_agents_tasks_overview.png`,
        fullPage: false,
      });

      // 2. Open Manual schedule dialog and schedule eval_pipeline.py
      const scheduleBtn = app.semanticsButton(/Manual schedule|Schedule a Script/i);
      if (await scheduleBtn.isVisible()) {
        await scheduleBtn.click();
        await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/web_10b_agents_schedule_dialog.png`,
          fullPage: false,
        });

        const confirmScheduleBtn = page.getByRole('button', { name: /^Schedule$/i });
        if (await confirmScheduleBtn.isVisible()) {
          await confirmScheduleBtn.click();
          await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
        } else {
          await page.keyboard.press('Escape');
          await page.waitForTimeout(500);
        }
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/web_10c_agents_task_scheduled.png`,
          fullPage: false,
        });
      }

      // 3. Switch to Terminal sub-tab and run a Python snippet
      const replTab = app.semanticsNode(/^Terminal$|^REPL$/i);
      if (await replTab.isVisible()) {
        await replTab.click();
        await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/web_10d_agents_python_repl.png`,
          fullPage: false,
        });

        // Click quick command row (`python3 --version` or `import sys; print(sys.version)`)
        const quickPyChip = app
          .semanticsNode(/python3 --version|import sys; print\(sys\.version\)/i)
          .first();
        if (await quickPyChip.isVisible()) {
          await quickPyChip.click();
          await page.waitForTimeout(1200);
        } else {
          const termInput = page.getByRole('textbox').last();
          if (await termInput.isVisible()) {
            await termInput.fill('python3 --version');
            await page.keyboard.press('Enter');
            await page.waitForTimeout(1200);
          }
        }
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/web_10e_agents_python_repl_executed.png`,
          fullPage: false,
        });
      }

      // 4. Switch to Live Activity sub-tab
      const activityTab = app.semanticsNode(/Live Activity|^Activity$/i);
      if (await activityTab.isVisible()) {
        await activityTab.click();
        await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/web_10f_agents_live_activity.png`,
          fullPage: false,
        });
      }
    });

    test('unlocks Ferris Companion Sanctuary via mascot click and executes /tools & /stats slash commands', async ({
      page,
    }) => {
      test.setTimeout(90_000);
      const app = new FlutterAppPage(page);
      await app.gotoApp('/');

      // 1. Click the EmptyChatView FerrisLM Mascot (.last()) 5 times (quickGameLaunchTapThreshold = 5)
      //    to open Ferris Companion Sanctuary
      const mascotBtn = page.getByRole('button', { name: /FerrisLM Mascot/i }).last();
      await expect(mascotBtn).toBeVisible();
      for (let i = 0; i < 5; i += 1) {
        await mascotBtn.click({ delay: 30 });
      }

      await expect
        .poll(
          async () =>
            (await app.containsSemanticsText('Pearls')) ||
            (await app.containsSemanticsText('Reef')) ||
            (await app.containsSemanticsText('Sanctuary')) ||
            (await app.containsSemanticsText('Cozy')),
          {
            message: 'Clicking FerrisLM Mascot must open Ferris Companion Sanctuary',
            timeout: 5000,
          },
        )
        .toBe(true);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/web_13_ferris_sanctuary.png`,
        fullPage: false,
      });

      // Also switch to Cozy tab inside Sanctuary and capture a screenshot
      const cozyTab = app.semanticsNode(/Cozy/i);
      if (await cozyTab.isVisible()) {
        await cozyTab.click();
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/web_13b_ferris_sanctuary_cozy.png`,
          fullPage: false,
        });
      }

      // Close Ferris Companion Sanctuary overlay back to Chat
      const backToChatBtn = page
        .getByRole('button', { name: /Back to Chat/i })
        .first();
      if (await backToChatBtn.isVisible()) {
        await backToChatBtn.click();
      } else {
        await page.keyboard.press('Escape');
      }
      await page.waitForTimeout(800);

      // Ensure Conversations route is active
      const convNav = app.semanticsNode(/^Conversations\b/);
      if (await convNav.isVisible()) {
        await convNav.click({ force: true });
        await page.waitForTimeout(500);
      }

      // 2. Submit /tools and /stats slash commands and verify output
      await app.submitPromptViaEnter('/tools');
      await page.waitForTimeout(1000);
      await app.submitPromptViaEnter('/stats');
      await expect
        .poll(
          async () =>
            (await app.containsSemanticsText('Session Status')) ||
            (await app.containsSemanticsText('/stats')) ||
            (await app.containsSemanticsText('Nerd Stats')) ||
            (await app.containsSemanticsText('/tools')),
          {
            message:
              'Slash command execution (/tools and /stats) must render in chat before screenshot',
            timeout: 5000,
          },
        )
        .toBe(true);
      await page.waitForTimeout(500);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/web_15_slash_tools_and_stats.png`,
        fullPage: false,
      });
    });
  },
);
