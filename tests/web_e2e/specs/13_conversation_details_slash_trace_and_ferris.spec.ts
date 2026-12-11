import os from 'node:os';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FlutterAppPage } from '../fixtures/flutter_page.js';

const SCREENSHOT_DIR =
  process.env.SCREENSHOT_DIR || path.join(os.tmpdir(), 'ferrislm_web_e2e_screenshots');

test.describe('Slash Commands Sheet, Conversation Details, Rename, Fullscreen Markdown, Trace Export, and Ferris Portal', () => {
  test('exercises Slash Commands Sheet, Rename Conversation, Conversation Details & Metrics, Fullscreen Markdown, Trace Export, and Ferris Sanctuary Portal', async ({
    page,
  }) => {
    test.setTimeout(90_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp('/');
    await page.waitForTimeout(700);

    // 1. Open SlashCommandsSheet via '/' button in Composer
    const slashBtn = page.getByRole('button', { name: /Slash Commands/i }).first();
    if (await slashBtn.isVisible()) {
      await slashBtn.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_01_slash_commands_sheet.png`,
        fullPage: false,
      });
      await page.keyboard.press('Escape');
      await page.waitForTimeout(400);
    }

    // 2. Submit a prompt so the conversation has real tokens/metrics
    await app.submitPromptViaEnter('Explain sparse MoE expert routing.');
    await expect(app.turnStatsButtons.first()).toBeAttached();
    await page.waitForTimeout(500);

    // 3. Tap the user prompt bubble to reveal its action bar, then open Fullscreen Markdown View
    const userBubble = app.semanticsNode(/^Explain sparse MoE expert routing\.$/i);
    if (await userBubble.isVisible()) {
      await userBubble.click();
      await page.waitForTimeout(400);
    }
    const fullscreenMdBtn = page.getByRole('button', { name: /Open Fullscreen Markdown View/i }).first();
    if (await fullscreenMdBtn.isVisible()) {
      await fullscreenMdBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_02_markdown_fullscreen_modal.png`,
        fullPage: false,
      });
      const closeMdBtn = page.getByRole('button', { name: /Close/i }).first();
      if (await closeMdBtn.isVisible()) {
        await closeMdBtn.click();
      } else {
        await page.keyboard.press('Escape');
      }
      await page.waitForTimeout(400);
    }

    // 4. Open RenameConversationDialog from the conversation rail item quick rename button
    const renameBtn = page.getByRole('button', { name: /^Rename( Conversation)?$/i }).first();
    if (await renameBtn.isVisible()) {
      await renameBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_03_rename_conversation_dialog.png`,
        fullPage: false,
      });
      await page.keyboard.press('Escape');
      await page.waitForTimeout(400);
    }

    // 5. Open Conversation Options context menu -> Details & Metrics
    const convOptionsBtn = page.getByRole('button', { name: /Conversation options/i }).first();
    if (await convOptionsBtn.isVisible()) {
      await convOptionsBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_04a_conversation_context_menu.png`,
        fullPage: false,
      });
      const detailsMenuItem = page.getByRole('menuitem', { name: /Details & Metrics/i })
        .or(app.semanticsNode(/Details & Metrics/i))
        .first();
      if (await detailsMenuItem.isVisible()) {
        await detailsMenuItem.click();
        await page.waitForTimeout(700);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass34_04b_conversation_details_dialog.png`,
          fullPage: false,
        });
        await page.keyboard.press('Escape');
        await page.waitForTimeout(400);
      } else {
        await page.keyboard.press('Escape');
        await page.waitForTimeout(400);
      }
    }

    // 6. Switch to Telemetry workbench (Ctrl+6), enable telemetry switch, scroll down to inspect MoE Heatmap & Routing Ribbon, and open TraceExportDialog
    await page.keyboard.press('Control+6');
    await page.waitForTimeout(700);
    const telemetrySwitch = page.getByRole('switch').first();
    if (await telemetrySwitch.isVisible()) {
      await telemetrySwitch.click();
      await page.waitForTimeout(700);
      await page.mouse.move(1100, 400);
      await page.mouse.wheel(0, 1400);
      await page.waitForTimeout(500);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_05a_telemetry_scrolled_moe_cards.png`,
        fullPage: false,
      });
      const exportTraceBtn = page.getByRole('button', { name: /Export Trace/i }).first();
      if (await exportTraceBtn.isVisible()) {
        await exportTraceBtn.click();
        await page.waitForTimeout(700);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass34_05_trace_export_dialog.png`,
          fullPage: false,
        });
        await page.keyboard.press('Escape');
        await page.waitForTimeout(400);
      }
    }

    // 7. Tap FerrisLM Mascot 3 times in quick succession to open FerrisGamePortalOverlay
    const ferrisMascotBtn = page.getByRole('button', { name: /FerrisLM Mascot/i }).first();
    if (await ferrisMascotBtn.isVisible()) {
      await ferrisMascotBtn.click();
      await page.waitForTimeout(80);
      await ferrisMascotBtn.click();
      await page.waitForTimeout(80);
      await ferrisMascotBtn.click();
    } else {
      await page.mouse.click(24, 28);
      await page.waitForTimeout(80);
      await page.mouse.click(24, 28);
      await page.waitForTimeout(80);
      await page.mouse.click(24, 28);
    }
    await page.waitForTimeout(800);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass34_06a_ferris_portal_cozy.png`,
      fullPage: false,
    });

    const reefTab = app.semanticsNode(/^Reef$/i);
    if (await reefTab.isVisible()) {
      await reefTab.dispatchEvent('click');
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_06b_ferris_portal_reef.png`,
        fullPage: false,
      });
    }

    const arcadeTab = app.semanticsNode(/^Arcade$/i);
    if (await arcadeTab.isVisible()) {
      await arcadeTab.dispatchEvent('click');
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_06c_ferris_portal_arcade.png`,
        fullPage: false,
      });
    }

    const battleTab = app.semanticsNode(/^Battle$/i);
    if (await battleTab.isVisible()) {
      await battleTab.dispatchEvent('click');
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_06d_ferris_portal_battle.png`,
        fullPage: false,
      });

      const mapSubTab = app.semanticsNode(/^MAP$/i);
      if (await mapSubTab.isVisible()) {
        await mapSubTab.dispatchEvent('click');
        await page.waitForTimeout(500);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass40_01_pocket_map.png`,
          fullPage: false,
        });
      }
      const dexSubTab = app.semanticsNode(/^DEX$/i);
      if (await dexSubTab.isVisible()) {
        await dexSubTab.dispatchEvent('click');
        await page.waitForTimeout(500);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass40_02_pocket_dex.png`,
          fullPage: false,
        });
      }
      const specsSubTab = app.semanticsNode(/^SPECS$/i);
      if (await specsSubTab.isVisible()) {
        await specsSubTab.dispatchEvent('click');
        await page.waitForTimeout(500);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass40_03_pocket_specs.png`,
          fullPage: false,
        });
      }
      const centerSubTab = app.semanticsNode(/^CENTER$/i);
      if (await centerSubTab.isVisible()) {
        await centerSubTab.dispatchEvent('click');
        await page.waitForTimeout(500);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass40_04_pocket_center.png`,
          fullPage: false,
        });
      }
      const martSubTab = app.semanticsNode(/^MART$/i);
      if (await martSubTab.isVisible()) {
        await martSubTab.dispatchEvent('click');
        await page.waitForTimeout(500);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass40_05_pocket_mart.png`,
          fullPage: false,
        });
      }
    }

    const styleTab = app.semanticsNode(/^Style$/i);
    if (await styleTab.isVisible()) {
      await styleTab.dispatchEvent('click');
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_06e_ferris_portal_style.png`,
        fullPage: false,
      });

      const storeBtn = page.getByRole('button', { name: /^Store$/i }).first();
      if (await storeBtn.isVisible()) {
        await storeBtn.click();
        await page.waitForTimeout(400);
      }
      const vaultBtn = page.getByRole('button', { name: /^Vault/i }).first();
      if (await vaultBtn.isVisible()) {
        await vaultBtn.click();
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass34_06i_ferris_vault_dialog.png`,
          fullPage: false,
        });
        await page.keyboard.press('Escape');
        await page.waitForTimeout(400);
      }
    }

    // 8. Open Daily Quests, Logbook, and Reef Research Lab modals inside FerrisGamePortalOverlay
    const dailyQuestsBtn = page.getByRole('button', { name: /Daily Quests/i }).first();
    if (await dailyQuestsBtn.isVisible()) {
      await dailyQuestsBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_06f_ferris_daily_quests_dialog.png`,
        fullPage: false,
      });
      await page.keyboard.press('Escape');
      await page.waitForTimeout(400);
    }

    const logbookBtn = page.getByRole('button', { name: /Logbook|Achievements/i }).first();
    if (await logbookBtn.isVisible()) {
      await logbookBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_06g_ferris_logbook_dialog.png`,
        fullPage: false,
      });
      await page.keyboard.press('Escape');
      await page.waitForTimeout(400);
    }

    const researchBtn = page.getByRole('button', { name: /Research|Sparks/i }).first();
    if (await researchBtn.isVisible()) {
      await researchBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass34_06h_ferris_reef_research_dialog.png`,
        fullPage: false,
      });
      await page.keyboard.press('Escape');
      await page.waitForTimeout(400);
    }
  });

  test('exercises Workspace Add File/Folder/Wget Dialogs, Studio New Script & Fullscreen, and Settings Search', async ({
    page,
  }) => {
    test.setTimeout(90_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp('/');
    await page.waitForTimeout(700);

    // 1. Open Project Files '+' menu -> New File, New Folder, Fetch Webpage (wget)
    const addFileBtn = page.getByRole('button', { name: /Add to workspace/i }).first();
    if (await addFileBtn.isVisible()) {
      await addFileBtn.click();
      await page.waitForTimeout(500);
      const newFileItem = page.getByRole('menuitem', { name: /New File|Add File/i })
        .or(app.semanticsNode(/New File|Add File/i))
        .first();
      if (await newFileItem.isVisible()) {
        await newFileItem.click();
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass38_01_new_workspace_file_dialog.png`,
          fullPage: false,
        });
        await page.keyboard.press('Escape');
        await page.waitForTimeout(400);
      }
    }

    if (await addFileBtn.isVisible()) {
      await addFileBtn.click();
      await page.waitForTimeout(500);
      const newFolderItem = page.getByRole('menuitem', { name: /New Folder/i })
        .or(app.semanticsNode(/New Folder/i))
        .first();
      if (await newFolderItem.isVisible()) {
        await newFolderItem.click();
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass38_02_new_workspace_folder_dialog.png`,
          fullPage: false,
        });
        await page.keyboard.press('Escape');
        await page.waitForTimeout(400);
      }
    }

    if (await addFileBtn.isVisible()) {
      await addFileBtn.click();
      await page.waitForTimeout(500);
      const wgetItem = page.getByRole('menuitem', { name: /Fetch Webpage|wget|Import URL/i })
        .or(app.semanticsNode(/Fetch Webpage|wget|Import URL/i))
        .first();
      if (await wgetItem.isVisible()) {
        await wgetItem.click();
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass38_03_fetch_webpage_wget_dialog.png`,
          fullPage: false,
        });
        await page.keyboard.press('Escape');
        await page.waitForTimeout(400);
      }
    }

    // 2. Switch to Studio (Ctrl+1), click New Script, and open Full screen Studio
    await page.keyboard.press('Control+1');
    await page.waitForTimeout(600);
    const newScriptBtn = page.getByRole('button', { name: /New Script/i }).first();
    if (await newScriptBtn.isVisible()) {
      await newScriptBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass38_04_studio_new_script.png`,
        fullPage: false,
      });
      const fullScreenBtn = page.getByRole('button', { name: /Full screen|Open full screen/i }).first();
      if (await fullScreenBtn.isVisible()) {
        await fullScreenBtn.click();
        await page.waitForTimeout(700);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass38_05_studio_fullscreen.png`,
          fullPage: false,
        });
      }
    }

    // 3. Navigate to Settings and search 'sandbox' in Settings search bar
    await page.getByRole('button', { name: /Settings Tab 4 of 4/i }).click();
    await page.waitForTimeout(700);
    const settingsSearch = page.getByRole('textbox', { name: /Search settings/i }).first();
    if (await settingsSearch.isVisible()) {
      await settingsSearch.click();
      await page.waitForTimeout(150);
      await settingsSearch.click();
      await page.waitForTimeout(100);
      await page.keyboard.type('sandbox', { delay: 30 });
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass38_06_settings_search_results.png`,
        fullPage: false,
      });
    }
  });
});
