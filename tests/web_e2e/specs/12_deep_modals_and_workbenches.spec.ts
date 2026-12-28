import fs from "node:fs";
import path from "node:path";
import { test, expect } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

const SCREENSHOT_DIR =
  process.env.SCREENSHOT_DIR || path.resolve(process.cwd(), "test-results/screenshots");
if (!fs.existsSync(SCREENSHOT_DIR)) {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
}

async function captureViewport(
  page: import("@playwright/test").Page,
  fileName: string,
): Promise<void> {
  await page.screenshot({
    path: `${SCREENSHOT_DIR}/${fileName}`,
    fullPage: false,
  });
}

test.describe("Deep Modals, Command Palette, Context Inspector, File Editor, Training Studio, LoRA & MCP", () => {
  test("exercises Command Palette, Context Window Inspector, File Preview Editor, and Export Dialog", async ({
    page,
  }) => {
    test.setTimeout(90_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    // 1. Open Desktop Command Palette via status bar pill or Ctrl+K
    const paletteBtn = app.semanticsNode(/Ctrl\+K Palette|Open Desktop Command Palette/i);
    if (await paletteBtn.isVisible()) {
      await paletteBtn.dispatchEvent("click");
    } else {
      await page.keyboard.press("Control+k");
    }
    await page.waitForTimeout(800);
    await page.mouse.move(640, 400);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass5_01_command_palette.png`,
      fullPage: false,
    });
    await page.keyboard.press("Escape");
    await page.waitForTimeout(500);

    // 2. Open Context Window Inspector sheet from status bar or composer
    const ctxBtn = app.semanticsButton(
      /Click to inspect context window|Context window budget usage/i,
    );
    if (await ctxBtn.isVisible()) {
      await ctxBtn.dispatchEvent("click");
      await page.waitForTimeout(800);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass5_02_context_inspector.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }

    // 3. Click compute_kernel.wgsl in Project Files right pane -> opens File Preview, Edit, and Run eval_pipeline.py
    const wgslTile = page.getByRole("button", { name: /compute_kernel\.wgsl/i }).first();
    if (await wgslTile.isVisible()) {
      await wgslTile.dispatchEvent("click");
      await page.waitForTimeout(800);
      const previewTab = app.semanticsNode(/^Preview$/i);
      if (await previewTab.isVisible()) {
        await previewTab.dispatchEvent("click");
        await page.waitForTimeout(500);
      }
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass5_03_file_preview_editor.png`,
        fullPage: false,
      });
      const editTab = app.semanticsNode(/^Edit$/i);
      if (await editTab.isVisible()) {
        await editTab.dispatchEvent("click");
        await page.waitForTimeout(500);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass5_03a_file_inline_edit.png`,
          fullPage: false,
        });
      }
      const backFilesBtn = page.getByRole("button", { name: /^Files$/i }).first();
      if (await backFilesBtn.isVisible()) {
        await backFilesBtn.click();
        await page.waitForTimeout(500);
      }
    }
    const runEvalBtn = page
      .getByRole("button", { name: /Run Script \(eval_pipeline\.py\)/i })
      .first();
    if (await runEvalBtn.isVisible()) {
      await runEvalBtn.dispatchEvent("click");
      await page.waitForTimeout(1200);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass5_03b_file_console_executed.png`,
        fullPage: false,
      });
    }

    // 3b. Open SlashCommandsSheet via '/' button in composer
    const slashBtn = page.getByRole("button", { name: /Slash commands/i }).first();
    if (await slashBtn.isVisible()) {
      await slashBtn.click();
      await page.waitForTimeout(700);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass5_03c_slash_commands_sheet.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }

    // 4. Submit a prompt and open Export / Share Conversation dialog
    await app.submitPromptViaEnter("Summarize zero-copy safetensors mmap alignment.");
    await expect(app.turnStatsButtons.first()).toBeAttached();
    const shareBtn = page.getByRole("button", { name: /Share|Export/i }).first();
    if (await shareBtn.isVisible()) {
      await shareBtn.click();
      await page.waitForTimeout(800);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass5_04_export_dialog.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }
  });

  test("exercises LoRA Adapters, Training & Distillation Studio, Add MCP Server, and Live MCP Traffic Inspector", async ({
    page,
  }) => {
    test.setTimeout(90_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    // 1. Navigate to Settings -> Models & Backend
    await app.semanticsNode(/^Settings\b/).click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await app.semanticsNode(/^Models & Backend\b/).dispatchEvent("click");
    await page.waitForTimeout(800);

    // 2. Open LoRA Adapters screen
    const loraBtn = app.semanticsButton(/LoRA Adapters/i);
    if (await loraBtn.isVisible()) {
      await loraBtn.dispatchEvent("click");
      await page.waitForTimeout(800);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass5_05_lora_adapters.png`,
        fullPage: false,
      });
      const backBtn = page.getByRole("button", { name: /Back/i }).first();
      if (await backBtn.isVisible()) {
        await backBtn.click();
      } else {
        await page.keyboard.press("Escape");
      }
      await page.waitForTimeout(600);
    }

    // 3. Open Training & Distillation Studio sheet
    const trainBtn = app.semanticsButton(/Training & Distillation Studio/i);
    if (await trainBtn.isVisible()) {
      await trainBtn.dispatchEvent("click");
      await page.waitForTimeout(800);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass5_06_training_studio.png`,
        fullPage: false,
      });
      const qloraTab = app.semanticsNode(/QLoRA|Fine-Tune/i);
      if (await qloraTab.isVisible()) {
        await qloraTab.dispatchEvent("click");
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass5_06b_training_studio_qlora.png`,
          fullPage: false,
        });
      }
      const startTrainBtn = page.getByRole("button", { name: /Start Training/i }).first();
      if (await startTrainBtn.isVisible()) {
        if (await startTrainBtn.isEnabled()) {
          await startTrainBtn.click();
          await page.waitForTimeout(700);
          await page.screenshot({
            path: `${SCREENSHOT_DIR}/pass5_06c_training_studio_started.png`,
            fullPage: false,
          });
        } else {
          await expect(startTrainBtn).toBeDisabled();
        }
      }
      await page.keyboard.press("Escape");
      await page.waitForTimeout(600);
    }

    // 4. Switch to Settings -> Tools & Agents -> Add MCP Server & Live MCP Traffic Inspector
    const toolsNav = app.semanticsNode(/^Tools & Agents\b/);
    if (await toolsNav.isVisible()) {
      await toolsNav.dispatchEvent("click");
      await page.waitForTimeout(800);

      const addMcpBtn = app.semanticsButton(/Add MCP Server/i);
      if (await addMcpBtn.isVisible()) {
        await addMcpBtn.dispatchEvent("click");
        await page.waitForTimeout(800);
        await page.mouse.move(640, 400);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass5_07_add_mcp_server_dialog.png`,
          fullPage: false,
        });
        await page.keyboard.press("Escape");
        await page.waitForTimeout(600);
      }

      const trafficTab = app.semanticsNode(/Live MCP JSON-RPC Traffic Inspector/i);
      if (await trafficTab.isVisible()) {
        await trafficTab.dispatchEvent("click");
        await page.waitForTimeout(800);
        await page.mouse.move(640, 400);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass5_08_mcp_traffic_inspector.png`,
          fullPage: false,
        });
      }
    }
  });

  test("exercises Inline Code Block Run, Timeline & Checkpoints, Studio Workbench, and Mobile/Tablet Viewports", async ({
    page,
  }) => {
    test.setTimeout(90_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    // 1. Submit prompt and click Run on inline code block in assistant response
    await app.submitPromptViaEnter("Summarize zero-copy safetensors mmap alignment.");
    await expect(app.turnStatsButtons.first()).toBeAttached();
    await page.waitForTimeout(600);

    const inlineRunBtn = page.getByRole("button", { name: /^Run$/i }).first();
    if (await inlineRunBtn.isVisible()) {
      await inlineRunBtn.click();
      await page.waitForTimeout(900);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass7_01_inline_code_run.png`,
        fullPage: false,
      });
    }

    // 2. Open Confirm Rewind dialog from top AppBar, capture screenshot, then close it
    const rewindBtn = app.semanticsNode(/^Timeline\b/i);
    if (await rewindBtn.isVisible()) {
      await rewindBtn.dispatchEvent("click");
      await page.waitForTimeout(700);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass7_02a_confirm_rewind_dialog.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }

    // 3. Switch right workbench to Timeline tab (Ctrl+4), Diffs tab (Ctrl+3), and Telemetry tab (Ctrl+6)
    await page.keyboard.press("Control+4");
    await page.waitForTimeout(800);
    await page.mouse.move(640, 400);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass7_02_timeline_workbench.png`,
      fullPage: false,
    });

    await page.keyboard.press("Control+3");
    await page.waitForTimeout(800);
    await page.mouse.move(640, 400);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass7_03_diffs_workbench.png`,
      fullPage: false,
    });

    await page.keyboard.press("Control+6");
    await page.waitForTimeout(800);
    await page.mouse.move(640, 400);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass7_04_telemetry_workbench.png`,
      fullPage: false,
    });

    // Enable Telemetry switch in right workbench and capture live telemetry HUD
    const telemetrySwitch = page.getByRole("switch").first();
    if (await telemetrySwitch.isVisible()) {
      await telemetrySwitch.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass8_01_telemetry_enabled.png`,
        fullPage: false,
      });
    }

    // Switch right workbench to Studio (Ctrl+1), create a New Note, and then switch to Agents (Ctrl+5)
    await page.keyboard.press("Control+1");
    await page.waitForTimeout(700);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass8_02_studio_workbench.png`,
      fullPage: false,
    });
    const newNoteBtn = page.getByRole("button", { name: /New Note/i }).first();
    if (await newNoteBtn.isVisible()) {
      await newNoteBtn.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass8_02b_studio_note_opened.png`,
        fullPage: false,
      });
    }

    await page.keyboard.press("Control+5");
    await page.waitForTimeout(700);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass8_03_agents_workbench.png`,
      fullPage: false,
    });

    // 4. Switch to Tablet viewport (768x1024) and Mobile viewport (390x844)
    await page.setViewportSize({ width: 768, height: 1024 });
    await page.waitForTimeout(800);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass7_04b_tablet_chat.png`,
      fullPage: false,
    });

    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(800);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass7_05_mobile_chat.png`,
      fullPage: false,
    });

    // Navigate mobile bottom nav tabs: Agents (x=145, y=810), Files (x=245, y=810), Settings (x=345, y=810)
    await page.mouse.click(145, 810);
    await page.waitForTimeout(800);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass8_04_mobile_agents.png`,
      fullPage: false,
    });

    await page.mouse.click(245, 810);
    await page.waitForTimeout(800);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass8_05_mobile_files.png`,
      fullPage: false,
    });

    await page.mouse.click(345, 810);
    await page.waitForTimeout(800);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass8_06_mobile_settings.png`,
      fullPage: false,
    });
  });

  test("exercises Persona Sheet, Model Benchmark Studio, Settings Pages, Export/Import State, Onboarding Wizard, and Agents REPL", async ({
    page,
  }) => {
    test.setTimeout(90_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    // 1. Open Persona / TuneAssistantSheet from Chat AppBar
    const personaBtn = page.getByRole("button", { name: /Persona|Tune Assistant/i }).first();
    if (await personaBtn.isVisible()) {
      await personaBtn.click();
      await page.waitForTimeout(700);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_01_persona_sheet.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }

    // 2. Open Telemetry workbench (Ctrl+6) -> Benchmark Model -> Run Benchmark
    await page.keyboard.press("Control+6");
    await page.waitForTimeout(600);
    const benchBtn = page.getByRole("button", { name: /Benchmark Model/i }).first();
    if ((await benchBtn.isVisible()) && (await benchBtn.isEnabled())) {
      await benchBtn.click();
      await page.waitForTimeout(700);
      await page.mouse.move(640, 400);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_02_benchmark_studio.png`,
        fullPage: false,
      });
      const runBenchBtn = page.getByRole("button", { name: /Run Benchmark/i }).first();
      if (await runBenchBtn.isVisible()) {
        await runBenchBtn.click();
        await page.waitForTimeout(1600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass12_02b_benchmark_completed.png`,
          fullPage: false,
        });
      }
      const closeBenchBtn = page.getByRole("button", { name: /Close|Back/i }).first();
      if (await closeBenchBtn.isVisible()) {
        await closeBenchBtn.click();
      } else {
        await page.keyboard.press("Escape");
      }
      await page.waitForTimeout(500);
    }

    // 3. Navigate to Agents & Tasks screen -> Schedule a Script dialog, Quick Script Run, and REPL subtab
    await page.getByRole("button", { name: /Agents Tab 2 of 4/i }).click();
    await page.waitForTimeout(800);
    const schedBtn = page.getByRole("button", { name: /Schedule a Script|New Task/i }).first();
    if (await schedBtn.isVisible()) {
      await schedBtn.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_03_schedule_script_dialog.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }
    const quickRunBtn = page.getByRole("button", { name: /Run Script|^Run$/i }).first();
    if (await quickRunBtn.isVisible()) {
      await quickRunBtn.click();
      await page.waitForTimeout(800);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_03b_agents_quick_run.png`,
        fullPage: false,
      });
    }
    const replSubTab = app.semanticsNode(/Shell & Python REPL|^REPL$/i);
    if (await replSubTab.isVisible()) {
      await replSubTab.dispatchEvent("click");
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_03c_agents_repl.png`,
        fullPage: false,
      });
      const jjStatusStarter = page.getByRole("button", { name: /jj status/i }).first();
      if (await jjStatusStarter.isVisible()) {
        await jjStatusStarter.click();
        await page.waitForTimeout(700);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass12_03d_agents_repl_executed.png`,
          fullPage: false,
        });
      }
    }

    // 4. Navigate to Settings -> Assistant, Security & Privacy, Developer, Export/Import State, and Setup Wizard
    await page.getByRole("button", { name: /Settings Tab 4 of 4/i }).click();
    await page.waitForTimeout(800);

    const assistantNav = app.semanticsNode(/^Assistant\b/);
    if (await assistantNav.isVisible()) {
      await assistantNav.dispatchEvent("click");
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_04_settings_assistant.png`,
        fullPage: false,
      });
    }

    const securityNav = app.semanticsNode(/^Security & Privacy\b/);
    if (await securityNav.isVisible()) {
      await securityNav.dispatchEvent("click");
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_05_settings_security.png`,
        fullPage: false,
      });
    }

    const devNav = app.semanticsNode(/^Developer\b/);
    if (await devNav.isVisible()) {
      await devNav.dispatchEvent("click");
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_06_settings_developer.png`,
        fullPage: false,
      });
    }

    const exportStateBtn = page.getByRole("button", { name: /Export.*Import|State/i }).first();
    if (await exportStateBtn.isVisible()) {
      await exportStateBtn.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_07_state_export_import.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }

    const setupBtn = page.getByRole("button", { name: /Setup/i }).first();
    if (await setupBtn.isVisible()) {
      await setupBtn.click();
      await page.waitForTimeout(800);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass12_08_onboarding_wizard.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }
  });

  test("exercises Appearance Themes (Light & Lights Out), Manage Models, Hugging Face Hub, Add Remote Model, and Workspaces Modal", async ({
    page,
  }) => {
    test.setTimeout(90_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");
    await page.waitForTimeout(800);

    // 1. Open Project Files switcher modal ('Project Files' header button in right workbench)
    const wsSwitcher = page.getByRole("button", { name: /Project Files/i }).first();
    if (await wsSwitcher.isVisible()) {
      await wsSwitcher.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass14_01_workspaces_modal.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }

    // 1b. Open Project Files '+' Add menu and 'Clone Repo / SSH Keys…' sheet
    const addFileBtn = page.getByRole("button", { name: /Add to workspace/i }).first();
    if (await addFileBtn.isVisible()) {
      await addFileBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass16_01_workspace_add_menu.png`,
        fullPage: false,
      });
      const cloneMenuItem = page
        .getByRole("menuitem", { name: /Clone Repo/i })
        .or(page.getByRole("button", { name: /Clone Repo/i }))
        .first();
      if (await cloneMenuItem.isVisible()) {
        await cloneMenuItem.click();
        await page.waitForTimeout(700);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass16_01b_ssh_clone_sheet.png`,
          fullPage: false,
        });
        const genKeyBtn = page.getByRole("button", { name: /Generate Ed25519 Key/i }).first();
        if (await genKeyBtn.isVisible()) {
          await genKeyBtn.click();
          await page.waitForTimeout(600);
        }
        const cloneRepoBtn = page.getByRole("button", { name: /Clone Repository/i }).first();
        if (await cloneRepoBtn.isVisible()) {
          await cloneRepoBtn.click();
          await page.waitForTimeout(600);
        }
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass16_01c_ssh_generated_and_cloned.png`,
          fullPage: false,
        });
      }
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }

    // 2. Navigate to Settings -> Appearance and test Light & Lights Out themes
    await page.getByRole("button", { name: /Settings Tab 4 of 4/i }).click();
    await page.waitForTimeout(800);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass14_02_settings_appearance_dark.png`,
      fullPage: false,
    });

    const lightThemeChip = page.getByRole("checkbox", { name: /^Light$/i }).first();
    if (await lightThemeChip.isVisible()) {
      await lightThemeChip.dispatchEvent("click");
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass14_02b_settings_appearance_light.png`,
        fullPage: false,
      });
    }

    const lightsOutChip = page.getByRole("checkbox", { name: /Lights Out/i }).first();
    if (await lightsOutChip.isVisible()) {
      await lightsOutChip.dispatchEvent("click");
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass14_02c_settings_appearance_lights_out.png`,
        fullPage: false,
      });
    }

    const darkThemeChip = page.getByRole("checkbox", { name: /^Dark$/i }).first();
    if (await darkThemeChip.isVisible()) {
      await darkThemeChip.dispatchEvent("click");
      await page.waitForTimeout(500);
    }

    // 3. Open Manage Models from Settings AppBar -> Installed & Pinned, Hugging Face Hub, Add Remote Model
    const manageModelsBtn = page.getByRole("button", { name: /^Model Management$/i }).first();
    if (await manageModelsBtn.isVisible()) {
      await manageModelsBtn.click();
      await page.waitForTimeout(800);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass14_03_manage_models_installed.png`,
        fullPage: false,
      });

      const addRemoteBtn = page.getByRole("button", { name: /Add Remote Model/i }).first();
      if (await addRemoteBtn.isVisible()) {
        await addRemoteBtn.dispatchEvent("click");
        await page.waitForTimeout(700);
        const probeBtn = page.getByRole("button", { name: /^Probe$/i }).first();
        if (await probeBtn.isVisible()) {
          await probeBtn.click();
          await page.waitForTimeout(400);
        }
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass14_04_add_remote_model_dialog.png`,
          fullPage: false,
        });
        const cancelRemoteBtn = page.getByRole("button", { name: /^Cancel$/i }).first();
        if (await cancelRemoteBtn.isVisible()) {
          await cancelRemoteBtn.click();
        } else {
          await page.keyboard.press("Escape");
        }
        await page.waitForTimeout(500);
      }

      const hfTab = page
        .getByRole("checkbox", { name: /Explore Hugging Face Hub/i })
        .or(page.getByRole("button", { name: /Explore Hugging Face Hub/i }))
        .first();
      if (await hfTab.isVisible()) {
        await hfTab.dispatchEvent("click");
        await page.waitForTimeout(800);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass14_05_manage_models_hf_hub.png`,
          fullPage: false,
        });
      }

      // Click Import Local Checkpoint button in Model Management AppBar
      const importLocalBtn = page
        .getByRole("button", { name: /Import Local|Local Checkpoint/i })
        .first();
      if (await importLocalBtn.isVisible()) {
        await importLocalBtn.click();
        await page.waitForTimeout(700);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass16_02_import_local_checkpoint.png`,
          fullPage: false,
        });
        await page.keyboard.press("Escape");
        await page.waitForTimeout(400);
      }
    }

    // 4. Open Mobile Files view (390x844) and test Artifacts Gallery & Checkpoints sub-views
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(700);
    await page.mouse.click(245, 810);
    await page.waitForTimeout(700);

    const galleryBtn = page
      .getByRole("button", { name: /Open Project Artifacts Gallery/i })
      .first();
    if (await galleryBtn.isVisible()) {
      await galleryBtn.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass16_03a_mobile_artifacts_gallery.png`,
        fullPage: false,
      });
      const backToFiles = page.getByRole("button", { name: /Back/i }).first();
      if (await backToFiles.isVisible()) {
        await backToFiles.click();
        await page.waitForTimeout(500);
      }
    }

    const checkpointsBtn = page
      .getByRole("button", { name: /Checkpoints|Snapshots|Timeline/i })
      .first();
    if (await checkpointsBtn.isVisible()) {
      await checkpointsBtn.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass16_03_mobile_checkpoints.png`,
        fullPage: false,
      });
    }
  });

  test("exercises Deep Settings Scroll Views, Turn Introspection Modal, Notification History, State Import/Recover Tabs, and Storage Analyzer", async ({
    page,
  }) => {
    test.setTimeout(90_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");
    await page.waitForTimeout(700);

    // 1. Navigate to Settings -> Models & Backend and scroll through lower cards + Storage Analyzer
    await page.getByRole("button", { name: /Settings Tab 4 of 4/i }).click();
    await page.waitForTimeout(700);
    await app.semanticsNode(/^Models & Backend\b/).dispatchEvent("click");
    await page.waitForTimeout(700);

    await page.mouse.move(760, 400);
    await page.mouse.wheel(0, 700);
    await page.waitForTimeout(600);
    await captureViewport(page, "pass20_01_models_backend_scrolled_mid.png");

    await page.mouse.wheel(0, 900);
    await page.waitForTimeout(600);
    await captureViewport(page, "pass20_02_models_backend_scrolled_bottom.png");

    const storageAnalyzerBtn = page
      .getByRole("button", { name: /Storage.*Analyzer|Manage Storage|Analyze Storage/i })
      .first();
    if (await storageAnalyzerBtn.isVisible()) {
      await storageAnalyzerBtn.dispatchEvent("click");
      await page.waitForTimeout(700);
      await captureViewport(page, "pass20_02b_storage_analyzer.png");
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }

    // 2. Settings -> Tools & Agents scrolled down
    await app.semanticsNode(/^Tools & Agents\b/).dispatchEvent("click");
    await page.waitForTimeout(700);
    await page.mouse.move(760, 400);
    await page.mouse.wheel(0, 800);
    await page.waitForTimeout(600);
    await captureViewport(page, "pass20_03_tools_agents_scrolled.png");

    // 3. Settings -> Security & Privacy scrolled down + Permissions Wizard
    await app.semanticsNode(/^Security & Privacy\b/).dispatchEvent("click");
    await page.waitForTimeout(700);
    const permsWizardBtn = page.getByRole("button", { name: /Permissions Wizard/i }).first();
    if (await permsWizardBtn.isVisible()) {
      await permsWizardBtn.dispatchEvent("click");
      await page.waitForTimeout(700);
      await captureViewport(page, "pass20_04a_permissions_wizard.png");
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }
    await page.mouse.move(760, 400);
    await page.mouse.wheel(0, 800);
    await page.waitForTimeout(600);
    await captureViewport(page, "pass20_04_security_privacy_scrolled.png");

    const allowlistsBtn = app.semanticsNode(/Security, Sandbox & Allowlists/i);
    if (await allowlistsBtn.isVisible()) {
      await allowlistsBtn.dispatchEvent("click");
      await page.waitForTimeout(700);
      await captureViewport(page, "pass22_06_security_allowlists_screen.png");
      const policyBtn = page
        .getByRole("button", { name: /Tool Permissions|Policy|Permission Rules/i })
        .first();
      if (await policyBtn.isVisible()) {
        await policyBtn.dispatchEvent("click");
        await page.waitForTimeout(700);
        await captureViewport(page, "pass22_06b_policy_settings_screen.png");
      }
      const backBtn = page.getByRole("button", { name: /Back/i }).first();
      if (await backBtn.isVisible()) {
        await backBtn.dispatchEvent("click");
        await page.waitForTimeout(600);
      }
    }

    const privacyBtn = app.semanticsNode(/Privacy Statement/i);
    if (await privacyBtn.isVisible()) {
      await privacyBtn.dispatchEvent("click");
      await page.waitForTimeout(700);
      await captureViewport(page, "pass22_07_privacy_statement.png");
      const closePrivacyBtn = page.getByRole("button", { name: /Close|OK|Got it/i }).first();
      if (await closePrivacyBtn.isVisible()) {
        await closePrivacyBtn.click();
      } else {
        await page.keyboard.press("Escape");
      }
      await page.waitForTimeout(500);
    }

    // 4. Settings -> Developer -> Deep Turn Introspection, Notification History, and scrolled view
    await app.semanticsNode(/^Developer\b/).dispatchEvent("click");
    await page.waitForTimeout(700);

    const turnIntrospectBtn = page
      .getByRole("button", { name: /Deep Turn Introspection/i })
      .first();
    if (await turnIntrospectBtn.isVisible()) {
      await turnIntrospectBtn.dispatchEvent("click");
      await page.waitForTimeout(700);
      await captureViewport(page, "pass20_05a_turn_introspection_modal.png");
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }

    const notifHistBtn = page
      .getByRole("button", { name: /Session Notification & Diagnostic History/i })
      .first();
    if (await notifHistBtn.isVisible()) {
      await notifHistBtn.dispatchEvent("click");
      await page.waitForTimeout(700);
      await captureViewport(page, "pass20_05b_notification_history_modal.png");
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }

    await page.mouse.move(760, 400);
    await page.mouse.wheel(0, 800);
    await page.waitForTimeout(600);
    await captureViewport(page, "pass20_05_developer_scrolled.png");

    const jjStorageBtn = page
      .getByRole("button", { name: /Storage & Space Analyzer|Storage, Models & Jujutsu/i })
      .or(app.semanticsNode(/Storage & Space Analyzer/i))
      .first();
    if (await jjStorageBtn.isVisible()) {
      await jjStorageBtn.dispatchEvent("click");
      await page.waitForTimeout(700);
      await captureViewport(page, "pass20_05c_storage_analyzer.png");
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }

    // 5. Open Export / Import App State -> test Export, Import State & Recover & Repair tabs
    const exportStateBtn = page.getByRole("button", { name: /Export.*Import|State/i }).first();
    if (await exportStateBtn.isVisible()) {
      await exportStateBtn.click();
      await page.waitForTimeout(700);
      const runExportBtn = page
        .getByRole("button", { name: /Export State \(\.flmstate\)/i })
        .first();
      if (await runExportBtn.isVisible()) {
        await runExportBtn.click();
        await page.waitForTimeout(500);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass20_06_state_export_executed.png`,
          fullPage: false,
        });
      }
      const importTab = page
        .getByRole("tab", { name: /Import State/i })
        .or(page.getByRole("button", { name: /Import State/i }))
        .first();
      if (await importTab.isVisible()) {
        await importTab.click();
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass20_06a_state_import_tab.png`,
          fullPage: false,
        });
      }
      const recoverTab = page
        .getByRole("tab", { name: /Recover & Repair/i })
        .or(page.getByRole("button", { name: /Recover & Repair/i }))
        .first();
      if (await recoverTab.isVisible()) {
        await recoverTab.click();
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass20_06b_state_recover_tab.png`,
          fullPage: false,
        });
        const runRecoverBtn = page.getByRole("button", { name: /Scan & Recover/i }).first();
        if (await runRecoverBtn.isVisible()) {
          await runRecoverBtn.click();
          await page.waitForTimeout(600);
          await page.screenshot({
            path: `${SCREENSHOT_DIR}/pass20_06c_state_recover_executed.png`,
            fullPage: false,
          });
        }
      }
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }
  });

  test("exercises Multimodal Attachment Sheet, Prompt History Sheet, Search Modal, Shortcuts Help, Quick Entry, Security Allowlists, and Privacy Statement", async ({
    page,
  }) => {
    test.setTimeout(90_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");
    await page.waitForTimeout(700);

    // 1. Open MultimodalAttachmentSheet via 'Attach file' button in Composer
    const attachBtn = page.getByRole("button", { name: /Attach file/i }).first();
    if (await attachBtn.isVisible()) {
      await attachBtn.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass22_01_multimodal_attachment_sheet.png`,
        fullPage: false,
      });
      const addNoteTile = app.semanticsNode(/Add Text \/ Markdown Note/i);
      if (await addNoteTile.isVisible()) {
        await addNoteTile.dispatchEvent("click");
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass22_01b_attach_text_note_dialog.png`,
          fullPage: false,
        });
        const cancelNoteBtn = page.getByRole("button", { name: /^Cancel$/i }).first();
        if (await cancelNoteBtn.isVisible()) {
          await cancelNoteBtn.click();
        } else {
          await page.keyboard.press("Escape");
        }
        await page.waitForTimeout(400);
      }
    }

    if (await attachBtn.isVisible()) {
      await attachBtn.click();
      await page.waitForTimeout(600);
      const selectWsTile = app.semanticsNode(/Select from Workspace/i);
      if (await selectWsTile.isVisible()) {
        await selectWsTile.dispatchEvent("click");
        await page.waitForTimeout(600);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass22_01c_attach_workspace_file_dialog.png`,
          fullPage: false,
        });
        const cancelWsBtn = page.getByRole("button", { name: /^Cancel$/i }).first();
        if (await cancelWsBtn.isVisible()) {
          await cancelWsBtn.click();
        } else {
          await page.keyboard.press("Escape");
        }
        await page.waitForTimeout(400);
      } else {
        await page.keyboard.press("Escape");
        await page.waitForTimeout(400);
      }
    }

    // 2. Submit a prompt, then open StatsPopover, Turn Timestamps, PromptHistorySheet, and Full-Text SearchModal
    await app.submitPromptViaEnter("Explain sparse MoE expert routing.");
    await expect(app.turnStatsButtons.first()).toBeAttached();
    await page.waitForTimeout(500);

    await app.turnStatsButtons.first().click();
    await page.waitForTimeout(700);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass31_01_stats_popover.png`,
      fullPage: false,
    });
    await page.keyboard.press("Escape");
    await page.waitForTimeout(400);

    const timestampsBtn = page.getByRole("button", { name: /Turn Timestamps|Timestamps/i }).first();
    if (await timestampsBtn.isVisible()) {
      await timestampsBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass31_02_turn_timestamps_dialog.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }

    const promptHistBtn = page.getByRole("button", { name: /Browse old prompts|Prompts/i }).first();
    if (await promptHistBtn.isVisible()) {
      await promptHistBtn.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass22_02_prompt_history_sheet.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }

    const searchBtn = page
      .getByRole("button", { name: /Full-Text Search|Search conversations/i })
      .first();
    if (await searchBtn.isVisible()) {
      await searchBtn.click();
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass22_03_search_modal.png`,
        fullPage: false,
      });
      await page.keyboard.type("MoE");
      await page.waitForTimeout(500);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass22_03b_search_modal_results.png`,
        fullPage: false,
      });
      await page.keyboard.press("Escape");
      await page.waitForTimeout(400);
    }

    // 3. Open Keyboard Shortcuts Help (Ctrl+/) and Quick Entry Dialog (Alt+Space)
    await page.keyboard.press("Control+Slash");
    await page.waitForTimeout(700);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass22_04_shortcuts_help_dialog.png`,
      fullPage: false,
    });
    await page.keyboard.press("Escape");
    await page.waitForTimeout(400);

    await page.keyboard.press("Alt+Space");
    await page.waitForTimeout(700);
    await page.screenshot({
      path: `${SCREENSHOT_DIR}/pass22_05_quick_entry_dialog.png`,
      fullPage: false,
    });
    await page.keyboard.press("Escape");
    await page.waitForTimeout(500);

    // 4. Open Agents & Tasks -> Live Activity sub-tab
    await page.getByRole("button", { name: /Agents Tab 2 of 4/i }).click();
    await page.waitForTimeout(700);
    const liveActivitySubTab = app.semanticsNode(/Live Activity|^Activity$/i);
    if (await liveActivitySubTab.isVisible()) {
      await liveActivitySubTab.dispatchEvent("click");
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${SCREENSHOT_DIR}/pass31_03_agents_live_activity.png`,
        fullPage: false,
      });
      const runBgTaskBtn = page.getByRole("button", { name: /^Run$/i }).first();
      if (await runBgTaskBtn.isVisible()) {
        await runBgTaskBtn.click();
        await page.waitForTimeout(800);
        await page.screenshot({
          path: `${SCREENSHOT_DIR}/pass31_03b_agents_live_activity_executed.png`,
          fullPage: false,
        });
      }
    }
  });
});
