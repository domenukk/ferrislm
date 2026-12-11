import { test, expect } from '@playwright/test';
import { FlutterAppPage, UI_CONSTANTS } from '../fixtures/flutter_page.js';

const STATS_PROMPT = 'Synthesize a breakdown of MoE routing efficiency.';
const EXPECTED_MODEL_HEADER = 'Model Checkpoint';
const EXPECTED_QUANT_HEADER = 'Weights Quantization';
const EXPECTED_HEATMAP_HEADER = 'Active MoE Experts Heatmap';
const EXPECTED_LAYER_BREAKDOWN = 'Per-Layer Execution Latency Breakdown';
const EXPECTED_RAM_PEAK = 'RAM Peak';
const EXPECTED_VRAM_PEAK = 'VRAM Peak';

test.describe('Turn Statistics and MoE Introspection Modal', () => {
  let app: FlutterAppPage;

  test.beforeEach(async ({ page }) => {
    app = new FlutterAppPage(page);
    await app.gotoApp('/');
  });

  test('opens Turn Statistics modal and inspects MoE heatmap and layer latencies', async () => {
    // 1. Submit prompt and await completion
    await app.submitPromptViaEnter(STATS_PROMPT);
    await expect(app.turnStatsButtons.first()).toBeAttached();

    // 2. Click Turn Statistics on the completed assistant turn
    await app.turnStatsButtons.first().click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 3. Verify introspection modal contains all nerdy metrics
    const hasModelHeader = await app.containsSemanticsText(EXPECTED_MODEL_HEADER);
    expect(hasModelHeader, 'Modal must display model checkpoint name').toBe(true);

    const hasQuantHeader = await app.containsSemanticsText(EXPECTED_QUANT_HEADER);
    expect(hasQuantHeader, 'Modal must display weights quantization').toBe(true);

    const hasHeatmap = await app.containsSemanticsText(EXPECTED_HEATMAP_HEADER);
    expect(hasHeatmap, 'Modal must display 2D MoE active experts heatmap').toBe(true);

    const hasLayerBreakdown = await app.containsSemanticsText(EXPECTED_LAYER_BREAKDOWN);
    expect(hasLayerBreakdown, 'Modal must display per-layer execution latencies').toBe(true);

    const hasRamPeak = await app.containsSemanticsText(EXPECTED_RAM_PEAK);
    expect(hasRamPeak, 'Modal must display RAM peak (VmHWM)').toBe(true);

    const hasVramPeak = await app.containsSemanticsText(EXPECTED_VRAM_PEAK);
    expect(hasVramPeak, 'Modal must display VRAM peak').toBe(true);
    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      await app.page.screenshot({ path: `${screenshotDir}/chat_04_turn_nerd_stats_modal.png`, fullPage: false });
    }

    // 4. Press Escape to dismiss the modal bottom sheet
    await app.page.keyboard.press('Escape');
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 5. Verify modal closed
    const hasHeatmapAfterDismiss = await app.containsSemanticsText(EXPECTED_HEATMAP_HEADER);
    expect(hasHeatmapAfterDismiss, 'Modal must close after pressing Escape').toBe(false);
  });
});
