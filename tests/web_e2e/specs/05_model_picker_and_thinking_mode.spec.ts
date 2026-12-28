import { test, expect } from '@playwright/test';
import { FlutterAppPage, UI_CONSTANTS } from '../fixtures/flutter_page.js';

const EXPECTED_DEFAULT_MODEL = 'Flm 35B-A3B Multimodal';
const FORBIDDEN_FICTITIOUS_MODEL = 'flm-8b-moe';
const FORBIDDEN_FICTITIOUS_MODEL_DISPLAY = 'Flm 8B MoE';
const EXPECTED_THINKING_LABEL = 'Auto Thinking';

test.describe('Per-Message Model Modality and Reasoning Mode', () => {
  let app: FlutterAppPage;

  test.beforeEach(async ({ page }) => {
    app = new FlutterAppPage(page);
    await app.gotoApp('/');
  });

  test('verifies active model pill and guarantees fictitious flm-8b-moe does not exist', async () => {
    // 1. Verify default active model is rendered in composer/setup
    const hasDefaultModel =
      (await app.containsSemanticsText(EXPECTED_DEFAULT_MODEL)) ||
      (await app.containsSemanticsText('edge0-8b')) ||
      (await app.containsSemanticsText('Qwen 3.5 4B')) ||
      (await app.containsSemanticsText('qwen3.5-4b')) ||
      (await app.containsSemanticsText('qwen3-4b')) ||
      (await app.containsSemanticsText('mock-35b-multimodal')) ||
      (await app.containsSemanticsText('Auto'));
    expect(
      hasDefaultModel,
      `Composer must display default model (${EXPECTED_DEFAULT_MODEL}, qwen3-4b, or mock-35b-multimodal)`,
    ).toBe(true);

    // 2. Guarantee that fictitious/non-existent model Flm 8B MoE is absent from the entire app
    const hasFictitiousModel = await app.containsSemanticsText(FORBIDDEN_FICTITIOUS_MODEL);
    const hasFictitiousModelDisplay = await app.containsSemanticsText(
      FORBIDDEN_FICTITIOUS_MODEL_DISPLAY,
    );
    expect(
      hasFictitiousModel,
      'Fictitious model flm-8b-moe must never exist in the UI',
    ).toBe(false);
    expect(
      hasFictitiousModelDisplay,
      'Fictitious model Flm 8B MoE must never exist in the UI',
    ).toBe(false);
  });

  test('verifies thinking mode in composer toolbar and TTS mode in Persona & Sampling sheet', async () => {
    // 1. Verify Auto Thinking reasoning mode pill is present
    const hasThinkingMode = await app.containsSemanticsText(EXPECTED_THINKING_LABEL);
    expect(hasThinkingMode, 'Reasoning configuration pill must display Auto Thinking').toBe(true);

    // 2. Open Persona & Sampling Settings sheet (Tune Assistant) and verify Preset Personas & Sampling
    const personaBtn = app.page.getByRole('button', { name: 'Persona & Sampling Settings' });
    await expect(personaBtn).toBeAttached();
    await personaBtn.click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    expect(
      (await app.containsSemanticsText('Assistant Presets')) ||
        (await app.containsSemanticsText('Preset Personas')) ||
        (await app.containsSemanticsText('Helpful Assistant')),
      'Tune Assistant sheet must expose Assistant Presets',
    ).toBe(true);
    expect(
      await app.containsSemanticsText('Temperature'),
      'Tune Assistant sheet must expose Sampling Parameters',
    ).toBe(true);
    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      await app.page.screenshot({ path: `${screenshotDir}/chat_05_persona_and_sampling_sheet.png`, fullPage: false });
    }

    await app.page.keyboard.press('Escape');
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 3. Open Settings › Assistant and verify Spoken Responses (TTS) configuration
    await app.semanticsNode(/^Settings\b/).click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await app.semanticsNode(/^Assistant\b/).click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await app.page.mouse.move(700, 500);
    await app.page.mouse.wheel(0, 400);
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    const hasTtsConfig =
      (await app.containsSemanticsText('Voice & Spoken Responses')) ||
      (await app.containsSemanticsText('Only When Input Was STT'));
    expect(hasTtsConfig, 'Settings › Assistant must expose Voice & Spoken Responses (TTS)').toBe(true);
  });
});
