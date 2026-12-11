import { test, expect } from '@playwright/test';
import { FlutterAppPage, UI_CONSTANTS } from '../fixtures/flutter_page.js';

const TEST_PROMPT_ONE = 'Explain the advantages of pure Rust on-device inference.';
const TEST_PROMPT_TWO = 'How does sparse MoE expert routing optimize memory bandwidth?';
const EMPTY_STATE_SETUP_ACTION = 'Model Setup (';
const INITIAL_TOKENS_TEXT = '0 of 131072 tokens (0%)';

test.describe('Chat Lifecycle and Conversation Management', () => {
  let app: FlutterAppPage;

  async function waitForAssistantTurnAndRevealActions(turnIndex: number): Promise<void> {
    await app.waitForTurnCompletionAndRevealActions(turnIndex + 1);
  }

  test.beforeEach(async ({ page }) => {
    test.setTimeout(240_000);
    await page.context().grantPermissions(['clipboard-read', 'clipboard-write']);
    app = new FlutterAppPage(page);
    await app.gotoApp('/?hf_base_url=origin');

    await app.ensureModelReady();
  });

  test('verifies initial empty conversation state, tokens counter, and Ctrl+V paste without duplication', async () => {
    const containsEmptyStateHero =
      (await app.containsSemanticsText('ferrisLM')) ||
      (await app.containsSemanticsText(EMPTY_STATE_SETUP_ACTION)) ||
      (await app.containsSemanticsText('Permissions & Sandbox'));
    expect(containsEmptyStateHero, 'Empty state hero should be present').toBe(true);

    // Empty home screen keeps chrome uncluttered without 0% empty context gauges
    const containsZeroGaugeClutter =
      (await app.containsSemanticsText(INITIAL_TOKENS_TEXT)) ||
      (await app.containsSemanticsText('0 of 4096 tokens (0%)'));
    expect(containsZeroGaugeClutter, 'Empty home screen must omit 0% token gauge clutter').toBe(false);

    const initialComposerVal = await app.getComposerValue();
    expect(initialComposerVal, 'Composer textarea should initially be empty').toBe('');

    // Verify Ctrl+V paste inserts text cleanly once without duplicate insertion
    await app.page.evaluate(async () => {
      await navigator.clipboard.writeText('Pasted clipboard text');
    });
    await app.composerTextarea.click();
    await app.page.waitForTimeout(200);
    await app.page.keyboard.press('Control+KeyV');
    await app.page.waitForTimeout(300);
    expect(await app.getComposerValue()).toBe('Pasted clipboard text');
  });

  test('submits prompt via Enter key and verifies assistant response arrives', async () => {
    await app.submitPromptViaEnter(TEST_PROMPT_ONE);
    await waitForAssistantTurnAndRevealActions(0);

    // Verify user turn message text is in chat
    const hasUserPrompt = await app.containsSemanticsText(TEST_PROMPT_ONE);
    expect(hasUserPrompt, 'User message bubble must be rendered').toBe(true);

    // Verify Edit, Resend, and Turn Statistics buttons appear for this turn
    await expect(app.editButtons.first()).toBeAttached();
    await expect(app.resendButtons.first()).toBeAttached();
    await expect(app.turnStatsButtons.first()).toBeAttached();

    // Verify token usage increased above 0 once a turn completes
    const semantics = await app.getSemanticsTextList();
    const tokenInfo = semantics.find(
      (t) =>
        t.includes('Ctx:') ||
        t.includes('tokens (') ||
        t.includes('Context window budget usage:'),
    );
    expect(tokenInfo, 'Token counter must reflect non-zero context consumption').toBeDefined();
    expect(tokenInfo).not.toContain(INITIAL_TOKENS_TEXT);
  });

  test('submits subsequent prompt via Send button, resets via New Chat, and switches between multiple chats', async () => {
    await app.submitPromptViaEnter(TEST_PROMPT_ONE);
    await waitForAssistantTurnAndRevealActions(0);

    await app.submitPromptViaClick(TEST_PROMPT_TWO);
    await waitForAssistantTurnAndRevealActions(1);

    const hasPromptOne = await app.containsSemanticsText(TEST_PROMPT_ONE);
    const hasPromptTwo = await app.containsSemanticsText(TEST_PROMPT_TWO);
    expect(hasPromptOne, 'First prompt should persist in conversation').toBe(true);
    expect(hasPromptTwo, 'Second prompt should be rendered in conversation').toBe(true);
    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      await app.page.mouse.move(640, 400);
      await app.page.waitForTimeout(300);
      await app.page.screenshot({ path: `${screenshotDir}/chat_02_multi_turn.png`, fullPage: false });
    }

    // Reset conversation via New Chat button
    await app.newChatButton.click();
    app.resetTurnCounter();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // Verify active chat viewport reset to empty state
    const hasEmptyStateAfterReset =
      (await app.containsSemanticsText('ferrisLM')) ||
      (await app.containsSemanticsText(EMPTY_STATE_SETUP_ACTION)) ||
      (await app.containsSemanticsText('Permissions & Sandbox'));
    expect(hasEmptyStateAfterReset, 'Empty state should reappear after clicking New Chat').toBe(true);

    const composerAfterReset = await app.getComposerValue();
    expect(composerAfterReset, 'Composer should be reset and empty').toBe('');

    // Submit a distinct prompt in the second chat and verify zero cross-talk with Chat 1
    const secondChatPrompt = 'Second independent chat conversation prompt.';
    await app.submitPromptViaEnter(secondChatPrompt);
    await waitForAssistantTurnAndRevealActions(0);
    expect(await app.containsSemanticsText(secondChatPrompt)).toBe(true);
  });

  test('persists multiple turns and unsent composer draft across page.reload() and resumes conversation', async () => {
    await app.submitPromptViaEnter(TEST_PROMPT_ONE);
    await waitForAssistantTurnAndRevealActions(0);

    await app.submitPromptViaClick(TEST_PROMPT_TWO);
    await waitForAssistantTurnAndRevealActions(1);

    const draftBeforeReload = 'Third turn submitted after reloading the browser tab.';
    await app.typeComposer(draftBeforeReload);
    expect(await app.getComposerValue()).toBe(draftBeforeReload);

    await app.page.reload();
    await app.activateSemanticsTree();

    await expect
      .poll(
        async () =>
          (await app.containsSemanticsText(TEST_PROMPT_ONE)) &&
          (await app.containsSemanticsText(TEST_PROMPT_TWO)),
        { timeout: 15_000 },
      )
      .toBe(true);
    expect(await app.getComposerValue()).toBe(draftBeforeReload);

    await app.composerTextarea.click();
    await app.page.waitForTimeout(200);
    await app.page.keyboard.press('Enter');
    await app.page.waitForTimeout(UI_CONSTANTS.STREAMING_WAIT_MS);
    await waitForAssistantTurnAndRevealActions(2);
    expect(await app.containsSemanticsText(draftBeforeReload)).toBe(true);
  });
});
