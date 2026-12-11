import { test, expect } from '@playwright/test';
import { FlutterAppPage, UI_CONSTANTS } from '../fixtures/flutter_page.js';

const PROMPT_TURN_ONE = 'Explain zero-cost abstractions in systems programming.';
const PROMPT_TURN_TWO = 'How do trait objects differ from generic monomorphization?';
const UNCOMMITTED_DRAFT = 'Draft inquiry regarding async runtime executors.';

test.describe('Backlog Management and History Keyboard Navigation', () => {
  let app: FlutterAppPage;

  test.beforeEach(async ({ page }) => {
    app = new FlutterAppPage(page);
    await app.gotoApp('/');
  });

  test('navigates through prompt history with Arrow Up and Arrow Down', async () => {
    // 1. Send first prompt and wait for turn completion
    await app.submitPromptViaEnter(PROMPT_TURN_ONE);
    await expect(app.editButtons.first()).toBeAttached();

    // 2. Send second prompt and wait for turn completion
    await app.submitPromptViaEnter(PROMPT_TURN_TWO);
    await expect(app.turnStatsButtons.first()).toBeAttached();

    // 3. In the empty composer, press Arrow Up to recall the most recent prompt
    await app.composerTextarea.click();
    await app.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
    await app.page.keyboard.press('ArrowUp');
    await app.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);

    const recalledSecond = await app.getComposerValue();
    expect(recalledSecond, 'First ArrowUp should recall PROMPT_TURN_TWO').toBe(PROMPT_TURN_TWO);

    // 4. Press Arrow Up again to recall the earlier prompt
    await app.page.keyboard.press('ArrowUp');
    await app.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);

    const recalledFirst = await app.getComposerValue();
    expect(recalledFirst, 'Second ArrowUp should recall PROMPT_TURN_ONE').toBe(PROMPT_TURN_ONE);

    // 5. Press Arrow Down to navigate forward in history
    await app.page.keyboard.press('ArrowDown');
    await app.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);

    const navigatedDown = await app.getComposerValue();
    expect(navigatedDown, 'ArrowDown should navigate back to PROMPT_TURN_TWO').toBe(PROMPT_TURN_TWO);
  });

  test('stashes draft in backlog when editing and preserves history entries', async () => {
    // 1. Send initial prompt
    await app.submitPromptViaEnter(PROMPT_TURN_ONE);
    await expect(app.editButtons.first()).toBeAttached();

    // 2. Type an unsent draft in composer
    await app.typeComposer(UNCOMMITTED_DRAFT);
    expect(await app.getComposerValue()).toBe(UNCOMMITTED_DRAFT);

    // 3. Move prompt 1 to composer via Edit
    await app.revealLatestTurnActions();
    await app.editButtons.first().click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 4. Verify composer now holds prompt 1 and backlog badge is active
    expect(await app.getComposerValue()).toBe(PROMPT_TURN_ONE);
    expect(await app.hasBacklogBadge()).toBe(true);

    // 5. Submitting the edited prompt restores the stashed draft
    await expect(app.sendButton).toBeEnabled();
    await app.sendButton.click();
    await app.waitForTurnCompletionAndRevealActions(1);
    await expect(app.editButtons.first()).toBeAttached();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    expect(await app.getComposerValue()).toBe(UNCOMMITTED_DRAFT);
    expect(await app.hasBacklogBadge()).toBe(false);
  });
});
