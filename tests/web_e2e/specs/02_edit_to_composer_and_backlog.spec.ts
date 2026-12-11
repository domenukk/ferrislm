import { test, expect } from '@playwright/test';
import { FlutterAppPage, UI_CONSTANTS } from '../fixtures/flutter_page.js';

const PROMPT_ORIGINAL = 'What makes Rust memory safe without a garbage collector?';
const PROMPT_DRAFT = 'Hold on, let me also ask about cell and refcell mechanics.';
const PROMPT_EDITED = 'What makes Rust memory safe without a GC, specifically affine types?';

test.describe('Edit to Composer, Draft Backlog Stash, and Auto-Restore', () => {
  let app: FlutterAppPage;

  test.beforeEach(async ({ page }) => {
    app = new FlutterAppPage(page);
    await app.gotoApp('/');
  });

  test('clicking Edit moves turn prompt to composer and stashes draft into backlog', async () => {
    // 1. Submit initial prompt and await response completion
    await app.submitPromptViaEnter(PROMPT_ORIGINAL);
    await expect(app.editButtons.first()).toBeAttached();

    // 2. Start typing a new draft in the composer
    await app.typeComposer(PROMPT_DRAFT);
    const draftBeforeEdit = await app.getComposerValue();
    expect(draftBeforeEdit, 'Composer must contain the typed draft').toBe(PROMPT_DRAFT);

    // 3. Click Edit on the completed turn
    await app.revealLatestTurnActions();
    await app.editButtons.first().click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 4. Verify prompt moved back down to composer input
    const composerValAfterEdit = await app.getComposerValue();
    expect(
      composerValAfterEdit,
      'Composer should now hold the original turn prompt'
    ).toBe(PROMPT_ORIGINAL);

    // 5. Verify draft was stashed into backlog
    const hasBacklog = await app.hasBacklogBadge();
    expect(hasBacklog, 'Backlog badge must appear when a draft is stashed').toBe(true);
    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      await app.page.screenshot({ path: `${screenshotDir}/chat_03_edit_to_composer_backlog.png`, fullPage: false });
    }
  });

  test('submitting edited prompt automatically restores stashed draft to composer', async () => {
    // 1. Submit initial prompt and await response
    await app.submitPromptViaEnter(PROMPT_ORIGINAL);
    await expect(app.editButtons.first()).toBeAttached();

    // 2. Type draft in composer
    await app.typeComposer(PROMPT_DRAFT);

    // 3. Click Edit on the completed turn
    await app.revealLatestTurnActions();
    await app.editButtons.first().click();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 4. Edit the prompt text in composer and send it
    await app.typeComposer(' ' + PROMPT_EDITED);
    await expect(app.sendButton).toBeEnabled();
    await app.sendButton.click();

    // 5. Wait for the edited turn to complete streaming
    await app.waitForTurnCompletionAndRevealActions(1);
    await expect(app.editButtons.first()).toBeAttached();
    await app.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 6. Verify that the stashed draft automatically reappeared in the composer!
    const restoredVal = await app.getComposerValue();
    expect(
      restoredVal,
      'Stashed draft should automatically reappear in composer after sending'
    ).toBe(PROMPT_DRAFT);

    // 7. Verify backlog badge has cleared
    const hasBacklogAfterRestore = await app.hasBacklogBadge();
    expect(
      hasBacklogAfterRestore,
      'Backlog badge should clear once stashed draft is restored'
    ).toBe(false);
  });
});
