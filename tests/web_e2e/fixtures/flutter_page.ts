import { Page, Locator, expect } from "@playwright/test";

export const UI_CONSTANTS = {
  PAGE_TITLE: "ferrisLM",
  ACCESSIBILITY_PLACEHOLDER: "flt-semantics-placeholder",
  SEMANTICS_NODE_SELECTOR: "flt-semantics",
  SEMANTICS_BUTTON_SELECTOR: 'flt-semantics[role="button"]',
  COMPOSER_TEXTAREA_SELECTOR: "textarea",
  SEND_BUTTON_NAME: "Send",
  RESEND_BUTTON_NAME: "Resend",
  EDIT_BUTTON_NAME: "Edit",
  TURN_STATS_BUTTON_NAME: "Turn Statistics",
  NEW_CHAT_BUTTON_NAME: "New Chat",
  DISMISS_BUTTON_NAME: "Dismiss",
  TURN_FAILED_DEFAULT_MESSAGE: "Response generation failed or was interrupted before completing.",
  DEFAULT_WAIT_MS: 1_000,
  STREAMING_WAIT_MS: 3_000,
  KEY_PRESS_DELAY_MS: 20,
  INPUT_DEBOUNCE_MS: 300,
} as const;

/**
 * Strongly typed Page Object Model for ferrisLM Flutter Web App.
 */
export class FlutterAppPage {
  readonly page: Page;
  private _completedTurns = 0;

  constructor(page: Page) {
    this.page = page;
  }

  /**
   * Navigates to the root web app, waits for load, and activates the Flutter semantics tree.
   * Defaults to `/?demo=true&ttft_ms=50` so chat/composer E2E tests have a ready multimodal model;
   * pass `'/'` explicitly when testing raw uninitialized WebGPU/OPFS state.
   */
  async gotoApp(path = "/?demo=true&ttft_ms=50&hf_base_url=origin"): Promise<void> {
    this._completedTurns = 0;
    let resolvedPath = path === "/" ? "/?demo=true&ttft_ms=50&hf_base_url=origin" : path;
    if (resolvedPath.includes("demo=true") && !resolvedPath.includes("hf_base_url=")) {
      resolvedPath = `${resolvedPath}&hf_base_url=origin`;
    }
    const response = await this.page.goto(resolvedPath);
    expect(response, "Web server returned null HTTP response").not.toBeNull();
    expect(response?.status(), "Web server returned non-200 HTTP status").toBe(200);

    await expect(this.page).toHaveTitle(UI_CONSTANTS.PAGE_TITLE);
    await this.activateSemanticsTree();
  }

  /**
   * Checks whether any test model checkpoint is already cached in OPFS.
   */
  async hasOpfsModel(): Promise<boolean> {
    return await this.page.evaluate(async () => {
      try {
        const rootDir = await navigator.storage.getDirectory();
        const iter = rootDir as unknown as {
          keys?: () => AsyncIterableIterator<string>;
        };
        if (typeof iter.keys === "function") {
          const seenSafetensors = new Set<string>();
          const seenTokenizers = new Set<string>();
          for await (const name of iter.keys()) {
            if (name.endsWith("__model.safetensors")) {
              const fh = await rootDir.getFileHandle(name, { create: false });
              const file = await fh.getFile();
              if (file.size > 0) {
                seenSafetensors.add(name.slice(0, -"__model.safetensors".length));
              }
            } else if (name.endsWith("__tokenizer.json")) {
              const fh = await rootDir.getFileHandle(name, { create: false });
              const file = await fh.getFile();
              if (file.size > 0) {
                seenTokenizers.add(name.slice(0, -"__tokenizer.json".length));
              }
            }
          }
          for (const prefix of seenSafetensors) {
            if (seenTokenizers.has(prefix)) {
              return true;
            }
          }
        }
      } catch {
        return false;
      }
      return false;
    });
  }

  /**
   * Ensures a local OPFS model is provisioned via the EmptyChatView setup button before submitting turns.
   */
  async ensureModelReady(): Promise<void> {
    if (await this.hasOpfsModel()) {
      return;
    }
    const recommendedBtn = this.page.getByRole("button", { name: /Set Up .*/i }).first();
    const directDownloadBtn = this.page.getByRole("button", { name: /^Download(\b|\s)/i }).first();
    const modelSetupBtn = this.page.getByRole("button", { name: /^Model Setup \(/i }).first();

    // Allow initial EmptyChatView / Model Setup semantics buttons to mount
    await expect
      .poll(
        async () =>
          (await this.hasOpfsModel()) ||
          (await recommendedBtn.isVisible()) ||
          (await directDownloadBtn.isVisible()) ||
          (await modelSetupBtn.isVisible()),
        { timeout: 10_000, intervals: [200, 400] },
      )
      .toBe(true);

    if (await this.hasOpfsModel()) {
      return;
    }
    if (await recommendedBtn.isVisible()) {
      await recommendedBtn.click();
    } else if (await directDownloadBtn.isVisible()) {
      await directDownloadBtn.click();
    } else if (await modelSetupBtn.isVisible()) {
      await modelSetupBtn.click();
      await this.page.waitForTimeout(600);
      const dlBtn = this.page.getByRole("button", { name: /^Download(\b|\s)/i }).first();
      if (await dlBtn.isVisible()) {
        await dlBtn.click();
      }
    } else {
      return;
    }
    await expect
      .poll(async () => await this.hasOpfsModel(), {
        timeout: 30_000,
        intervals: [500, 1000],
      })
      .toBe(true);
    await expect
      .poll(
        async () =>
          !(await this.containsSemanticsText("Downloading")) &&
          !(await this.containsSemanticsText("Verifying")) &&
          !(await this.containsSemanticsText("Loading model")) &&
          !(await this.containsSemanticsText("Mounting")),
        { timeout: 15_000, intervals: [250, 500] },
      )
      .toBe(true);
    await this.page.waitForTimeout(900);
    const startChattingBtn = this.page.getByRole("button", { name: /^Start Chatting$/i }).first();
    if ((await startChattingBtn.isVisible()) && (await startChattingBtn.isEnabled())) {
      await startChattingBtn.click();
      await this.page.waitForTimeout(400);
    }
    if (!(await this.composerTextarea.isVisible())) {
      const convTab = this.page
        .getByRole("button", { name: /Conversations Tab 1 of 4|^Conversations\b/i })
        .first();
      if (await convTab.isVisible()) {
        await convTab.click();
        await this.page.waitForTimeout(500);
      }
    }
  }

  /**
   * Resets the internal turn counter after starting a New Chat.
   */
  resetTurnCounter(): void {
    this._completedTurns = 0;
  }

  /**
   * Clicks the latest assistant turn's Ferris Mascot Avatar to reveal its MessageActionsBar.
   */
  async revealLatestTurnActions(): Promise<void> {
    const ferrisAvatars = this.page.getByRole("button", { name: /Ferris Mascot Avatar/i });
    if ((await ferrisAvatars.count()) > 0 && !(await this.editButtons.first().isVisible())) {
      await ferrisAvatars.last().click();
      await this.page.waitForTimeout(300);
    }
  }

  /**
   * Waits for the assistant turn to complete streaming and clicks the assistant bubble to reveal action buttons.
   */
  async waitForTurnCompletionAndRevealActions(expectedTurnCount?: number): Promise<void> {
    const targetTurns = expectedTurnCount ?? this._completedTurns + 1;
    const ferrisAvatars = this.page.getByRole("button", { name: /Ferris Mascot Avatar/i });
    const minRenderedAvatars = Math.min(targetTurns, 3);
    await expect
      .poll(
        async () =>
          (await ferrisAvatars.count()) >= minRenderedAvatars &&
          (await this.sendButton.isVisible()) &&
          !(await this.containsSemanticsText("Reading prompt")) &&
          !(await this.containsSemanticsText("Generating...")) &&
          !(await this.containsSemanticsText("KV Prefill")),
        { timeout: 60_000 },
      )
      .toBe(true);
    expect(
      await this.containsSemanticsText(UI_CONSTANTS.TURN_FAILED_DEFAULT_MESSAGE),
      "Assistant turn failed with empty/interrupted generation instead of producing a response",
    ).toBe(false);
    this._completedTurns = targetTurns;
    await this.revealLatestTurnActions();
  }

  /**
   * Clicks the hidden accessibility placeholder to hydrate Flutter Web's DOM semantics tree.
   */
  async activateSemanticsTree(): Promise<void> {
    const placeholder = this.page.locator(UI_CONSTANTS.ACCESSIBILITY_PLACEHOLDER);
    await expect(placeholder).toBeAttached();

    const clicked = await this.page.evaluate((selector: string) => {
      const el = document.querySelector(selector) as HTMLElement | null;
      if (el) {
        el.click();
        return true;
      }
      return false;
    }, UI_CONSTANTS.ACCESSIBILITY_PLACEHOLDER);

    expect(clicked, "Failed to click accessibility placeholder").toBe(true);
    await this.page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
  }

  /**
   * Returns the main composer textarea locator inside the Message Composer group
   * (works both when empty with the 'Message ferrisLM' hint and when pre-populated with a restored draft).
   */
  get composerTextarea(): Locator {
    return this.page
      .getByRole("group", { name: "Message Composer" })
      .getByRole("textbox")
      .or(
        this.page.getByRole("textbox", {
          name: /Message Composer|Message ferrisLM|Download or connect a model/i,
        }),
      )
      .and(this.page.locator(":visible"))
      .first();
  }

  /**
   * Returns the Send button locator (matching both `"Send"` and `"Send Send"` when Tooltip is visible).
   */
  get sendButton(): Locator {
    return this.page.getByRole("button", { name: /^Send(\s+Send)?$/ });
  }

  /**
   * Returns the New Chat button locator.
   */
  get newChatButton(): Locator {
    return this.page.getByRole("button", { name: UI_CONSTANTS.NEW_CHAT_BUTTON_NAME, exact: true });
  }

  /**
   * Returns the Context Budget Bar locator.
   */
  get contextBudgetBar(): Locator {
    return this.page.locator('[aria-label*="Pull up/down to scroll backlog"]').first();
  }

  /**
   * Types text into the composer using keyboard events that Flutter Web listens to,
   * handling the 0->1 char semantics rebuild and deduplicating the leading char if needed.
   */
  async typeComposer(text: string): Promise<void> {
    if (text.length === 0) {
      return;
    }
    const input = this.composerTextarea;
    await input.click();
    await this.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);

    // If composer already has text, append text cleanly at the end
    const initialVal = await input.inputValue();
    if (initialVal.length > 0) {
      await this.page.keyboard.press("End");
      await this.page.keyboard.type(text, { delay: UI_CONSTANTS.KEY_PRESS_DELAY_MS });
      await this.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
      return;
    }

    // Type the first character to trigger the 0->1 collapse transition of leading buttons
    await this.page.keyboard.type(text.charAt(0), { delay: UI_CONSTANTS.KEY_PRESS_DELAY_MS });
    await this.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);

    // Re-focus and verify the first char landed
    await input.click();
    await this.page.waitForTimeout(50);
    const afterFirst = await input.inputValue();

    if (afterFirst.length === 0) {
      // First character dropped during layout transition; re-type entire text
      await this.page.keyboard.type(text, { delay: UI_CONSTANTS.KEY_PRESS_DELAY_MS });
    } else if (text.length > 1) {
      await this.page.keyboard.press("End");
      await this.page.keyboard.type(text.slice(afterFirst.length), {
        delay: UI_CONSTANTS.KEY_PRESS_DELAY_MS,
      });
    }
    await this.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);

    // Final safety check: if inputValue still misses leading characters due to delayed Flutter Web DOM sync
    const finalVal = await input.inputValue();
    if (finalVal !== text && !finalVal.startsWith(text)) {
      if (text.endsWith(finalVal)) {
        const missingPrefix = text.slice(0, text.length - finalVal.length);
        await this.page.keyboard.press("Home");
        await this.page.keyboard.type(missingPrefix, { delay: UI_CONSTANTS.KEY_PRESS_DELAY_MS });
        await this.page.keyboard.press("End");
        await this.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
      }
    }
  }

  /**
   * Types text into composer and presses Enter to submit.
   */
  async submitPromptViaEnter(text: string): Promise<void> {
    await this.ensureModelReady();
    await this.typeComposer(text);
    await this.page.keyboard.press("Enter");
    await this.page.waitForTimeout(UI_CONSTANTS.STREAMING_WAIT_MS);
    await this.waitForTurnCompletionAndRevealActions();
  }

  /**
   * Types text into composer and clicks the Send button to submit.
   */
  async submitPromptViaClick(text: string): Promise<void> {
    await this.ensureModelReady();
    await this.typeComposer(text);
    await expect(this.sendButton).toBeEnabled();
    await this.sendButton.click();
    await this.page.waitForTimeout(UI_CONSTANTS.STREAMING_WAIT_MS);
    await this.waitForTurnCompletionAndRevealActions();
  }

  /**
   * Retrieves the current value of the composer textarea.
   */
  async getComposerValue(): Promise<string> {
    await this.composerTextarea.click();
    await this.page.waitForTimeout(UI_CONSTANTS.INPUT_DEBOUNCE_MS);
    return await this.composerTextarea.inputValue();
  }

  /**
   * Returns all Edit / Edit & branch buttons currently present on message turns.
   */
  get editButtons(): Locator {
    return this.page.getByRole("button", { name: /^Edit(\s*&\s*branch)?$/i });
  }

  /**
   * Returns all Resend / Regenerate buttons currently present on message turns.
   */
  get resendButtons(): Locator {
    return this.page.getByRole("button", { name: /^(Regenerate|Resend)$/i });
  }

  /**
   * Returns all Turn Statistics buttons.
   */
  get turnStatsButtons(): Locator {
    return this.page.getByRole("button", {
      name: UI_CONSTANTS.TURN_STATS_BUTTON_NAME,
      exact: true,
    });
  }

  /**
   * Checks if the Backlog badge or count is currently visible in the semantics tree.
   */
  async hasBacklogBadge(): Promise<boolean> {
    return await this.page.evaluate(() => {
      const nodes = Array.from(document.querySelectorAll("flt-semantics, [aria-label]"));
      return nodes.some((el) => {
        const text = (el as HTMLElement).innerText || el.textContent || "";
        const label = el.getAttribute("aria-label") || "";
        return (
          /Backlog\s*\([1-9]\d*\)/.test(text) ||
          /Backlog\s*\([1-9]\d*\)/.test(label) ||
          /Browse old prompts \(History\)(?:\s+[1-9]\d*)?/.test(text) ||
          /Browse old prompts \(History\)(?:\s+[1-9]\d*)?/.test(label) ||
          /Prompts\s*\([1-9]\d*\)/.test(text) ||
          /Prompts\s*\([1-9]\d*\)/.test(label) ||
          /scroll backlog\s+[1-9]\d*\s+<?\d+(?:\.\d+)?%/.test(text) ||
          /scroll backlog\s+[1-9]\d*\s+<?\d+(?:\.\d+)?%/.test(label)
        );
      });
    });
  }

  /**
   * Returns the deepest Flutter semantics node whose text matches `pattern`.
   *
   * Flutter Web exposes tooltips and labels as `flt-semantics` innerText rather than
   * ARIA names, so `getByRole`/`getByLabel` do not resolve them. Ancestors repeat the
   * text of their descendants, hence `.last()` selects the leaf node.
   */
  semanticsNode(pattern: RegExp): Locator {
    return this.page.locator(UI_CONSTANTS.SEMANTICS_NODE_SELECTOR, { hasText: pattern }).last();
  }

  /**
   * Returns the deepest Flutter semantics node with `role="button"` whose text matches `pattern`.
   */
  semanticsButton(pattern: RegExp): Locator {
    return this.page
      .getByRole("button", { name: pattern })
      .or(this.page.locator(UI_CONSTANTS.SEMANTICS_BUTTON_SELECTOR, { hasText: pattern }))
      .last();
  }

  /**
   * Retrieves all text and aria-label contents currently in the semantics tree (including child inputs).
   */
  async getSemanticsTextList(): Promise<string[]> {
    return await this.page.evaluate(() => {
      const nodes = Array.from(
        document.querySelectorAll("flt-semantics, flt-semantics input, flt-semantics textarea"),
      );
      const results: string[] = [];
      for (const el of nodes) {
        const text = ((el as HTMLElement).innerText || el.textContent || "").trim();
        if (text) results.push(text);
        const label = (el.getAttribute("aria-label") || "").trim();
        if (label) results.push(label);
      }
      return results;
    });
  }

  /**
   * Checks if a given substring exists anywhere in the semantics text or aria-labels.
   */
  async containsSemanticsText(substring: string): Promise<boolean> {
    const list = await this.getSemanticsTextList();
    return list.some((t) => t.includes(substring));
  }
}
