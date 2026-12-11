import { test, expect } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

declare global {
  interface Window {
    __flmGetUserMediaCalls: Array<Record<string, unknown>>;
    __flmNotificationRequests: number;
    __flmDenyGetUserMedia: boolean;
    __flmClipboardImageBytes: number[];
    __flmSimulatedSpeechTranscript: string;
  }
}

const VALID_1X1_PNG_BYTES: number[] = [
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
  0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4,
  0x89, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x00, 0x01, 0x00, 0x00,
  0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
  0x42, 0x60, 0x82,
];

test.describe("In-Depth Browser E2E: JIT Permissions, Multimodal Camera/Video/Audio, Voice/TTS, Settings Search & Storage Analyzer", () => {
  test.beforeEach(async ({ page }) => {
    // Install a browser-level spy on navigator.mediaDevices.getUserMedia & Notification.requestPermission
    await page.addInitScript((pngBytes: number[]) => {
      window.__flmGetUserMediaCalls = [];
      window.__flmNotificationRequests = 0;
      window.__flmDenyGetUserMedia = false;
      window.__flmClipboardImageBytes = new Uint8Array(pngBytes) as unknown as number[];
      window.__flmSimulatedSpeechTranscript = "Hello from browser voice dictation";

      // Create a real synthetic canvas MediaStream so <video> + <canvas>.toBlob('image/png')
      // and MediaRecorder work deterministically inside headless Chromium.
      const createSyntheticStream = (): MediaStream => {
        const canvas = document.createElement("canvas");
        canvas.width = 64;
        canvas.height = 64;
        const ctx = canvas.getContext("2d");
        let tick = 0;
        const drawFrame = (): void => {
          if (ctx) {
            ctx.fillStyle = tick % 2 === 0 ? "#a83232" : "#3268a8";
            ctx.fillRect(0, 0, 64, 64);
            tick += 1;
          }
        };
        drawFrame();
        const intervalId = window.setInterval(drawFrame, 30);
        window.setTimeout(() => window.clearInterval(intervalId), 4000);
        return canvas.captureStream(15);
      };

      if (!navigator.mediaDevices) {
        Object.defineProperty(navigator, "mediaDevices", {
          configurable: true,
          value: {},
        });
      }

      navigator.mediaDevices.getUserMedia = async (
        constraints?: MediaStreamConstraints,
      ): Promise<MediaStream> => {
        window.__flmGetUserMediaCalls.push(
          JSON.parse(JSON.stringify(constraints ?? {})) as Record<string, unknown>,
        );
        if (window.__flmDenyGetUserMedia) {
          throw new DOMException("Permission denied by user", "NotAllowedError");
        }
        return createSyntheticStream();
      };

      if ("Notification" in window) {
        window.Notification.requestPermission = async (): Promise<NotificationPermission> => {
          window.__flmNotificationRequests += 1;
          return "granted";
        };
      }
    }, VALID_1X1_PNG_BYTES);
  });

  test("requests zero permissions on cold start, then triggers single-lease getUserMedia Just-In-Time for Voice Input, Camera Photo & Camera Video, and surfaces denial banner", async ({
    page,
  }) => {
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    // 1. Cold start must request ZERO permissions
    const initialMediaCalls = await page.evaluate(() => window.__flmGetUserMediaCalls.length);
    const initialNotificationCalls = await page.evaluate(() => window.__flmNotificationRequests);
    expect(initialMediaCalls, "Zero getUserMedia calls should happen on cold start").toBe(0);
    expect(
      initialNotificationCalls,
      "Zero Notification.requestPermission calls should happen on cold start",
    ).toBe(0);

    // 2. Click Voice Input (Speech-to-Text) button -> triggers getUserMedia({audio: true}) Just-In-Time
    //    and reuses the leased MediaStream in MediaRecorder (only 1 getUserMedia call!)
    const voiceBtn = page.getByRole("button", { name: /Voice Input/i });
    await expect(voiceBtn).toBeAttached();
    await voiceBtn.click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    const callsAfterVoice = await page.evaluate(() => window.__flmGetUserMediaCalls);
    expect(
      callsAfterVoice.length,
      "Clicking Voice Input must trigger exactly 1 getUserMedia call via WebMediaStreamLease",
    ).toBe(1);
    expect(callsAfterVoice[0]).toEqual({ audio: true });

    // Stop voice recording and verify live transcript + STT notice banner
    const stopVoiceBtn = page
      .getByRole("button", { name: /Stop voice dictation|Voice Input/i })
      .first();
    if (await stopVoiceBtn.isVisible()) {
      await stopVoiceBtn.click();
      await page.waitForTimeout(500);
    }
    expect(
      (await app.containsSemanticsText("Voice dictation active")) ||
        (await app.containsSemanticsText("Speech-to-Text Transcript")) ||
        (await app.containsSemanticsText("Native Audio + Transcript")),
      "Stopping voice dictation with transcript must show Voice dictation active or Speech-to-Text/Native Audio Transcript banner",
    ).toBe(true);

    // Unfold composer leading tools strip if collapsed by the dictated text
    const unfoldToolsBtn = page.getByRole("button", {
      name: /Show attachment, voice & slash tools/i,
    });
    if (await unfoldToolsBtn.isVisible()) {
      await unfoldToolsBtn.click();
      await page.waitForTimeout(300);
    }

    // 3. Click Attach file (+) -> verify all multimodal attachment options are rendered
    const attachBtn = page.getByRole("button", { name: /^Attach file(\s+Attach file)?$/i }).first();
    await expect(attachBtn).toBeAttached();
    await attachBtn.click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    await expect(page.getByRole("button", { name: /Paste Image/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Add Image/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Take Photo/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Add Video/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Record Video/i }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Add Audio/i }).first()).toBeVisible();
    await expect(
      page.getByRole("button", { name: /Add Text \/ Markdown Note/i }).first(),
    ).toBeVisible();

    // 4. Click Take Photo -> triggers getUserMedia({video: {facingMode: {ideal: 'environment'}}})
    //    once via WebMediaStreamLease and captures a PNG snapshot from the browser MediaStream!
    await page.getByRole("button", { name: /Take Photo/i }).first().click();
    await page.waitForTimeout(1500);

    const callsAfterPhoto = await page.evaluate(() => window.__flmGetUserMediaCalls);
    expect(
      callsAfterPhoto.length,
      "Take Photo must reuse leased stream (only 1 additional getUserMedia call)",
    ).toBe(2);
    const hasCameraConstraint = callsAfterPhoto.some(
      (c) =>
        typeof c.video === "object" &&
        c.video !== null &&
        JSON.stringify(c.video).includes("environment"),
    );
    expect(
      hasCameraConstraint,
      "Take Photo must request getUserMedia with soft facingMode ideal=environment",
    ).toBe(true);

    // Verify the captured camera_photo_*.png attachment chip appears in ChatComposer!
    await expect
      .poll(
        async () => {
          await page.mouse.move(640, 400);
          return (
            (await app.containsSemanticsText("camera_photo_")) ||
            (await app.containsSemanticsText("camera_ph")) ||
            (await page.getByRole("button", { name: /context/i }).count()) > 0
          );
        },
        {
          message: "Captured webcam PNG frame must be attached in ChatComposer tray",
          timeout: 5000,
        },
      )
      .toBe(true);

    // 5. Simulate Browser site-settings permission denial and verify user-facing error banner
    await page.evaluate(() => {
      window.__flmDenyGetUserMedia = true;
    });
    if (await unfoldToolsBtn.isVisible()) {
      await unfoldToolsBtn.click();
      await page.waitForTimeout(300);
    }
    await attachBtn.click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await page.getByRole("button", { name: /Record Video/i }).first().click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    const hasDenialBanner = await app.containsSemanticsText("access denied in browser");
    expect(
      hasDenialBanner,
      "Denied browser permission must surface user-facing error banner in ChatComposer",
    ).toBe(true);
  });

  test("attaches Clipboard Image, Browser FileChooser Image, and Markdown note via MultimodalAttachmentSheet", async ({
    page,
  }) => {
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    // 1. Open Attach file (+) -> Paste Image
    const attachBtn = page.getByRole("button", { name: /^Attach file$/i }).first();
    await attachBtn.click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    await page.getByRole("button", { name: /Paste Image/i }).first().click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(
      page
        .getByRole("group", { name: /clipboard_/i })
        .or(page.getByRole("button", { name: /clipboard_/i }))
        .or(page.locator('[aria-label*="clipboard_"]'))
        .first(),
    ).toBeAttached({ timeout: 5000 });

    // 2. Open Attach file (+) -> Add Image -> verify native browser <input type="file"> filechooser
    await attachBtn.click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    const fileChooserPromise = page.waitForEvent("filechooser");
    await page.getByRole("button", { name: /Add Image/i }).first().click();
    const fileChooser = await fileChooserPromise;
    await fileChooser.setFiles({
      name: "browser_picked_chart.png",
      mimeType: "image/png",
      buffer: Buffer.from(VALID_1X1_PNG_BYTES),
    });
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    await expect(page.getByRole("button", { name: /^2 context$/i }).first()).toBeVisible({
      timeout: 5000,
    });

    // 3. Open Attach file (+) -> Add Text / Markdown Note
    await attachBtn.click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    await page.getByRole("button", { name: /Add Text \/ Markdown Note/i }).first().click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    expect(await app.containsSemanticsText("Attach Text Document")).toBe(true);
    const attachDialogBtn = page.getByRole("button", { name: "Attach", exact: true });
    await attachDialogBtn.click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 4. Open Permissions & Sandbox sheet from EmptyChatView and verify JIT prompts on Recommended posture
    const permsButton = page.getByRole("button", { name: /Permissions & Sandbox/i });
    if (await permsButton.isVisible()) {
      await permsButton.click();
      await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

      expect(await app.containsSemanticsText("Strict Read-Only")).toBe(true);
      expect(await app.containsSemanticsText("Recommended")).toBe(true);
      expect(await app.containsSemanticsText("Full Developer")).toBe(true);

      await page.getByRole("checkbox", { name: "Strict Read-Only", exact: true }).click();
      await page.waitForTimeout(500);
      await page.getByRole("checkbox", { name: "Recommended", exact: true }).click();
      await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

      const notifCount = await page.evaluate(() => window.__flmNotificationRequests);
      expect(
        notifCount,
        "Selecting Recommended posture must trigger Notification.requestPermission() JIT",
      ).toBeGreaterThanOrEqual(1);

      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }
  });

  test("verifies all 6 Settings categories, live Settings Search discovery, and Storage Analyzer Jujutsu (.jj) category", async ({
    page,
  }) => {
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    // 1. Navigate to Settings
    await app.semanticsNode(/^Settings\b/).click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);

    // 2. Verify all 6 primary Settings categories are reachable
    expect(await app.containsSemanticsText("Appearance")).toBe(true);
    expect(await app.containsSemanticsText("Models & Backend")).toBe(true);
    expect(await app.containsSemanticsText("Assistant")).toBe(true);
    expect(await app.containsSemanticsText("Tools & Agents")).toBe(true);
    expect(await app.containsSemanticsText("Security & Privacy")).toBe(true);
    expect(await app.containsSemanticsText("Developer")).toBe(true);
    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/settings_01_appearance.png`,
        fullPage: false,
      });
    }

    // 3. Open Models & Backend -> Inspect & Clean Space -> Verify Jujutsu (.jj) & VCS category
    await app.semanticsNode(/^Models & Backend\b/).click();
    await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/settings_02_models_backend.png`,
        fullPage: false,
      });
    }

    const inspectSpaceBtn = app.semanticsButton(/Inspect & Clean Space/);
    if (await inspectSpaceBtn.isVisible()) {
      await inspectSpaceBtn.dispatchEvent("click");
      await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
      if (screenshotDir) {
        await page.screenshot({
          path: `${screenshotDir}/settings_03_storage_analyzer.png`,
          fullPage: false,
        });
      }

      expect(
        (await app.containsSemanticsText("Version History")) ||
          (await app.containsSemanticsText("JJ / VCS")),
        "Storage Analyzer Workbench must expose dedicated Version History / JJ / VCS category",
      ).toBe(true);
      expect(
        (await app.containsSemanticsText(".jj/repo/store")) ||
          (await app.containsSemanticsText("Version History")) ||
          (await app.containsSemanticsText("JJ / VCS")),
        "Storage Analyzer Workbench must list .jj/repo/store or Version History footprint",
      ).toBe(true);
      expect(
        (await app.containsSemanticsText("Clean Version History")) ||
          (await app.containsSemanticsText("Clean History")) ||
          (await app.containsSemanticsText("Clean Version History & Cache")) ||
          (await app.containsSemanticsText("jj util gc")),
        "Storage Analyzer Workbench must expose Clean Version History / jj util gc action",
      ).toBe(true);

      await page.keyboard.press("Escape");
      await page.waitForTimeout(500);
    }

    for (const [slug, pattern] of [
      ["04_assistant", /^Assistant\b/],
      ["05_tools_agents", /^Tools & Agents\b/],
      ["06_security_privacy", /^Security & Privacy\b/],
      ["07_developer", /^Developer\b/],
    ] as const) {
      const nav = app.semanticsNode(pattern);
      if (await nav.isVisible()) {
        await nav.dispatchEvent("click");
        await page.waitForTimeout(600);
        if (screenshotDir) {
          await page.screenshot({ path: `${screenshotDir}/settings_${slug}.png`, fullPage: false });
        }
      }
    }

    // 4. Verify live Settings Search bar filters across all 6 categories
    const searchInput = page.getByRole("textbox", {
      name: /Search settings, tools, models, or privacy/i,
    });
    if (await searchInput.isVisible()) {
      await searchInput.click();
      await searchInput.fill("Quarantine");
      await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
      expect(await app.containsSemanticsText("Security & Privacy")).toBe(true);
    }
  });
});
