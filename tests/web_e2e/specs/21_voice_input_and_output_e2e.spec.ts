import { expect, Page, test } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

interface SpokenUtteranceRecord {
  readonly text: string;
  readonly rate: number;
  readonly pitch: number;
}

declare global {
  interface Window {
    __flmSpokenUtterances: SpokenUtteranceRecord[];
    __flmSpeechCancelCount: number;
    __flmEmitInterimHypothesis: (phrase: string) => void;
    __flmEmitResultSegments: (
      segments: ReadonlyArray<{ transcript: string; isFinal: boolean }>,
    ) => void;
    __flmTriggerSpeechEnd: () => void;
    __flmTriggerSpeechError: (errorCode: string) => void;
    __flmSetStopFlushTranscript: (phrase: string | null) => void;
    __flmGetSpeechStartCount: () => number;
    __flmCompleteActiveUtterance: () => void;
    __flmAutoCompleteTtsMs: number;
  }
}

interface BrowserErrorMonitor {
  readonly pageErrors: string[];
  readonly consoleErrors: string[];
}

function attachBrowserErrorMonitor(page: Page): BrowserErrorMonitor {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];
  page.on("pageerror", (err) => {
    pageErrors.push(err.message);
  });
  page.on("console", (msg) => {
    if (msg.type() === "error" && !/favicon\.ico/i.test(msg.text())) {
      consoleErrors.push(msg.text());
    }
  });
  return { pageErrors, consoleErrors };
}

test.describe("Live Browser Voice Input (Web Audio + SpeechRecognition) & Voice Output (TTS) E2E", () => {
  test.beforeEach(async ({ page }) => {
    await page.addInitScript(() => {
      window.__flmSpokenUtterances = [];
      window.__flmSpeechCancelCount = 0;
      window.__flmAutoCompleteTtsMs = 80;

      // 1. Provide a real Web Audio 440 Hz tone MediaStream so MediaRecorder & AnalyserNode both run end-to-end.
      if (!navigator.mediaDevices) {
        Object.defineProperty(navigator, "mediaDevices", {
          configurable: true,
          value: {},
        });
      }
      navigator.mediaDevices.getUserMedia = async (): Promise<MediaStream> => {
        const audioCtx = new AudioContext();
        if (audioCtx.state === "suspended") {
          await audioCtx.resume();
        }
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.frequency.value = 440;
        gain.gain.value = 0.25;
        const dest = audioCtx.createMediaStreamDestination();
        osc.connect(gain);
        gain.connect(dest);
        osc.start();
        return dest.stream;
      };

      // 2. Install deterministic SpeechRecognition harness emitting cumulative interim hypotheses.
      type ListenerFn = (event: Event) => void;
      let activeResultListeners: ListenerFn[] = [];
      let activeEndListeners: ListenerFn[] = [];
      let activeErrorListeners: ListenerFn[] = [];
      let stopFlushTranscript: string | null = null;
      let speechStartCount = 0;

      const dispatchSegments = (
        segments: ReadonlyArray<{ transcript: string; isFinal: boolean }>,
      ): void => {
        const fakeEvent = new Event("result") as Event & {
          results: {
            length: number;
            item: (idx: number) => {
              length: number;
              isFinal: boolean;
              item: (altIdx: number) => { transcript: string };
            };
          };
        };
        fakeEvent.results = {
          length: segments.length,
          item: (idx: number) => ({
            length: 1,
            isFinal: segments[idx].isFinal,
            item: () => ({ transcript: segments[idx].transcript }),
          }),
        };
        for (const fn of [...activeResultListeners]) {
          fn(fakeEvent);
        }
      };

      class MockSpeechRecognition {
        continuous = false;
        interimResults = false;
        lang = "";
        private readonly listeners = new Map<string, ListenerFn[]>();

        addEventListener(type: string, listener: ListenerFn): void {
          const existing = this.listeners.get(type) ?? [];
          existing.push(listener);
          this.listeners.set(type, existing);
          if (type === "result") {
            activeResultListeners = existing;
          } else if (type === "end") {
            activeEndListeners = existing;
          } else if (type === "error") {
            activeErrorListeners = existing;
          }
        }

        removeEventListener(type: string, listener: ListenerFn): void {
          const existing = this.listeners.get(type) ?? [];
          this.listeners.set(
            type,
            existing.filter((fn) => fn !== listener),
          );
        }

        start(): void {
          speechStartCount += 1;
          activeResultListeners = this.listeners.get("result") ?? [];
          activeEndListeners = this.listeners.get("end") ?? [];
          activeErrorListeners = this.listeners.get("error") ?? [];
        }

        stop(): void {
          const flushText = stopFlushTranscript;
          stopFlushTranscript = null;
          if (flushText !== null) {
            dispatchSegments([{ transcript: flushText, isFinal: true }]);
          }
          const endFns = [...activeEndListeners];
          activeResultListeners = [];
          activeEndListeners = [];
          activeErrorListeners = [];
          for (const fn of endFns) {
            fn(new Event("end"));
          }
        }

        abort(): void {
          activeResultListeners = [];
          activeEndListeners = [];
          activeErrorListeners = [];
        }
      }

      Object.defineProperty(window, "SpeechRecognition", {
        configurable: true,
        writable: true,
        value: MockSpeechRecognition,
      });

      window.__flmEmitResultSegments = dispatchSegments;
      window.__flmEmitInterimHypothesis = (phrase: string): void => {
        dispatchSegments([{ transcript: phrase, isFinal: false }]);
      };
      window.__flmTriggerSpeechEnd = (): void => {
        for (const fn of [...activeEndListeners]) {
          fn(new Event("end"));
        }
      };
      window.__flmTriggerSpeechError = (errorCode: string): void => {
        const errEv = new Event("error") as Event & { error: string };
        errEv.error = errorCode;
        for (const fn of [...activeErrorListeners]) {
          fn(errEv);
        }
      };
      window.__flmSetStopFlushTranscript = (phrase: string | null): void => {
        stopFlushTranscript = phrase;
      };
      window.__flmGetSpeechStartCount = (): number => speechStartCount;

      // 3. Spy on window.speechSynthesis while firing real start/end events.
      let activeUtterance: EventTarget | null = null;
      let activeTimer: number | null = null;
      let isSpeaking = false;

      window.__flmCompleteActiveUtterance = (): void => {
        if (activeTimer !== null) {
          window.clearTimeout(activeTimer);
          activeTimer = null;
        }
        const target = activeUtterance;
        activeUtterance = null;
        isSpeaking = false;
        if (target) {
          target.dispatchEvent(new Event("end"));
        }
      };

      class MockSpeechSynthesisUtterance extends EventTarget {
        text: string;
        rate = 1.0;
        pitch = 1.0;
        constructor(text: string) {
          super();
          this.text = text;
        }
      }

      const mockSynth = {
        get speaking(): boolean {
          return isSpeaking;
        },
        get pending(): boolean {
          return false;
        },
        get paused(): boolean {
          return false;
        },
        getVoices(): SpeechSynthesisVoice[] {
          return [];
        },
        cancel(): void {
          window.__flmSpeechCancelCount += 1;
          if (activeTimer !== null) {
            window.clearTimeout(activeTimer);
            activeTimer = null;
          }
          activeUtterance = null;
          isSpeaking = false;
        },
        speak(utterance: MockSpeechSynthesisUtterance): void {
          window.__flmSpokenUtterances.push({
            text: utterance.text,
            rate: utterance.rate,
            pitch: utterance.pitch,
          });
          activeUtterance = utterance;
          isSpeaking = true;
          utterance.dispatchEvent(new Event("start"));
          if (window.__flmAutoCompleteTtsMs >= 0) {
            activeTimer = window.setTimeout(() => {
              window.__flmCompleteActiveUtterance();
            }, window.__flmAutoCompleteTtsMs);
          }
        },
      };

      Object.defineProperty(window, "SpeechSynthesisUtterance", {
        configurable: true,
        writable: true,
        value: MockSpeechSynthesisUtterance,
      });
      Object.defineProperty(window, "speechSynthesis", {
        configurable: true,
        writable: true,
        value: mockSynth,
      });
    });
  });

  test("deduplicates cumulative SpeechRecognition interims live, cancels cleanly, captures real Web Audio MediaRecorder clip, auto-speaks STT turn reply, and exercises Read Aloud + TtsPlayerBar controls", async ({
    page,
  }) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const monitor = attachBrowserErrorMonitor(page);

    const app = new FlutterAppPage(page);
    await app.gotoApp("/?hf_base_url=origin");
    await app.ensureModelReady();

    // 1. Start Voice Input -> emit cumulative interim hypotheses -> verify ZERO duplication live in composer!
    const voiceBtn = page.getByRole("button", { name: /Voice Input/i }).first();
    await expect(voiceBtn).toBeVisible({ timeout: 10_000 });
    await voiceBtn.click();
    await page.waitForTimeout(350);

    await expect(
      page.getByRole("button", { name: /Stop & Attach Audio/i }).first(),
    ).toBeVisible({ timeout: 10_000 });

    await page.evaluate(() => {
      window.__flmEmitInterimHypothesis("Verify");
    });
    await page.waitForTimeout(120);
    await page.evaluate(() => {
      window.__flmEmitInterimHypothesis("Verify live");
    });
    await page.waitForTimeout(120);
    await page.evaluate(() => {
      window.__flmEmitInterimHypothesis("Verify live voice roundtrip");
    });
    await page.waitForTimeout(200);
    // Focus composer textbox so Flutter Web mounts the live DOM <textarea> value
    await app.composerTextarea.click();

    await expect
      .poll(async () => (await app.composerTextarea.inputValue()).trim(), {
        timeout: 10_000,
      })
      .toBe("Verify live voice roundtrip");

    // 2. Stop standard STT dictation -> verify clean transcript without duplication
    const stopVoiceBtn = page.getByRole("button", { name: /Stop Voice Dictation/i }).first();
    await expect(stopVoiceBtn).toBeVisible({ timeout: 5_000 });
    await stopVoiceBtn.click();
    await page.waitForTimeout(300);

    await app.composerTextarea.click();
    await page.waitForTimeout(150);
    expect((await app.composerTextarea.inputValue()).trim()).toBe("Verify live voice roundtrip");

    // 3. Submit the STT-originated prompt -> verify clean conversation title (no <SYSTEM> leak!),
    //    real assistant turn completion, AND Auto-TTS speaking the assistant reply!
    await app.sendButton.click();
    let resendAttempts = 0;
    await expect
      .poll(
        async () => {
          const spokenCount = await page.evaluate(() => window.__flmSpokenUtterances.length);
          if (spokenCount >= 1) {
            return spokenCount;
          }
          // Tiny synthetic test weights may occasionally sample immediate EOS (0 tokens); retry via Resend.
          const resendBtn = page.getByRole("button", { name: /^Resend$/i }).first();
          if (resendAttempts < 3 && (await resendBtn.isVisible())) {
            resendAttempts += 1;
            await resendBtn.click();
          }
          return spokenCount;
        },
        {
          message: "Assistant response to STT prompt must automatically trigger speechSynthesis",
          timeout: 45_000,
          intervals: [400, 600, 1000],
        },
      )
      .toBeGreaterThanOrEqual(1);

    await expect(
      page
        .getByRole("heading", { name: /Verify live voice roundtrip/ })
        .or(page.getByRole("button", { name: /Verify live voice roundtrip/ }))
        .first(),
    ).toBeVisible({ timeout: 10_000 });
    expect(await app.containsSemanticsText("<SYSTEM> The following text is from speech to text")).toBe(
      false,
    );

    // Wait for turn completion (Send button returns once streaming stops), then hold next TTS utterance open
    await expect(app.sendButton).toBeVisible({ timeout: 20_000 });
    await page.evaluate(() => {
      window.__flmAutoCompleteTtsMs = -1;
    });
    await page.getByRole("button", { name: /Ferris Mascot Avatar/i }).last().click();

    // 4. Click Read Response Aloud (TTS) -> verify TtsPlayerBar controls
    const readAloudBtn = page.getByRole("button", { name: /Read Response Aloud \(TTS\)/i }).first();
    await expect(readAloudBtn).toBeVisible({ timeout: 10_000 });
    const countBeforeManual = await page.evaluate(() => window.__flmSpokenUtterances.length);
    await readAloudBtn.click();

    await expect
      .poll(async () => await page.evaluate(() => window.__flmSpokenUtterances.length), {
        timeout: 10_000,
      })
      .toBeGreaterThan(countBeforeManual);

    // TtsPlayerBar must now be visible with Pause, Stop, and speed selector!
    const pauseTtsBtn = page.getByRole("button", { name: /Pause/i }).first();
    await expect(pauseTtsBtn).toBeVisible({ timeout: 10_000 });

    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/web_e2e_voice_tts_active.png`,
        fullPage: false,
      });
    }

    // Pause -> verify cancel was called, Resume -> verify new speak call, Stop -> verify bar clears!
    const cancelsBeforePause = await page.evaluate(() => window.__flmSpeechCancelCount);
    await pauseTtsBtn.click();
    await expect
      .poll(async () => await page.evaluate(() => window.__flmSpeechCancelCount), {
        timeout: 5000,
      })
      .toBeGreaterThan(cancelsBeforePause);

    const resumeTtsBtn = page.getByRole("button", { name: /Resume/i }).first();
    await expect(resumeTtsBtn).toBeVisible({ timeout: 5000 });
    const speaksBeforeResume = await page.evaluate(() => window.__flmSpokenUtterances.length);
    await resumeTtsBtn.click();
    await expect
      .poll(async () => await page.evaluate(() => window.__flmSpokenUtterances.length), {
        timeout: 5000,
      })
      .toBeGreaterThan(speaksBeforeResume);

    const stopTtsBtn = page.getByRole("button", { name: /Stop Reading Aloud|Stop speech/i }).first();
    await expect(stopTtsBtn).toBeVisible({ timeout: 5000 });
    await stopTtsBtn.click();
    await expect(
      page.getByRole("button", { name: /Stop reading aloud.*Speaking/i }).first(),
    ).toBeHidden({ timeout: 5000 });

    // 5. Verify Stop & Attach Audio captures a real Web Audio MediaRecorder clip chip (`voice_recording_*.webm`)
    const unfoldBtn = page.getByRole("button", { name: /Show attachment, voice & slash tools/i });
    if (await unfoldBtn.isVisible()) {
      await unfoldBtn.click();
      await page.waitForTimeout(200);
    }
    await page.getByRole("button", { name: /Voice Input/i }).first().click();
    await expect(
      page.getByRole("button", { name: /Stop & Attach Audio/i }).first(),
    ).toBeVisible({ timeout: 10_000 });
    await page.waitForTimeout(750);
    await page.getByRole("button", { name: /Stop & Attach Audio/i }).first().click();
    await expect(
      page
        .getByRole("group", { name: /voice_recording_/i })
        .or(page.getByRole("button", { name: /voice_recording_/i }))
        .or(page.locator('[aria-label*="voice_recording_"]'))
        .first(),
    ).toBeAttached({ timeout: 10_000 });

    // 6. Verify Cancel recording discards interim dictation and restores clean empty composer
    if (await unfoldBtn.isVisible()) {
      await unfoldBtn.click();
      await page.waitForTimeout(200);
    }
    await page.getByRole("button", { name: /Voice Input/i }).first().click();
    await expect(
      page.getByRole("button", { name: /Stop & Attach Audio/i }).first(),
    ).toBeVisible({ timeout: 10_000 });
    await page.evaluate(() => {
      window.__flmEmitInterimHypothesis("Temporary cancelled phrase");
    });
    await page.waitForTimeout(200);
    await app.composerTextarea.click();
    await expect
      .poll(async () => (await app.composerTextarea.inputValue()).trim(), {
        timeout: 5000,
      })
      .toBe("Temporary cancelled phrase");

    // Click the close button right next to "Stop & Attach Audio" inside VoiceRecordingPill
    const stopAttachBox = await page
      .getByRole("button", { name: /Stop & Attach Audio/i })
      .first()
      .boundingBox();
    expect(stopAttachBox).not.toBeNull();
    if (stopAttachBox) {
      await page.mouse.click(
        stopAttachBox.x + stopAttachBox.width + 14,
        stopAttachBox.y + stopAttachBox.height / 2,
      );
    }
    await page.waitForTimeout(250);
    await app.composerTextarea.click();
    await expect
      .poll(async () => (await app.composerTextarea.inputValue()).trim(), {
        timeout: 5000,
      })
      .toBe("");

    expect(monitor.pageErrors).toEqual([]);
    expect(monitor.consoleErrors).toEqual([]);
  });

  test("never duplicates cumulative Chrome Android results, punctuation/contraction revisions, silence auto-restarts, or final result flushed on stop", async ({
    page,
  }) => {
    test.setTimeout(120_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const monitor = attachBrowserErrorMonitor(page);

    const app = new FlutterAppPage(page);
    await app.gotoApp("/?demo=true&ttft_ms=50&hf_base_url=origin");

    const voiceBtn = page.getByRole("button", { name: /Voice Input/i }).first();
    await expect(voiceBtn).toBeVisible({ timeout: 10_000 });
    await voiceBtn.click();
    await expect(
      page.getByRole("button", { name: /Stop Voice Dictation/i }).first(),
    ).toBeVisible({ timeout: 10_000 });

    // 1. Emit Chrome-for-Android style cumulative multi-entry results[] where each slot repeats the prior text.
    await page.evaluate(() => {
      window.__flmEmitResultSegments([
        { transcript: "hello", isFinal: true },
        { transcript: "hello world", isFinal: true },
        { transcript: "hello world how are you", isFinal: false },
      ]);
    });
    await page.waitForTimeout(120);
    // 2. Emit punctuation, contraction, and first-word revisions that previously copy-pasted the entire buffer.
    await page.evaluate(() => {
      window.__flmEmitResultSegments([
        { transcript: "Hello, world! How are you?", isFinal: true },
      ]);
    });
    await page.waitForTimeout(120);
    await page.evaluate(() => {
      window.__flmEmitInterimHypothesis("i am testing");
    });
    await page.waitForTimeout(100);
    await page.evaluate(() => {
      window.__flmEmitInterimHypothesis("I'm testing audio");
    });
    await page.waitForTimeout(100);
    await page.evaluate(() => {
      window.__flmEmitResultSegments([
        { transcript: "I'm testing audio", isFinal: true },
        { transcript: "I'm testing audio", isFinal: true },
        { transcript: "I'm testing, live audio.", isFinal: true },
      ]);
    });

    await app.composerTextarea.click();
    await expect
      .poll(async () => (await app.composerTextarea.inputValue()).trim(), {
        timeout: 5_000,
      })
      .toBe("I'm testing, live audio.");

    // 3. Simulate browser silence `end` -> auto-restart -> second sentence with overlapping words.
    const startsBeforeEnd = await page.evaluate(() => window.__flmGetSpeechStartCount());
    await page.evaluate(() => {
      window.__flmTriggerSpeechEnd();
    });
    await expect
      .poll(async () => await page.evaluate(() => window.__flmGetSpeechStartCount()), {
        timeout: 5_000,
      })
      .toBeGreaterThan(startsBeforeEnd);

    await page.evaluate(() => {
      window.__flmEmitResultSegments([
        { transcript: "live audio. Second sentence works cleanly.", isFinal: true },
      ]);
    });
    await page.waitForTimeout(150);
    await app.composerTextarea.click();
    await expect
      .poll(async () => (await app.composerTextarea.inputValue()).trim(), {
        timeout: 5_000,
      })
      .toBe("I'm testing, live audio. Second sentence works cleanly.");

    // 4. Stop dictation and confirm the transcript remains exact with zero duplication.
    await page.getByRole("button", { name: /Stop Voice Dictation/i }).first().click();
    await page.waitForTimeout(250);
    await app.composerTextarea.click();
    expect((await app.composerTextarea.inputValue()).trim()).toBe(
      "I'm testing, live audio. Second sentence works cleanly.",
    );

    // 4b. Verify multi-sentence dictation sharing scattered stopwords ("the", "audio" = 2/3)
    //     and post-pause interims sharing the first sentence's opening words never erase/suppress text.
    await app.newChatButton.click();
    await page.waitForTimeout(200);
    const unfoldBtnForMulti = page.getByRole("button", {
      name: /Show attachment, voice & slash tools/i,
    });
    if (await unfoldBtnForMulti.isVisible()) {
      await unfoldBtnForMulti.click();
      await page.waitForTimeout(150);
    }
    await page.getByRole("button", { name: /Voice Input/i }).first().click();
    await expect(
      page.getByRole("button", { name: /Stop Voice Dictation/i }).first(),
    ).toBeVisible({ timeout: 10_000 });
    await page.evaluate(() => {
      window.__flmEmitResultSegments([{ transcript: "Fix the audio.", isFinal: true }]);
    });
    await page.waitForTimeout(120);
    const startsBeforeSecondPause = await page.evaluate(() => window.__flmGetSpeechStartCount());
    await page.evaluate(() => {
      window.__flmTriggerSpeechEnd();
    });
    await expect
      .poll(async () => await page.evaluate(() => window.__flmGetSpeechStartCount()), {
        timeout: 5_000,
      })
      .toBeGreaterThan(startsBeforeSecondPause);
    await page.evaluate(() => {
      window.__flmEmitResultSegments([{ transcript: "Fix the", isFinal: false }]);
    });
    await page.waitForTimeout(120);
    await app.composerTextarea.click();
    await expect
      .poll(async () => (await app.composerTextarea.inputValue()).trim(), {
        timeout: 5_000,
      })
      .toBe("Fix the audio. Fix the");
    await page.evaluate(() => {
      window.__flmEmitResultSegments([
        { transcript: "Make sure the new audio input works.", isFinal: true },
      ]);
    });
    await page.waitForTimeout(120);
    await app.composerTextarea.click();
    await expect
      .poll(async () => (await app.composerTextarea.inputValue()).trim(), {
        timeout: 5_000,
      })
      .toBe("Fix the audio. Make sure the new audio input works.");
    await page.getByRole("button", { name: /Stop Voice Dictation/i }).first().click();
    await page.waitForTimeout(200);

    // 5. Clear draft, start a short utterance where the browser only flushes the final result inside recognition.stop().
    await app.newChatButton.click();
    await page.waitForTimeout(250);
    const unfoldBtn = page.getByRole("button", { name: /Show attachment, voice & slash tools/i });
    if (await unfoldBtn.isVisible()) {
      await unfoldBtn.click();
      await page.waitForTimeout(150);
    }
    await page.getByRole("button", { name: /Voice Input/i }).first().click();
    await expect(
      page.getByRole("button", { name: /Stop Voice Dictation/i }).first(),
    ).toBeVisible({ timeout: 10_000 });
    await page.evaluate(() => {
      window.__flmSetStopFlushTranscript("Short utterance flushed on stop");
    });
    await page.getByRole("button", { name: /Stop Voice Dictation/i }).first().click();
    await page.waitForTimeout(250);
    await app.composerTextarea.click();
    expect((await app.composerTextarea.inputValue()).trim()).toBe(
      "Short utterance flushed on stop",
    );

    // 6. Verify SpeechRecognition `network` error keeps recording open for Stop & Attach Audio
    //    and surfaces the specific network diagnostic (instead of generic permission error) on normal Stop.
    await app.newChatButton.click();
    await page.waitForTimeout(250);
    if (await unfoldBtn.isVisible()) {
      await unfoldBtn.click();
      await page.waitForTimeout(150);
    }
    await page.getByRole("button", { name: /Voice Input/i }).first().click();
    await expect(
      page.getByRole("button", { name: /Stop & Attach Audio/i }).first(),
    ).toBeVisible({ timeout: 10_000 });
    await page.evaluate(() => {
      window.__flmTriggerSpeechError("network");
    });
    await page.waitForTimeout(150);
    await expect(
      page.getByRole("button", { name: /Stop & Attach Audio/i }).first(),
    ).toBeVisible();
    await page.getByRole("button", { name: /Stop Voice Dictation/i }).first().click();
    await page.mouse.move(10, 10);
    await expect
      .poll(
        async () =>
          await app.containsSemanticsText(
            "could not reach the speech service (network error)",
          ),
        { timeout: 5_000 },
      )
      .toBe(true);

    const screenshotDir = process.env.SCREENSHOT_DIR;
    if (screenshotDir) {
      await page.screenshot({
        path: `${screenshotDir}/voice_network_diagnostic_rust_red.png`,
      });
    }

    expect(monitor.pageErrors).toEqual([]);
    expect(monitor.consoleErrors).toEqual([]);
  });
});
