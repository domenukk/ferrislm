import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { expect, Page, test } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";

const DEMO_URL = "/?demo=true&ttft_ms=50&hf_base_url=origin";
const LIVE_WEBGPU_URL = "/?hf_base_url=origin";

interface BrowserErrorMonitor {
  readonly pageErrors: string[];
  readonly consoleErrors: string[];
}

function attachErrorMonitor(page: Page): BrowserErrorMonitor {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];
  page.on("pageerror", (err) => pageErrors.push(err.message));
  page.on("console", (msg) => {
    if (msg.type() !== "error") return;
    const text = msg.text();
    if (/favicon\.(ico|png)|status of 404/i.test(text)) {
      return;
    }
    consoleErrors.push(text);
  });
  return { pageErrors, consoleErrors };
}

function rleCompress(input: Buffer): Buffer {
  const out: number[] = [];
  let i = 0;
  while (i < input.length) {
    const byte = input[i] ?? 0;
    let run = 1;
    while (i + run < input.length && input[i + run] === byte && run < 255) {
      run += 1;
    }
    if (run >= 4 || byte === 0xff) {
      out.push(0xff, run, byte);
    } else {
      for (let k = 0; k < run; k += 1) {
        out.push(byte);
      }
    }
    i += run;
  }
  return Buffer.from(out);
}

function buildNativeBinaryFlmState(bundleObj: Record<string, unknown>): Buffer {
  const plain = Buffer.from(JSON.stringify(bundleObj), "utf8");
  const rlePayload = rleCompress(plain);
  const sha256 = crypto.createHash("sha256").update(rlePayload).digest();
  const header = Buffer.alloc(52);
  header.write("FLMSTATE", 0, "ascii");
  header.writeUInt32LE(1, 8);
  header.writeUInt32LE(plain.length, 12);
  header.writeUInt32LE(0, 16);
  sha256.copy(header, 20);
  return Buffer.concat([header, rlePayload]);
}

async function saveShot(page: Page, fileName: string): Promise<void> {
  const dir = process.env.SCREENSHOT_DIR;
  if (!dir) return;
  fs.mkdirSync(dir, { recursive: true });
  await page.screenshot({ path: path.join(dir, fileName) });
}

test.describe("Web Cross-Format Binary FLMSTATE & Agentic Python Workflow E2E", () => {
  test("imports real native binary FLMSTATE v1 archive, rejects tampered archive, executes restored agentic Python script in Monty WASM generating live interactive HTML, and persists across reload", async ({
    page,
  }, testInfo) => {
    test.setTimeout(150_000);
    const monitor = attachErrorMonitor(page);
    await page.setViewportSize({ width: 1280, height: 800 });

    const digest = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
    const agentGeneratedCronPy = [
      "import json",
      "runs = [",
      "    {'tick': 1, 'battery': 88, 'action': 'ok'},",
      "    {'tick': 2, 'battery': 54, 'action': 'ok'},",
      "    {'tick': 3, 'battery': 13, 'action': 'wake'},",
      "]",
      "escalated = [r['tick'] for r in runs if r['action'] == 'wake']",
      "summary = {'total_ticks': len(runs), 'wake_ticks': escalated, 'min_battery': min(r['battery'] for r in runs)}",
      "print('[agentic_cron] ' + json.dumps(summary, sort_keys=True))",
    ].join("\n");

    const statusCardHtml = [
      "<!doctype html>",
      "<html><head><meta charset='utf-8'>",
      "<link rel='stylesheet' href='assets/dashboard.css'>",
      "<script src='assets/dashboard.js'></script>",
      "</head><body>",
      "<h1 id='dash-title'>Agentic Telemetry Board</h1>",
      "<p>Recurring Runs: <span id='tick-readout'>3</span></p>",
      "<button id='simulate-tick' type='button'>Run Next Tick</button>",
      "</body></html>",
    ].join("\n");

    const dashboardCss =
      "body { background: rgb(15, 23, 42); color: rgb(241, 245, 249); font-family: system-ui; } #dash-title { color: rgb(56, 189, 248); }";
    const dashboardJs = [
      "window.addEventListener('DOMContentLoaded', () => {",
      "  const btn = document.getElementById('simulate-tick');",
      "  const out = document.getElementById('tick-readout');",
      "  if (btn && out) {",
      "    btn.addEventListener('click', () => {",
      "      out.textContent = String(Number(out.textContent || '0') + 1);",
      "    });",
      "  }",
      "});",
    ].join("\n");

    const nativeArchive = buildNativeBinaryFlmState({
      manifest: {
        format_version: 1,
        exported_at_unix_ms: 1765002222000,
        source_workspace_root: "/data/user/0/com.ferrislm.app/files/flm_workspace",
        includes_secrets: false,
        section_digests: {
          config: digest,
          trajectories: digest,
          timers: digest,
          tasks: digest,
          grants: digest,
          session: digest,
        },
      },
      config: { sampling: { temperature: 0.3 } },
      conversations: [
        {
          conversation_id: "conv_phone_handoff_01",
          title: "Phone Recurring Guardian Handoff",
          preset: "assistant",
          created_at: 1765002000,
          updated_at: 1765002100,
          root: "n1",
          cursor: "n2",
          nodes: {
            n1: {
              id: "n1",
              parent: null,
              children: ["n2"],
              branch_id: "main",
              created_at: 1765002000,
              attachments: [],
              tool_timings: [],
              message: {
                id: "n1",
                role: "User",
                content: [{ Text: "Set up a recurring battery guardian on my phone." }],
                meta: {},
              },
            },
            n2: {
              id: "n2",
              parent: "n1",
              children: [],
              branch_id: "main",
              created_at: 1765002100,
              attachments: [],
              tool_timings: [],
              message: {
                id: "n2",
                role: "Assistant",
                content: [{ Text: "Scheduled agentic_cron.py every 5 minutes with Stage-0 wakeup." }],
                meta: { model: "gemma-4-e4b" },
              },
            },
          },
        },
      ],
      scheduled_timers: { tmr_phone_01: { timer_id: "tmr_phone_01" } },
      scheduled_scripts: { tsk_phone_01: { task_id: "tsk_phone_01" } },
      permission_grants: [{ grant_id: "grant_cal_01" }],
      session_state: {},
      box_vfs_files: {
        "agentic_cron.py": Array.from(Buffer.from(agentGeneratedCronPy, "utf8")),
        "dashboard.html": Array.from(Buffer.from(statusCardHtml, "utf8")),
        "assets/dashboard.css": Array.from(Buffer.from(dashboardCss, "utf8")),
        "assets/dashboard.js": Array.from(Buffer.from(dashboardJs, "utf8")),
      },
      box_vfs_dirs: ["logs", "logs/archive_empty"],
    });

    const validPath = testInfo.outputPath("phone-handoff-native-v1.flmstate");
    const tamperedPath = testInfo.outputPath("tampered-native-v1.flmstate");
    fs.writeFileSync(validPath, nativeArchive);
    const tamperedBytes = Buffer.from(nativeArchive);
    const lastIdx = tamperedBytes.length - 1;
    tamperedBytes[lastIdx] = (tamperedBytes[lastIdx] ?? 0) ^ 0x01;
    fs.writeFileSync(tamperedPath, tamperedBytes);

    const app = new FlutterAppPage(page);
    await app.gotoApp(DEMO_URL);

    // 1. Reject 1-bit SHA-256 tampered native binary .flmstate in the real browser UI!
    await page.getByRole("button", { name: /Add to workspace/i }).first().click();
    await page.waitForTimeout(250);
    await page.getByRole("menuitem", { name: /Export \/ Import Workspace/i }).first().click();
    await page.getByRole("tab", { name: /Import State/i }).first().click();
    await page.getByRole("radio", { name: /Replace All Existing State/i }).first().click();

    const [badChooser] = await Promise.all([
      page.waitForEvent("filechooser", { timeout: 15_000 }),
      page.getByRole("button", { name: /Select \.flmstate Archive/i }).first().click(),
    ]);
    await badChooser.setFiles(tamperedPath);
    await page.getByRole("button", { name: /Import State \(\.flmstate\)/i }).first().click();
    await expect(page.getByText(/SHA-256 integrity verification failed/i).first()).toBeVisible({
      timeout: 10_000,
    });

    // 2. Clear tampered selection, upload valid native binary `FLMSTATE` v1 archive, and verify live restoration!
    await page.getByRole("button", { name: /^Clear$/i }).first().click();
    await page.waitForTimeout(200);
    const [goodChooser] = await Promise.all([
      page.waitForEvent("filechooser", { timeout: 15_000 }),
      page.getByRole("button", { name: /Select \.flmstate Archive/i }).first().click(),
    ]);
    await goodChooser.setFiles(validPath);
    await page.getByRole("button", { name: /Import State \(\.flmstate\)/i }).first().click();
    await expect(page.getByText(/Import Succeeded/i).first()).toBeVisible({ timeout: 10_000 });
    await expect(page.getByText(/Conversations imported: 1/i).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByText(/Scheduled timers rearmed: 1/i).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByText(/Permission grants loaded: 1/i).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByText(/Workspace files restored: 4/i).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByText(/Scheduled scripts restored: 2/i).first()).toBeVisible({
      timeout: 10_000,
    });
    await saveShot(page, "24_01_cross_format_binary_import_succeeded.png");

    await page.keyboard.press("Escape");
    await page.waitForTimeout(350);

    // Verify restored workspace files & empty dirs appear immediately without reload
    await expect(page.getByRole("button", { name: /agentic_cron\.py/i }).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByRole("button", { name: /dashboard\.html/i }).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByRole("button", { name: /\blogs\b/i }).first()).toBeVisible({
      timeout: 10_000,
    });

    // 3. Execute the restored `agentic_cron.py` right inside the browser's embedded Rust/WASM Monty Python runner!
    await page
      .getByRole("button", { name: /agentic_cron\.py/i })
      .first()
      .click({ position: { x: 40, y: 14 } });
    await page.waitForTimeout(350);
    const runBtn = page.getByRole("button", { name: /^Run$/i }).first();
    await expect(runBtn).toBeVisible({ timeout: 10_000 });
    await runBtn.click();
    await expect(
      page
        .getByText(
          /\[agentic_cron\] \{"min_battery": 13, "total_ticks": 3, "wake_ticks": \[3\]\}/,
        )
        .first(),
    ).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText(/EXIT 0/i).first()).toBeVisible({ timeout: 10_000 });
    await saveShot(page, "24_02_restored_agentic_python_executed.png");

    // 4. Reload onto live WebGPU mode: verify the imported phone conversation (`2 msgs`) appears in sidebar,
    //    open it, and verify both restored message bubbles render live in the chat viewport!
    await app.gotoApp(LIVE_WEBGPU_URL);
    await app.ensureModelReady();
    const handoffConvItem = page
      .getByRole("button", { name: /Phone Recurring Guardian[\s\S]*Handoff/i })
      .first();
    await expect(handoffConvItem).toBeVisible({ timeout: 15_000 });
    await expect(handoffConvItem).toHaveAccessibleName(/2 msgs/i);
    await handoffConvItem.click({ position: { x: 40, y: 18 } });
    await page.waitForTimeout(400);
    await expect(
      page.getByText(/Set up a recurring battery guardian on my phone\./i).first(),
    ).toBeVisible({ timeout: 10_000 });
    await expect
      .poll(
        async () =>
          await app.containsSemanticsText(
            "Scheduled agentic_cron.py every 5 minutes with Stage-0 wakeup.",
          ),
        { timeout: 10_000 },
      )
      .toBe(true);

    // Open the right-hand Files inspector (or primary Files view) -> open `dashboard.html` -> Preview -> verify linked CSS & live tick button!
    const filesBtn = page.getByRole("button", { name: /^Files\b/i }).first();
    const dashboardVisible = await page
      .getByRole("button", { name: /dashboard\.html/i })
      .first()
      .isVisible();
    if (!dashboardVisible) {
      await filesBtn.click();
      await page.waitForTimeout(UI_CONSTANTS.DEFAULT_WAIT_MS);
    }
    await page
      .getByRole("button", { name: /dashboard\.html/i })
      .first()
      .click({ position: { x: 40, y: 14 } });
    await page.waitForTimeout(350);
    const previewBtn = page.getByRole("button", { name: /^Preview$/i }).first();
    if (await previewBtn.isVisible()) {
      await previewBtn.click();
      await page.waitForTimeout(450);
    }
    const frame = page.frameLocator("iframe").first();
    await expect(frame.locator("#dash-title")).toHaveText("Agentic Telemetry Board", {
      timeout: 15_000,
    });
    const titleColor = await frame
      .locator("#dash-title")
      .evaluate((el) => window.getComputedStyle(el).color);
    expect(titleColor).toBe("rgb(56, 189, 248)");
    await frame.locator("#simulate-tick").click();
    await expect(frame.locator("#tick-readout")).toHaveText("4");
    await saveShot(page, "24_03_agentic_dashboard_preview_and_handoff.png");

    expect(monitor.pageErrors).toEqual([]);
    expect(monitor.consoleErrors).toEqual([]);
  });
});
